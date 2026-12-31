"""The battles: many at once in the simulator, and the choice of a move from the network's answer."""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch

from .paths import PATHS, ROOT

os.environ.setdefault("JAVA_HOME", str(PATHS["java"]))
sys.path.insert(0, str(PATHS["crforge"] / "python"))
from crforge_env.vector import LadderConfig, SideSetup, VectorBattle  # noqa: E402

SLOTS, TILES = {"normal": 0, "evo": 1, "hero": 2}, 576
ABILITY = 1 + 4 * TILES
HOG = {"slug": "hog-26", "cards": ["Cannon", "Skeletons", "Musketeer", "Fireball", "HogRider", "IceGolemite", "IceSpirits", "Log"],
       "slots": ["evo", "evo", "hero"] + ["normal"] * 5, "tower": "King_PrincessTowers"}


def pool(path=ROOT / "hog26/data/decks.json") -> tuple[list[dict], np.ndarray]:
    d = json.loads(Path(path).read_text(encoding="utf-8"))["decks"]
    w = np.array([x["weight"] for x in d])
    return d, w / w.sum()


def simulator(count: int, threads: int = 6, level: int = 16) -> VectorBattle:
    return VectorBattle(count, threads, install=PATHS["crforge"] / "env/build/install/env", tables=PATHS["tables"],
                        config=LadderConfig(level=level, tower_level=level))


def start(v: VectorBattle, decks0: list[dict], decks1: list[dict], seeds) -> None:
    v.reset([int(s) for s in seeds], [d["cards"] for d in decks0], [d["cards"] for d in decks1], [[SLOTS[s] for s in d["slots"]] for d in decks0],
            [[SLOTS[s] for s in d["slots"]] for d in decks1], [SideSetup(towers=d["tower"]) for d in decks0], [SideSetup(towers=d["tower"]) for d in decks1])


def open_masks(o: np.ndarray, m: np.ndarray) -> np.ndarray:
    """The simulator's masks, less an ability already on its way."""
    m = m.astype(bool)
    m[:, ABILITY] &= o[:, 101 + 5] <= 0
    m[:, ABILITY + 1] &= o[:, 107 + 5] <= 0
    return m


def log_probs(o, first, tile, masks, temperature: float, sharp: bool = True):
    """The choice as it is played: whether to play now, then which card and where. ``sharp`` is GolemSmash v3's rule: the first
    question 2.3 times sharper, and a push to play as the elixir fills up."""
    cards = masks[:, 1:ABILITY].view(-1, 4, TILES)
    can = torch.cat([cards.any(2), masks[:, ABILITY:]], 1)
    wait = first[:, 0].clamp(-30, -1e-6)
    act = torch.log(-torch.expm1(wait)) - wait
    if sharp:
        free = ((o[:, 2] - o[:, 3]) / 10000).clamp(0, 10)
        act = -1.8 + 2.3 * (act + 1.8) + ((free - 9.2) / .8).clamp(0, 1)
    pick = torch.log_softmax(torch.where(can, first[:, 1:].clamp(min=-60) / temperature, -1e9), 1)
    tile = torch.log_softmax(torch.where(cards, tile.clamp(min=-60) / temperature, -1e9), 2)
    return torch.nn.functional.logsigmoid(-act), torch.nn.functional.logsigmoid(act), pick, tile


def sample(o, first, tile, masks, temperature: float, sharp: bool = True):
    wait, act, pick, tile = log_probs(o, first, tile, masks, temperature, sharp)
    n = torch.arange(len(wait), device=wait.device)
    c = torch.multinomial(pick.exp(), 1)[:, 0]
    s = c.clamp(max=3)
    t = torch.multinomial(tile[n, s].exp().clamp(min=1e-30), 1)[:, 0]
    go = torch.rand_like(wait) >= wait.exp()
    a = torch.where(go, torch.where(c < 4, 1 + s * TILES + t, ABILITY + c - 4), 0)
    return a, torch.where(go, act + pick[n, c] + torch.where(c < 4, tile[n, s, t], 0.0), wait)


class Player:
    """A model of the family: its weights, or a list of them with the rule that says who answers."""

    def __init__(self, engine, weights, name: str, temperature: float = .25, sharp: bool = True, choose=None):
        self.engine, self.weights, self.name, self.t, self.sharp, self.choose = engine, weights if choose else [weights], name, temperature, sharp, choose

    def act(self, o: np.ndarray, m: np.ndarray) -> np.ndarray:
        out = np.zeros(len(o), np.int32)
        who = self.choose(o) if self.choose else np.zeros(len(o), int)
        for k, w in enumerate(self.weights):
            i = np.flatnonzero(who == k)
            if len(i):
                self.engine.use(w, (self.name, k))
                first, tile = self.engine(o[i], m[i])[:2]
                out[i] = sample(torch.from_numpy(o[i, :4]).cuda(), first, tile, torch.from_numpy(m[i]).cuda(), self.t, self.sharp)[0].cpu().numpy()
        return out

    def sit(self, v, envs, sides, decks, level: int = 16):
        return Seated(self, v, envs, sides)


class Seated:
    """A player without memory on one side of some battles."""

    def __init__(self, player: Player, v: VectorBattle, envs, sides):
        self.player, self.v, self.envs, self.sides = player, v, envs, sides

    def act(self, new: np.ndarray) -> np.ndarray:
        o = self.v.observations[self.envs, self.sides]
        m = open_masks(o, self.v.masks[self.envs, self.sides])
        out, i = np.zeros(len(o), np.int32), np.flatnonzero(m[:, 1:].any(1))
        if len(i):
            out[i] = self.player.act(o[i], m[i])
        return out


def by_deck(table: np.ndarray):
    """GolemSmash v3's rule: its first network once enough cards of a deck of its list are seen, the second otherwise."""
    def choose(o):
        seen = o[:, 28:36]
        c = (seen >= 0).sum(1)
        miss = c - table[np.clip(seen + 1, 0, 1677)].sum(1).max(1)
        return np.where((c >= 4) & (miss <= .5) | (c >= 6) & (miss <= 1.5), 0, 1)
    return choose


def interval(wins: float, games: int) -> tuple[float, float]:
    p = (wins + 1) / (games + 2)
    return 100 * wins / max(games, 1), 196 * math.sqrt(p * (1 - p) / (games + 2))


def matches(a, b, decks_a: list[dict], decks_b: list[dict], seed: int = 1, threads: int = 6, level: int = 16, max_steps: int = 1300, who=None, numbers=None) -> np.ndarray:
    """One battle for each pair of decks, the sides in turn, against ``b``, or ``b[who]`` for a list of players: a's result, 1, .5 or 0 (NaN for a battle the simulator could not finish).
    ``numbers``: which battles of the seed these are, when only a part is played."""
    n = len(decks_a)
    v, side, e = simulator(n, threads, level), np.arange(n) % 2, np.arange(n)
    start(v, [decks_a[i] if side[i] == 0 else decks_b[i] for i in e], [decks_b[i] if side[i] == 0 else decks_a[i] for i in e], seed * 100003 + (e if numbers is None else numbers))
    pa, at = a.sit(v, e, side, decks_a, level), [np.flatnonzero(who == k) for k in range(len(b))] if who is not None else [e]
    others = [(i, p.sit(v, i, 1 - side[i], [decks_b[j] for j in i], level)) for i, p in zip(at, b if who is not None else [b]) if len(i)]
    out, info, on, new, over = np.full(n, np.nan), v.schema.info, np.ones(n, bool), np.ones(n, bool), np.zeros(n, bool)
    for _ in range(max_steps):
        v.actions[e, side] = pa.act(new)
        for i, p in others:
            v.actions[i, 1 - side[i]] = p.act(new[i])
        v.step()
        new, over = over, v.dones != 0             # a battle that is over takes a step to begin again
        for i in e[on & over]:
            out[i] = result(v, info, i, side[i])
        on &= ~over
        if not on.any():
            break
    v.close()
    return out


def full(o: np.ndarray) -> np.ndarray:
    """Whose elixir bar is full: what comes now is lost."""
    return o[..., 2] >= 99000


def opens(player, count: int = 64, seed: int = 1, threads: int = 6, level: int = 16, steps: int = 120) -> np.ndarray:
    """Hog 2.6 against itself: in which battles somebody plays a card in the first ``steps`` moments, half a minute."""
    v, e = simulator(count, threads, level), np.arange(count)
    start(v, [HOG] * count, [HOG] * count, seed * 100003 + e)
    both, new, played = [player.sit(v, e, np.full(count, s), [HOG] * count, level) for s in (0, 1)], np.ones(count, bool), np.zeros(count, bool)
    for _ in range(steps):
        for s, p in enumerate(both):
            v.actions[e, s] = p.act(new)
        played |= (v.actions[e] > 0).any(1)
        if played.all():
            break
        v.step()
        new[:] = False
    v.close()
    return played


def result(v: VectorBattle, info: dict, e: int, side: int) -> float:
    won, bad = v.infos[e][info["winner"]], v.infos[e][info["fault"]]
    return np.nan if bad or won < 0 else .5 if won == 2 else float(won == side)

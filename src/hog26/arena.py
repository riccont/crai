"""Many battles at once: worker processes step the envs, the main process runs the networks in batches.

Training (``hog26.league``) and evaluation (``hog26.evaluate``) both play through this file, so the model is fed the same
way in both. Seats in here are "agent" (the model being trained or judged) and "opponent", whatever side they sit on.

Envs are split into two groups: while the workers step one, the networks answer the other.
"""
from __future__ import annotations

import gc
import multiprocessing as mp
import sys
import traceback
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass, field
from multiprocessing import shared_memory

import numpy as np

from hog26 import compat
from hog26 import env as E

GHOST = -1                                       # an opponent driven by a recorded script, not a network
GHOST_PATIENCE = 12                              # decisions a ghost waits for a play to become legal before skipping it
SIDES = ("blue", "red")


@dataclass(frozen=True)
class Script:
    """One side of a recorded match: what was played, when and where, in the engine's absolute frame."""
    side: E.Side                                 # deck in the order it was dealt
    team: int                                    # the side it was recorded on
    events: tuple[tuple[int, str, str, int, int], ...]     # tick, kind, card, x, y
    tag: str = ""


@dataclass(frozen=True)
class Episode:
    agent: E.Side
    opponent: E.Side
    agent_team: int
    net: int                                     # which network plays the opponent, or GHOST
    seed: int
    label: str                                   # what the result is counted under
    script: Script | None = None
    then_net: int | None = None                  # a network takes over when the script runs out (training only)
    tags: dict = field(default_factory=dict)


class Ghost:
    """Plays a script open-loop. It does not react: a play that is not legal is waited for, then skipped."""

    def __init__(self, script: Script, ids: dict[str, int], delay: int):
        self.todo, self.ids, self.delay = list(script.events), ids, delay
        self.team, self.tried, self.made, self.skipped = script.team, 0, 0, 0

    def act(self, state, team: int, mask) -> int:
        if not self.todo or self.todo[0][0] - self.delay - 1 > state.tick + 2:
            return 0
        _, kind, card, x, y = self.todo[0]
        me, a = state.players[team], None
        if kind == "ability":
            ks = [k for k, r in enumerate(me.abilities) if (r[3] == self.ids[card] if card else mask[E.button_action(k)])]
            a = E.button_action(ks[0]) if len(ks) == 1 else None
        elif self.ids[card] in me.hand:
            a = E.encode(me.hand.index(self.ids[card]), *E.tile_of(x, y, self.team))     # own-frame tile: side-free
        if a is not None and mask[a]:
            self.todo.pop(0)
            self.tried, self.made = 0, self.made + 1
            return a
        self.tried += 1
        if self.tried > GHOST_PATIENCE:
            self.todo.pop(0)
            self.tried, self.skipped = 0, self.skipped + 1
        return 0


def _layout(spec: dict, n: int) -> tuple[dict, int]:
    """Byte offsets of the shared arrays. Observations are [env, seat, ...]; seat 0 is the agent."""
    out, at = {}, 0
    full = {f"o_{k}": ((n, 2, *shape), dt) for k, (shape, dt) in spec.items()} | {
        "action": ((n, 2), "int32"), "reward": ((n,), "float32"), "done": ((n,), "bool"),
        "live": ((n,), "bool"), "start": ((n,), "bool"), "net": ((n,), "int32"),
        "where": ((n, 2), "int64")}                                # (battle, decision) of the decision to make next
    for k, (shape, dt) in full.items():
        out[k] = (shape, dt, at)
        at += (int(np.prod(shape)) * np.dtype(dt).itemsize + 63) // 64 * 64
    return out, at


def _views(layout: dict, buf) -> dict[str, np.ndarray]:
    return {k: np.ndarray(shape, dt, buf, at) for k, (shape, dt, at) in layout.items()}


class _Slot:
    """One env inside a worker."""

    def __init__(self, index: int, views: dict, reward: dict | None):
        self.i, self.v = index, views
        self.env = E.make(reward=E.reward_fn(reward), quick=True)
        self.new: list[tuple[int, dict]] = []                      # (seat, observation) to put in the shared arrays
        self.ep: Episode | None = None
        self.n, self.k, self.credits = 0, 0, []                    # battles begun here, decisions in this one, credits due
        w = reward or {}
        self.credit = None
        if w.get("play_elixir") or w.get("play_tower"):
            from hog26.credit import PlayCredit
            self.credit = PlayCredit(self.env.env.engine, w.get("play_elixir", 0.0), w.get("play_tower", 0.0))

    def begin(self, ep: Episode | None) -> None:
        self.ep = ep
        self.v["live"][self.i], self.v["start"][self.i] = ep is not None, True
        if ep is None:
            return
        self.n, self.k = self.n + 1, 0
        self.v["where"][self.i] = self.n, 0
        if self.credit:
            self.credit.reset(ep.agent_team)
        sides = (ep.agent, ep.opponent) if ep.agent_team == 0 else (ep.opponent, ep.agent)
        unread = ep.script is not None and ep.then_net is None              # a ghost to the end needs no inputs
        obs, _ = self.env.reset(E.Matchup(*sides, shuffle=0 if ep.script else 1), ep.seed,
                                blind=(SIDES[1 - ep.agent_team],) if unread else ())
        self.ghost = Ghost(ep.script, self.env.ids, self.env.delay) if ep.script else None
        self.who = (SIDES[ep.agent_team], SIDES[1 - ep.agent_team])
        self.v["net"][self.i] = ep.net
        self.show(obs)

    def show(self, obs) -> None:
        self.foe_mask = obs[self.who[1]]["action_mask"]
        self.new = [(seat, obs[self.who[seat]]) for seat in ((0, 1) if self.v["net"][self.i] != GHOST else (0,))]

    def step(self) -> dict | None:
        """One decision for both seats. Returns the result when the battle ends."""
        i, v = self.i, self.v
        v["start"][i] = False
        mine, theirs = (int(a) for a in v["action"][i])
        if v["net"][i] == GHOST:
            theirs = self.ghost.act(self.env.env.battle_state, 1 - self.ep.agent_team, self.foe_mask)
            if not self.ghost.todo and self.ep.then_net is not None:
                v["net"][i] = self.ep.then_net
        prev = self.env.env.battle_state
        obs, rew, _, _, info = self.env.env.step({self.who[0]: mine, self.who[1]: theirs})
        v["reward"][i], v["done"][i] = rew[self.who[0]], not self.env.env.agents
        if self.credit:
            self.credits += [(self.n, k, x) for k, x in self.credit.see(self.k, prev, self.env.env.battle_state,
                                                                        self.env.env.last_results)]
        self.k += 1
        v["where"][i] = self.n, self.k
        if self.env.env.agents:
            self.show(obs)
            return None
        x = info[self.who[0]]
        out = {"env": i, "label": self.ep.label, "team": self.ep.agent_team, "outcome": int(x["outcome"]),
               "crowns": (x["own_crowns"], x["enemy_crowns"]), "tick": x["tick"],
               "tower_hp": (x["own_tower_hp_frac"], x["enemy_tower_hp_frac"]), "leak": x["elixir_leak_steps"],
               **self.ep.tags}
        if self.ghost:
            out |= {"ghost_made": self.ghost.made, "ghost_skipped": self.ghost.skipped}
        return out


def _share(slots: list[_Slot], bulk, views: dict) -> None:
    """The new observations of all these envs, made into arrays together."""
    todo = [(s.i, seat, o) for s in slots for seat, o in s.new]
    for s in slots:
        s.new = []
    if todo:
        at, seat = np.array([t[0] for t in todo]), np.array([t[1] for t in todo])
        for k, x in bulk.many([t[2] for t in todo]).items():
            views[f"o_{k}"][at, seat] = x


def _worker(conn, name: str, layout: dict, mine: list[list[int]], reward: dict | None) -> None:
    from hog26.quick import Bulk
    shm = shared_memory.SharedMemory(name=name)
    compat.full_speed(helper=True)
    try:
        views = _views(layout, shm.buf)
        slots = {i: _Slot(i, views, reward) for group in mine for i in group}
        bulk = Bulk(next(iter(slots.values())).env.env.obs_builder)
        gc.freeze()                                                # the card tables never go away: do not look at them again
        gc.set_threshold(50_000, 20, 100)
        conn.send(("ready", None))
        spare: dict[int, Episode | None] = {}
        while True:
            msg = conn.recv()
            if msg is None:
                return
            kind, group, episodes = msg
            if kind == "begin":
                for i, ep in episodes.items():
                    slots[i].begin(ep)
                _share([slots[i] for i in episodes], bulk, views)
                conn.send(("ok", []))
                continue
            spare.update(episodes)
            over = []
            for i in mine[group]:
                if not views["live"][i]:
                    views["done"][i] = False
                    continue
                r = slots[i].step()
                if slots[i].credits:                               # what earlier plays earned, for the league to write back
                    over.append({"env": i, "credit": slots[i].credits})
                    slots[i].credits = []
                if r is not None:
                    over.append(r)
                    slots[i].begin(spare.pop(i))
            _share([slots[i] for i in mine[group]], bulk, views)
            conn.send(("ok", over))
    except (KeyboardInterrupt, EOFError):
        pass
    except Exception:
        conn.send(("error", traceback.format_exc()))
    finally:
        views = slots = None
        try:
            shm.close()
        except BufferError:
            pass


@contextmanager
def _light_start():
    """A spawned process imports the main script again, and with it PyTorch: 500 MB per worker for nothing. Workers only
    need this module, so the main script is hidden while they start."""
    main = sys.modules["__main__"]
    kept = {k: getattr(main, k, None) for k in ("__spec__", "__file__")}
    try:
        main.__spec__ = main.__file__ = None
        yield
    finally:
        for k, x in kept.items():
            setattr(main, k, x)


class Arena:
    """``source(env)`` gives an env's next Episode, or None to leave it idle."""

    def __init__(self, workers: int, per_group: int, source: Callable[[int], Episode | None],
                 reward: dict | None = None):
        from hog26.obs import Packer
        probe = E.make()
        self.num_cards, self.ids, self.stamp = probe.num_cards, probe.ids, probe.stamp
        side = E.Side(("Knight", "Archer", "Giant", "Musketeer", "Fireball", "Arrows", "MiniPekka", "Minions"),
                      ("base",) * 8, (16,) * 8)
        pack = Packer(probe.env.obs_builder)
        one = pack(probe.reset(E.Matchup(side, side), 0)[0]["blue"])
        self.keys, self.n, self.source = list(one), 2 * workers * per_group, source
        self.credits: list[tuple[int, int, int, float]] = []
        layout, size = _layout({k: (x.shape, x.dtype.str) for k, x in one.items()}, self.n)
        self.shm = shared_memory.SharedMemory(create=True, size=size)
        self.v = _views(layout, self.shm.buf)
        self.v["live"][:] = False
        half = self.n // 2
        self.group = [slice(0, half), slice(half, self.n)]
        ctx = mp.get_context("spawn")
        self.conns, self.procs, self.mine = [], [], []
        for w in range(workers):
            mine = [list(range(g * half + w * per_group, g * half + (w + 1) * per_group)) for g in (0, 1)]
            a, b = ctx.Pipe()
            p = ctx.Process(target=_worker, args=(b, self.shm.name, layout, mine, reward), daemon=True)
            with _light_start():
                p.start()
            b.close()
            self.conns.append(a)
            self.procs.append(p)
            self.mine.append(mine)
        for c in self.conns:
            self._answer(c)
        self.fresh: list[dict] = [{} for _ in self.conns]
        for c, mine in zip(self.conns, self.mine):
            c.send(("begin", 0, {i: source(i) for g in mine for i in g}))
        for w, c in enumerate(self.conns):
            self._answer(c)
            self.fresh[w] = {i: source(i) for g in self.mine[w] for i in g}

    @staticmethod
    def _answer(c):
        kind, x = c.recv()
        if kind == "error":
            raise RuntimeError(f"an arena worker failed:\n{x}")
        return x

    def obs(self, rows, seat: int) -> dict[str, np.ndarray]:
        return {k: self.v[f"o_{k}"][rows, seat] for k in self.keys}

    def send(self, g: int) -> None:
        """Start stepping group ``g`` with the actions in ``v["action"]``."""
        for w, c in enumerate(self.conns):
            c.send(("step", g, self.fresh[w]))
            self.fresh[w] = {}

    def wait(self, g: int) -> list[dict]:
        """Finish stepping group ``g``: the battles that ended. Their envs already show the next battle. Play credits go
        to ``self.credits`` as (env, battle, decision, value), the battle counted from 1 per env."""
        over = []
        for w, c in enumerate(self.conns):
            for r in self._answer(c):
                if "credit" in r:
                    self.credits += [(r["env"], *x) for x in r["credit"]]
                    continue
                over.append(r)
                self.fresh[w][r["env"]] = self.source(r["env"])
        return over

    def close(self) -> None:
        for c in self.conns:
            try:
                c.send(None)
            except (BrokenPipeError, OSError):
                pass
        for p in self.procs:
            p.join(10)
            if p.is_alive():
                p.terminate()
        self.v = None
        try:
            self.shm.close()
            self.shm.unlink()
        except (BufferError, FileNotFoundError):
            pass

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


@contextmanager
def playing(dev):
    """Around a whole stretch of play: the weights are then turned to half precision once, not at every decision. They must
    not change inside."""
    import torch
    with torch.no_grad(), torch.autocast(dev.type, torch.bfloat16, enabled=dev.type == "cuda"):
        yield


class Player:
    """A network with one memory per env. This is how a model plays, in training and in evaluation."""

    def __init__(self, net, n: int, device, greedy: bool = False):
        import torch
        self.net, self.dev, self.greedy = net, torch.device(device), greedy
        self.h = torch.zeros(1, n, net.hp["core"], device=self.dev)

    def act(self, obs: dict, rows: np.ndarray, start: np.ndarray):
        """rows: env numbers. Returns actions, their log-probability and the values, as numpy arrays. The card is chosen
        first and then its tile, so only the battles that play a card need a map."""
        import torch

        from hog26 import model as M

        def choose(logp):
            a = logp.argmax(-1) if self.greedy else torch.multinomial(logp.exp(), 1).squeeze(-1)
            return a, logp.gather(-1, a[:, None]).squeeze(-1)
        with playing(self.dev):
            b = M.prepare({k: x[:, None] for k, x in obs.items()}, start[:, None])
            t = M.unload(*M.load(b.t | {"rows": np.asarray(rows, np.int64)}), self.dev)
            at, b.t = t.pop("rows"), t
            c = self.net.core(b, self.h[:, at])
            self.h[:, at] = c.memory.to(self.h.dtype)
            what, lp = choose(c.what)
            what, lp, val = torch.stack([what.float(), lp, c.value]).cpu().numpy()
            what = what.astype(np.int64)
            act = np.where(what > M.SLOTS, what - M.SLOTS + M.SLOTS * M.N_TILES, 0)
            on = np.flatnonzero((what > 0) & (what <= M.SLOTS))
            if len(on):
                w = M.Where(**M.unload(*M.load(M.pick(b, on, what[on] - 1)), self.dev))
                tile, more = torch.stack([x.float() for x in choose(self.net.tiles(c, w))]).cpu().numpy()
                act[on] = 1 + (what[on] - 1) * M.N_TILES + tile.astype(np.int64)
                lp[on] += more
            return act, lp, val

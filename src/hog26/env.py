"""The training environment: RoyaleGym's two-seat battle on the pinned RoyaleSim engine.

- Engine: ``RustEngine`` with the pinned client's arms; the command delay (configs/engine.yaml) is given to the
  engine's CONSTRUCTOR, so it holds before the first reset, and ``make`` checks the engine reports it.
- Observation: ``hog26.obs.FullObs``: one input contract for training and play (the opponent's elixir is COUNTED, its
  hand and cycle deduced), a switch for early information, and the hidden truth for the critic only.
- Tower troops: RoyaleGym's MatchSetup has none, so ``Engine`` hands them to RoyaleSim's reset itself.
- Actions: ``TileActionParser(ability_buttons=True)``: no-op, 4 hand slots x 18 x 32 tiles, then the ability buttons.
- Decks with forms and levels come from a ``Matchup`` per episode (``hog26.env.Matchups``).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from royalegym import ClashParallelEnv, MatchSetup, RustEngine, StateMutator, TileActionParser, WinLossReward
from royalegym.reward import CombinedReward, CrownReward, ElixirTradeReward, RewardFunction, TowerHPReward
from royalegym.rust_engine import client_overrides

from hog26 import compat
from hog26.catalog import FORMS
from hog26.obs import OBS_KW, FullObs

DECISION_MS = 250                  # 5 ticks: a Log or an Ice Spirit answer can't wait half a second


class _TowerTroops:
    """The raw battle, with ``tower_troops`` added to the one ``reset`` call it is used for."""

    def __init__(self, raw, troops):
        self._raw = raw

        def reset(*args, **kw):
            return raw.reset(*args, tower_troops=troops, **kw)
        reset.__text_signature__ = raw.reset.__text_signature__      # RoyaleGym reads it to see what reset takes
        self.reset = reset

    def __getattr__(self, name):
        return getattr(self._raw, name)


class Engine(RustEngine):
    tower_troops: list = [None, None]

    def reset(self, seed, setup):
        raw = self._battle
        self._battle = _TowerTroops(raw, list(self.tower_troops))
        try:
            super().reset(seed, setup)
        finally:
            self._battle = raw


@dataclass(frozen=True)
class Side:
    cards: tuple[str, ...]          # 8 engine names, in deal order when shuffle is off
    forms: tuple[str, ...]          # base | evolution | hero
    levels: tuple[int, ...]
    tower_level: int = 16
    tower_troop: str | None = None  # None = Tower Princess, or Cannoneer / DaggerDuchess / ChefTower
    early: bool = True              # this side gets the early information (hog26.obs)


@dataclass(frozen=True)
class Matchup:
    blue: Side
    red: Side
    shuffle: int = 1                # 0 dealt in the listed order (a replay's deal), 1 shuffled


class Matchups(StateMutator):
    """Hands the env the next episode's decks; ``next`` is set by the caller before each reset."""

    def __init__(self, ids: dict[str, int]):
        self.ids = ids
        self.next: Matchup | None = None

    def build(self, rng, cards):
        m = self.next
        if m is None:
            raise RuntimeError("no matchup set for this episode")
        s = (m.blue, m.red)
        return MatchSetup(decks=[[self.ids[c] for c in x.cards] for x in s], shuffle=int(m.shuffle),
                          forms=[[FORMS[f] for f in x.forms] for x in s], levels=[list(x.levels) for x in s],
                          tower_levels=[x.tower_level for x in s])


class TowerHP(TowerHPReward):
    """The same numbers; most steps no tower is hit, and then nothing is added up."""

    def get_reward(self, team, prev, state, results):
        if all(p.tower_hp == q.tower_hp and p.tower_max_hp == q.tower_max_hp for p, q in zip(prev.players, state.players)):
            return 0.0
        return super().get_reward(team, prev, state, results)


# A unit's hit points against its card's row in the catalogue, by level. The catalogue lists one level, and RoyaleGym's
# elixir trade prices a unit only when its hit points equal the row's: at level 16 no unit did (35,489 of 35,489 in 12
# random meta battles), so the term paid nothing for kills and charged every spell. Measured: 1.595 to 1.605 at level 16
# for every card's own unit. Units a card produces (a Witch's skeletons, a Goblin Gang's spear goblins) stay unpriced.
LEVEL_HP = {16: 1.598}


class LevelElixirTrade(ElixirTradeReward):
    """RoyaleGym's elixir trade with units priced at their level (``LEVEL_HP``; other levels as RoyaleGym prices them)."""

    def unit_value(self, e):
        row = self.own_unit.get(e.card_id)
        scale = LEVEL_HP.get(getattr(e, "level", 0))
        if row is None or scale is None or (e.radius, e.flying) != row[1:]:
            return super().unit_value(e)
        return self.value[e.card_id] if abs(e.max_hp - row[0] * scale) <= max(2.0, 0.01 * e.max_hp) else 0


class ElixirTrade(LevelElixirTrade):
    """The same numbers. Most steps nothing dies and no spell is cast, which is seen at once, for both sides."""
    _step: tuple = (None, None, False)

    def get_reward(self, team, prev, state, results):
        if self._step[0] is not prev or self._step[1] is not state:
            quiet = not results and not {e.uid for e in prev.entities} - {e.uid for e in state.entities}
            self._step = (prev, state, quiet)
        return 0.0 if self._step[2] else super().get_reward(team, prev, state, results)


class NoReward(RewardFunction):
    """For building training files, where nobody reads it."""

    def get_reward(self, team, prev, state, results):
        return 0.0


def reward_fn(cfg: dict | None = None):
    """Win/loss and crown differential, plus small shaping (tower damage, elixir trades). Weights in configs."""
    cfg = cfg or {"win": 1.0, "crown": 0.25, "tower_hp": 0.5, "elixir_trade": 0.02}
    return CombinedReward([(WinLossReward(), cfg["win"]), (CrownReward(), cfg["crown"]),
                           (TowerHP(), cfg["tower_hp"]), (ElixirTrade(), cfg["elixir_trade"])])


@dataclass
class Env:
    env: ClashParallelEnv
    mutator: Matchups
    ids: dict[str, int]
    delay: int
    stamp: dict = field(default_factory=dict)

    @property
    def num_cards(self) -> int:
        return len(self.ids)

    def reset(self, matchup: Matchup, seed: int, blind: tuple[str, ...] = ()):
        """``blind``: sides ("blue", "red") nobody reads this battle. They only get the action mask, which is quicker."""
        self.mutator.next = matchup
        sides = (matchup.blue, matchup.red)
        self.env.engine.tower_troops = [s.tower_troop for s in sides]
        self.env.obs_builder.tower_info = [(s.tower_troop, s.tower_level) for s in sides]
        self.env.obs_builder.early = [s.early for s in sides]
        self.env.obs_builder.levels = [list(s.levels) for s in sides]
        held = tuple(self.env.engine.command_delay_ticks)
        if held != (self.delay, self.delay):
            raise RuntimeError(f"engine holds delay {held}, not {self.delay}")
        return self.env.reset(seed=int(seed), options={"mask_only": list(blind)} if blind else None)


def make(cfg: dict | None = None, delay: int | None = None, reward: Callable | None = None, quick: bool = False) -> Env:
    """``quick``: the observations are for ``hog26.quick.Bulk``; same battles, same inputs, several times faster."""
    cfg = cfg or compat.check()
    delay = int(cfg["command_delay_ticks"] if delay is None else delay)
    eng = Engine(calibration_overrides=client_overrides(cfg["client"]), command_delay_ticks=delay)
    if tuple(eng.command_delay_ticks) != (delay, delay):
        raise RuntimeError(f"the engine did not take delay {delay}: {eng.command_delay_ticks}")
    ids = {c.name: c.card_id for c in eng.cards()}
    mut = Matchups(ids)
    if quick:
        from hog26.quick import Masks, QuickObs
        obs, parser = QuickObs(), Masks()
    else:
        obs, parser = FullObs(), TileActionParser(ability_buttons=True)
    env = ClashParallelEnv(eng, obs_builder=obs, action_parser=parser, state_mutator=mut, decision_ms=DECISION_MS,
                           reward_fn=reward or reward_fn())
    return Env(env, mut, ids, delay, stamp={"delay": delay, "client": cfg["client"], "decision_ms": DECISION_MS,
                                            "obs": OBS_KW, "num_cards": len(ids)})


def deck_side(deck, level: int = 16, tower_level: int = 16) -> Side:
    """A ``hog26.catalog.Deck`` as a ``Side`` (one level for all cards, the configured default)."""
    return Side(tuple(c.name for c in deck.cards), tuple(c.form for c in deck.cards), (level,) * 8, tower_level)


def tile_of(x: int, y: int, team: int) -> tuple[int, int]:
    """Engine units (absolute frame) -> the acting seat's own-frame tile (x_idx, y_idx) of the action parser."""
    from hog26.engine import TILE
    tx, ty = min(max(int(x) // TILE, 0), 17), min(max(int(y) // TILE, 0), 31)
    return (17 - tx, 31 - ty) if team == 1 else (tx, ty)


def encode(slot: int, tx: int, ty: int) -> int:
    return 1 + slot * 18 * 32 + ty * 18 + tx


NOOP = 0
N_TILE_ACTIONS = 1 + 4 * 18 * 32


def button_action(k: int) -> int:
    return N_TILE_ACTIONS + k


def legal(obs: dict, action: int) -> bool:
    return bool(np.asarray(obs["action_mask"])[action])

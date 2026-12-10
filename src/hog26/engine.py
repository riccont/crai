"""Making battles: the command delay is set BEFORE every reset, and checked.

A delay set after the reset silently reached only the next battle before RoyaleSim 0.1.65. Here ``make_battle`` sets it on the fresh object, ``start`` checks the object still holds it right before
each reset, and tests/test_delay.py measures, in the engine, that a play tapped on tick T runs on T + delay.
"""
from __future__ import annotations

from dataclasses import dataclass

import royalesim

from hog26 import compat
from hog26.catalog import Deck

TILE = royalesim.SUBTILE          # engine units per tile (18,000)
BLUE, RED = 0, 1
SHUFFLE_NONE, SHUFFLE_INDEPENDENT, SHUFFLE_MIRRORED = 0, 1, 2


class DelayNotApplied(RuntimeError):
    pass


@dataclass
class Battle:
    """A royalesim.Battle with the delay this project asks for, and its stamp."""
    raw: royalesim.Battle
    card_names: list[str]
    delay: int
    client: str
    card_level: int
    tower_level: int

    @property
    def stamp(self) -> compat.EngineStamp:
        return compat.engine_stamp(self.raw, self.client)

    def card_id(self, name: str) -> int:
        return self.card_names.index(name)

    def start(self, seed: int, decks: list[Deck], shuffle: int = SHUFFLE_INDEPENDENT) -> None:
        """Reset to a new battle: both decks with their forms, both sides at the configured levels."""
        held = tuple(self.raw.command_delay_ticks())
        if held != (self.delay, self.delay):          # set before reset: never trusted, always checked
            raise DelayNotApplied(f"the battle holds delay {held}, this project asks for {self.delay} on both sides")
        ids = [[self.card_id(c.name) for c in d.cards] for d in decks]
        self.raw.reset(int(seed), ids, int(shuffle), 0, None, None, [],
                       forms=[d.forms for d in decks],
                       levels=[[self.card_level] * 8, [self.card_level] * 8],
                       tower_levels=[self.tower_level, self.tower_level])


def make_battle(card_names: list[str], cfg: dict | None = None, delay: int | None = None) -> Battle:
    """``card_names``: every card either side may play (the engine indexes decks into this list)."""
    cfg = cfg or compat.check()
    delay = int(cfg["command_delay_ticks"] if delay is None else delay)
    names = list(dict.fromkeys(card_names))
    raw = royalesim.Battle(card_names=names, slot_of_k=[[0, 1, 2]] * 2,
                           calibration_overrides=royalesim.client_arms(cfg["client"]),
                           level=int(cfg["card_level"]), tower_level=int(cfg["tower_level"]))
    raw.set_command_delay_ticks(delay, delay)          # BEFORE the first reset
    return Battle(raw=raw, card_names=names, delay=delay, client=cfg["client"],
                  card_level=int(cfg["card_level"]), tower_level=int(cfg["tower_level"]))

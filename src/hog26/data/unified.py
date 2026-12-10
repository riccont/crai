"""One internal replay format, whatever dataset a match came from.

Everything is in the ENGINE's terms: card names and forms as the catalogue holds them, coordinates in engine units
(18,000 per tile) in the engine's absolute frame (blue = side 0 at the bottom), ticks of 50 ms (the datasets' 20 Hz
clock is the engine's). Side 0 is the dataset's "team" player, side 1 its "opponent".
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field, fields

SCHEMA = "hog26-replay.v1"
CARD, ABILITY = "card", "ability"


@dataclass(frozen=True)
class DeckEntry:
    card: str            # engine card name (catalogue)
    form: str            # base | evolution | hero
    level: int


@dataclass(frozen=True)
class Event:
    tick: int            # the tick the play shows in the replay (20 Hz)
    side: int            # 0 team (blue), 1 opponent (red)
    kind: str            # card | ability
    card: str            # the card played, or the hero / champion whose ability was pressed
    x: int | None = None  # engine units, absolute frame; None for an ability press
    y: int | None = None


@dataclass
class Replay:
    source: str                          # dataset name
    tag: str                             # replay_tag (both perspectives of one battle share it)
    mode: str                            # e.g. Ranked
    league: str                          # e.g. Ultimate Champion ("" when unknown)
    decks: list[list[DeckEntry]]         # [side0, side1], 8 each, in the dataset's listed order
    tower_troops: list[str | None]       # engine record name, None = Princess
    tower_levels: list[int]
    crowns: list[int]
    tower_hp: list[list[int]]            # final [king, left, right] per side, as the dataset reports them
    events: list[Event]
    duration_ticks: int | None = None
    challenge_wins: int | None = None
    schema: str = SCHEMA
    notes: list[str] = field(default_factory=list)

    @property
    def content_hash(self) -> str:
        """The battle itself, not its packaging: decks, towers, and every event. Two copies of one battle (in both
        datasets, or listed twice) hash alike."""
        body = {
            "decks": [[(d.card, d.form, d.level) for d in deck] for deck in self.decks],
            "towers": [self.tower_troops, self.tower_levels],
            "events": [(e.tick, e.side, e.kind, e.card, e.x, e.y) for e in self.events],
        }
        return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()[:24]

    def to_json(self) -> str:
        """``json.dumps(asdict(self))``, the same text, without ``asdict``'s deep copies."""
        d = {f: getattr(self, f) for f in _FIELDS}
        d["decks"] = [[{"card": e.card, "form": e.form, "level": e.level} for e in deck] for deck in self.decks]
        d["events"] = [{"tick": e.tick, "side": e.side, "kind": e.kind, "card": e.card, "x": e.x, "y": e.y}
                       for e in self.events]
        d["tower_troops"], d["tower_levels"], d["crowns"] = list(self.tower_troops), list(self.tower_levels), list(self.crowns)
        d["tower_hp"], d["notes"] = [list(h) for h in self.tower_hp], list(self.notes)
        return json.dumps(d, separators=(",", ":"))

    @staticmethod
    def from_json(text: str) -> "Replay":
        d = json.loads(text)
        d["decks"] = [[DeckEntry(**e) for e in deck] for deck in d["decks"]]
        d["events"] = [Event(**e) for e in d["events"]]
        return Replay(**d)

    def deck_key(self, side: int) -> frozenset[tuple[str, str]]:
        return frozenset((d.card, d.form) for d in self.decks[side])


_FIELDS = tuple(f.name for f in fields(Replay))
assert all(f.name in ("card", "form", "level") for f in fields(DeckEntry)) and len(fields(Event)) == 6

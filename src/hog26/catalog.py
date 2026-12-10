"""Decks resolved against the engine's own card catalogue, at runtime.

Nothing here hard-codes a card id or a form id: a deck is written as card names with a form word ("base",
"evolution", "hero"), and ``resolve`` reads the live catalogue (``Battle.catalogue_json``) to check that every card
exists and that its evolution or hero form is offered, and to get each card's id, cost and kind. A future card table
that renames, adds or rebalances cards changes the catalogue, not this file.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import royalesim

FORMS = {"base": 0, "evolution": 1, "hero": 2}     # the engine's form codes (Battle.reset `forms`)


@dataclass(frozen=True)
class DeckCard:
    name: str
    form: str
    card_id: int
    elixir: int
    kind: str          # TROOP / BUILDING / SPELL
    evo_cycle: int     # plays per evolution cycle (0 = no evolution)

    @property
    def form_code(self) -> int:
        return FORMS[self.form]


@dataclass(frozen=True)
class Deck:
    name: str
    cards: tuple[DeckCard, ...]

    @property
    def ids(self) -> list[int]:
        return [c.card_id for c in self.cards]

    @property
    def forms(self) -> list[int]:
        return [c.form_code for c in self.cards]

    @property
    def avg_elixir(self) -> float:
        return sum(c.elixir for c in self.cards) / len(self.cards)


class DeckError(ValueError):
    pass


def catalogue(battle) -> dict[str, dict]:
    rows = json.loads(battle.catalogue_json())
    fields = royalesim.CATALOGUE_FIELDS
    out = {}
    for i, row in enumerate(rows):
        rec = dict(zip(fields, row))
        rec["card_id"] = i
        out[rec["name"]] = rec
    return out


def resolve(spec: dict, battle) -> Deck:
    """``spec``: {"name": ..., "cards": [{"card": "HogRider", "form": "base"}, ...]} (configs/deck.yaml).
    ``battle`` must have been made with the deck's card names (hog26.engine.make_battle)."""
    cat = catalogue(battle)
    cards = []
    for entry in spec["cards"]:
        name, form = entry["card"], entry.get("form", "base")
        if form not in FORMS:
            raise DeckError(f"{name}: unknown form {form!r} (one of {sorted(FORMS)})")
        rec = cat.get(name)
        if rec is None:
            raise DeckError(f"{name} is not in the engine's catalogue ({battle.card_table()})")
        if form == "hero" and not rec.get("hero"):
            raise DeckError(f"{name} has no hero form in {battle.card_table()}")
        if form == "evolution" and not rec.get("evo_cycle"):
            raise DeckError(f"{name} has no evolution in {battle.card_table()}")
        cards.append(DeckCard(name=name, form=form, card_id=int(rec["card_id"]), elixir=int(rec["elixir"]),
                              kind=str(rec["card_kind"]), evo_cycle=int(rec.get("evo_cycle") or 0)))
    if len(cards) != 8 or len({c.name for c in cards}) != 8:
        raise DeckError(f"a deck is 8 different cards, got {[c.name for c in cards]}")
    return Deck(name=spec["name"], cards=tuple(cards))


def model_file_name(family: str, deck_slug: str, round_: int) -> str:
    """Checkpoint names: ``<family letter>-<deck slug>-v<round>.pt`` (e.g. A-hog26-v0.pt).
    The round counts training rounds across the whole lineage (imitation warm start = v0)."""
    if len(family) != 1 or not family.isalpha() or not family.isupper():
        raise ValueError(f"the family is one capital letter, got {family!r}")
    return f"{family}-{deck_slug}-v{int(round_)}.pt"

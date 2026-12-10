"""The opponents' decks: the real meta, plus a guaranteed share of decks with December's new cards.

The meta pool is the most played decks of IL_Replay_1115, forms and tower troops included. The datasets end before
December 2026, so no replay holds the Barbarian King or the Evo Archer Queen; their decks are built from real ones:
- Evo Archer Queen: a real Archer Queen deck with her evolved. She fills two special slots, so the deck keeps at most one
  more evolution, hero or champion (the engine's own rule); the others go back to their base form.
- Barbarian King: a real champion deck with its champion replaced by him.
"""
from __future__ import annotations

import random
from collections import Counter
from itertools import accumulate

from hog26.env import Side

NEW_CARDS = {"barbarian_king": "BarbarianKing", "evo_archer_queen": "ArcherQueen"}


def _side(deck: tuple[str, ...], troop: str, level: int) -> Side:
    cards, forms = zip(*(c.split(":") for c in deck))
    return Side(cards, forms, (level,) * 8, level, troop or None)


def evo_archer_queen(deck: tuple[str, ...], champions) -> tuple[str, ...] | None:
    if "ArcherQueen:base" not in deck:
        return None
    out, spare = [], 1
    for c in deck:
        name, form = c.split(":")
        if name == "ArcherQueen":
            form = "evolution"
        elif name in champions:
            return None                                  # two champions: not a deck to build on
        elif form != "base":
            form, spare = (form, 0) if spare else ("base", 0)
        out.append(f"{name}:{form}")
    return tuple(out)


def barbarian_king(deck: tuple[str, ...], champions) -> tuple[str, ...] | None:
    mine = [c for c in deck if c.split(":")[0] in champions]
    if len(mine) != 1:
        return None
    return tuple("BarbarianKing:base" if c == mine[0] else c for c in deck)


class Pool:
    def __init__(self, index: list[dict], champions, new_share: float = 0.25,
                 rare_share: float = 0.05, top: int = 1500, level: int = 16):
        seen = Counter()
        for r in index:
            if r["dataset"] == "IL_Replay_1115":
                for s in (0, 1):
                    seen[(tuple(r[f"deck{s}"]), r[f"tower{s}"])] += 1
        self.level, self.new_share, self.rare_share = level, new_share, rare_share
        self.meta = seen.most_common(top)
        self.by_card = {}                                # every card and form in the data -> its most played deck
        for (deck, troop), _ in seen.most_common():
            for c in deck:
                self.by_card.setdefault(c, (deck, troop))
        self.new = {}
        for name, make in (("evo_archer_queen", evo_archer_queen), ("barbarian_king", barbarian_king)):
            made = Counter()
            for (deck, troop), n in seen.items():
                d = make(deck, champions)
                if d is not None:
                    made[(d, troop)] += n
            self.new[name] = made.most_common(300)
        # what ``random.choices`` would add up from the weights at every draw, added up once: the same draws
        self._sum = {g: list(accumulate([n ** 0.5 for _, n in rows]))
                     for g, rows in (("meta", self.meta), *self.new.items())}
        self._cards = sorted(self.by_card)

    def sample(self, rng: random.Random) -> tuple[str, Side]:
        """(group, deck): ``new_share`` of battles are against a December card, the rest the meta. Within a group a
        deck is drawn by the square root of its play count, so popular decks lead without crowding out the others."""
        u = rng.random()
        if u < self.rare_share:                          # any card and form, all equally likely
            return "rare", _side(*self.by_card[rng.choice(self._cards)], self.level)
        group = rng.choice(sorted(self.new)) if u < self.rare_share + self.new_share else "meta"
        return group, self.draw(group, rng)

    def draw(self, group: str, rng: random.Random) -> Side:
        rows = self.meta if group == "meta" else self.new[group]
        (deck, troop), _ = rng.choices(rows, cum_weights=self._sum[group])[0]
        return _side(deck, troop, self.level)

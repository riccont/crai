"""Who the agent meets: the deck pool, and recorded players (ghosts). Used by the league and by evaluation."""
from __future__ import annotations

import gzip
import random
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import yaml

from hog26 import compat
from hog26 import env as E
from hog26.arena import Script
from hog26.decks import Pool


@lru_cache
def hog() -> E.Side:
    """The specialist's deck (configs/deck.yaml) at the fixed levels; the engine checks names and forms at each reset."""
    cfg = compat.pins()
    cards = yaml.safe_load(open(compat.ROOT / "configs" / "deck.yaml", encoding="utf-8"))["cards"]
    return E.Side(tuple(c["card"] for c in cards), tuple(c["form"] for c in cards), (cfg["card_level"],) * 8,
                  cfg["tower_level"])


def pool(data: Path, **kw) -> Pool:
    import pyarrow.parquet as pq

    from hog26.data.adapters import CHAMPIONS
    cols = ["dataset", "deck0", "deck1", "tower0", "tower1"]
    return Pool(pq.read_table(data / "index.parquet", columns=cols).to_pylist(), CHAMPIONS, **kw)


def ghosts(data: Path, split: str, limit: int | None = None) -> list[Script]:
    """The ghost set's scripts. The "eval" ones are never met in training, by any model."""
    import pyarrow.parquet as pq

    from hog26.data.unified import Replay
    cfg, want = compat.pins(), defaultdict(list)
    rows = [r for r in pq.read_table(data / "sets" / "ghosts.parquet").to_pylist() if r["split"] == split]
    for r in rows[:limit]:
        want[r["file"]].append(r)
    out = []
    for file, rows in sorted(want.items()):
        at = defaultdict(list)
        for r in rows:
            at[r["line"]].append(r)
        last = max(at)
        with gzip.open(compat.here(file), "rt", encoding="utf-8") as fh:
            for i, text in enumerate(fh):
                if i > last:                                       # nothing further down this file is wanted
                    break
                for r in at.get(i, ()):
                    rep, s = Replay.from_json(text), r["side"]
                    form = {d.card: d.form for d in rep.decks[s]}
                    side = E.Side(tuple(r["deal"]), tuple(form[c] for c in r["deal"]), (cfg["card_level"],) * 8,
                                  cfg["tower_level"], rep.tower_troops[s])
                    ev = tuple((e.tick, e.kind, e.card, e.x or 0, e.y or 0) for e in rep.events if e.side == s)
                    out.append(Script(side, s, ev, r["tag"]))
    return out


def shuffled(side: E.Side, rng: random.Random) -> E.Side:
    """The same deck in another deal order, for battles that deal in the listed order (ghosts)."""
    from dataclasses import replace
    k = rng.sample(range(8), 8)
    return replace(side, cards=tuple(side.cards[i] for i in k), forms=tuple(side.forms[i] for i in k),
                   levels=tuple(side.levels[i] for i in k))

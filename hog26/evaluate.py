"""Saved versions with Hog 2.6 against the strong models, each with the ladder's decks: the same decks and seeds for every version."""
from __future__ import annotations

import argparse
import time

import numpy as np

from .cryptonite import Cryptonite
from .game import HOG, interval, matches, pool
from .models import Mastermind, family, saved


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("versions", nargs="+", help="saved versions (.pt), Mastermind, CRYPtonite, or a name of the GolemSmash family: v2, v3, Ss")
    p.add_argument("--against", nargs="+", default=["Mastermind", "Ss", "v3"]), p.add_argument("--games", type=int, default=256)
    p.add_argument("--seed", type=int, default=5), p.add_argument("--threads", type=int, default=6), p.add_argument("--level", type=int, default=16)
    args = p.parse_args()
    names = [*args.versions, *args.against]
    players = family()[1] if any(not x.endswith(".pt") and x not in ("Mastermind", "CRYPtonite") for x in names) else {}
    players["Mastermind"] = Mastermind() if "Mastermind" in names else None
    players["CRYPtonite"] = Cryptonite() if "CRYPtonite" in names else None
    decks, w = pool()
    theirs = [decks[k] for k in np.random.default_rng(args.seed).choice(len(decks), args.games, p=w)]
    for name in args.versions:
        one = saved(name) if name.endswith(".pt") else players[name]
        for rival in args.against:
            t = time.time()
            r = matches(one, players[rival], [HOG] * args.games, theirs, args.seed, args.threads, args.level)
            n = int((~np.isnan(r)).sum())
            won, about = interval(np.nansum(r), n)
            print(f"{one.name} with Hog 2.6 against {rival}, level {args.level}: {won:.1f}% ± {about:.1f} of {n} battles ({time.time() - t:.0f} s)", flush=True)


if __name__ == "__main__":
    main()

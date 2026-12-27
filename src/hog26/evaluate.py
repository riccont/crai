"""Saved versions with Hog 2.6 against the strong models, each with the ladder's decks: the same decks and seeds for every version."""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from .game import HOG, interval, matches, pool
from .models import family, saved


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("versions", nargs="+", help="files of weights, or names of the family: v2, v3, 'v3 else', Ss")
    p.add_argument("--against", nargs="+", default=["v3", "Ss"]), p.add_argument("--games", type=int, default=256)
    p.add_argument("--seed", type=int, default=5), p.add_argument("--threads", type=int, default=6), p.add_argument("--temperature", type=float, default=.25)
    args = p.parse_args()
    torch.backends.cudnn.benchmark = True
    engine, players = family()
    decks, w = pool()
    theirs = [decks[k] for k in np.random.default_rng(args.seed).choice(len(decks), args.games, p=w)]
    for name in args.versions:
        one = saved(engine, name, temperature=args.temperature) if Path(name).suffix == ".pt" else players[name]
        for rival in args.against:
            t = time.time()
            r = matches(one, players[rival], [HOG] * args.games, theirs, args.seed, args.threads)
            n = int((~np.isnan(r)).sum())
            won, about = interval(np.nansum(r), n)
            print(f"{one.name} with Hog 2.6 against {rival}: {won:.1f}% ± {about:.1f} of {n} battles ({time.time() - t:.0f} s)", flush=True)


if __name__ == "__main__":
    main()

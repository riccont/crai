"""Where the time goes in one battle step with the full observation: python scripts/profile_env.py"""
import cProfile
import pstats
import sys
import time

import numpy as np

sys.path.insert(0, "tests")
from hog26 import env as E  # noqa: E402
from hog26.obs import Packer  # noqa: E402
from test_env import HOG  # noqa: E402

e = E.make()
pack = Packer(e.env.obs_builder)


def battle(seed):
    rng, n = np.random.default_rng(seed), 0
    o, _ = e.reset(E.Matchup(HOG, HOG), seed)
    while e.env.agents:
        a = {w: int(rng.choice(np.flatnonzero(o[w]["action_mask"]))) if rng.random() < .05 else 0 for w in e.env.agents}
        o, *_ = e.env.step(a)
        for w in o:
            pack(o[w])
        n += 1
    return n


t, c = time.perf_counter(), time.process_time()
n = battle(1)
print(f"{n} steps: {n / (time.perf_counter() - t):.0f}/s wall, {n / max(1e-9, time.process_time() - c):.0f}/s of CPU time")
p = cProfile.Profile()
p.runcall(battle, 1)
pstats.Stats(p).sort_stats("tottime").print_stats(28)

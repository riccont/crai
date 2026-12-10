"""How long one batched decision takes: python scripts/profile_policy.py"""
import time

import numpy as np
import torch

from hog26 import env as E
from hog26 import model as M
from hog26.arena import Player
from hog26.obs import Packer
from hog26.opponents import hog

e = E.make()
pack = Packer(e.env.obs_builder)
o, _ = e.reset(E.Matchup(hog(), hog()), 0)
for _ in range(60):
    o, *_ = e.env.step({"blue": 0, "red": 0})
one = pack(o["blue"])
for dev in ("cuda", "cpu"):
    net = M.build(e).to(dev).eval()
    for n in (1, 6, 60):
        p, obs = Player(net, n, dev), {k: np.repeat(x[None], n, 0) for k, x in one.items()}
        rows, start = np.arange(n), np.zeros(n, bool)
        for _ in range(5):
            p.act(obs, rows, start)[0].cpu()
        t = time.perf_counter()
        for _ in range(30):
            p.act(obs, rows, start)[0].cpu()
        print(f"{dev} batch {n}: {(time.perf_counter() - t) / 30 * 1000:.1f} ms, torch threads {torch.get_num_threads()}")

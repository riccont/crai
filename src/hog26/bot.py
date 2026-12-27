"""The model as a TowerBench bot: ``towerbench eval --bot hog26.bot:make --deck data/hog26.json --level 16``.
The version to play is in the variable HOG26_MODEL; without it, the starting model plays."""
from __future__ import annotations

import os

import numpy as np
import torch
from towerbench.bots import Bot

from .game import open_masks
from .models import family, saved


class HogBot(Bot):
    needs_fields = False
    max_batch = None

    def __init__(self):
        torch.backends.cudnn.benchmark = True
        engine, players = family()
        file = os.environ.get("HOG26_MODEL")
        self.player = saved(engine, file) if file else players[os.environ.get("HOG26_BASE", "v3")]

    def bind(self, vector, registry=None, oracle=None) -> None:
        self.vector = vector

    def begin(self, env, seat, game) -> None:
        pass

    def end(self, env, seat) -> None:
        pass

    def act(self, envs: np.ndarray, seats: np.ndarray) -> np.ndarray:
        o = np.array(self.vector.observations[envs, seats], dtype=np.int32)
        m = open_masks(o, self.vector.masks[envs, seats])
        out, i = np.zeros(len(o), np.int32), np.flatnonzero(m[:, 1:].any(1))
        if len(i):
            out[i] = self.player.act(o[i], m[i])
        return out


def make(**_) -> HogBot:
    return HogBot()

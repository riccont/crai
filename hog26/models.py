"""The players: Mastermind, which we start from, our versions of it, and the GolemSmash family, to play against."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
import torch
from onnx import numpy_helper

from . import mastermind
from .game import Player, by_deck
from .network import Engine, load, weights_of
from .paths import PATHS

V2, V3, SS = (PATHS["models"] / x for x in ("golemsmash_v2.onnx", "golemsmash_s90.onnx", "Ss-babaaini.onnx"))


def deck_table() -> np.ndarray:
    """The decks that GolemSmash v3's first network was made for, a column each, by card."""
    return next(numpy_helper.to_array(i) for i in onnx.load(str(V3)).graph.initializer if i.dims[:] == [1678, 17])


def family() -> tuple[Engine, dict[str, Player]]:
    net = load(V2).cuda().eval()
    engine, v2 = Engine(net), {k: p.detach() for k, p in net.weights.items()}
    known, others = weights_of(V3, net, "then_branch", V2), weights_of(V3, net, "else_branch", V2)
    players = [Player(engine, v2, "v2", sharp=False), Player(engine, v2, "v2 sharp"), Player(engine, others, "v3 else"), Player(engine, known, "v3 then"),
               Player(engine, [known, others], "v3", choose=by_deck(deck_table())), Player(engine, weights_of(SS, net, None, V2), "Ss", sharp=False)]
    return engine, {p.name: p for p in players}


class Mastermind:
    """Mastermind, or a version of ours, ready to sit at any battles."""

    def __init__(self, net=None, name: str = "Mastermind", how: dict = mastermind.PLAY):
        self.net, self.name, self.how = net or mastermind.compiled(mastermind.load()), name, how

    def sit(self, v, envs, sides, decks, level: int = 16, guests: int = 0) -> mastermind.Seats:
        return mastermind.Seats(self.net, v, envs, sides, decks, level, self.how, guests=guests)


def saved(file: str | Path) -> Mastermind:
    return Mastermind(mastermind.compiled(mastermind.load(file)), Path(file).stem)

"""CRYPtonite, a strong model that was trained from zero, to play against: its ONNX graph through the same converter as the
GolemSmash family's, and its memory of the battle. Only its weights are its author's; nothing of it goes into ours."""
from __future__ import annotations

import numpy as np
import onnx
import torch
import torch.nn.functional as F

from .network import OPS, Graph, _ints, _reduce, run
from .paths import PATHS

FILE = PATHS["models"] / "CRYPtonite-v0.6.onnx"
INPUTS, OUTPUTS = ("observations", "masks", "memory", "last_action"), ("first_logp", "tile_logp", "memory_out")
HALF = torch.float16                                       # BF16 is too coarse for how sharply it chooses
SEEN, MEMORY, TILES, BATCH, LONGEST = 224 + 64 * 34, 2902, 576, 256, (64, 192)      # it reads the first 64 units


def _part(x, sizes, axis, k):
    s = _ints(sizes)
    return x.narrow(axis, sum(s[:k]), s[k])


def _pad(x, pads, value=None, mode="constant"):
    p, n = _ints(pads), x.dim()
    return F.pad(x, [p[i + side * n] for i in reversed(range(n)) for side in (0, 1)], value=_ints(value)[0] if value is not None else 0)


def _one_hot(i, depth, values, axis=-1):
    return (i.unsqueeze(-1) == torch.arange(_ints(depth)[0], device=i.device)).float()


OPS.update({
    "AveragePool": lambda x, kernel_shape, strides, **_: F.avg_pool2d(x, kernel_shape, strides), "CumSum": lambda x, axis: torch.cumsum(x, _ints(axis)[0], dtype=x.dtype),
    "Einsum": lambda *x, equation: torch.einsum(equation, *x), "Flatten": lambda x, axis: x.reshape(int(np.prod(x.shape[:axis])), -1),
    "GatherElements": lambda x, i, axis: torch.gather(x, axis, torch.where(i < 0, i + x.shape[axis], i).long()), "IsNaN": torch.isnan, "OneHot": _one_hot, "Pad": _pad,
    "Part": _part, "ReduceMean": _reduce(lambda x, a, k: torch.mean(x, a, k)), "Pow": torch.pow, "Resize": lambda x, _, scales, **k: F.interpolate(x, scale_factor=tuple(_ints(scales)[2:]), mode="nearest"),
})
HEAVY = ("MatMul", "Gemm", "Conv", "Einsum")
OPS.update({op + " whole": (lambda fn: lambda *x, **at: fn(*x, **at).float())(OPS[op]) for op in HEAVY})


class Net(Graph):
    """The graph for batches of one size. It cuts two lists at the longest of the batch, the units and the moments it remembers:
    here they are always whole, and what is empty is masked anyway. With ``half`` only the heavy products are in
    half precision: its norms, worked out in small steps, do not fit in FP16."""

    def __init__(self, path=FILE):
        g = onnx.load(str(path)).graph
        for i in g.initializer:
            assert not i.external_data, i.name
        super().__init__(g, inputs=INPUTS, outputs=list(OUTPUTS))
        self.nodes = [n for op, ins, outs, at in self.nodes for n in (
            [("Part", ins, [o], {"axis": at["axis"], "k": k}) for k, o in enumerate(outs)] if op == "Split" else
            [("Identity", ins[:1], outs[:1], {})] if op == "Dropout" else [(op + " whole" if op in HEAVY else op, ins, outs, at)])]
        longest = [k for k, n in enumerate(self.nodes) if n[0] == "ReduceMax" and n[3].get("keepdims") == 0]
        for k, whole in zip(longest, LONGEST, strict=True):
            self.nodes[k] = "Constant", [], self.nodes[k][2], {"value": torch.tensor(whole)}

    def ready(self, x: dict):
        light, handed, net = self.plan(x, 0)
        early = [o for o in self.outputs if o in {c[2] for c in light}]                      # the memory: no weight in it
        first, second = run(light, list(INPUTS), handed + early), run(net, handed + list(self.names), [o for o in self.outputs if o not in early])
        weights = [self.weights[k] for k in self.names.values()]

        def go(*a):
            with torch.autocast("cuda", enabled=False):
                got = first(*a)
            late = second(*got[:len(handed)], *weights)
            found = dict(zip(early, got[len(handed):])) | dict(zip([o for o in self.outputs if o not in early], late))
            return tuple(found[o] for o in self.outputs)
        return go


class Cryptonite:
    """Its author's rules: when to play as the network says, what and where nearly always its first choice (temperature 0.1)."""

    name = "CRYPtonite"

    def __init__(self, path=FILE, half: bool = True):
        self.path, self.half, self.graphs, self.pool = path, half, {}, None

    @torch.no_grad()
    def record(self, size: int, o, m, memory, last):
        """The calls for this size, from true positions: made-up ones can point outside a table."""
        net = Net(self.path).cuda().eval()                      # a new one: a plan changes the names of the outputs
        if self.graphs:
            net.weights = next(iter(self.graphs.values()))[3].weights
        j = np.resize(np.arange(len(o)), size)
        x = [torch.from_numpy(o[j].astype(np.int32)).cuda(), torch.from_numpy(m[j] != 0).cuda(), memory[j].clone(), last[j].clone()]
        with torch.autocast("cuda", enabled=False):
            go = net.ready(dict(zip(INPUTS, x)))

        def once():
            with torch.autocast("cuda", HALF, enabled=self.half, cache_enabled=False):
                return go(*x)
        once(), once()
        torch.cuda.synchronize(), torch.cuda.empty_cache()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, pool=self.pool):
            out = once()
        self.pool = g.pool()
        self.graphs[size] = g, x, out, net, go                   # the constants live in go

    @torch.no_grad()
    def __call__(self, o: np.ndarray, m: np.ndarray, memory: torch.Tensor, last: torch.Tensor):
        """The answers for any number of positions, in batches of a few sizes; ``memory`` is brought up to date."""
        first, tile = torch.empty(len(o), 7, device="cuda"), torch.empty(len(o), 4, TILES, device="cuda")
        for at in range(0, len(o), BATCH):
            k = slice(at, min(at + BATCH, len(o)))
            n = k.stop - at
            size = -(-n // 32) * 32
            if size not in self.graphs:
                self.record(size, o[k], m[k], memory[k], last[k])
            g, x, out = self.graphs[size][:3]
            x[0][:n, :SEEN].copy_(torch.from_numpy(np.ascontiguousarray(o[k, :SEEN]))), x[1][:n].copy_(torch.from_numpy(np.ascontiguousarray(m[k])) != 0)
            x[2][:n].copy_(memory[k]), x[3][:n].copy_(last[k])
            g.replay()
            first[k], tile[k], memory[k] = out[0][:n].float(), out[1][:n].float(), out[2][:n].int()
        return first, tile

    def sit(self, v, envs, sides, decks, level: int = 16):
        return Seated(self, v, envs, sides)


def choose(first: torch.Tensor, tile: torch.Tensor, temperature: float = .1) -> torch.Tensor:
    n, first = torch.arange(len(first), device=first.device), first.clamp(min=-1e9)       # it says -inf when it is sure to wait
    can = first[:, 1:].amax(1) > -1e8
    c = torch.multinomial(torch.softmax(first[:, 1:] / temperature, 1), 1)[:, 0]
    s = c.clamp(max=3)
    t = torch.multinomial(torch.softmax(tile[n, s] / temperature, 1), 1)[:, 0]
    a = torch.where(c < 4, 1 + s * TILES + t, 1 + 4 * TILES + c - 4)
    return torch.where(can & (torch.rand(len(first), device=first.device) >= first[:, 0].exp()), a, 0)


class Seated:
    """On one side of some battles. It is asked at every moment, also when it can only wait: its memory needs it."""

    def __init__(self, player: Cryptonite, v, envs, sides):
        self.player, self.v, self.envs, self.sides = player, v, envs, sides
        self.memory, self.last = torch.zeros(len(envs), MEMORY, dtype=torch.int32, device="cuda"), torch.zeros(len(envs), dtype=torch.int64, device="cuda")

    def act(self, new: np.ndarray) -> np.ndarray:
        if new.any():
            i = torch.from_numpy(np.flatnonzero(new)).cuda()
            self.memory[i], self.last[i] = 0, 0
        first, tile = self.player(self.v.observations[self.envs, self.sides], self.v.masks[self.envs, self.sides], self.memory, self.last)
        self.last = choose(first, tile)
        return self.last.int().cpu().numpy()

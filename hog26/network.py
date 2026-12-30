"""The network: GolemSmash's ONNX graph as a PyTorch module that can be trained, and the engine that plays with it.

The graph is worked out once for each batch size: whatever does not depend on the inputs or the weights (two nodes in
three: shapes, ranges, constants) becomes a constant, and the rest a list of calls."""
from __future__ import annotations

import importlib.util
import warnings
from functools import partial
from pathlib import Path

import numpy as np
import onnx
import torch
import torch.nn.functional as F
from onnx import numpy_helper
from torch import nn

from .mastermind import HALF

HEADER, ROW, ENTITY_COUNT, ROWS = 224, 34, 48, (48, 200)
TYPES = {1: torch.float32, 6: torch.int32, 7: torch.int64, 9: torch.bool, 11: torch.float64}


def _ints(t) -> list[int]:
    return t if isinstance(t, list) else [int(v) for v in t.reshape(-1).tolist()]


def _number(t):
    return t.item() if isinstance(t, torch.Tensor) else t


def _slice(x, starts, ends, axes=None, steps=None):
    starts, ends = _ints(starts), _ints(ends)
    axes = _ints(axes) if axes is not None else range(len(starts))
    at = [slice(None)] * x.dim()
    for a, s, e, k in zip(axes, starts, ends, _ints(steps) if steps is not None else [1] * len(starts)):
        if k < 0:
            if k != -1 or s != -1 or e > -x.shape[a]:
                raise NotImplementedError("a slice backwards")
            x = x.flip(a)                                  # the whole of it, back to front
            continue
        at[a] = slice(s, None if e >= 2 ** 31 - 1 else e, k)
    return x[tuple(at)]


def _gather(x, i, axis=0):
    i = torch.where(i < 0, i + x.shape[axis], i).long()
    if axis % x.dim() == 0 and x.dim() == 2 and x.is_floating_point() and i.dim() > 0:
        return F.embedding(i, x)
    return x.index_select(axis, i.reshape(-1)).reshape(x.shape[:axis] + i.shape + x.shape[axis % x.dim() + 1:])


def _reshape(x, shape, allowzero=0):
    s = _ints(shape)
    return x.reshape([x.shape[i] if v == 0 else v for i, v in enumerate(s)])


def _expand(x, shape):
    return x.expand(torch.broadcast_shapes(x.shape, _ints(shape)))


def _scatter(x, i, v, axis=0, reduction="none"):
    return x.scatter_add(axis, i, v) if reduction == "add" else x.scatter(axis, i, v)


def _scatter_nd(x, i, v):
    return x.index_put(tuple(i.unbind(-1)), v)


def _reduce(fn):
    def run(x, axes=None, keepdims=1, axis_list=None, **_):
        a = axis_list if axis_list is not None else _ints(axes) if axes is not None else list(range(x.dim()))
        return fn(x, a, bool(keepdims))
    return run


def _div(a, b):
    return a / b if a.is_floating_point() else torch.div(a, b, rounding_mode="trunc")


def _clip(x, low=None, high=None):
    return x.clamp(_number(low), _number(high))


def _conv(x, w, b=None, dilations=(1, 1), group=1, pads=(0, 0, 0, 0), strides=(1, 1), **_):
    return F.conv2d(x, w, b, strides, pads[:2], dilations, group)


def _squeeze(x, axes=None):
    for a in sorted((v % x.dim() for v in _ints(axes)), reverse=True) if axes is not None else ():
        x = x.squeeze(a)
    return x if axes is not None else x.squeeze()


def _unsqueeze(x, axes):
    axes = _ints(axes)
    for a in sorted(v % (x.dim() + len(axes)) for v in axes):
        x = x.unsqueeze(a)
    return x


torch._C._jit_set_texpr_fuser_enabled(False)     # fusing the 1,800 small calls takes minutes and gains nothing
torch._C._jit_set_profiling_executor(False)
torch._C._jit_set_profiling_mode(False)
warnings.filterwarnings("ignore", category=torch.jit.TracerWarning)

OPS = {
    "Abs": torch.abs, "Add": torch.add, "And": torch.logical_and, "Or": torch.logical_or, "Xor": torch.logical_xor, "Not": torch.logical_not,
    "Cast": lambda x, to: x.to(TYPES[to]), "Clip": _clip, "Concat": lambda *x, axis: torch.cat(x, axis), "Conv": _conv, "Div": _div,
    "ConstantOfShape": lambda s, value=None: torch.full(_ints(s), 0.0 if value is None else value.item(), dtype=torch.float32 if value is None else value.dtype),
    "Equal": torch.eq, "Erf": torch.erf, "Exp": torch.exp, "Expand": _expand, "Floor": torch.floor, "Gather": _gather,
    "Gemm": lambda x, w, b, **_: F.linear(x, w, b), "Greater": torch.gt, "GreaterOrEqual": torch.ge, "Less": torch.lt, "LessOrEqual": torch.le,
    "Identity": lambda x: x, "InstanceNormalization": lambda x, s, b, epsilon: F.instance_norm(x, weight=s, bias=b, eps=epsilon),
    "LayerNormalization": lambda x, s, b=None, axis=-1, epsilon=1e-5: F.layer_norm(x, s.shape, s, b, epsilon),
    "Log": torch.log, "LogSoftmax": lambda x, axis: F.log_softmax(x, axis), "Softmax": lambda x, axis: F.softmax(x, axis),
    "MatMul": torch.matmul, "Max": torch.maximum, "Min": torch.minimum, "Mod": lambda a, b, fmod=0: torch.remainder(a, b), "Mul": torch.mul,
    "Neg": torch.neg, "Range": lambda a, b, c: torch.arange(a.item(), b.item(), c.item(), dtype=a.dtype), "Reciprocal": torch.reciprocal,
    "ReduceMax": _reduce(lambda x, a, k: torch.amax(x, a, k)), "ReduceMin": _reduce(lambda x, a, k: torch.amin(x, a, k)),
    "ReduceSum": _reduce(lambda x, a, k: torch.sum(x, a, k)), "Reshape": _reshape, "ScatterElements": _scatter, "ScatterND": _scatter_nd,
    "Shape": lambda x: torch.tensor(x.shape), "Sigmoid": torch.sigmoid, "Slice": _slice, "Sqrt": torch.sqrt, "Squeeze": _squeeze, "Sub": torch.sub,
    "Tanh": torch.tanh, "Transpose": lambda x, perm: x.permute(perm), "Unsqueeze": _unsqueeze, "Where": torch.where,
}


NUMBERS = ("Reshape", "Expand", "Slice", "Squeeze", "Unsqueeze", "Clip", "Part", "Pad", "OneHot", "CumSum", "Resize")    # what follows their first input is read as numbers


def attributes(node) -> dict:
    out = {}
    for a in node.attribute:
        v = onnx.helper.get_attribute_value(a)
        if a.type == onnx.AttributeProto.TENSOR:
            v = torch.from_numpy(numpy_helper.to_array(v).copy())
        out[a.name] = v.decode() if isinstance(v, bytes) else v
    if node.op_type.startswith("Reduce") and "axes" in out:
        out["axis_list"] = out.pop("axes")
    return out


INPUTS = ("observations", "masks")


class Graph(nn.Module):
    """``frozen(name, array)`` says which floats are not weights but tables, such as the cards' stats."""

    def __init__(self, graph, frozen=lambda name, x: False, inputs=INPUTS, outputs=("first_logp", "tile_logp")):
        super().__init__()
        self.quick = importlib.util.find_spec("triton") is not None and torch.cuda.is_available()
        self.inputs, self.outputs, self.plans, self.names = inputs, outputs, {}, {}
        self.weights, self.tables = nn.ParameterDict(), {}
        for i in graph.initializer:
            x = numpy_helper.to_array(i)
            t = torch.from_numpy(x.copy())
            if t.is_floating_point() and x.ndim > 0 and not frozen(i.name, x):
                key = i.name.replace(".", "/")
                self.weights[key] = nn.Parameter(t)
                self.names[i.name] = key
            else:
                self.tables[i.name] = t
        self.nodes = [(n.op_type, list(n.input), list(n.output), attributes(n)) for n in graph.node]
        self.longest = None
        if inputs == INPUTS:
            self.find_longest()

    def find_longest(self) -> None:
        """The graph cuts the entity rows at the longest list of the batch, the only size that depends on the data: here it is given."""
        by, x = {n[2][0]: n for n in self.nodes}, next(n for n in self.nodes if n[0] == "Slice" and n[1][0] == self.inputs[0] and n[1][2] in {o[2][0] for o in self.nodes if o[0] == "Unsqueeze"})
        x = by[x[1][2]]
        while x[0] != "ReduceMax":
            x = by[x[1][0]]
        self.longest = x[2][0]

    def plan(self, x: dict, rows: int) -> tuple[list, list, list]:
        """Runs the graph once, slowly, and keeps the calls that a next batch of this size needs: those that prepare the inputs
        (no weight before them), the names they hand over, and those of the network itself."""
        dev = next(self.parameters()).device
        const, live, same, calls, moved = dict(self.tables), dict(x) | {n: self.weights[k] for n, k in self.names.items()}, {}, [], {}
        heavy, made = set(self.names), {}
        last = {i: k for k, n in enumerate(self.nodes) for i in n[1]}
        ends = {}
        for k, (op, ins, outs, at) in enumerate(self.nodes):
            for i in ends.pop(k - 1, ()):                    # let go what no later call reads
                if last.get(i, 0) < k and i not in self.outputs and i not in self.names and i not in self.inputs:
                    live.pop(i, None)
            ins, out = [same.get(i, i) for i in ins], outs[0]
            for i in ins:
                ends.setdefault(max(last.get(i, 0), k), []).append(i)
            if op == "Constant":
                const[out] = at["value"]
            elif out == self.longest:
                const[out] = torch.tensor(rows, dtype=live[ins[0]].dtype)
            elif op == "Shape" and ins[0] in live:
                const[out] = torch.tensor(live[ins[0]].shape)
            elif all(not i or i in const for i in ins):
                const[out] = OPS[op](*(const[i] if i else None for i in ins), **at)
            else:
                small = op in NUMBERS or op.startswith("Reduce")      # read as numbers
                args, key = [], [op, str(sorted(at.items()))]
                for k, i in enumerate(ins):
                    if i in live:
                        args.append((True, i))
                        key.append(i)
                    else:
                        c = const[i] if i else None
                        if c is not None and not (small and k > 0):
                            c = moved.setdefault(i, c.to(dev))
                        args.append((False, c))
                        key.append(None if c is None else (c.dtype, tuple(c.shape), c.cpu().numpy().tobytes()) if c.numel() < 5000 else i)
                key = tuple(key)
                if key in made and made[key] in live:
                    same[out] = made[key]
                    last[same[out]] = max(last.get(same[out], 0), last.get(out, 0))
                    continue
                y = OPS[op](*(live[a] if is_live else a for is_live, a in args), **at)
                first = live[args[0][1]] if args[0][0] else None
                if first is not None and (op == "Identity" or op in ("Cast", "Expand", "Reshape", "Clip") and y.shape == first.shape and y.dtype == first.dtype
                                          and (op != "Clip")):
                    same[out] = args[0][1]
                    last[same[out]] = max(last.get(same[out], 0), last.get(out, 0))
                    continue
                made[key], live[out] = out, y
                heavy |= {out} if any(is_live and a in heavy for is_live, a in args) else set()
                calls.append(settle(op, args, at, out, first))
        self.outputs = [same.get(o, o) for o in self.outputs]
        calls = gelu(calls)
        need, kept = set(self.outputs), []
        for c in reversed(calls):
            if c[2] in need:
                need |= set(c[1])
                kept.append(c)
        kept.reverse()
        light, net = [c for c in kept if c[2] not in heavy], [c for c in kept if c[2] in heavy]
        made = {c[2] for c in light} | set(x)
        return light, sorted({a for c in net for a in c[1] if a in made}), net

    def halves(self, observations, masks, rows: int | None = None):
        rows = int(observations[:, ENTITY_COUNT].max()) if rows is None else rows
        rows = next(r for r in ROWS if r >= rows)
        key = (len(observations), rows, observations.device.type)
        if key not in self.plans:
            with torch.no_grad(), torch.autocast(observations.device.type, enabled=False):
                light, handed, net = self.plan(dict(zip(self.inputs, (observations, masks))), rows)
                light = torch.jit.trace(run(light, self.inputs, handed), (observations, masks), check_trace=False)
                names = list(self.names)
                net = run(net, handed + names, self.outputs)
                if rows == ROWS[0] and self.quick:          # twice as fast; the first time on a PC it takes minutes, then it is remembered
                    net = torch.compile(net, dynamic=False, fullgraph=True)
            self.plans[key] = light, net, [self.names[n] for n in names]
        return self.plans[key]

    def prepare(self, observations: torch.Tensor, masks: torch.Tensor, rows: int | None = None) -> tuple:
        """The network's inputs from the simulator's integers: no weight in it, so once is enough for every pass over a position."""
        with torch.no_grad(), torch.autocast(observations.device.type, enabled=False):
            return self.halves(observations, masks, rows)[0](observations, masks)

    def forward(self, observations: torch.Tensor, masks: torch.Tensor, rows: int | None = None, weights=None):
        """``weights`` plays with other weights of the same network, by the names of this one's."""
        _, net, names = self.halves(observations, masks, rows)
        w = self.weights if weights is None else weights
        return net(*self.prepare(observations, masks, rows), *(w[k] for k in names))


def run(calls, names: list[str], outputs: list[str]):
    """A function of the calls; what is not needed any more is let go at once."""
    last = {a: i for i, c in enumerate(calls) for a in (*c[1], c[2])}
    done = [[] for _ in calls]
    for a, i in last.items():
        if a not in outputs:
            done[i].append(a)

    def go(*values):
        live = dict(zip(names, values))
        for (fn, args, out), drop in zip(calls, done):
            live[out] = fn(*[live[a] for a in args])
            for a in drop:
                del live[a]
        return tuple(live[o] for o in outputs)
    return go


def settle(op, args, at, out, first):
    """One call with its constants already in place."""
    names, fixed = [a for is_live, a in args if is_live], [None if is_live else a for is_live, a in args]
    if op == "Gather" and args[0][0] and not args[1][0]:
        axis, i = at.get("axis", 0) % first.dim(), fixed[1]
        if i.dim() == 0:
            i = int(i)
            return (lambda x: x.select(axis, i)), names, out
        i = torch.where(i < 0, i + first.shape[axis], i).long()
        shape, i = first.shape[:axis] + i.shape + first.shape[axis + 1:], i.reshape(-1)
        n = i.tolist()
        if n == list(range(n[0], n[0] + len(n))):
            return (lambda x: x.narrow(axis, n[0], len(n)).reshape(shape)), names, out
        return (lambda x: x.index_select(axis, i).reshape(shape)), names, out
    if op in NUMBERS or op.startswith("Reduce"):
        fixed = [None if f is None else f.item() if op == "Clip" else _ints(f) for f in fixed]
    if all(is_live for is_live, _ in args):
        return partial(OPS[op], **at), names, out
    if len(args) == 2 and op in ("Add", "Sub", "Mul", "Div", "Equal", "Greater", "Less", "GreaterOrEqual", "LessOrEqual", "Mod") and args[0][0] and fixed[1].numel() == 1 \
            and fixed[1].dim() == 0:
        n, fn = fixed[1].item(), OPS[op]
        if op == "Div" and first.dtype in (torch.int32, torch.int64):
            return (lambda x: torch.div(x, n, rounding_mode="trunc")), names, out
        return (lambda x: x / n) if op == "Div" else (lambda x: fn(x, n)), names, out
    fn, where = OPS[op], [is_live for is_live, _ in args]

    def call(*x):
        x = iter(x)
        return fn(*[next(x) if w else f for w, f in zip(where, fixed)], **at)
    return call, names, out


def gelu(calls):
    """x / sqrt 2, erf, + 1, * x, / 2 in one call."""
    by, uses = {c[2]: c for c in calls}, {}
    for c in calls:
        for a in c[1]:
            uses.setdefault(a, []).append(c)
    new = {}
    for c in calls:
        if getattr(c[0], "func", None) is torch.erf:
            x, y = by[c[1][0]][1][0], c[2]
            path = [uses[y][0]]
            for _ in range(2):
                path.append(uses[path[-1][2]][0])
            if len(uses[y]) == 1 and x in path[1][1]:
                new[path[-1][2]] = (F.gelu, [x], path[-1][2])
    return [new.get(c[2], c) for c in calls]


def branches(graph) -> dict:
    """The graphs inside an If, by name: the file may hold more than one network."""
    return {a.name: a.g for n in graph.node if n.op_type == "If" for a in n.attribute}


def load(path: str | Path, branch: str | None = None, like: str | Path | None = None) -> Graph:
    """``like``: a file of the same network with readable names; what is identical in both is a table, not a weight."""
    g = onnx.load(str(path)).graph
    main = g
    if branch:
        g = branches(g)[branch]
    if like:
        same = [numpy_helper.to_array(i) for i in onnx.load(str(like)).graph.initializer]
        frozen = lambda name, x: any(x.shape == y.shape and np.array_equal(x, y) for y in same)
    else:
        frozen = lambda name, x: ".feat" in name or "Expand" in name
    out = Graph(g, frozen, outputs=[o.name for o in g.output])
    if branch:
        for i in main.initializer:
            out.tables.setdefault(i.name, torch.from_numpy(numpy_helper.to_array(i).copy()))
    return out


OUTPUTS = ("first_logp", "tile_logp", "value", "win_logit")


def in_order(n: Graph) -> list[str]:
    """The weights in the order the graph first uses them, the same in every file of this family whatever the names."""
    return list(dict.fromkeys(i for _, ins, _, _ in n.nodes for i in ins if i in n.names))


def weights_of(path, into: Graph, branch: str | None = None, like=None) -> dict:
    """The weights of another file of the family under this one's names. A file without the value head keeps this one's."""
    n = load(path, branch, like)
    ours, theirs = in_order(into), in_order(n)
    ours = ours if len(ours) == len(theirs) else [i for i in ours if "pub_val_head" not in i]
    out = {k: p.detach().clone() for k, p in into.weights.items()}
    for a, b in zip(ours, theirs, strict=True):
        x = n.weights[n.names[b]].detach()
        assert x.shape == out[into.names[a]].shape, (a, b)
        out[into.names[a]] = x.to(out[into.names[a]].device).clone()
    return out


class Engine:
    """Plays with any weights of the family. Each batch size is recorded once as a CUDA graph and replayed: launching the 2,300
    calls one by one costs more than the calculation itself."""

    SIZES = {48: (64, 128, 256), 200: (32,)}

    def __init__(self, net: Graph):
        self.net, self.graphs, self.memory, self.now = net, {}, None, None
        self.weights = {k: p.detach().clone() for k, p in net.weights.items()}

    def use(self, weights: dict, tag) -> None:
        if tag is None or tag != self.now:
            keys = list(self.weights)
            torch._foreach_copy_([self.weights[k] for k in keys], [weights[k].detach() for k in keys])
            self.now = tag

    @torch.no_grad()
    def record(self, size: int, rows: int, o, m):
        O, M = o.clone(), m.clone()

        def run():
            with torch.autocast("cuda", HALF, cache_enabled=False):
                return self.net(O, M, rows, self.weights)
        run(), run()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, pool=self.memory):
            out = run()
        self.memory = g.pool()
        self.graphs[size, rows] = g, O, M, out, O.cpu().pin_memory(), M.cpu().pin_memory()

    @torch.no_grad()
    def __call__(self, o: np.ndarray, m: np.ndarray) -> list[torch.Tensor]:
        """Everything asked, in batches: the few positions with a long list of units apart from the rest."""
        long = o[:, ENTITY_COUNT] > 48
        out = [torch.empty((len(o), *s), device="cuda") for s in ((7,), (4, 576), (), ())]
        for rows, idx in ((48, np.flatnonzero(~long)), (200, np.flatnonzero(long))):
            at = 0
            while at < len(idx):
                left = len(idx) - at
                size = next((x for x in self.SIZES[rows] if x >= left), self.SIZES[rows][-1])
                i = idx[at:at + size]
                j, wide = np.resize(i, size), HEADER + ROW * rows
                if (size, rows) not in self.graphs:
                    self.record(size, rows, torch.from_numpy(o[j, :wide]).cuda(), torch.from_numpy(m[j]).cuda())
                g, O, M, r, a, b = self.graphs[size, rows]
                np.take(o[:, :wide], j, 0, a.numpy(), "clip"), np.take(m, j, 0, b.numpy(), "clip")
                O.copy_(a), M.copy_(b)                      # not in the background: the buffers are used again at once
                g.replay()
                k = torch.from_numpy(i).cuda()
                for x, y in zip(out, r):
                    x[k] = y[:len(i)].float()
                at += size
        return out

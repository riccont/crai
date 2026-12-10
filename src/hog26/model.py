"""The recurrent policy.

Every object is a token (entities, spells, shots, recent plays, deck cards, hand slots), and a card in any of them is its
catalogue stats plus a learned embedding. Attention relates the tokens; a summary token feeds a GRU (the match's memory).
The policy picks WHAT first (wait, one of four hand slots, an ability button) and then WHERE, on a map built by putting the
board's tokens back on their tiles. The value head also reads the critic-only inputs; the policy has no path from them.

Speed. Two things are never computed: empty token rows (``prepare`` keeps the real ones and groups decisions of similar
length), and the map of a decision that plays no card (``tiles`` is asked only for the rows that need one). Neither changes a
result: log p(play) = log p(what) + log p(where | what), and "wait" has no where.
"""
from __future__ import annotations

import math
import queue
import threading
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

N_TILES, SLOTS, BUTTONS = 32 * 18, 4, 3
N_ACTIONS = 1 + SLOTS * N_TILES + BUTTONS
NEG = -1e9


GROUPS = ("deck", "ent", "spell", "shot", "event", "waiting", "foe")
XY = {"ent": 7, "spell": 7, "shot": 3, "event": 2, "waiting": 2, "foe": 2}       # where a group's own-frame x, y start
ON_BOARD = ("ent", "spell", "shot", "waiting", "foe")


def unpack_mask(bits: torch.Tensor) -> torch.Tensor:
    shift = torch.arange(7, -1, -1, device=bits.device, dtype=torch.uint8)
    return ((bits.unsqueeze(-1) >> shift) & 1).flatten(-2)[..., :N_ACTIONS].bool()


@dataclass
class Batch:
    """Decisions [B, T], flattened to N rows, with only the tokens that exist. Made by ``prepare``."""
    lead: tuple[int, int]
    t: dict                                      # tensors
    buckets: list[tuple[int, int]]               # (rows, tokens per row) of each length group, in storage order
    sizes: list[int]                             # tokens per group of GROUPS
    board: tuple                                 # numpy, for picking a few rows' tokens: row, place, x, y
    mask: np.ndarray                             # packed action masks [N, bytes]
    clear: list[int]                             # steps where some battle starts

    def to(self, dev) -> "Batch":
        self.t = unload(*load(self.t), dev)
        return self


def load(arrays: dict, pin: bool = False):
    """Many arrays in one buffer, so the GPU gets one transfer instead of thirty."""
    at, places = 0, {}
    arrays = {k: np.ascontiguousarray(x.numpy() if isinstance(x, torch.Tensor) else x) for k, x in arrays.items()}
    for k, x in arrays.items():
        places[k] = (at, x.nbytes, x.shape, torch.from_numpy(np.empty(0, x.dtype)).dtype)
        at += (x.nbytes + 63) // 64 * 64
    buf = torch.empty(at, dtype=torch.uint8, pin_memory=pin)
    raw = buf.numpy()
    for k, x in arrays.items():
        raw[places[k][0]:places[k][0] + x.nbytes] = x.reshape(-1).view(np.uint8)
    return buf, places


def unload(buf, places: dict, dev) -> dict:
    buf = buf.to(dev, non_blocking=True)
    return {k: buf[at:at + size].view(kind).view(shape) for k, (at, size, shape, kind) in places.items()}


def ahead(it, depth: int = 6):
    """Run an iterator in a thread, in the same order, so the GPU never waits for the next batch."""
    q, stop = queue.Queue(depth), threading.Event()

    def put(x) -> bool:
        while not stop.is_set():
            try:
                q.put(x, timeout=0.2)
                return True
            except queue.Full:
                pass
        return False

    def work():
        try:
            for x in it:
                if not put((x, None)):
                    return
            put(None)
        except BaseException as e:                                 # shown by the main loop, not lost in the thread
            put((None, e))
    t = threading.Thread(target=work, daemon=True)
    t.start()
    try:
        while (got := q.get()) is not None:
            if got[1] is not None:
                raise got[1]
            yield got[0]
    finally:
        stop.set()
        t.join()


def prepare(o: dict, start: np.ndarray | None = None) -> Batch:
    """Packed numpy arrays [B, T, ...] -> Batch, on the CPU (it can run in a loader thread). start [B, T] marks a battle's
    first step: memory is cleared there."""
    lead = o["scalars"].shape[:2]
    n = lead[0] * lead[1]
    flat = {k: o[k].reshape(n, *o[k].shape[2:]) for k in o}
    fixed = 1 + flat["slots"].shape[1]
    count = np.stack([np.count_nonzero(flat[g][..., 0], axis=1) for g in GROUPS])       # real rows come first
    length = fixed + count.sum(0)
    order = np.argsort(length, kind="stable")
    parts = np.array_split(order, max(1, min(4, n // 96)))
    base, buckets, at, keep, owner = np.empty(n, np.int64), [], 0, [], []
    for part in parts:
        w = int(length[part[-1]])
        base[part] = at + w * np.arange(len(part))
        buckets.append((len(part), w))
        keep.append(np.arange(w) < length[part, None])
        owner.append(np.where(keep[-1], part[:, None], n).reshape(-1))                  # row n collects the padding
        at += w * len(part)
    first = base + fixed + np.cumsum(count, 0) - count
    out, place, cards, xys, rows, board_at = {}, [], [], [], [], []
    for g, name in enumerate(GROUPS):
        c = count[g]
        r = np.repeat(np.arange(n), c)
        k = np.arange(len(r)) - np.repeat(np.cumsum(c) - c, c)
        f = flat[name][r, k]
        place.append(first[g][r] + k)
        cards.append(flat[f"{name}_card"][r, k])
        out[f"f_{name}"] = f
        if name == "ent":
            out["ids"] = flat["ent_ids"][r, k]
        if name != "deck":
            xys.append(f[:, XY[name]:XY[name] + 2])
        if name in ON_BOARD:
            rows.append(r)
            board_at.append(place[-1])
    bits = np.unpackbits(flat["mask"], axis=1)[:, :N_ACTIONS].astype(bool)
    tiles = bits[:, 1:1 + SLOTS * N_TILES].reshape(n, SLOTS, N_TILES).any(-1)
    out |= {"place": np.concatenate(place), "card": np.concatenate(cards), "xy": np.concatenate(xys),
            "fixed": (base[:, None] + np.arange(fixed)).reshape(-1), "base": base, "length": length,
            "keep": np.concatenate([k.reshape(-1) for k in keep]), "owner": np.concatenate(owner),
            "what": np.concatenate([bits[:, :1], tiles, bits[:, 1 + SLOTS * N_TILES:]], 1),
            **{k: flat[k] for k in ("slots", "scalars", "critic_cards", "critic_scalars")}}
    xy = np.concatenate([out[f"f_{g}"][:, XY[g]:XY[g] + 2] for g in ON_BOARD])
    clear = [] if start is None else np.flatnonzero(start.any(0)).tolist()
    if clear:
        out["go"] = ~start                                          # sent with the rest: a copy later would stall the GPU
    return Batch(lead, out, buckets, [len(c) for c in cards], (np.concatenate(rows), np.concatenate(board_at), xy),
                 flat["mask"], clear)


@dataclass
class Core:
    """What the network knows of each row before choosing a tile."""
    what: torch.Tensor                           # log p(wait, slot 0-3, button 0-2) [N, 8]
    value: torch.Tensor                          # [N]
    memory: torch.Tensor                         # the GRU's state after the last step
    y: torch.Tensor
    hand: torch.Tensor
    tokens: torch.Tensor                         # every token's final state, at its place


@dataclass
class Where:
    """The rows that need a map, and their tokens."""
    rows: torch.Tensor
    token: torch.Tensor
    owner: torch.Tensor
    xy: torch.Tensor
    mask: torch.Tensor
    slots: torch.Tensor | None = None            # one slot per row, or None for all four



def pick(b: Batch, rows: np.ndarray, slots: np.ndarray | None) -> dict:
    """The arrays of a Where (still on the CPU), for row numbers, each once, and the slot each one plays."""
    place = np.full(b.lead[0] * b.lead[1], -1, np.int64)
    place[rows] = np.arange(len(rows))
    r, at, xy = b.board
    on = place[r] >= 0
    bits = np.unpackbits(b.mask[rows], axis=1)[:, 1:1 + SLOTS * N_TILES].reshape(-1, SLOTS, N_TILES).astype(bool)
    out = {"rows": np.asarray(rows, np.int64), "token": at[on], "owner": place[r[on]], "xy": xy[on]}
    if slots is None:
        return out | {"mask": bits}
    return out | {"slots": np.asarray(slots, np.int64), "mask": bits[np.arange(len(rows)), slots]}


def ready(o: dict, start: np.ndarray, act: np.ndarray, valid: np.ndarray, pin: bool, **more):
    """A batch of decisions and what was played in them, as one parcel for the GPU (``more``: further arrays [N, ...])."""
    x, act = prepare(o, start), act.reshape(-1).astype(np.int64)
    on = np.flatnonzero(valid.reshape(-1) & (act > 0) & (act <= SLOTS * N_TILES))
    slot, tile = np.divmod(act[on] - 1, N_TILES)
    what = np.where(act > SLOTS * N_TILES, act - SLOTS * N_TILES + SLOTS, 0)
    what[on] = 1 + slot
    return x, load({("x", k): v for k, v in x.t.items()} | {("w", k): v for k, v in pick(x, on, slot).items()}
                   | {("y", k): v for k, v in {"what": what, "tile": tile, **more}.items()}, pin)


class Norm(nn.LayerNorm):
    """In the precision of its input. Autocast would go up to float32 and back at every layer, which costs more than the
    matrix products do."""

    def forward(self, x):
        with torch.autocast(x.device.type, enabled=False):
            return F.layer_norm(x, self.normalized_shape, self.weight.to(x.dtype), self.bias.to(x.dtype), self.eps)


class Block(nn.Module):
    def __init__(self, d: int, heads: int):
        super().__init__()
        self.heads, self.n1, self.n2 = heads, Norm(d), Norm(d)
        self.qkv, self.out = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))

    def forward(self, x, groups):
        """x: all tokens in one list. Only attention needs to know which belong together."""
        d = x.shape[-1]
        out = []
        parts = self.pre(x).split([r * w for r, w, _ in groups])                       # one split: a slice each is slow
        for part, (r, w, keep) in zip(parts, groups):
            q, k, v = part.view(r, w, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
            out.append(F.scaled_dot_product_attention(q, k, v, attn_mask=keep).transpose(1, 2).reshape(-1, d))
        return self.post(x, torch.cat(out))

    def pre(self, x):
        return self.qkv(self.n1(x))

    def post(self, x, attended):
        x = x + self.out(attended)
        return x + self.ff(self.n2(x))


def compiled(net: "Policy") -> "Policy":
    """The blocks' layer norms, products and activations fused into fewer GPU kernels: imitation learns about 10% faster.
    Only with a GPU and Triton installed; otherwise the network is left as it is. The weights are the same either way."""
    import importlib.util
    if net.tile.device.type != "cuda" or importlib.util.find_spec("triton") is None:
        return net
    for blk in net.blocks:
        blk.pre, blk.post = torch.compile(blk.pre, dynamic=True), torch.compile(blk.post, dynamic=True)
    return net


class Policy(nn.Module):
    def __init__(self, sizes: dict, card_stats, n_units: int, d: int = 128, layers: int = 3,
                 heads: int = 4, core: int = 256):
        super().__init__()
        self.hp = dict(sizes=dict(sizes), n_units=n_units, d=d, layers=layers, heads=heads, core=core)
        n = sizes["num_cards"]
        stats = torch.as_tensor(card_stats, dtype=torch.float32)
        self.register_buffer("stats", stats)
        self.card_emb = nn.Embedding(n + 1, d)
        nn.init.normal_(self.card_emb.weight, std=0.02)                # stats lead, the embedding refines
        self.card_stats = nn.Linear(stats.shape[1], d)
        self.unit_emb = nn.Embedding(n_units + 1, d)
        self.inp = nn.ModuleDict({k: nn.Linear(s, d) for k, s in dict(
            ent=sizes["entity"] + 1, spell=sizes["spell"], shot=8, event=8, waiting=6, foe=6, deck=sizes["card"],
            scalars=sizes["scalars"]).items()})
        self.kind = nn.Embedding(9, d)
        self.slot_pos = nn.Embedding(sizes["slots"], d)
        self.pos = nn.Linear(16, d)
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(layers))
        self.norm = Norm(d)
        self.gru = nn.GRU(2 * d, core, batch_first=True)
        self.what = nn.Sequential(nn.Linear(core + d, d), nn.GELU(), nn.Linear(d, 1))
        self.wait = nn.Linear(core, 1)
        self.button = nn.Linear(core, BUTTONS)
        self.tile = nn.Parameter(torch.randn(1, d // 2, 32, 18) * 0.02)
        self.to_map = nn.Linear(d, d // 2)
        self.film = nn.Linear(core, d)
        self.c1, self.c2 = nn.Conv2d(d // 2, d // 2, 5, padding=2), nn.Conv2d(d // 2, d // 2, 3, padding=1)
        self.query = nn.Linear(core + d, d // 2)
        self.value = nn.Sequential(nn.Linear(core + 8 * d, 256), nn.GELU(), nn.Linear(256, 1))
        self.critic_scalars = nn.Linear(2, d)

    def cards(self, ids):
        ids = ids.long()
        return self.card_emb(ids) + self.card_stats(self.stats[ids])

    def where(self, xy):
        f = xy.unsqueeze(-1) * (2 ** torch.arange(4, device=xy.device)) * math.pi
        return self.pos(torch.cat([f.sin(), f.cos()], -1).flatten(-2))

    def encode(self, b: Batch):
        """Returns (summary [N, 2d], hand tokens [N, 4, d], all tokens at their places)."""
        t, d, n = b.t, self.hp["d"], b.lead[0] * b.lead[1]
        own = []
        for k, name in enumerate(GROUPS):
            f = t[f"f_{name}"].float()
            if name == "ent":
                f = torch.cat([f, t["ids"][:, 1:].float() / 16], -1)
            x = self.inp[name](f) + self.kind.weight[2 + k]
            own.append(x + self.unit_emb(t["ids"][:, 0].long()) if name == "ent" else x)
        x = torch.cat(own) + self.cards(t["card"])
        deck = b.sizes[0]                                              # cards in the deck have no place on the board
        x = torch.cat([x[:deck], x[deck:] + self.where(t["xy"].float())])
        fixed = torch.cat([(self.inp["scalars"](t["scalars"].float()) + self.kind.weight[0])[:, None],
                           self.cards(t["slots"]) + self.slot_pos.weight + self.kind.weight[1]], 1)
        total = sum(r * w for r, w in b.buckets)
        store = x.new_zeros(total, d).index_copy(0, torch.cat([t["fixed"], t["place"]]),
                                                 torch.cat([fixed.flatten(0, 1).to(x.dtype), x]))
        groups, at = [], 0
        for r, w in b.buckets:
            groups.append((r, w, t["keep"][at:at + r * w].view(r, 1, 1, w)))
            at += r * w
        if torch.is_autocast_enabled(store.device.type):
            store = store.to(torch.get_autocast_dtype(store.device.type))
        for blk in self.blocks:
            store = blk(store, groups)
        tokens, base = self.norm(store), t["base"]
        mean = torch.zeros(n + 1, d, device=store.device).index_add(0, t["owner"], tokens.float())[:n] / t["length"][:, None]
        first = tokens[(base[:, None] + torch.arange(1 + SLOTS, device=base.device)).flatten()].view(n, 1 + SLOTS, d)
        return torch.cat([first[:, 0], mean], -1), first[:, 1:], tokens

    def core(self, b: Batch, h=None) -> Core:
        (n, t), (z, hand, tokens) = b.lead, self.encode(b)
        z = z.view(n, t, -1)
        h = z.new_zeros(1, n, self.hp["core"]) if h is None else h
        cuts = sorted({0, *b.clear})
        ys = []
        for i, j in zip(cuts, [*cuts[1:], t]):                         # the GRU runs whole stretches between new battles
            if i in b.clear:
                h = h * b.t["go"][:, i].view(1, n, 1)
            y, h = self.gru(z[:, i:j], h.contiguous())
            ys.append(y)
        y = torch.cat(ys, 1).flatten(0, 1)
        per = torch.cat([y[:, None].expand(-1, SLOTS, -1), hand], -1)
        what = torch.cat([self.wait(y), self.what(per).squeeze(-1), self.button(y)], -1).float()
        what = F.log_softmax(what.masked_fill(~b.t["what"], NEG), -1)
        priv = torch.cat([self.cards(b.t["critic_cards"]).flatten(1), self.critic_scalars(b.t["critic_scalars"].float())], -1)
        return Core(what, self.value(torch.cat([y, priv], -1)).squeeze(-1).float(), h, y, hand, tokens)

    def tiles(self, c: Core, w: Where) -> torch.Tensor:
        """log p(tile | slot): [R, 576] for the slot each row plays, or [R, 4, 576]."""
        n, half = len(w.rows), self.hp["d"] // 2
        cell = (w.xy[:, 1].float() * 32).long().clamp(0, 31) * 18 + (w.xy[:, 0].float() * 18).long().clamp(0, 17)
        put = self.to_map(c.tokens[w.token])
        grid = c.y.new_zeros(n * N_TILES, half, dtype=torch.float32).index_add(0, w.owner * N_TILES + cell, put.float())
        grid, y = grid.view(n, N_TILES, half).transpose(1, 2).reshape(n, half, 32, 18), c.y[w.rows]
        g, shift = self.film(y).chunk(2, -1)
        m = F.gelu(self.c1(grid + self.tile)) * (1 + g[..., None, None]) + shift[..., None, None]
        m = F.gelu(self.c2(m)).flatten(2)
        hand = c.hand[w.rows]
        if w.slots is not None:
            hand = hand[torch.arange(n, device=hand.device), w.slots][:, None]
        q = self.query(torch.cat([y[:, None].expand(-1, hand.shape[1], -1), hand], -1))
        logits = (torch.bmm(q, m) / math.sqrt(half)).float()
        if w.slots is not None:
            logits = logits[:, 0]
        return F.log_softmax(logits.masked_fill(~w.mask, NEG), -1)

    def score(self, x: Batch, parcel, h, dev):
        """For a ``ready`` batch: the log-probability of what was played [N], the parts it is made of, and the extras."""
        part = {"x": {}, "w": {}, "y": {}}
        for (g, k), v in unload(*parcel, dev).items():
            part[g][k] = v
        x.t, w, y = part["x"], Where(**part["w"]), part["y"]
        with torch.autocast(dev.type, torch.bfloat16, enabled=dev.type == "cuda"):
            c = self.core(x, h)
            where = self.tiles(c, w)
        lp = c.what.gather(-1, y["what"][:, None]).squeeze(-1)
        return lp.index_add(0, w.rows, where.gather(-1, y["tile"][:, None]).squeeze(-1)), c, where, w, y

    def forward(self, o: dict, h=None, start=None):
        """Everything at once, for checks: log-probabilities of all actions [B, T, actions], values [B, T], memory."""
        dev = self.tile.device
        o = {k: np.asarray(v.cpu() if isinstance(v, torch.Tensor) else v) for k, v in o.items()}
        b = prepare(o, None if start is None else np.asarray(start)).to(dev)
        c = self.core(b, h)
        n = b.lead[0] * b.lead[1]
        where = self.tiles(c, Where(**unload(*load(pick(b, np.arange(n), None)), dev))) + c.what[:, 1:1 + SLOTS, None]
        mask = unpack_mask(torch.from_numpy(np.ascontiguousarray(b.mask)).to(dev))
        logp = torch.cat([c.what[:, :1], where.flatten(1), c.what[:, 1 + SLOTS:]], -1).masked_fill(~mask, NEG)
        return logp.view(*b.lead, -1), c.value.view(*b.lead), c.memory


def build(env, **kw) -> Policy:
    """A fresh policy sized for an env (``hog26.env.Env``)."""
    from hog26 import features
    from hog26.obs import Packer
    eng = env.env.engine
    return Policy(Packer(env.env.obs_builder).sizes, features.card_matrix(env.ids, eng._battle.card_table()),
                  len(eng.unit_types()), **kw)

"""Mastermind v1 (Mr-Badass2, AGPL-3.0), played in large batches and made to learn: its own network and inputs, from its own folder;
here are the battles' memory, the choice of a move on the GPU, a critic, and the pass that learns with the memory as it was in play."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .paths import PATHS

sys.path.insert(0, str(PATHS["mastermind"]))
from mastermind.encoder import ObservationLayout, SeatObservationEncoder  # noqa: E402
from mastermind.features import TOWERS_START  # noqa: E402
from mastermind.model import MastermindActor, MastermindConfig, rope_cos_sin  # noqa: E402
from mastermind.tables import DEFAULT_TABLES_PATH, load_static_bundle_with_sha  # noqa: E402

FILE = PATHS["mastermind"] / "weights/mastermind_v1.pt"
TILES, LONG, SHORT, SCENE = 576, 128, 16, 8
ABILITY = 1 + 4 * TILES
SLOTS = {"normal": 0, "evo": 1, "hero": 2}
INPUTS = ("role", "identity", "buff_ids", "nums", "prev", "ability_card", "legal_cand", "ability_unit_slot")
# BF16 where the GPU really has it; older ones (a T4) only pretend to, and are faster in FP16
HALF = torch.float16 if os.environ.get("HOG26_HALF") == "fp16" or torch.cuda.is_available() and not torch.cuda.is_bf16_supported(including_emulation=False) else torch.bfloat16
PLAY = dict(gate=1., card=.25, tile=.25, top=.9)      # how sharply Mastermind chooses when it is judged


def load(file: str | Path = FILE) -> MastermindActor:
    s = torch.load(file, map_location="cpu", weights_only=True)
    net = MastermindActor(MastermindConfig.from_dict(s["config"]))
    net.load_state_dict(s["state_dict"])
    return net.float().cuda().eval()


def save(net: MastermindActor, file: str | Path) -> None:
    """In the form of the original file: Mastermind's own bot plays it."""
    torch.save({"config": net.config.to_dict(), "state_dict": {k: x.detach().float().cpu() for k, x in net.state_dict().items()}}, file)


class Critic(nn.Module):
    """Who is winning, from what Mastermind has already understood: a question put to the board. Its lessons do not touch Mastermind."""

    def __init__(self, d: int = 384, heads: int = 6):
        super().__init__()
        self.ask, self.look, self.norm = nn.Linear(2 * d, d), nn.MultiheadAttention(d, heads, batch_first=True), nn.LayerNorm(d)
        self.say = nn.Sequential(nn.Linear(3 * d, d), nn.SiLU(), nn.Linear(d, 1))
        nn.init.zeros_(self.say[2].weight), nn.init.zeros_(self.say[2].bias)

    def forward(self, d, long, board, key_mask):
        d, long, board = (x.detach().float() for x in (d, long, board))
        with torch.autocast("cuda", enabled=False):
            seen = self.look(self.ask(torch.cat([d, long], 1))[:, None], board, board, key_padding_mask=~key_mask, need_weights=False)[0][:, 0]
            return self.say(torch.cat([self.norm(seen), d, long], 1))[:, 0]


def rope(size: int = 2048):
    return rope_cos_sin(torch.arange(size), 32, torch.device("cuda"), HALF)


# places for units, and batches: few sizes, for each has to be compiled. Nine battles in ten fit in the first width.
SIZES, PLACES = {40: (64, 128, 192, 256), 64: (16, 64), 112: (4, 16)}, (32, 64, 128)
WIDTHS = tuple(SIZES)


def compiled(net: MastermindActor) -> MastermindActor:
    """The two heavy parts compiled for a few fixed sizes: twice as fast."""
    torch._dynamo.config.recompile_limit = 128
    net.fast = torch.compile(net.encode_board, dynamic=False), torch.compile(net.tile_head.forward, dynamic=False)
    return net


def up(a: np.ndarray):
    """To the GPU without waiting for what it is doing."""
    return torch.from_numpy(a).pin_memory().cuda(non_blocking=True)


def cost(counts) -> float:
    """What the GPU needs for so many positions of each width, filled up as they are for the network: every unit looks at every
    other, so it goes with the square. In positions of the first width."""
    out = 0.
    for n, (wide, sizes) in zip(counts, SIZES.items()):
        n = int(n)
        out += (n // sizes[-1] * sizes[-1] + (fit(n % sizes[-1], sizes) if n % sizes[-1] else 0)) * (wide / WIDTHS[0]) ** 2
    return out


def even(x, size: int, at: int):
    """Zeros up to a size along the first or the second direction."""
    return x if x.shape[at] == size else F.pad(x, [0, 0] * (x.dim() - 1 - at) + [0, size - x.shape[at]])


def fit(n: int, sizes) -> int:
    return next((s for s in sizes if s >= n), sizes[-1])


def widths(role: np.ndarray) -> np.ndarray:
    """How much room each position needs: up to its last place in use, for there are empty ones before it."""
    last = role.shape[1] - (role[:, ::-1] != 0).argmax(1)
    return np.array(WIDTHS)[np.searchsorted(WIDTHS, last)]


def encode(net, x: dict):
    """The board, each position with others of its size: one crowded battle does not weigh on all."""
    if not hasattr(net, "fast"):
        return net.encode_board(*(x[k] for k in INPUTS[:4]))
    order, parts, most = [], [], int(x["wide"].max())
    for wide, sizes in SIZES.items():
        rows = np.flatnonzero(x["wide"] == wide)
        for at in range(0, len(rows), sizes[-1]):
            some = rows[at:at + sizes[-1]]
            i, n = up(some), len(some)
            out = net.fast[0](*(even(even(x[k][:, :wide][i], wide, 1), fit(n, sizes), 0) for k in INPUTS[:4]))
            order.append(some)
            parts.append([even(a[:n], most - (0 if k < 2 else TOWERS_START), 1) for k, a in enumerate(out)])
    back = up(np.argsort(np.concatenate(order)))
    return [torch.cat(a)[back] for a in zip(*parts)]


def board_part(net, x: dict):
    board, key_mask, xy, radius = encode(net, x)
    cond = net.conditioning_embed(len(board), board.dtype)
    scene = net.extract_scene_tokens(board, key_mask)
    return board, key_mask, xy, radius, cond, scene, net.make_long_token(board[:, 0], net.short_pool_proj(scene), x["prev"], cond)


def heads_part(net, x: dict, board, key_mask, cond, h_long, h_short):
    x = x | {k: even(x[k][:, :board.shape[1]], board.shape[1], 1) for k in ("role", "identity")}
    d = net.fuse_decision(h_long, net.short_pool_proj(h_short), cond, board, key_mask)
    cards = net.build_candidates(board, x["identity"], x["ability_card"], *net.gather_heroes(board, x["role"], x["ability_unit_slot"]))
    return d, cards, net.gate_logits(d, cards, x["legal_cand"]).float(), net.cand_logits(d, cards, x["legal_cand"]).float()


def step_part(net, x: dict, rings, slots, times, cos, sin):
    """One moment of many battles. ``rings``: the keys and values of the last 128 moments, twice, and of the last 16 scenes."""
    board, key_mask, xy, radius, cond, scene, token = board_part(net, x)
    n = torch.arange(len(times), device=times.device)
    h = token.to(HALF)[:, None]
    seen = (torch.arange(LONG, device=times.device)[None] <= times[:, None])[:, None, None]
    for block, (kb, vb) in zip(net.long_blocks, rings[:2]):
        q, k, v = block.project_qkv_step(h, cos[times, None], sin[times, None])
        kb[n, :, slots[0]], vb[n, :, slots[0]] = k[:, :, 0].to(kb.dtype), v[:, :, 0].to(vb.dtype)
        h = h + block.out(F.scaled_dot_product_attention(q, kb.to(q.dtype), vb.to(q.dtype), attn_mask=seen).transpose(1, 2).reshape_as(h))
        h = h + block.ffn(block.norm2(h))
    h_long = net.long_norm(h[:, 0])
    block, (kb, vb) = net.short_blocks[0], rings[2]
    s = scene.to(HALF) + net.scene_slot_emb.to(HALF)
    q, k, v = block.project_qkv_step(s, cos[times, None].expand(-1, SCENE, -1), sin[times, None].expand(-1, SCENE, -1))
    kb[n, :, slots[1]], vb[n, :, slots[1]] = k.to(kb.dtype), v.to(vb.dtype)
    seen = (torch.arange(SHORT, device=times.device)[None] <= times[:, None]).repeat_interleave(SCENE, 1)[:, None, None]
    s = s + block.out(F.scaled_dot_product_attention(q, kb.flatten(2, 3).to(q.dtype), vb.flatten(2, 3).to(q.dtype), attn_mask=seen).transpose(1, 2).reshape_as(s))
    h_short = net.short_norm(s + block.ffn(block.norm2(s)))
    d, cards, gate, card = heads_part(net, x, board, key_mask, cond, h_long, h_short)
    return dict(board=board, key_mask=key_mask, xy=xy, radius=radius, h_short=h_short, h_long=h_long, d=d, cards=cards, gate=gate, card=card, token=token, scene=scene)


def tile_part(net, o: dict, rows, card, wide: int = 0):
    """Where to put the card: asked only for the places that play one. ``wide``: the room that these need."""
    x = [o["d"][rows], o["cards"][rows, card], *(o[k][rows] for k in ("board", "h_short", "xy", "radius", "key_mask"))]
    if not hasattr(net, "fast"):
        return net.tile_head(*x).float()
    room = {2: wide, 4: wide - TOWERS_START, 5: wide - TOWERS_START, 6: wide}
    x = [a[:, :room[k]] if k in room else a for k, a in enumerate(x)]
    most = PLACES[-1]
    return torch.cat([net.fast[1](*(even(a[i:i + most], fit(len(a[i:i + most]), PLACES), 0) for a in x))[:len(rows) - i] for i in range(0, len(rows), most)]).float()


def cold(logits, mask, t: float):
    return torch.log_softmax(logits.float().masked_fill(~mask, -torch.inf) / t, 1)


def draw(logp, top: float = 1.):
    """One of the choices; with ``top``, only among the likeliest that together make up so much."""
    p = logp.exp()
    if top < 1:
        s, i = p.sort(1, descending=True)
        s = torch.where(s.cumsum(1) - s < top, s, 0.)
        return i.gather(1, torch.multinomial(s, 1))[:, 0]
    return torch.multinomial(p, 1)[:, 0]


class Seats:
    """Mastermind on one side of ``count`` battles that go on together, each from its own moment."""

    def __init__(self, net: MastermindActor, v, envs: np.ndarray, sides: np.ndarray, decks: list[dict], level: int = 16, how: dict = PLAY, critic=None, guests: int = 0):
        """``guests``: battles of someone else that this network only looks at, after its own."""
        self.net, self.v, self.envs, self.sides, self.how, self.critic, n = net, v, np.asarray(envs), np.asarray(sides), how, critic, len(envs)
        self.n, self.rows, self.layout, h = n, np.arange(n), ObservationLayout(v.schema), v.schema.header
        self.inputs = SeatObservationEncoder(self.layout, v.metadata, n, bundle())
        self.decks, self.level = [(d["cards"], [SLOTS[s] for s in d["slots"]]) for d in decks], level
        self.rings = [[torch.zeros(n + guests, 12, *s, 32, device="cuda", dtype=HALF) for _ in range(2)] for s in ((LONG,), (LONG,), (SHORT, SCENE))]
        self.cos, self.sin = rope()
        self.time, self.asked, self.casts = np.zeros(n, np.int64), np.full((n, 2, 2), -1, np.int64), [{} for _ in range(n)]
        self.cast = np.zeros((n, 5), np.int64)
        self.hand, self.coming, self.unit = np.array(h["hand_card"]), np.array(h["ability_command_ticks"]), np.array(h["ability_unit"])
        self.waiting, self.tick, self.entities = (int(h[k][0]) for k in ("pending_count", "tick", "entity_count"))
        self.mirror, self.e, self.alive, self.character = int(v.card_id("Mirror")), v.schema.entity, int(v.schema.flags["alive"]), int(v.schema.kinds["character"])
        self.begin(np.ones(n, bool))

    def begin(self, new: np.ndarray) -> None:
        for i in np.flatnonzero(new):
            self.inputs.rebind_seat(int(i), *self.decks[i], [self.level] * 8)
            self.casts[i] = {}
        self.time[new], self.asked[new], self.cast[new] = 0, -1, (0, -1, -1, -1, -1)

    def see(self) -> tuple[np.ndarray, np.ndarray]:
        """What the player sees and may do, in Mastermind's form."""
        o, m = np.asarray(self.v.observations[self.envs, self.sides], np.int32), self.v.masks[self.envs, self.sides].astype(np.int32)
        copying = (o[:, self.hand] == self.mirror) & (o[:, self.waiting, None] > 0)
        for i, s in zip(*np.nonzero(copying)):                 # no Mirror while another card is on its way
            m[i, 1 + s * TILES:1 + (s + 1) * TILES] = 0
        now, unit = o[:, self.tick, None], o[:, self.unit]     # nor an ability twice
        since = now - self.asked[:, :, 0]
        again = (self.asked[:, :, 0] >= 0) & (since >= 0) & (since <= 20) & (unit == self.asked[:, :, 1]) & (unit > 0)
        self.asked[~again] = -1
        m[:, ABILITY:ABILITY + 2][again | (o[:, self.coming] > 0)] = 0
        L, e = self.layout, self.e
        x = np.zeros((self.n, L.header_ints + L.max_entities * 37), np.int32)
        x[:, :L.header_ints] = o[:, :L.header_ints]
        there = o[:, L.header_ints:L.header_ints + L.max_entities * L.src_entity_ints].reshape(self.n, L.max_entities, L.src_entity_ints)
        most = max(1, int(np.clip(o[:, self.entities], 0, L.max_entities).max()))
        to = x[:, L.header_ints:].reshape(self.n, L.max_entities, 37)
        there = there[:, :most]
        to[:, :most, :34] = there[:, :, :34]
        is_character = there[:, :, e["kind"]] == self.character
        to[:, :most, 34] = np.where(is_character, 255, 0)
        listed = np.arange(most)[None] < o[:, self.entities, None]
        seen = listed & is_character & (there[:, :, e["side"]] == 1) & (there[:, :, e["flags"]] & self.alive != 0) & (there[:, :, e["ability_ticks"]] >= 0) & (there[:, :, e["id"]] > 0)
        before, self.casts = self.casts, [{} for _ in range(self.n)]
        for i in np.flatnonzero([len(b) > 0 for b in before]):
            self.casts[i] = {k: (None, c) for k, (_, c) in before[i].items()}
        for i, j in zip(*np.nonzero(seen)):                    # the other side's abilities, from what shows on their units
            r = there[i, j]
            ago, who, t = int(r[e["ability_ticks"]]), int(r[e["id"]]), int(o[i, self.tick])
            last, cast = before[i].get(who, (None, None))
            if (cast is None or t - ago > cast) and (ago <= 5 or last is not None and ago < last):
                cast = t - ago
                self.cast[i] = self.cast[i, 0] + 1, r[e["row"]], cast, r[e["x"]], r[e["y"]]
            self.casts[i][who] = ago, cast
        c, b = self.cast, L.ab_base
        x[:, b], x[:, b + 1], x[:, b + 2], x[:, b + 3], x[:, b + 4] = c[:, 0], c[:, 1], np.where(c[:, 2] >= 0, o[:, self.tick] - c[:, 2], -1), c[:, 3], c[:, 4]
        return x, m

    @torch.no_grad()
    def ask(self, new: np.ndarray, guests: dict | None = None) -> dict:
        """Puts this moment of all the battles to the network, and does not wait; ``new``: those that have just begun.
        ``guests``: what another player asked, for its first battles."""
        if new.any():
            self.begin(new)
        o, m = self.see()
        x = self.inputs.encode_step(self.rows, o, m, self.time, pad_to=16)
        heads, native = x["headers"], x["model_to_native_ab"]
        x, time = {k: x[k] for k in INPUTS}, self.time
        if guests:
            many, most = len(self.rings[0][0]) - self.n, max(x["role"].shape[1], guests["x"]["role"].shape[1])
            pad = lambda a, k: np.pad(a, [(0, 0), (0, most - a.shape[1])] + [(0, 0)] * (a.ndim - 2)) if k in INPUTS[:4] else a
            x, time = {k: np.concatenate([pad(a, k), pad(guests["x"][k][:many], k)]) for k, a in x.items()}, np.concatenate([time, guests["time"][:many]])
        on = {k: up(a) for k, a in x.items()} | {"wide": widths(x["role"])}
        t = up(time)
        with torch.autocast("cuda", HALF):
            out = step_part(self.net, on, self.rings, (t % LONG, t % SHORT), t, self.cos, self.sin)
        value = self.critic(out["d"], out["h_long"], out["board"], out["key_mask"]) if self.critic else None
        legal = on["legal_cand"]
        can = legal.any(1)
        gate = torch.log_softmax(out["gate"] / self.how["gate"], 1)
        go = (torch.rand(len(time), device="cuda") < gate[:, 1].exp()) & can
        pick = cold(out["card"], legal | ~can[:, None], self.how["card"])
        card = draw(pick, self.how["top"])
        logp = torch.where(go, gate[:, 1] + pick.gather(1, card[:, None])[:, 0], torch.where(can, gate[:, 0], 0.))
        return dict(o=o, m=m, x=x, heads=heads, native=native, wide=on["wide"], time=self.time.copy(), out=out, value=value, logp=logp, card=torch.where(go, card, -1))

    def act(self, new: np.ndarray, keep: bool = False):
        return self.answer(self.ask(new), keep)

    @torch.no_grad()
    def answer(self, q: dict, keep: bool = False):
        """The moves for what was asked. ``keep``: also what a lesson needs."""
        o, m, x, heads, native, out, logp, value = (q[k] for k in ("o", "m", "x", "heads", "native", "out", "logp", "value"))
        card = q["card"][:self.n].cpu().numpy()
        actions, tile, plays = np.zeros(self.n, np.int32), np.full(self.n, -1), np.flatnonzero((card >= 0) & (card < 4))
        if len(plays):
            j = up(plays)
            c = q["card"][j]
            free = up(m[plays, 1:ABILITY].reshape(-1, 4, TILES)[np.arange(len(plays)), card[plays]] != 0)
            with torch.autocast("cuda", HALF):
                where = cold(tile_part(self.net, out, j, c, int(q["wide"][plays].max())), free, self.how["tile"])
            at = draw(where, self.how["top"])
            logp[j] += where.gather(1, at[:, None])[:, 0]
            tile[plays] = at.cpu().numpy()
            actions[plays] = 1 + card[plays] * TILES + tile[plays]
        for i in np.flatnonzero(card >= 4):
            k = int(native[i, card[i] - 4])
            actions[i] = ABILITY + k
            self.asked[i, k] = o[i, self.tick], o[i, self.unit[k]]
        for i in np.flatnonzero(card >= 0):
            self.inputs.record_action(int(i), int(card[i]), int(tile[i]), int(self.time[i]), heads[i]["hand"])
        self.time += 1
        if not keep:
            return actions
        return actions, dict(x=x, m=m, card=card, tile=tile, time=q["time"], can=x["legal_cand"].any(1), logp=logp, value=value, token=out["token"].to(HALF), scene=out["scene"].to(HALF))


_bundle = None


def bundle():
    global _bundle
    _bundle = _bundle or load_static_bundle_with_sha(DEFAULT_TABLES_PATH)[0]
    return _bundle


def in_line(rings, time: torch.Tensor):
    """The memory at a moment, oldest first, instead of in the order of the ring."""
    out = []
    for (k, v), w in zip(rings, (LONG, LONG, SHORT)):
        i = (time[:, None] - w + torch.arange(w, device=time.device)) % w
        i = i.view(len(time), 1, w, *[1] * (k.dim() - 3)).expand_as(k)
        out.append((k.gather(2, i), v.gather(2, i)))
    return out


def lesson_part(net, critic, x: dict, s, t, tokens, scenes, times, battle, memory, cos, sin):
    """The same answers as in play, now to learn from. The positions ``x`` are moments ``t`` of the rows ``s``; ``tokens`` and
    ``scenes`` hold every moment of those rows as it was in play, ``memory`` what came before. A row may go from one battle to the next."""
    S, T = tokens.shape[:2]
    board, key_mask, xy, radius, cond, scene, token = board_part(net, x)
    h = tokens.index_put((s, t), token.to(tokens.dtype))
    ago = times[:, :1] - torch.arange(LONG, 0, -1, device=t.device)
    when = torch.cat([ago, times], 1)
    which = torch.cat([torch.where(ago >= 0, battle[:, :1], -1), battle], 1)
    gap = times[:, :, None] - when[:, None]
    seen = ((gap >= 0) & (gap < LONG) & (which[:, None] == battle[:, :, None]))[:, None]
    for block, (kb, vb) in zip(net.long_blocks, memory[:2]):
        q, k, v = block.project_qkv_step(h, cos[times], sin[times])
        y = F.scaled_dot_product_attention(q, torch.cat([kb.to(q.dtype), k], 2), torch.cat([vb.to(q.dtype), v.to(q.dtype)], 2), attn_mask=seen)
        h = h + block.out(y.transpose(1, 2).reshape_as(h))
        h = h + block.ffn(block.norm2(h))
    h_long = net.long_norm(h[s, t])
    block, (kb, vb) = net.short_blocks[0], memory[2]
    sc = scenes.index_put((s, t), scene.to(scenes.dtype)) + net.scene_slot_emb.to(scenes.dtype)
    c, z = (a[times][:, :, None].expand(-1, -1, SCENE, -1).reshape(S, T * SCENE, -1) for a in (cos, sin))
    q, k, v = block.project_qkv_step(sc.reshape(S, T * SCENE, -1), c, z)
    q, k, v = (a.view(S, 12, T, SCENE, 32) for a in (q, k, v))
    k, v = torch.cat([kb.to(k.dtype), k], 2), torch.cat([vb.to(v.dtype), v], 2)
    back = t[:, None] + SHORT - torch.arange(SHORT, device=t.device)                      # the last 16 moments, among memory and round
    ok = (back - SHORT >= -times[s, 0][:, None]) & (torch.where(back >= SHORT, battle[s[:, None], (back - SHORT).clamp(min=0)], battle[s, 0][:, None]) == battle[s, t][:, None])
    k, v = (a[s[:, None], :, back].permute(0, 2, 1, 3, 4).flatten(2, 3) for a in (k, v))
    s0 = sc[s, t]
    y = F.scaled_dot_product_attention(q[s, :, t], k, v.to(k.dtype), attn_mask=ok.repeat_interleave(SCENE, 1)[:, None, None])
    s1 = s0 + block.out(y.transpose(1, 2).reshape_as(s0))
    h_short = net.short_norm(s1 + block.ffn(block.norm2(s1)))
    d, cards, gate, card = heads_part(net, x, board, key_mask, cond, h_long, h_short)
    return dict(board=board, key_mask=key_mask, xy=xy, radius=radius, h_short=h_short, h_long=h_long, d=d, cards=cards, gate=gate, card=card, value=critic(d, h_long, board, key_mask))

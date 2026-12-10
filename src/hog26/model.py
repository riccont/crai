"""The recurrent policy.

Every object is a token (entities, spells, shots, recent plays, deck cards, hand slots), and a card in any of them is its
catalogue stats plus a learned embedding. Attention relates the tokens; a summary token feeds a GRU (the match's memory).
The policy picks WHAT first (wait, one of four hand slots, an ability button) and then WHERE, on a map built by putting the
board's tokens back on their tiles. The value head also reads the critic-only inputs; the policy has no path from them.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

N_TILES, SLOTS, BUTTONS = 32 * 18, 4, 3
N_ACTIONS = 1 + SLOTS * N_TILES + BUTTONS
NEG = -1e9


def unpack_mask(bits: torch.Tensor) -> torch.Tensor:
    shift = torch.arange(7, -1, -1, device=bits.device, dtype=torch.uint8)
    return ((bits.unsqueeze(-1) >> shift) & 1).flatten(-2)[..., :N_ACTIONS].bool()


class Block(nn.Module):
    def __init__(self, d: int, heads: int):
        super().__init__()
        self.heads, self.n1, self.n2 = heads, nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.out = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))

    def forward(self, x, keep):
        b, t, d = x.shape
        q, k, v = self.qkv(self.n1(x)).view(b, t, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=keep[:, None, None, :])
        x = x + self.out(a.transpose(1, 2).reshape(b, t, d))
        return x + self.ff(self.n2(x))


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
        self.norm = nn.LayerNorm(d)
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

    def encode(self, o: dict):
        """o: packed arrays, [B, ...]. Returns (summary [B, 2d], hand tokens [B, 4, d], board map [B, d/2, 32, 18])."""
        b = o["scalars"].shape[0]
        x, keep, board = [self.inp["scalars"](o["scalars"])[:, None] + self.kind.weight[0]], [], []
        keep.append(torch.ones(b, 1, dtype=torch.bool, device=x[0].device))
        s = self.cards(o["slots"]) + self.slot_pos.weight + self.kind.weight[1]
        x.append(s)
        keep.append(torch.ones(s.shape[:2], dtype=torch.bool, device=s.device))
        at = 1 + s.shape[1]
        for k, name in enumerate(("deck", "ent", "spell", "shot", "event", "waiting", "foe")):
            f, c = o[name], o[f"{name}_card"]
            here = f[..., 0] != 0
            m = max(1, int(here.sum(1).max()))                         # rows are packed first: drop the empty tail
            f, c, here = f[:, :m], c[:, :m], here[:, :m]
            if name == "ent":
                ids = o["ent_ids"][:, :m]
                t = self.inp[name](torch.cat([f, ids[..., 1:].to(f.dtype) / 16], -1)) + self.unit_emb(ids[..., 0].long())
            else:
                t = self.inp[name](f)
            t = t + self.cards(c) + self.kind.weight[2 + k]
            if name != "deck":
                xy = {"ent": f[..., 7:9], "spell": f[..., 7:9], "shot": f[..., 3:5], "event": f[..., 2:4],
                      "waiting": f[..., 2:4], "foe": f[..., 2:4]}[name]
                t = t + self.where(xy)
                if name != "event":
                    board.append((at, m, xy, here))
            x.append(t)
            keep.append(here)
            at += m
        x, keep = torch.cat(x, 1), torch.cat(keep, 1)
        for blk in self.blocks:
            x = blk(x, keep)
        x = self.norm(x)
        pooled = (x * keep.unsqueeze(-1)).sum(1) / keep.sum(1, keepdim=True)
        grid = x.new_zeros(b, N_TILES, self.hp["d"] // 2)
        for at, m, xy, here in board:
            cell = (xy[..., 1] * 32).long().clamp(0, 31) * 18 + (xy[..., 0] * 18).long().clamp(0, 17)
            t = self.to_map(x[:, at:at + m]) * here.unsqueeze(-1)
            grid = grid.scatter_add(1, cell.unsqueeze(-1).expand_as(t), t.to(grid.dtype))
        return torch.cat([x[:, 0], pooled], -1), x[:, 1:1 + SLOTS], grid.transpose(1, 2).view(b, -1, 32, 18)

    def forward(self, o: dict, h=None, start=None):
        """o: packed arrays [B, T, ...]; start [B, T] marks a battle's first step (memory is cleared there).
        Returns log-probabilities [B, T, actions], values [B, T], memory."""
        b, t = o["scalars"].shape[:2]
        flat = {k: (v.flatten(0, 1).float() if v.is_floating_point() else v.flatten(0, 1)) for k, v in o.items()}
        z, hand, grid = self.encode(flat)
        z = z.view(b, t, -1)
        if h is None:
            h = z.new_zeros(1, b, self.hp["core"])
        if start is None or not bool(start[:, 1:].any()):
            if start is not None:
                h = h * (~start[:, 0]).view(1, b, 1)
            y, h = self.gru(z, h.contiguous())
        else:
            ys = []
            for i in range(t):
                y, h = self.gru(z[:, i:i + 1], (h * (~start[:, i]).view(1, b, 1)).contiguous())
                ys.append(y)
            y = torch.cat(ys, 1)
        y = y.flatten(0, 1)
        per = torch.cat([y[:, None].expand(-1, SLOTS, -1), hand], -1)
        what = torch.cat([self.wait(y), self.what(per).squeeze(-1), self.button(y)], -1).float()
        g, c = self.film(y).chunk(2, -1)
        m = F.gelu(self.c1(grid + self.tile)) * (1 + g[..., None, None]) + c[..., None, None]
        m = F.gelu(self.c2(m)).flatten(2)
        tiles = (torch.bmm(self.query(per), m) / math.sqrt(m.shape[1])).float()
        mask = unpack_mask(flat["mask"])
        tm = mask[:, 1:1 + SLOTS * N_TILES].view(-1, SLOTS, N_TILES)
        wm = torch.cat([mask[:, :1], tm.any(-1), mask[:, 1 + SLOTS * N_TILES:]], -1)
        lw = F.log_softmax(what.masked_fill(~wm, NEG), -1)
        lt = F.log_softmax(tiles.masked_fill(~tm, NEG), -1) + lw[:, 1:1 + SLOTS, None]
        logp = torch.cat([lw[:, :1], lt.flatten(1), lw[:, 1 + SLOTS:]], -1).masked_fill(~mask, NEG)
        priv = torch.cat([self.cards(flat["critic_cards"]).flatten(1), self.critic_scalars(flat["critic_scalars"])], -1)
        v = self.value(torch.cat([y, priv], -1)).squeeze(-1).float()
        return logp.view(b, t, -1), v.view(b, t), h


def build(env, **kw) -> Policy:
    """A fresh policy sized for an env (``hog26.env.Env``)."""
    from hog26 import features
    from hog26.obs import Packer
    eng = env.env.engine
    return Policy(Packer(env.env.obs_builder).sizes, features.card_matrix(env.ids, eng._battle.card_table()),
                  len(eng.unit_types()), **kw)

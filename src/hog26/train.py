"""Hog 2.6 by reinforcement learning, from a model that already plays: battles against strong models with the decks of the
ladder, then a few careful steps (PPO), held near the starting model by a small pull."""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from .game import ABILITY, HOG, TILES, log_probs, open_masks, pool, sample, simulator, start
from .models import V2, family
from .network import HEADER, ROW, ROWS, Engine, load

MOST = ROWS[0]                         # a lesson keeps positions with up to this many units
INTS = HEADER + ROW * MOST


class Battles:
    """The learner on one side with Hog 2.6, on the other a model and a deck that stay with each place: half the decks as often
    as the ladder meets them, half all alike, so that none is forgotten."""

    def __init__(self, count: int, rivals: list, shares: list[float], decks, weights, seed: int, threads: int):
        rng = np.random.default_rng(seed)
        self.v, self.e, self.side = simulator(count, threads), np.arange(count), np.arange(count) % 2
        p = .5 * weights + .5 / len(decks)
        self.deck = rng.permutation(np.repeat(np.arange(len(decks)), np.diff(np.round(np.r_[0, np.cumsum(p)] * count).astype(int))))
        self.rivals, self.rival = rivals, rng.permutation(np.repeat(np.arange(len(rivals)), np.diff(np.round(np.r_[0, np.cumsum(shares)] * count).astype(int))))
        a, b = [HOG] * count, [decks[k] for k in self.deck]
        start(self.v, [x if s == 0 else y for x, y, s in zip(a, b, self.side)], [y if s == 0 else x for x, y, s in zip(a, b, self.side)], rng.integers(1, 2 ** 31 - 1, count))
        self.fresh = np.ones(count, bool)      # False where a battle has just ended: the next step only starts the new one
        self.names, self.info = [d["slug"] for d in decks], self.v.schema.info


class Diary:
    """What a group of battles leaves for the lesson: the learner's positions where it had a choice."""

    def __init__(self, steps: int, count: int):
        self.kept = {k: [] for k in ("o", "m", "a", "logp", "value", "env", "step", "train")}
        self.paid, self.ended, self.results = np.zeros((steps, count), np.float32), np.zeros((steps, count), bool), []

    def add(self, **x) -> None:
        for k, v in x.items():
            self.kept[k].append(v)


def decide(b: Battles, d: Diary, t: int, engine: Engine, learner: dict, tag, temperature: float, waits: float, rng) -> None:
    v = b.v
    v.actions[:] = 0
    o = v.observations[b.e, b.side]
    m = open_masks(o, v.masks[b.e, b.side])
    i = np.flatnonzero(m[:, 1:].any(1) & b.fresh)
    if len(i):
        o, m = o[i], m[i]
        engine.use(learner, tag)
        first, tile, value, _ = engine(o, m)
        a, lp = sample(torch.from_numpy(o[:, :4]).cuda(), first, tile, torch.from_numpy(m).cuda(), temperature)
        a, lp, value = (x.cpu().numpy() for x in (a, lp, value))
        v.actions[i, b.side[i]] = a
        tr = ((a > 0) | (rng.random(len(i)) < waits)) & (o[:, 48] <= MOST)
        d.add(o=o[tr, :INTS], m=m[tr], a=a, logp=lp, value=value, env=i, step=np.full(len(i), t), train=tr)
    o = v.observations[b.e, 1 - b.side]
    m = open_masks(o, v.masks[b.e, 1 - b.side])
    can = m[:, 1:].any(1) & b.fresh
    for k, r in enumerate(b.rivals):
        i = np.flatnonzero(can & (b.rival == k))
        if len(i):
            v.actions[i, 1 - b.side[i]] = r.act(o[i], m[i])


def after(b: Battles, d: Diary, t: int) -> None:
    v = b.v
    done = v.dones != 0
    d.paid[t], d.ended[t] = v.rewards[b.e, b.side], done
    for e in np.flatnonzero(done):
        won, bad = v.infos[e][b.info["winner"]], v.infos[e][b.info["fault"]]
        d.results.append((int(b.rival[e]), int(b.deck[e]), None if bad or won < 0 else .5 if won == 2 else float(won == b.side[e])))
    b.fresh = ~done


def play(groups: list[Battles], engine: Engine, learner: dict, tag, steps: int, temperature: float, rng, waits: float) -> tuple[dict, list]:
    """``steps`` decisions in every battle. While the simulator moves one group on, the GPU decides for the other."""
    diaries = [Diary(steps, len(b.e)) for b in groups]
    with ThreadPoolExecutor(1) as hand:
        moving = [None] * len(groups)
        for t in range(steps + 1):
            for g, (b, d) in enumerate(zip(groups, diaries)):
                if t:
                    moving[g].result()
                    after(b, d, t - 1)
                if t < steps:
                    decide(b, d, t, engine, learner, tag, temperature, waits, rng)
                    moving[g] = hand.submit(b.v.step)
    at = np.cumsum([0] + [len(b.e) for b in groups])
    for d, start_at in zip(diaries, at):
        d.kept["env"] = [x + start_at for x in d.kept["env"]]
    out = {k: np.concatenate([x for d in diaries for x in d.kept[k]]) for k in diaries[0].kept}
    return out | {"paid": np.hstack([d.paid for d in diaries]), "ended": np.hstack([d.ended for d in diaries])}, [x for d in diaries for x in d.results]


def advantages(d: dict, gamma: float, lam: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """GAE over the learner's own choices: what is paid between two of them belongs to the first. A battle still open at the end
    of the round is worth what the network says at its last choice, which therefore teaches nothing itself."""
    n = len(d["a"])
    adv, known = np.zeros(n, np.float32), np.zeros(n, bool)
    order = np.lexsort((d["step"], d["env"]))
    env, step, value = d["env"][order], d["step"][order], d["value"][order]
    paid, ended = np.cumsum(d["paid"], 0), np.cumsum(d["ended"], 0)
    paid, ended = np.vstack([np.zeros((1, paid.shape[1])), paid]), np.vstack([np.zeros((1, ended.shape[1]), int), ended])
    last = 0.
    for k in range(n - 1, -1, -1):
        e, s = env[k], step[k]
        more = k + 1 < n and env[k + 1] == e
        to = step[k + 1] if more else len(paid) - 1
        over = ended[to, e] > ended[s, e]
        if not more and not over:
            last, known[order[k]] = 0., False
            continue
        r = paid[to, e] - paid[s, e]
        delta = r + (0. if over else gamma ** (to - s) * value[k + 1]) - value[k]
        last = delta + (0. if over else gamma ** (to - s) * lam * last)
        adv[order[k]], known[order[k]] = last, True
    return adv, adv + d["value"], known


def chosen(o, first, tile, masks, a, temperature):
    wait, act, pick, tl = log_probs(o, first, tile, masks, temperature)
    n = torch.arange(len(a), device=a.device)
    card = a < ABILITY
    c = torch.where(card, (a - 1).clamp(min=0) // TILES, a - ABILITY + 4)
    s, t = c.clamp(max=3), (a - 1).clamp(min=0) % TILES
    return torch.where(a == 0, wait, act + pick[n, c] + torch.where(card, tl[n, s, t], 0.)), (wait, act, pick, tl[n, s], card)


def distance(p, q, played):
    """How far the choices of q are from those of p: the first question, then card and place where a card was played."""
    d = p[0].exp() * (p[0] - q[0]) + p[1].exp() * (p[1] - q[1])
    d = d + p[1].exp() * (p[2].exp() * (p[2] - q[2]).clamp(-20, 20)).sum(1)
    return d + torch.where(played & p[4], (p[3].exp() * (p[3] - q[3]).clamp(-20, 20)).sum(1), 0.)


def learn(net, opt, d: dict, engine: Engine, base: dict, args, rng, only: str = "") -> dict:
    adv, target, known = advantages(d, args.gamma, args.lam)
    tr = d["train"]
    at = np.flatnonzero(known[tr])                       # rows of o and m that can be learned from
    a, logp, adv, target, old = (torch.from_numpy(x[tr]).cuda() for x in (d["a"].astype(np.int64), d["logp"], adv, target, d["value"]))
    w = torch.where(a > 0, 1., 1 / args.waits)
    k = torch.from_numpy(at).cuda()
    mean = (w[k] * adv[k]).sum() / w[k].sum()
    adv = (adv - mean) / ((w[k] * (adv[k] - mean) ** 2).sum() / w[k].sum()).sqrt()
    said = 1 - ((w[k] * (target[k] - old[k]) ** 2).sum() / (w[k] * (target[k] - (w[k] * target[k]).sum() / w[k].sum()) ** 2).sum()).item()
    if args.pull:
        full = np.zeros((len(d["o"]), 7024), np.int32)
        full[:, :INTS] = d["o"]
        engine.use(base, "base")
        first0, tile0 = zip(*[[x.cpu() for x in engine(full[i:i + 4096], d["m"][i:i + 4096])[:2]] for i in range(0, len(full), 4096)])
        first0, tile0 = torch.cat(first0), torch.cat(tile0)
    size, stats = args.chunk, []
    steps, stop = 0, False
    for epoch in range(args.epochs):
        perm = rng.permutation(at)
        for j in range(0, len(perm) - args.batch + 1, args.batch):
            idx, s = perm[j:j + args.batch], []
            whole = w[torch.from_numpy(idx).cuda()].sum()
            for c in range(0, args.batch, size):
                i = idx[c:c + size]
                ti = torch.from_numpy(i).cuda()
                o, m = torch.from_numpy(d["o"][i]).cuda(), torch.from_numpy(d["m"][i]).cuda()
                with torch.autocast("cuda", torch.bfloat16):
                    first, tile, value, _ = net(o, m, MOST)
                lp, q = chosen(o, first.float(), tile.float(), m, a[ti], args.temperature)
                ratio, x, ww = (lp - logp[ti]).clamp(-10, 10), adv[ti], w[ti] / whole
                r = ratio.exp()
                surrogate = -(torch.min(r * x, r.clamp(1 - args.clip, 1 + args.clip) * x) * ww).sum()
                worth = ((value.float() - target[ti]) ** 2 * ww).sum()
                loss = surrogate + args.value * worth
                kl = torch.zeros((), device="cuda")
                if args.pull:
                    _, p = chosen(o, first0[i].cuda(), tile0[i].cuda(), m, a[ti], args.temperature)
                    kl = (distance(p, q, a[ti] > 0) * ww).sum()
                    loss = loss + args.pull * kl
                loss.backward()
                s.append(torch.stack([surrogate.detach(), worth.detach(), kl.detach(), ((r - 1 - ratio) * ww).sum().detach(), (((r - 1).abs() > args.clip) * ww).sum().detach()]))
            for k, x in net.weights.items():
                if only not in k:
                    x.grad = None
            g = torch.nn.utils.clip_grad_norm_(net.parameters(), args.grad)
            s = torch.cat([torch.stack(s).sum(0), g[None]]).cpu().numpy()
            if not np.isfinite(s).all():
                opt.zero_grad(set_to_none=True)
                raise RuntimeError(f"a value that is not a number: {s}")
            stats.append(s)
            if s[3] > args.far:                            # too far from the players of these battles: enough for this round
                opt.zero_grad(set_to_none=True)
                stop = True
                break
            opt.step()
            opt.zero_grad(set_to_none=True)
            steps += 1
        if stop:
            break
    m = np.mean(stats, 0)
    return dict(steps=steps, first_kl=float(stats[0][3]), kl=float(stats[-1][3]), clipped=float(m[4]), value_loss=float(m[1]), explained=said, from_base=float(m[2]), grad=float(m[5]), learned=len(at))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="runs/hog"), p.add_argument("--rounds", type=int, default=100000), p.add_argument("--games", type=int, default=256), p.add_argument("--groups", type=int, default=2)
    p.add_argument("--steps", type=int, default=128), p.add_argument("--threads", type=int, default=6), p.add_argument("--temperature", type=float, default=.5)
    p.add_argument("--waits", type=float, default=.3), p.add_argument("--gamma", type=float, default=.9995), p.add_argument("--lam", type=float, default=.97)
    p.add_argument("--epochs", type=int, default=2), p.add_argument("--batch", type=int, default=1024), p.add_argument("--chunk", type=int, default=128)
    p.add_argument("--lr", type=float, default=1.5e-5), p.add_argument("--clip", type=float, default=.2), p.add_argument("--value", type=float, default=.5)
    p.add_argument("--grad", type=float, default=1.), p.add_argument("--far", type=float, default=.03), p.add_argument("--pull", type=float, default=.01)
    p.add_argument("--save", type=int, default=25), p.add_argument("--base", default="v3 else"), p.add_argument("--warm", type=int, default=5)
    args = p.parse_args()
    torch.backends.cudnn.benchmark = True
    run = Path(args.run)
    run.mkdir(parents=True, exist_ok=True)
    engine, players = family()
    base = {k: x.clone() for k, x in players[args.base].weights[0].items()}
    net = load(V2).cuda()
    with torch.no_grad():
        for k, x in net.weights.items():
            x.copy_(base[k])
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, betas=(.9, .99), weight_decay=0., eps=1e-6)
    done, games = 0, 0
    if (run / "latest.pt").exists():
        s = torch.load(run / "latest.pt", map_location="cuda", weights_only=True)
        net.load_state_dict(s["net"]), opt.load_state_dict(s["opt"])
        done, games = s["round"], s["games"]
    for g in opt.param_groups:
        g["lr"] = args.lr
    decks, weights = pool()
    rivals = [players["v3"], players["Ss"], players["v2 sharp"]]
    groups = [Battles(args.games, rivals, [.5, .35, .15], decks, weights, 1000 * (g + 1) + done, args.threads) for g in range(args.groups)]
    rng, recent = np.random.default_rng(done), []
    while done < args.rounds and not (run / "stop").exists():
        t0 = time.time()
        d, results = play(groups, engine, dict(net.weights.items()), f"round {done}", args.steps, args.temperature, rng, args.waits)
        t1 = time.time()
        s = learn(net, opt, d, engine, base, args, rng, only="pub_val_head" if done < args.warm else "")   # the value head first: it has to know this deck to judge
        torch.cuda.empty_cache()
        done, games = done + 1, games + len(results)
        recent = (recent + results)[-3000:]
        won = {r.name: [x[2] for x in recent if x[0] == k and x[2] is not None] for k, r in enumerate(rivals)}
        line = dict(round=done, games=games, choices=len(d["a"]), plays=int((d["a"] > 0).sum()), won={k: round(100 * float(np.mean(x)), 1) if x else None for k, x in won.items()},
                    faults=sum(x[2] is None for x in results), **{k: round(x, 5) if isinstance(x, float) else x for k, x in s.items()}, play=round(t1 - t0, 1), learn=round(time.time() - t1, 1))
        with open(run / "log.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(line) + "\n")
        print(json.dumps(line), flush=True)
        state = {"net": net.state_dict(), "opt": opt.state_dict(), "round": done, "games": games}
        torch.save(state, run / "new.pt")
        (run / "new.pt").replace(run / "latest.pt")
        if done % args.save == 0:
            torch.save({k: x.detach().half() for k, x in net.weights.items()}, run / f"round_{done:05d}.pt")


if __name__ == "__main__":
    main()

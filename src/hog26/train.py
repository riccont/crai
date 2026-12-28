"""Hog 2.6 by reinforcement learning, from Mastermind, which already plays: battles against strong models with the decks of the
ladder, then a few careful steps (PPO). Mastermind remembers the last minute, so a lesson takes whole stretches of battles."""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from .game import HOG, pool, result, simulator, start
from .mastermind import ABILITY, TILES, WIDTHS, Critic, Seats, cold, compiled, cost, in_line, lesson_part, load, rope, save, tile_part, up, widths
from .models import Mastermind, family

WIDE = ("role", "identity", "buff_ids", "nums")        # the inputs with a place for each unit


class Battles:
    """The learner on one side with Hog 2.6, on the other a model and a deck that stay with each place: half the decks as often
    as the ladder meets them, half all alike, so that none is forgotten."""

    def __init__(self, count: int, net, critic, how: dict, rivals: list, shares: list[float], decks, weights, seed: int, threads: int, level: int):
        rng = np.random.default_rng(seed)
        spread = lambda p: rng.permutation(np.repeat(np.arange(len(p)), np.diff(np.round(np.r_[0, np.cumsum(p)] * count).astype(int))))
        self.v, self.e, self.side = simulator(count, threads, level), np.arange(count), np.arange(count) % 2
        self.deck, self.rival = spread(.5 * weights + .5 / len(decks)), spread(shares)
        a, b = [HOG] * count, [decks[k] for k in self.deck]
        start(self.v, [x if s == 0 else y for x, y, s in zip(a, b, self.side)], [y if s == 0 else x for x, y, s in zip(a, b, self.side)], rng.integers(1, 2 ** 31 - 1, count))
        self.learner = Seats(net, self.v, self.e, self.side, a, level, how, critic)
        at = [np.flatnonzero(self.rival == k) for k in range(len(rivals))]
        self.others = [(i, r.sit(self.v, i, 1 - self.side[i], [b[j] for j in i], level)) for i, r in zip(at, rivals) if len(i)]
        self.new, self.over, self.number, self.info = np.ones(count, bool), np.zeros(count, bool), np.zeros(count, int), self.v.schema.info


class Diary:
    """What a group of battles leaves for the lesson: every moment in short, and in full those to learn from."""

    def __init__(self, b: Battles, steps: int):
        self.memory, self.first = [tuple(x.cpu() for x in r) for r in b.learner.rings], np.where(b.new, 0, b.learner.time)
        self.paid, self.ended, self.results = np.zeros((steps, len(b.e)), np.float32), np.zeros((steps, len(b.e)), bool), []
        self.moments = {k: [] for k in ("token", "scene", "time", "battle", "value", "over")}
        self.lessons = {k: [] for k in ("x", "free", "card", "tile", "logp", "row", "step")}


def decide(b: Battles, d: Diary, t: int, waits: float, rng) -> None:
    b.number += b.new
    asked = b.learner.ask(b.new)                       # the GPU works on it while the rivals' questions are prepared
    theirs = [r.ask(b.new[i]) if isinstance(r, Seats) else None for i, r in b.others]
    for (i, r), q in zip(b.others, theirs):
        if q is None:
            b.v.actions[i, 1 - b.side[i]] = np.where(b.over[i], 0, r.act(b.new[i]))
    a, k = b.learner.answer(asked, keep=True)
    a[b.over] = 0
    b.v.actions[b.e, b.side] = a
    for (i, r), q in zip(b.others, theirs):
        if q is not None:
            b.v.actions[i, 1 - b.side[i]] = np.where(b.over[i], 0, r.answer(q))
    for name, x in (("token", k["token"]), ("scene", k["scene"]), ("value", k["value"]), ("time", k["time"]), ("battle", b.number.copy()), ("over", b.over)):
        d.moments[name].append(x)
    i = np.flatnonzero(k["can"] & ~b.over & ((k["card"] >= 0) | (rng.random(len(a)) < waits)))
    c = k["card"][i]
    free = k["m"][i, 1:ABILITY].reshape(-1, 4, TILES)[np.arange(len(i)), c.clip(0, 3)] != 0
    for name, x in (("x", {n: y[i] for n, y in k["x"].items()}), ("free", free), ("card", c), ("tile", k["tile"][i]), ("logp", k["logp"][up(i)]), ("row", i), ("step", np.full(len(i), t))):
        d.lessons[name].append(x)


def after(b: Battles, d: Diary, t: int) -> None:
    d.paid[t] = np.where(b.over, 0, b.v.rewards[b.e, b.side])
    done = (b.v.dones != 0) & ~b.over
    d.ended[t] = done
    d.results += [(int(b.rival[e]), int(b.deck[e]), result(b.v, b.info, e, b.side[e])) for e in np.flatnonzero(done)]
    b.new, b.over = b.over, done                       # a battle that is over takes a step to begin again


def play(groups: list[Battles], steps: int, waits: float, rng) -> tuple[dict, dict, list]:
    """``steps`` moments of every battle. While the simulator moves one group on, the GPU decides for the other."""
    diaries = [Diary(b, steps) for b in groups]
    with ThreadPoolExecutor(1) as hand:
        moving = [None] * len(groups)
        for t in range(steps + 1):
            for g, (b, d) in enumerate(zip(groups, diaries)):
                if t:
                    moving[g].result()
                    after(b, d, t - 1)
                if t < steps:
                    decide(b, d, t, waits, rng)
                    moving[g] = hand.submit(b.v.step)
    at = np.cumsum([0] + [len(b.e) for b in groups])
    rows = {k: torch.cat([torch.stack(d.moments[k], 1).cpu() for d in diaries]) for k in ("token", "scene", "value")}
    rows |= {k: np.concatenate([np.stack(d.moments[k], 1) for d in diaries]) for k in ("time", "battle", "over")}
    rows |= {k: np.concatenate([getattr(d, k).T for d in diaries]) for k in ("paid", "ended")}
    rows["memory"] = [tuple(torch.cat([y.cpu() for y in x]) for x in zip(*ring)) for ring in zip(*[in_line(d.memory, torch.from_numpy(d.first)) for d in diaries])]
    out = {k: np.concatenate([x for d in diaries for x in d.lessons[k]]) for k in ("free", "card", "tile", "step")}
    out["row"] = np.concatenate([x + s for d, s in zip(diaries, at) for x in d.lessons["row"]])
    out["logp"] = torch.cat([x for d in diaries for x in d.lessons["logp"]])
    xs = [x for d in diaries for x in d.lessons["x"]]
    wide = max(x["role"].shape[1] for x in xs)
    pad = lambda a: np.pad(a, [(0, 0), (0, wide - a.shape[1])] + [(0, 0)] * (a.ndim - 2))
    out["x"] = {k: np.concatenate([pad(x[k]) if k in WIDE else x[k] for x in xs]) for k in xs[0]}
    return rows, out, [x for d in diaries for x in d.results]


def advantages(value, paid, ended, over, gamma: float, lam: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """GAE over every moment. The last moment of the round only says what an open battle is worth, and teaches nothing itself."""
    adv, known, last = np.zeros_like(value), ~over, np.zeros(len(value), np.float32)
    known[:, -1] &= ended[:, -1]
    for t in range(value.shape[1] - 1, -1, -1):
        on = ~ended[:, t] & (t + 1 < value.shape[1])
        ahead = value[:, min(t + 1, value.shape[1] - 1)]
        last = np.where(known[:, t], paid[:, t] - value[:, t] + on * gamma * (ahead + lam * last), 0.).astype(np.float32)
        adv[:, t] = last
    return adv, adv + value, known


def said(net, out: dict, x: dict, card, tile, free, t: float):
    """How likely the moves that were made are now: when to play, then what, then where."""
    gate = torch.log_softmax(out["gate"], 1)
    lp = torch.where(card < 0, gate[:, 0], gate[:, 1])
    i = (card >= 0).nonzero()[:, 0]
    if len(i):
        lp = lp.index_add(0, i, cold(out["card"][i], x["legal_cand"][i], t).gather(1, card[i, None])[:, 0])
    i = ((card >= 0) & (card < 4)).nonzero()[:, 0]
    if len(i):
        lp = lp.index_add(0, i, cold(tile_part(net, out, i, card[i], int(x["wide"][i.cpu().numpy()].max())), free[i], t).gather(1, tile[i, None])[:, 0])
    return lp


def parcels(rows, counts, plays, most: float, places: int = 64):
    """The rows a few at a time, so that no parcel is more than the GPU can take. ``counts``: the positions of each row by width."""
    part, size, cards = [], 0, 0
    for r in rows:
        if part and (cost(size + counts[r]) > most or cards + plays[r] > places):
            yield part
            part, size, cards = [], 0, 0
        part.append(r)
        size, cards = size + counts[r], cards + plays[r]
    if part:
        yield part


def learn(net, critic, opt, rows: dict, d: dict, args, rng, only_critic: bool) -> dict:
    value = rows["value"].cpu().numpy()
    adv, target, known = advantages(value, rows["paid"], rows["ended"], rows["over"], args.gamma, args.lam)
    at = np.flatnonzero(known[d["row"], d["step"]])
    cuda = lambda a: torch.from_numpy(np.asarray(a)).cuda()
    r, s = d["row"], d["step"]
    A, G, W = adv[r, s], target[r, s], np.where(d["card"] >= 0, 1., 1 / args.waits).astype(np.float32)
    mean = np.average(A[at], weights=W[at])
    A = (A - mean) / np.sqrt(np.average((A[at] - mean) ** 2, weights=W[at]) + 1e-8)
    explained = 1 - np.average((G[at] - value[r, s][at]) ** 2, weights=W[at]) / (np.average((G[at] - np.average(G[at], weights=W[at])) ** 2, weights=W[at]) + 1e-8)
    counts, of = np.bincount(r[at], minlength=len(value)), [[] for _ in value]
    for i in at:
        of[r[i]].append(i)
    plays = np.bincount(r[at], weights=(d["card"][at] >= 0) & (d["card"][at] < 4), minlength=len(value)).astype(int)
    wide = widths(d["x"]["role"])
    room = np.stack([np.bincount(r[at][wide[at] == w], minlength=len(value)) for w in WIDTHS], 1)
    A, G, W, card, tile, logp, cos, sin = *(cuda(x) for x in (A, G, W, d["card"], d["tile"])), d["logp"], *rope()
    time_, battle, stats, steps, stop = cuda(rows["time"]), cuda(rows["battle"]), [], 0, False
    again = lost = 0
    actor = [p for p in net.parameters()]
    for epoch in range(args.epochs):
        order = rng.permutation(np.flatnonzero(counts))
        for j in range(0, max(1, len(order) - args.rows // 2), args.rows):
            some, sums, most = order[j:j + args.rows], None, args.chunk
            whole = sum(W[i].sum() for i in [cuda(np.concatenate([of[q] for q in some]))])
            while sums is None and most > args.chunk / 9:
                try:
                    sums = []
                    for part in parcels(some, room, plays, most):
                        i = np.concatenate([of[q] for q in part])
                        place, q, ti = {q: k for k, q in enumerate(part)}, cuda(part), cuda(i)
                        x = {k: cuda(y[i][:, :wide[i].max()] if k in WIDE else y[i]) for k, y in d["x"].items()} | {"wide": wide[i]}
                        lines = torch.from_numpy(np.array(part))
                        memory = [(k[lines].cuda(), v[lines].cuda()) for k, v in rows["memory"]]
                        with torch.autocast("cuda", torch.bfloat16):
                            with torch.set_grad_enabled(not only_critic):
                                out = lesson_part(net, critic, x, cuda([place[k] for k in r[i]]), cuda(s[i]), rows["token"][lines].cuda(), rows["scene"][lines].cuda(), time_[q], battle[q], memory, cos, sin)
                                lp = said(net, out, x, card[ti], tile[ti], cuda(d["free"][i]), args.temperature)
                            worthy = out["value"] if not only_critic else critic(out["d"], out["h_long"], out["board"], out["key_mask"])
                        ratio, w = (lp - logp[ti]).clamp(-10, 10), W[ti] / whole
                        e = ratio.exp()
                        gain = (torch.min(e * A[ti], e.clamp(1 - args.clip, 1 + args.clip) * A[ti]) * w).sum()
                        worth = ((worthy - G[ti]) ** 2 * w).sum()
                        (worth if only_critic else worth - gain).backward()
                        sums.append(torch.stack([gain.detach(), worth.detach(), ((e - 1 - ratio) * w).sum().detach(), (((e - 1).abs() > args.clip) * w).sum().detach()]))
                except torch.OutOfMemoryError:                 # rare: the whole step again, in smaller parcels
                    sums = None
                if sums is None:
                    again, most = again + 1, most / 2
                    out = lp = worthy = ratio = e = w = gain = worth = x = memory = None
                    opt.zero_grad(set_to_none=True)
                    torch.cuda.empty_cache()
            if sums is None:
                lost += 1                                      # a training of days does not end for one step
                continue
            g = torch.nn.utils.clip_grad_norm_(actor, args.grad) if not only_critic else torch.zeros((), device="cuda")
            torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.)
            z = torch.cat([torch.stack(sums).sum(0), g[None]]).cpu().numpy()
            if not np.isfinite(z).all():
                raise RuntimeError(f"a value that is not a number: {z}")
            stats.append(z)
            if z[2] > args.far and not only_critic:            # too far from the player of these battles: enough for this round
                opt.zero_grad(set_to_none=True)
                stop = True
                break
            opt.step()
            opt.zero_grad(set_to_none=True)
            steps += 1
        if stop:
            break
    if not stats:
        raise RuntimeError("no step of this round fits in the GPU's memory: a smaller --chunk")
    m = np.mean(stats, 0)
    return dict(steps=steps, again=again, lost=lost, first_kl=float(stats[0][2]), kl=float(stats[-1][2]), clipped=float(m[3]), value_loss=float(m[1]), explained=float(explained), grad=float(m[4]), learned=len(at))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="runs/hog"), p.add_argument("--rounds", type=int, default=100000), p.add_argument("--games", type=int, default=384), p.add_argument("--groups", type=int, default=2)
    p.add_argument("--steps", type=int, default=128), p.add_argument("--threads", type=int, default=6), p.add_argument("--temperature", type=float, default=.5), p.add_argument("--level", type=int, default=16)
    p.add_argument("--waits", type=float, default=.3), p.add_argument("--gamma", type=float, default=.9995), p.add_argument("--lam", type=float, default=.985)
    p.add_argument("--epochs", type=int, default=2), p.add_argument("--rows", type=int, default=32), p.add_argument("--chunk", type=int, default=256, help="positions at once, counted as cost() does")
    p.add_argument("--lr", type=float, default=1e-5), p.add_argument("--critic", type=float, default=3e-4), p.add_argument("--slow", type=int, default=20, help="rounds in which the learning rate grows to its full size")
    p.add_argument("--clip", type=float, default=.2), p.add_argument("--grad", type=float, default=1.), p.add_argument("--far", type=float, default=.03)
    p.add_argument("--save", type=int, default=25), p.add_argument("--warm", type=int, default=20, help="rounds in which only the critic learns: it has to know this deck to judge")
    p.add_argument("--memory", type=float, default=.86, help="how much of the GPU's memory to use at most")
    args = p.parse_args()
    torch.cuda.set_per_process_memory_fraction(args.memory)      # past the GPU's own memory everything goes on, many times slower
    run = Path(args.run)
    run.mkdir(parents=True, exist_ok=True)
    net, critic = compiled(load()), Critic().cuda()
    opt = torch.optim.AdamW([{"params": list(net.parameters())}, {"params": list(critic.parameters())}], lr=args.lr, betas=(.9, .99), weight_decay=0., eps=1e-6)
    done, games = 0, 0
    if (run / "latest.pt").exists():
        s = torch.load(run / "latest.pt", map_location="cuda", weights_only=True)
        net.load_state_dict(s["net"]), critic.load_state_dict(s["critic"]), opt.load_state_dict(s["opt"])
        done, games = s["round"], s["games"]
        del s
    decks, weights = pool()
    players = family()[1]
    rivals, shares = [Mastermind(), players["Ss"], players["v3"]], [.4, .35, .25]
    how = dict(gate=1., card=args.temperature, tile=args.temperature, top=1.)
    groups = [Battles(args.games, net, critic, how, rivals, shares, decks, weights, 1000 * (g + 1) + done, args.threads, args.level) for g in range(args.groups)]
    rng, recent = np.random.default_rng(done), []
    while done < args.rounds and not (run / "stop").exists():
        t0, only_critic = time.time(), done < args.warm
        torch.cuda.reset_peak_memory_stats()
        opt.param_groups[0]["lr"], opt.param_groups[1]["lr"] = 0. if only_critic else args.lr * min(1., (done - args.warm + 1) / args.slow), args.critic
        rows, d, results = play(groups, args.steps, args.waits, rng)
        torch.cuda.empty_cache()                              # the lesson needs nearly all of the GPU
        t1, held = time.time(), torch.cuda.memory_allocated()
        s = learn(net, critic, opt, rows, d, args, rng, only_critic)
        del rows
        torch.cuda.empty_cache()
        done, games = done + 1, games + len(results)
        recent = (recent + results)[-3000:]
        won = {r.name: [x[2] for x in recent if x[0] == k and not np.isnan(x[2])] for k, r in enumerate(rivals)}
        line = dict(round=done, games=games, plays=int((d["card"] >= 0).sum()), won={k: round(100 * float(np.mean(x)), 1) if x else None for k, x in won.items()},
                    faults=int(sum(np.isnan(x[2]) for x in results)), **{k: round(x, 5) if isinstance(x, float) else x for k, x in s.items()}, play=round(t1 - t0, 1), learn=round(time.time() - t1, 1), gpu=[round(x() / 1e9, 1) for x in (lambda: held, torch.cuda.max_memory_allocated, torch.cuda.max_memory_reserved)])
        with open(run / "log.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(line) + "\n")
        print(json.dumps(line), flush=True)
        torch.save({"net": net.state_dict(), "critic": critic.state_dict(), "opt": opt.state_dict(), "round": done, "games": games}, run / "new.pt")
        (run / "new.pt").replace(run / "latest.pt")
        if done % args.save == 0 and not only_critic:
            save(net, run / f"round_{done:05d}.pt")


if __name__ == "__main__":
    main()

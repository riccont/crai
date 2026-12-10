"""python -m hog26.league [--smoke] [--resume] [--scratch]: recurrent PPO against a league of opponents.

Every ``round_every`` updates a round is saved (A-hog26-v1.pt, v2, ...) and joins the opponents. The log
(runs/<name>/log.jsonl) has a line per update: losses, and the results by opponent since the last line. Training win rates
are only a guide: the policy explores, and the opponents change. ``hog26.evaluate`` gives the real numbers.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from collections import defaultdict, deque
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
import yaml

from hog26 import checkpoint, compat, opponents
from hog26 import env as E
from hog26 import model as M
from hog26.arena import GHOST, Arena, Episode, Player
from hog26.catalog import model_file_name

SELF, GENERAL, PAST = 0, 1, 2                    # opponent network slots: itself, the generalist, then earlier rounds


class Matchmaker:
    """Draws battles by the configured shares. Earlier rounds the agent beats least come up most."""

    def __init__(self, cfg: dict, pool, scripts: list, rng: random.Random):
        self.cfg, self.pool, self.scripts, self.rng = cfg, pool, scripts, rng
        self.recent: dict[str, deque] = defaultdict(lambda: deque(maxlen=400))
        self.past: list[str] = []                # names in the past slots
        self.loaded = 0                          # counts slot changes, so a battle that saw one is not counted

    def __call__(self, env: int) -> Episode:
        c, r = self.cfg, self.rng
        share = {k: v for k, v in c["opponents"].items()
                 if v > 0 and (k != "past" or self.past) and (k != "ghosts" or self.scripts)}
        kind = r.choices(list(share), list(share.values()))[0]
        me = replace(opponents.hog(), early=r.random() >= c["agent_early_off"])
        early = r.random() >= c["opponent_early_off"]
        kw, label, net, foe = {}, kind, SELF, opponents.hog()
        if kind == "general":
            group, foe = self.pool.sample(r)
            label, net = f"general/{group}", GENERAL
        elif kind == "past":
            k = r.randrange(len(self.past))
            label, net = f"past/{self.past[k]}", PAST + k
        elif kind == "ghosts":
            s = r.choice(self.scripts)
            me, foe, net, kw = opponents.shuffled(me, r), s.side, GHOST, {"script": s, "then_net": GENERAL}
        return Episode(me, replace(foe, early=early), r.randrange(2), net, r.randrange(2 ** 31), label,
                       tags={"loaded": self.loaded, "early": me.early}, **kw)

    def note(self, results: list[dict]) -> None:
        for x in results:
            if not x["label"].startswith("past/") or x["loaded"] == self.loaded:
                self.recent[x["label"]].append((x["outcome"] + 1) / 2)

    def score(self, label: str) -> float:
        return (sum(self.recent[label]) + 1) / (len(self.recent[label]) + 2)

    def pick_past(self, names: list[str]) -> list[str]:
        """The newest earlier round, then draws by how little the agent beats them."""
        if not names:
            return []
        out, rest = [names[-1]], names[:-1]
        while rest and len(out) < self.cfg["past_slots"]:
            w = [(1 - self.score(f"past/{n}")) ** 2 + 0.02 for n in rest]
            out.append(rest.pop(self.rng.choices(range(len(rest)), w)[0]))
        return out


def gae(rew, done, val, last, gamma: float, lam: float):
    """Advantages of [env, time] arrays; ``last`` values the state after the final step, ``done`` cuts the sum."""
    adv, run = np.zeros_like(rew), np.zeros(len(rew), rew.dtype)
    for t in reversed(range(rew.shape[1])):
        go = 1.0 - done[:, t]
        after = last if t == rew.shape[1] - 1 else val[:, t + 1]
        run = rew[:, t] + gamma * after * go - val[:, t] + gamma * lam * go * run
        adv[:, t] = run
    return adv


class Rollout:
    """Plays ``steps`` decisions in every env and keeps what the update needs."""

    def __init__(self, arena: Arena, steps: int, dev):
        self.a, self.steps, self.dev = arena, steps, dev
        n = arena.n
        self.obs = {k: np.zeros((n, steps, *arena.v[f"o_{k}"].shape[2:]), arena.v[f"o_{k}"].dtype) for k in arena.keys}
        self.start, self.done = np.zeros((n, steps), bool), np.zeros((n, steps), np.float32)
        self.rew, self.val = np.zeros((n, steps), np.float32), np.zeros((n, steps), np.float32)
        self.act = torch.zeros(n, steps, dtype=torch.long, device=dev)
        self.logp = torch.zeros(n, steps, device=dev)
        self.ref = torch.zeros(n, steps, M.N_ACTIONS, dtype=torch.float16)         # the anchor's, kept off the GPU
        self.seat_net = np.full(n, GHOST - 1)

    def foes(self, players: dict[int, Player], g: slice) -> None:
        v, rows = self.a.v, np.arange(g.start, g.stop)
        net = v["net"][g].copy()
        start = v["start"][g] | (net != self.seat_net[g])          # a network that takes a seat over starts fresh
        self.seat_net[g] = net
        for k in np.unique(net[net != GHOST]):
            on = rows[net == k]
            a, *_ = players[int(k)].act(self.a.obs(on, 1), on, start[net == k])
            v["action"][on, 1] = a.cpu().numpy()

    def play(self, me: Player, anchor: Player | None, players: dict[int, Player]):
        a, h0, over = self.a, me.h.clone(), []

        def finish(g, t):
            over.extend(a.wait(g))
            s = a.group[g]
            self.rew[s, t], self.done[s, t] = a.v["reward"][s], a.v["done"][s]
        for t in range(self.steps):
            for g in (0, 1):
                if t:
                    finish(g, t - 1)
                s = a.group[g]
                rows, start = np.arange(s.start, s.stop), a.v["start"][s].copy()
                obs = a.obs(s, 0)
                for k, x in obs.items():
                    self.obs[k][s, t] = x
                self.start[s, t] = start
                act, logp, val, _ = me.act(obs, rows, start)
                if anchor:
                    self.ref[s, t] = anchor.act(obs, rows, start)[3].clamp(min=-50).half().cpu()
                self.act[s, t], self.logp[s, t] = act, logp
                self.foes(players, s)
                a.v["action"][s, 0], self.val[s, t] = act.cpu().numpy(), val.cpu().numpy()
                a.send(g)
        for g in (0, 1):
            finish(g, self.steps - 1)
        h, rows = me.h.clone(), np.arange(a.n)
        last = me.act(a.obs(slice(None), 0), rows, a.v["start"].copy())[2].cpu().numpy()
        me.h = h                                                   # valuing the next state is not a step
        return h0, last, over


def update(net, opt, roll: Rollout, h0, last, cfg: dict, anchor: float, critic_only: bool, rng) -> dict:
    adv = gae(roll.rew, roll.done, roll.val, last, cfg["gamma"], cfg["lambda"])
    ret = torch.as_tensor(adv + roll.val, device=roll.dev)
    adv_t = torch.as_tensor((adv - adv.mean()) / (adv.std() + 1e-8), device=roll.dev)
    for name, p in net.named_parameters():
        p.requires_grad_(not critic_only or name.startswith(("value.", "critic_scalars.")))
    tot, n, stop = defaultdict(float), 0, False
    for _ in range(cfg["epochs"]):
        order = rng.permutation(len(adv))
        for i in range(0, len(order), cfg["batch_envs"]):
            at = np.sort(order[i:i + cfg["batch_envs"]])
            g = torch.as_tensor(at, device=roll.dev)
            o = {k: torch.as_tensor(x[at], device=roll.dev) for k, x in roll.obs.items()}
            with torch.autocast(roll.dev.type, torch.bfloat16, enabled=roll.dev.type == "cuda"):
                logp, v, _ = net(o, h0[:, g], torch.as_tensor(roll.start[at], device=roll.dev))
            ratio = (logp.gather(-1, roll.act[g][..., None]).squeeze(-1) - roll.logp[g])
            with torch.no_grad():
                kl = (ratio.exp() - 1 - ratio).mean().item()
            vl = torch.nn.functional.smooth_l1_loss(v, ret[g])
            loss = cfg["value_coef"] * vl
            p = logp.exp()
            ent = -(p * logp.clamp(min=-50)).sum(-1).mean()
            if not critic_only:
                if kl > 1.5 * cfg["target_kl"]:
                    stop = True
                    break
                r, x = ratio.exp(), adv_t[g]
                pl = -torch.minimum(r * x, r.clamp(1 - cfg["clip"], 1 + cfg["clip"]) * x).mean()
                loss = loss + pl - cfg["entropy"] * ent
                tot["policy"] += pl.item()
                if anchor > 0:
                    ref = roll.ref[at].to(roll.dev).float()
                    q = ref.exp()
                    away = (q * (ref - logp.clamp(min=-50))).sum(-1).mean()
                    loss = loss + anchor * away
                    tot["anchor_kl"] += away.item()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(net.parameters(), cfg["grad_clip"])
            if not torch.isfinite(norm):
                raise RuntimeError("the gradient is not finite")
            opt.step()
            n += 1
            for k, x in dict(value=vl.item(), entropy=ent.item(), kl=kl, grad=norm.item()).items():
                tot[k] += x
        if stop:
            break
    for p in net.parameters():
        p.requires_grad_(True)
    var = float(np.var(adv + roll.val))
    return {k: round(x / max(n, 1), 5) for k, x in tot.items()} | {
        "steps": n, "explained": round(1 - float(np.var(adv)) / max(var, 1e-8), 3)}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="two tiny updates, end to end, on the smoke data")
    ap.add_argument("--scratch", action="store_true", help="the ablation: random weights, no imitation, no anchor")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--updates", type=int, default=2000)
    ap.add_argument("--name", help="run name, default the mode; checkpoints of a scratch run stay in its run folder")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(compat.ROOT / "configs" / "league.yaml", encoding="utf-8"))
    data, ckpt = compat.ROOT / "data", compat.ROOT / "checkpoints"
    name = a.name or ("smoke" if a.smoke else "scratch" if a.scratch else "league")
    run = compat.ROOT / "runs" / name
    if a.smoke:
        data, ckpt = data / "smoke", data / "smoke" / "checkpoints"
        cfg |= {"workers": 2, "per_group": 1, "rollout": 16, "batch_envs": 2, "round_every": 2, "critic_warmup": 1,
                "generalist": cfg["init"]}                         # the smoke data has no generalist
        a.updates = 4
    if a.scratch:
        cfg |= {"anchor": 0.0, "critic_warmup": 0}
    save_to = run / "checkpoints" if a.scratch or a.smoke else ckpt
    run.mkdir(parents=True, exist_ok=True)
    if not a.resume and (run / "state.pt").exists() and not a.smoke:
        raise SystemExit(f"{run} already holds a run: pass --resume to go on, or another --name")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg["seed"])
    rng, nprng = random.Random(cfg["seed"]), np.random.default_rng(cfg["seed"])

    probe = E.make()
    stamp = {**checkpoint.engine_info(), **probe.stamp}
    general = checkpoint.load(ckpt / cfg["generalist"], probe, dev)[0].eval()
    if a.scratch:
        net, anchor = M.build(probe).to(dev), None
    else:
        net = checkpoint.load(ckpt / cfg["init"], probe, dev)[0]
        anchor = checkpoint.load(ckpt / cfg["init"], probe, dev)[0].eval()
    opt = torch.optim.Adam(net.parameters(), cfg["lr"], eps=1e-5)
    rounds: list[str] = [] if a.scratch else [cfg["init"]]
    first, games, decisions = 0, 0, 0
    if a.resume:
        st = torch.load(run / "state.pt", map_location=dev, weights_only=False)
        net.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        first, games, decisions, rounds = st["update"], st["games"], st["decisions"], st["rounds"]
        rng.seed(cfg["seed"] + first)
        nprng = np.random.default_rng(cfg["seed"] + first)
        torch.manual_seed(cfg["seed"] + first)
    del probe
    scripts = opponents.ghosts(data, "train")
    match = Matchmaker(cfg, opponents.pool(data), scripts, rng)
    if a.resume:
        match.recent.update({k: deque(v, maxlen=400) for k, v in st["recent"].items()})
    print(f"{len(scripts)} ghosts, {len(match.pool.meta)} meta decks, starting at update {first}", flush=True)

    def find(n: str) -> Path:
        return save_to / n if (save_to / n).exists() else ckpt / n
    n_envs = 2 * cfg["workers"] * cfg["per_group"]
    players: dict[int, Player] = {SELF: Player(net, n_envs, dev), GENERAL: Player(general, n_envs, dev)}
    env = E.make()

    def load_past() -> None:
        match.past = match.pick_past(list(rounds))
        match.loaded += 1
        for k, r in enumerate(match.past):
            players[PAST + k] = Player(checkpoint.load(find(r), env, dev)[0].eval(), n_envs, dev)
    load_past()
    meta = {"kind": "league", "config": cfg, "parents": {n: digest(find(n)) for n in {cfg["generalist"], *rounds}},
            "trained_against": {"decks": "hog26.decks.Pool", "ghosts": "ghosts/train"}}

    with Arena(cfg["workers"], cfg["per_group"], match, cfg["reward"]) as arena, \
            open(run / "log.jsonl", "a", encoding="utf-8") as log:
        roll = Rollout(arena, cfg["rollout"], dev)
        me, ref = Player(net, arena.n, dev), Player(anchor, arena.n, dev) if anchor else None
        for u in range(first + 1, a.updates + 1):
            t0 = time.time()
            net.eval()
            pull = cfg["anchor"] * max(0.0, 1 - u / cfg["anchor_updates"])
            h0, last, over = roll.play(me, ref if pull > 0 else None, players)
            t1 = time.time()
            net.train()
            r = update(net, opt, roll, h0, last, cfg, pull, u <= cfg["critic_warmup"], nprng)
            match.note(over)
            games, decisions = games + len(over), decisions + arena.n * cfg["rollout"]
            by = defaultdict(list)
            for x in over:
                by[x["label"].split("/")[0]].append((x["outcome"] + 1) / 2)
            row = {"update": u, "games": games, "decisions": decisions, **r,
                   "play_s": round(t1 - t0, 1), "learn_s": round(time.time() - t1, 1),
                   "played": {k: [len(v), round(float(np.mean(v)), 3)] for k, v in sorted(by.items())},
                   "recent": {k: round(match.score(k), 3) for k in sorted(match.recent)}}
            log.write(json.dumps(row) + "\n")
            log.flush()
            if u % 10 == 0 or a.smoke:
                print(json.dumps(row), flush=True)
            if u % cfg["round_every"] == 0:
                k = u // cfg["round_every"]
                p = checkpoint.save(save_to, cfg["family"], cfg["deck"], k, net, stamp,
                                    meta | {"update": u, "games": games, "decisions": decisions, "last": row})
                rounds.append(model_file_name(cfg["family"], cfg["deck"], k))
                load_past()
                print("saved", p, "now meeting", match.past, flush=True)
            if u % min(20, cfg["round_every"]) == 0:
                tmp = run / "state.tmp"
                torch.save({"model": net.state_dict(), "opt": opt.state_dict(), "update": u, "games": games,
                            "decisions": decisions, "rounds": rounds,
                            "recent": {k: list(v) for k, v in match.recent.items()}}, tmp)
                tmp.replace(run / "state.pt")


if __name__ == "__main__":
    main()

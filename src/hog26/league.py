"""python -m hog26.league [--smoke] [--resume] [--scratch]: recurrent PPO against a league of opponents.

A version is named by its update count, from the imitation warm start (v0): A-hog26-v1000.pt has had 1,000 PPO updates.
After every update the policy is written to A-hog26-latest.pt, and every ``save_every`` updates a numbered checkpoint is
kept. Every ``snap_every`` updates a copy joins the past opponents (runs/<name>/past), which keep the newest ``snap_keep``
and the imitation model; the two met are drawn again every ``past_every`` updates. The log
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
from hog26.arena import GHOST, Arena, Episode, Player, playing
from hog26.catalog import model_file_name

SELF, GENERAL, PAST = 0, 1, 2                    # opponent network slots: itself, the generalist, then earlier versions


def several(names) -> list[str]:
    """A config entry that takes one model or a list of them."""
    return [names] if isinstance(names, str) else list(names)


class Matchmaker:
    """Draws battles by the configured shares. Earlier versions the agent beats least come up most, and a share of the
    generalist's battles replays decks that beat the agent recently (counted apart, as ``hard/``)."""

    def __init__(self, cfg: dict, pool, scripts: list, rng: random.Random):
        self.cfg, self.pool, self.scripts, self.rng = cfg, pool, scripts, rng
        self.recent: dict[str, deque] = defaultdict(lambda: deque(maxlen=400))
        self.past: list[str] = []                # names in the past slots
        self.loaded = 0                          # counts slot changes, so a battle that saw one is not counted
        self.lost: deque = deque(maxlen=cfg["hard_keep"])   # (group, deck) of generalist battles lost
        self.out: dict[int, tuple] = {}          # the generalist's deck of each battle under way
        self.n = 0

    def __call__(self, env: int) -> Episode:
        c, r = self.cfg, self.rng
        share = {k: v for k, v in c["opponents"].items()
                 if v > 0 and (k != "past" or self.past) and (k != "ghosts" or self.scripts)}
        kind = r.choices(list(share), list(share.values()))[0]
        any_deck = c.get("agent") == "pool"            # the generalist is being trained: both sides play sampled decks
        me = replace(self.pool.sample(r)[1] if any_deck else opponents.hog(), early=r.random() >= c["agent_early_off"])
        early = r.random() >= c["opponent_early_off"]
        kw, label, net, foe = {}, kind, SELF, self.pool.sample(r)[1] if any_deck else opponents.hog()
        if kind in ("general", "sparring"):            # the frozen generalist, or one of those trained in their own league
            if self.lost and r.random() < c["hard"]:
                group, foe = r.choice(self.lost)
                label = f"hard/{group}" if kind == "general" else f"sparring-hard/{group}"
            else:
                group, foe = self.pool.sample(r)
                label = f"{kind}/{group}"
            net = GENERAL if kind == "general" else PAST + c["past_slots"] + 2 + r.randrange(len(several(c["sparring"])))
            self.n += 1
            self.out[self.n] = group, foe
            kw["tags"] = {"deck": self.n}
        elif kind == "past":
            k = r.randrange(len(self.past))
            label, net = f"past/{self.past[k]}", PAST + k
        elif kind == "imitation":
            net = PAST + c["past_slots"]               # its own slot, after the past versions'
        elif kind == "specialist":
            foe, net = opponents.hog(), PAST + c["past_slots"] + 1
        elif kind == "ghosts":
            s = r.choice(self.scripts)
            if c.get("ghost_ticks"):                   # the recording plays the opening, then the generalist reacts
                s = replace(s, events=tuple(e for e in s.events if e[0] < c["ghost_ticks"]))
            me, foe, net, kw = opponents.shuffled(me, r), s.side, GHOST, {"script": s, "then_net": GENERAL}
        tags = {"loaded": self.loaded, "early": me.early} | kw.pop("tags", {})
        return Episode(me, replace(foe, early=early), r.randrange(2), net, r.randrange(2 ** 31), label,
                       tags=tags, **kw)

    def note(self, results: list[dict]) -> None:
        for x in results:
            deck = self.out.pop(x.get("deck"), None)
            if deck and x["outcome"] < 0:
                self.lost.append(deck)
            if not x["label"].startswith("past/") or x["loaded"] == self.loaded:
                self.recent[x["label"]].append((x["outcome"] + 1) / 2)

    def score(self, label: str) -> float:
        return (sum(self.recent[label]) + 1) / (len(self.recent[label]) + 2)

    def pick_past(self, names: list[str]) -> list[str]:
        """The newest earlier version, then draws by how little the agent beats them."""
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
        self.act, self.logp = np.zeros((n, steps), np.int64), np.zeros((n, steps), np.float32)
        self.seat_net = np.full(n, GHOST - 1)
        self.where = np.zeros((n, steps, 2), np.int64)              # (battle, decision) of each, to put play credits on
        self.placed = self.lost = 0.0

    def credit(self, items, upto: int) -> list:
        """Adds each play credit (env, battle, decision, value) to that decision's reward if it is among the first
        ``upto`` steps here. Returns the others."""
        left = []
        for e, b, k, x in items:
            t = np.flatnonzero((self.where[e, :upto, 0] == b) & (self.where[e, :upto, 1] == k))
            if len(t):
                self.rew[e, t[0]] += x
                self.placed += abs(x)
            else:
                left.append((e, b, k, x))
        return left

    def play(self, me: Player, players: dict[int, Player], before: "Rollout | None" = None):
        """``me`` has two memories per env: the agent's, then those of the seats where it meets itself. Play credits go
        to their decisions here or in ``before``, the rollout played just before, which is then trained on."""
        a, h0, over, n = self.a, me.h[:, :self.a.n].clone(), [], self.a.n
        self.placed = self.lost = 0.0

        def finish(g, t):
            over.extend(a.wait(g))
            s = a.group[g]
            self.rew[s, t], self.done[s, t] = a.v["reward"][s], a.v["done"][s]
            if a.credits:
                left = self.credit(a.credits, t + 1)
                left = before.credit(left, self.steps) if before is not None else left
                self.lost += sum(abs(x[3]) for x in left)
                a.credits = []
        for t in range(self.steps):
            for g in (0, 1):
                if t:
                    finish(g, t - 1)
                s, v = a.group[g], a.v
                rows, start, net = np.arange(s.start, s.stop), v["start"][s].copy(), v["net"][s].copy()
                fresh = start | (net != self.seat_net[s])          # a network that takes a seat over starts fresh
                self.seat_net[s] = net
                obs = a.obs(s, 0)
                for k, x in obs.items():
                    self.obs[k][s, t] = x
                self.start[s, t] = start
                self.where[s, t] = v["where"][s]
                same = net == SELF                                 # its own seats join its batch
                both = {k: np.concatenate([x, v[f"o_{k}"][rows[same], 1]]) for k, x in obs.items()}
                act, logp, val = me.act(both, np.concatenate([rows, n + rows[same]]), np.concatenate([start, fresh[same]]))
                m = len(rows)
                v["action"][s, 0], v["action"][rows[same], 1] = act[:m], act[m:]
                self.act[s, t], self.logp[s, t], self.val[s, t] = act[:m], logp[:m], val[:m]
                for k in np.unique(net[(net != GHOST) & ~same]):
                    on = rows[net == k]
                    v["action"][on, 1] = players[int(k)].act(a.obs(on, 1), on, fresh[net == k])[0]
                a.send(g)
        for g in (0, 1):
            finish(g, self.steps - 1)
        h = me.h.clone()
        last = me.act(a.obs(slice(None), 0), np.arange(n), a.v["start"].copy())[2]
        me.h = h                                                   # valuing the next state is not a step
        return h0, last, over

    def batch(self, at: np.ndarray, **more):
        """The decisions of envs ``at``, ready for the GPU."""
        return M.ready({k: x[at] for k, x in self.obs.items()}, self.start[at], self.act[at],
                       np.ones((len(at), self.steps), bool), self.dev.type == "cuda",
                       **{k: x[at].reshape(len(at) * self.steps, *x.shape[2:]) for k, x in more.items()})


class Anchor:
    """The imitation policy, asked after each rollout about the decisions made in it, whole sequences at a time."""

    def __init__(self, net, n: int, dev):
        self.net, self.h = net, torch.zeros(1, n, net.hp["core"], device=dev)

    @torch.no_grad()
    def see(self, roll: Rollout, size: int):
        n, t = roll.act.shape
        what, where = torch.zeros(n * t, 1 + M.SLOTS + M.BUTTONS, device=roll.dev), []
        place, count = np.full(n * t, -1, np.int64), 0
        parts = [np.arange(i, min(i + size, n)) for i in range(0, n, size)]
        for at, b in zip(parts, M.ahead(roll.batch(at) for at in parts)):
            _, c, tiles, w, _ = self.net.score(*b, self.h[:, at[0]:at[-1] + 1], roll.dev)
            self.h[:, at[0]:at[-1] + 1] = c.memory.to(self.h.dtype)
            what[at[0] * t:(at[-1] + 1) * t] = c.what
            act = roll.act[at].reshape(-1)
            on = at[0] * t + np.flatnonzero((act > 0) & (act <= M.SLOTS * M.N_TILES))
            place[on] = count + np.arange(len(on))
            count += len(on)
            where.append(tiles)
        return what, torch.cat(where), place.reshape(n, t)


def update(net, opt, roll: Rollout, h0, last, cfg: dict, anchor: float, ref, critic_only: bool, rng) -> dict:
    """The entropy and the distance to the anchor have two parts, like the policy: over what to do, exactly, and over the
    tile for the card that was played. The second is right on average, since cards come up as often as they are played."""
    adv = gae(roll.rew, roll.done, roll.val, last, cfg["gamma"], cfg["lambda"])
    more = {"adv": ((adv - adv.mean()) / (adv.std() + 1e-8)).astype(np.float32), "ret": (adv + roll.val).astype(np.float32),
            "old": roll.logp, "row": np.arange(adv.size).reshape(adv.shape)}
    if ref:
        more["place"] = ref[2]
    for name, p in net.named_parameters():
        p.requires_grad_(not critic_only or name.startswith(("value.", "critic_scalars.")))
    tot, n, stop = defaultdict(float), 0, False
    cuts = [np.sort(order[i:i + cfg["batch_envs"]]) for order in (rng.permutation(len(adv)) for _ in range(cfg["epochs"]))
            for i in range(0, len(adv), cfg["batch_envs"])]
    feed = M.ahead(roll.batch(at, **more) for at in cuts)
    for at, b in zip(cuts, feed):
        lp, c, where, w, y = net.score(*b, h0[:, torch.from_numpy(at).to(roll.dev)], roll.dev)
        ratio, size = lp - y["old"], len(lp)
        kl = (ratio.detach().exp() - 1 - ratio.detach()).mean()
        vl = torch.nn.functional.smooth_l1_loss(c.value, y["ret"])
        loss = cfg["value_coef"] * vl

        def spread(q, logq, logp):                                 # sum of q (log q - log p) over the choices
            return (q * (logq.clamp(min=-50) - logp.clamp(min=-50))).sum()
        zero = torch.zeros((), device=roll.dev)
        ent = -(spread(c.what.exp(), c.what, zero) + spread(where.exp(), where, zero)) / size
        seen = {"value": vl, "entropy": ent, "kl": kl}
        if not critic_only:
            r, x = ratio.exp(), y["adv"]
            pl = -torch.minimum(r * x, r.clamp(1 - cfg["clip"], 1 + cfg["clip"]) * x).mean()
            loss = loss + pl - cfg["entropy"] * ent
            seen["policy"] = pl
            if ref:
                q, qt = ref[0][y["row"]], ref[1][y["place"][w.rows]]
                away = (spread(q.exp(), q, c.what) + spread(qt.exp(), qt, where)) / size
                loss = loss + anchor * away
                seen["anchor_kl"] = away
        if not critic_only and kl.item() > 1.5 * cfg["target_kl"]:
            stop = True
            break
        opt.zero_grad(set_to_none=True)
        loss.backward()
        seen["grad"] = torch.nn.utils.clip_grad_norm_(net.parameters(), cfg["grad_clip"])
        names, x = list(seen), torch.stack([v.detach().float() for v in seen.values()]).tolist()
        if not np.isfinite(x[-1]):
            raise RuntimeError("the gradient is not finite")
        opt.step()
        n += 1
        for k, v in zip(names, x):
            tot[k] += v
    feed.close()
    for p in net.parameters():
        p.requires_grad_(True)
    var = float(np.var(adv + roll.val))
    return {k: round(x / max(n, 1), 5) for k, x in tot.items()} | {
        "steps": n, "early_stop": stop, "explained": round(1 - float(np.var(adv)) / max(var, 1e-8), 3)}


def round_of(name: str) -> int:
    """A-hog26-v4.pt -> 4"""
    return int(name.rsplit("-v", 1)[1].split(".")[0])


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="two tiny updates, end to end, on the smoke data")
    ap.add_argument("--scratch", action="store_true", help="the ablation: random weights, no imitation, no anchor")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--updates", type=int, default=1000)
    ap.add_argument("--name", help="run name, default the mode; checkpoints of a scratch run stay in its run folder")
    ap.add_argument("--config", help="another league config, e.g. for an ablation; default configs/league.yaml")
    ap.add_argument("--keep-apart", action="store_true", help="checkpoints stay in the run folder, like a scratch run's")
    a = ap.parse_args()
    compat.full_speed()
    torch.set_float32_matmul_precision("high")
    cfg = yaml.safe_load(open(a.config or compat.ROOT / "configs" / "league.yaml", encoding="utf-8"))
    data, ckpt = compat.ROOT / "data", compat.ROOT / "checkpoints"
    name = a.name or ("smoke" if a.smoke else "scratch" if a.scratch else "league")
    run = compat.ROOT / "runs" / name
    if a.smoke:
        data, ckpt = data / "smoke", data / "smoke" / "checkpoints"
        cfg |= {"workers": 2, "per_group": 1, "rollout": 16, "batch_envs": 2, "save_every": 2, "snap_every": 1,
                "snap_keep": 2, "past_every": 2, "critic_warmup": 1,
                "init": cfg["imitation"], "generalist": cfg["imitation"], "specialist": cfg["imitation"],
                "sparring": cfg["imitation"]}   # the smoke data has only the imitation model
        a.updates = 4
    if a.scratch:
        cfg |= {"anchor": 0.0, "critic_warmup": 0}
    save_to = run / "checkpoints" if a.scratch or a.smoke or a.keep_apart else ckpt
    run.mkdir(parents=True, exist_ok=True)
    if not a.resume and (run / "state.pt").exists() and not a.smoke:
        raise SystemExit(f"{run} already holds a run: pass --resume to go on, or another --name")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg["seed"])
    rng, nprng = random.Random(cfg["seed"]), np.random.default_rng(cfg["seed"])

    probe = E.make()
    stamp = {**checkpoint.engine_info(), **probe.stamp}
    general = checkpoint.load(ckpt / cfg["generalist"], probe, dev)[0].eval()
    base = 0 if a.scratch else round_of(cfg["init"])           # updates are counted on from the start's
    if a.scratch:
        net, anchor = M.build(probe).to(dev), None
    else:
        net = checkpoint.load(ckpt / cfg["init"], probe, dev)[0]
        anchor = checkpoint.load(ckpt / cfg["imitation"], probe, dev)[0].eval()
    opt = torch.optim.Adam(net.parameters(), cfg["lr"], eps=1e-5, fused=dev.type == "cuda")
    past = run / "past"
    rounds: list[str] = [] if a.scratch else [cfg["imitation"]]   # the past opponents: imitation, then the snapshots
    first, games, decisions, beta = base, 0, 0, cfg["anchor"]
    if a.resume:
        st = torch.load(run / "state.pt", map_location=dev, weights_only=False)
        net.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        first, games, decisions, rounds = st["update"], st["games"], st["decisions"], st["rounds"]
        beta = st["beta"]
        rng.seed(cfg["seed"] + first)
        nprng = np.random.default_rng(cfg["seed"] + first)
        torch.manual_seed(cfg["seed"] + first)
    del probe
    scripts = opponents.ghosts(data, "train")
    match = Matchmaker(cfg, opponents.pool(data), scripts, rng)
    if a.resume:
        match.recent.update({k: deque(v, maxlen=400) for k, v in st["recent"].items()})
        match.lost.extend(st["lost"])
    print(f"{len(scripts)} ghosts, {len(match.pool.meta)} meta decks, starting at update {first}", flush=True)

    def find(n: str) -> Path:
        return next((d / n for d in (past, save_to) if (d / n).exists()), ckpt / n)
    rounds = [n for n in rounds if find(n).exists()]   # on a resume, snapshots made after the saved state replaced some
    n_envs = 2 * cfg["workers"] * cfg["per_group"]
    players: dict[int, Player] = {GENERAL: Player(general, n_envs, dev)}
    env = E.make()

    own = not a.scratch and cfg["opponents"].get("imitation", 0) > 0    # imitation has its own share: not drawn as a past one
    if own:
        players[PAST + cfg["past_slots"]] = Player(checkpoint.load(find(cfg["imitation"]), env, dev)[0].eval(), n_envs, dev)
    else:
        cfg["opponents"]["imitation"] = 0

    extra = {PAST + cfg["past_slots"] + at + i: n for k, at in (("specialist", 1), ("sparring", 2))
             if cfg["opponents"].get(k, 0) > 0 for i, n in enumerate(several(cfg[k]))}
    for slot, n in extra.items():
        players[slot] = Player(checkpoint.load(find(n), env, dev)[0].eval(), n_envs, dev)

    def load_past() -> None:
        match.past = match.pick_past([n for n in rounds if not own or n != cfg["imitation"]])
        match.loaded += 1
        for k, r in enumerate(match.past):
            players[PAST + k] = Player(checkpoint.load(find(r), env, dev)[0].eval(), n_envs, dev)
    load_past()
    meta = {"kind": "league", "config": cfg,
            "parents": {n: digest(find(n)) for n in {cfg["generalist"], *extra.values(), *([] if a.scratch else [cfg["imitation"]]), *rounds}},
            "trained_against": {"decks": "hog26.decks.Pool", "ghosts": "ghosts/train"}}

    with Arena(cfg["workers"], cfg["per_group"], match, cfg["reward"]) as arena, \
            open(run / "log.jsonl", "a", encoding="utf-8") as log:
        roll = Rollout(arena, cfg["rollout"], dev)
        me, guide = Player(net, 2 * arena.n, dev), Anchor(anchor, arena.n, dev) if anchor else None
        latest = f"{cfg['family']}-{cfg['deck']}-latest.pt"
        late = bool(cfg["reward"].get("play_elixir") or cfg["reward"].get("play_tower"))
        if late:                                   # credits for a play arrive up to a rollout later: train one behind
            ahead = Rollout(arena, cfg["rollout"], dev)
            net.eval()
            with playing(dev):
                played = roll.play(me, players)
        for u in range(first + 1, base + a.updates + 1):
            t0 = time.time()
            net.eval()
            pull = beta
            with playing(dev):
                if late:
                    nxt = ahead.play(me, players, before=roll)
                    (h0, last, over), played = played, nxt
                else:
                    h0, last, over = roll.play(me, players)
            t1 = time.time()
            ref = guide.see(roll, cfg["batch_envs"]) if guide and pull > 0 else None
            net.train()
            r = update(net, opt, roll, h0, last, cfg, pull, ref, u - base <= cfg["critic_warmup"], nprng)
            if "anchor_kl" in r:                   # keep the distance to the imitation policy near its target
                band = cfg["anchor_band"]
                if r["anchor_kl"] > band * cfg["anchor_target"]:
                    beta = min(beta * 1.5, 10.0)
                elif r["anchor_kl"] < cfg["anchor_target"] / band:
                    beta = max(beta / 1.5, cfg["anchor_floor"])
                r["anchor"] = round(beta, 5)
            if late:
                plays = int(((roll.act > 0) & (roll.act <= M.SLOTS * M.N_TILES)).sum())
                r |= {"credit": round(roll.placed / max(1, plays), 4), "credit_lost": round(ahead.lost, 2)}
                roll, ahead = ahead, roll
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
            info = meta | {"update": u, "games": games, "decisions": decisions, "last": row}
            checkpoint.save(save_to, cfg["family"], cfg["deck"], u, net, stamp, info, name=latest)
            if u % cfg["save_every"] == 0:
                p = checkpoint.save(save_to, cfg["family"], cfg["deck"], u, net, stamp, info)
                print("saved", p, flush=True)
            if u % cfg["snap_every"] == 0:
                p = checkpoint.save(past, cfg["family"], cfg["deck"], u, net, stamp, info)
                rounds.append(p.name)
                snaps = [n for n in rounds if n != cfg["imitation"]]
                for old in snaps[:-cfg["snap_keep"]]:
                    rounds.remove(old)
                    (past / old).unlink(missing_ok=True)
            if u % cfg["past_every"] == 0:                 # longer than a battle, so most battles meet one opponent
                load_past()
            if u % 20 == 0 or a.smoke:
                tmp = run / "state.tmp"
                torch.save({"model": net.state_dict(), "opt": opt.state_dict(), "update": u, "games": games,
                            "decisions": decisions, "rounds": rounds, "beta": beta, "lost": list(match.lost),
                            "recent": {k: list(v) for k, v in match.recent.items()}}, tmp)
                tmp.replace(run / "state.pt")


if __name__ == "__main__":
    main()

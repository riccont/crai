"""python -m hog26.il [--smoke]: the imitation warm start, recurrent behaviour cloning -> checkpoints/A-hog26-v0.pt
python -m hog26.il --config il_general: the generalist, any deck -> checkpoints/B-general-v0.pt

Reported on held-out games (split by replay tag): the likelihood, and how often the model's first choice on a human's play
matches it (to play at all, the card, and the tile within 2 tiles).
"""
from __future__ import annotations

import argparse
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import yaml

from hog26 import checkpoint, compat
from hog26 import env as E
from hog26 import model as M
from hog26.obs import hide_early


def load_game(path) -> dict:
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def batch(parts: list[dict], window: int, none_card: int) -> dict:
    """Stack windows of different games: pad each group to the longest, and time to ``window``."""
    out = {}
    for k in parts[0]:
        shape = tuple(np.max([p[k].shape[1:] for p in parts], 0).astype(int))
        fill = none_card if k.endswith("_card") else 0
        a = np.full((len(parts), window, *shape), fill, parts[0][k].dtype)
        for i, p in enumerate(parts):
            a[(i, slice(0, len(p[k])), *[slice(0, s) for s in p[k].shape[1:]])] = p[k]
        out[k] = a
    out["valid"] = np.arange(window)[None] < np.array([len(p["action"]) for p in parts])[:, None]
    out["mask"][..., 0] |= 128                       # padding steps: "wait" stays legal
    return out


def windows(files: list[Path], games: int, window: int, none_card: int, rng: random.Random | None,
            off: float = 0.0):
    """``games`` streams side by side; a stream that ends starts the next game (start=True clears its memory)."""
    files = list(files)
    if rng:
        rng.shuffle(files)
    with ThreadPoolExecutor(6) as pool:
        ahead, it = [], iter(files)

        def more():
            while len(ahead) < 2 * games:
                f = next(it, None)
                if f is None:
                    return
                ahead.append(pool.submit(load_game, f))
        more()
        live = [None] * games
        while True:
            parts, start = [], []
            for i in range(games):
                fresh = live[i] is None
                if fresh and ahead:
                    game = ahead.pop(0).result()
                    if off >= 1 or (rng and rng.random() < off):
                        hide_early(game, slice(None), none_card)
                    live[i] = (game, 0)
                    more()
                start.append(fresh)
                if live[i] is None:
                    parts.append(None)
                    continue
                g, at = live[i]
                parts.append({k: v[at:at + window] for k, v in g.items() if k != "meta"} |
                             {"m": np.repeat(g["meta"][None], len(g["action"][at:at + window]), 0)})
                live[i] = None if at + window >= len(g["action"]) else (g, at + window)
            full = [p for p in parts if p is not None]
            if len(full) < (games if rng else 1):    # training stops when streams run dry; evaluation uses every game
                return
            blank = {k: v[:0] for k, v in full[0].items()}
            yield batch([p if p is not None else blank for p in parts], window, none_card), np.array(start)


def step(net, b, h, start, dev, loss_weight):
    t = {k: torch.as_tensor(v, device=dev) for k, v in b.items()}
    act, valid, m = t.pop("action").long(), t.pop("valid"), t.pop("m").float()
    s = torch.zeros_like(valid)
    s[:, 0] = torch.as_tensor(start, device=dev)
    with torch.autocast(dev.type, torch.bfloat16, enabled=dev.type == "cuda"):
        logp, v, h = net(t, h, s)
    lp = logp.gather(-1, act[..., None]).squeeze(-1)
    w = valid * m[..., 1] * torch.where(m[..., 0] < 0, loss_weight, 1.0)
    n = w.sum().clamp(min=1)
    return -(lp * w).sum() / n, ((v - m[..., 0]) ** 2 * w).sum() / n, h.detach(), logp, act, valid


@torch.no_grad()
def evaluate(net, files, cfg, dev, none_card, off=0.0) -> dict:
    net.eval()
    tot, h = np.zeros(7), None
    for b, start in windows(files, cfg["games"], cfg["window"], none_card, None, off):
        _, _, h, logp, act, valid = step(net, b, h, start, dev, 1.0)
        lp = logp.gather(-1, act[..., None]).squeeze(-1)
        play = valid & (act > 0)
        tile = valid & (act > 0) & (act <= 4 * M.N_TILES)
        best = logp[..., 1:1 + 4 * M.N_TILES]
        slot_lp = best.unflatten(-1, (4, M.N_TILES)).logsumexp(-1)
        a = act - 1
        slot, cell = a // M.N_TILES, a % M.N_TILES
        own = best.unflatten(-1, (4, M.N_TILES)).gather(-2, slot.clamp(0, 3)[..., None, None].expand(
            *act.shape, 1, M.N_TILES)).squeeze(-2).argmax(-1)
        near = torch.maximum((own // 18 - cell // 18).abs(), (own % 18 - cell % 18).abs()) <= 2
        tot += [x.item() for x in (-(lp * valid).sum(), valid.sum(), -(lp * play).sum(), play.sum(),
                                   ((slot_lp.argmax(-1) == slot) & tile).sum(), (near & tile).sum(), tile.sum())]
    net.train()
    return {"nll": tot[0] / tot[1], "nll_on_plays": tot[2] / tot[3], "card_match": tot[4] / tot[6],
            "tile_within_2": tot[5] / tot[6], "decisions": int(tot[1]), "plays": int(tot[3])}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="a few games and steps, end to end")
    ap.add_argument("--config", default="il", help="configs/<name>.yaml")
    ap.add_argument("--resume", action="store_true", help="go on from the last saved state (runs/<config>/state.pt)")
    ap.add_argument("--stop-after", type=int, help="save the state and stop after this many steps")
    ap.add_argument("--out", default=str(compat.ROOT / "checkpoints"))
    a = ap.parse_args()
    cfg = yaml.safe_load(open(compat.ROOT / "configs" / f"{a.config}.yaml", encoding="utf-8"))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg["seed"])
    if a.smoke:
        cfg |= {"games": 4, "stages": [{"sets": [cfg["test"]], "epochs": 1}]}
    env = E.make()
    net = M.build(env).to(dev)
    none_card = env.num_cards
    cache = compat.ROOT / "data" / ("smoke/cache" if a.smoke else "cache")
    split = {}
    for name in {s for st in cfg["stages"] for s in st["sets"]}:
        files = sorted((cache / name).glob("*-[01].npz"))[: 24 if a.smoke else None]
        held = {f for f, e in zip(files, ThreadPoolExecutor(8).map(lambda f: np.load(f)["meta"][2] > 0, files)) if e}
        split[name] = ([f for f in files if f not in held], sorted(held))
    test = split[cfg["test"]][1] or split[cfg["test"]][0][:4]
    print(f"{sum(p.numel() for p in net.parameters()) / 1e6:.2f}M parameters, "
          f"{ {k: (len(x), len(y)) for k, (x, y) in split.items()} } (train, held out)", flush=True)
    opt = torch.optim.AdamW(net.parameters(), cfg["lr"], weight_decay=cfg["weight_decay"])
    log, best, out = [], None, Path(a.out)
    state = compat.ROOT / "runs" / (a.config + ("-smoke" if a.smoke else "")) / "state.pt"
    state.parent.mkdir(parents=True, exist_ok=True)
    epochs, done, steps, saved, old = sum(s["epochs"] for s in cfg["stages"]), 0, 0, time.time(), None
    if a.resume and state.exists():
        old = torch.load(state, map_location=dev, weights_only=False)
        if old["config"] != cfg or old["files"] != {k: [len(x), len(y)] for k, (x, y) in split.items()}:
            raise SystemExit(f"{state} was made with other settings or data: train without --resume")
        net.load_state_dict(old["model"])
        opt.load_state_dict(old["opt"])
        log, best = old["log"], old["best"]
        print(f"going on from epoch {old['done'] + 1}, step {old['n']}", flush=True)

    def keep(n, tot, h) -> None:
        tmp = state.with_suffix(".tmp")
        torch.save({"model": net.state_dict(), "opt": opt.state_dict(), "log": log, "best": best, "done": done, "n": n,
                    "tot": tot, "h": h, "config": cfg,
                    "files": {k: [len(x), len(y)] for k, (x, y) in split.items()}}, tmp)
        tmp.replace(state)
    for stage in cfg["stages"]:
        files = [f for s in stage["sets"] for f in split[s][0]]
        for _ in range(stage["epochs"]):
            if old and done < old["done"]:
                done += 1
                continue
            t0, n, tot, h, skip = time.time(), 0, np.zeros(2), None, 0
            if old:
                skip, tot, h, old = old["n"], old["tot"], old["h"], None
            rng = random.Random(f"{cfg['seed']}-{done}")           # an epoch's order depends on nothing before it
            for g in opt.param_groups:
                g["lr"] = cfg["lr"] * (1 - 0.9 * done / max(1, epochs - 1))
            for b, start in windows(files, cfg["games"], cfg["window"], none_card, rng, cfg["early_off"]):
                if n < skip:                                       # already learned before the stop
                    n, t0 = n + 1, time.time()
                    continue
                pl, vl, h, *_ = step(net, b, h, start, dev, cfg["loss_weight"])
                opt.zero_grad(set_to_none=True)
                (pl + cfg["value_coef"] * vl).backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), cfg["clip"])
                opt.step()
                n += 1
                tot += pl.item(), vl.item()
                steps += 1
                if time.time() - saved > 300 or steps == a.stop_after:
                    keep(n, tot, h)
                    saved = time.time()
                if steps == a.stop_after:
                    print(f"stopped in epoch {done + 1} at step {n}", flush=True)
                    return
                if n % 200 == 0:
                    print(f"  epoch {done + 1} step {n} loss {tot[0] / n:.4f} value {tot[1] / n:.3f} "
                          f"{(n - skip) * cfg['games'] * cfg['window'] / (time.time() - t0):.0f} decisions/s", flush=True)
            done += 1
            r = {"epoch": done, "sets": stage["sets"], "train_nll": tot[0] / max(n, 1), **evaluate(net, test, cfg, dev, none_card),
                 "without_early": evaluate(net, test, cfg, dev, none_card, 1.0),
                 "minutes": round((time.time() - t0) / 60, 1)}
            log.append(r)
            print(json.dumps(r), flush=True)
            if best is None or r["nll"] < best:
                best = r["nll"]
                stamp = {**checkpoint.engine_info(), **env.stamp}
                path = checkpoint.save(out, cfg["family"], cfg["deck"], 0, net, stamp, {"kind": "imitation", "config": cfg, "log": log})
                print("saved", path, flush=True)
            keep(0, np.zeros(2), None)


if __name__ == "__main__":
    main()

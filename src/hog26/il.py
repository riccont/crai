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


def ready(b: dict, start: np.ndarray, pin: bool):
    s, m = np.zeros(b["valid"].shape, bool), b["m"].reshape(-1, b["m"].shape[-1]).astype(np.float32)
    s[:, 0] = start
    return M.ready({k: v for k, v in b.items() if k not in ("action", "valid", "m")}, s, b["action"], b["valid"], pin,
                   real=b["valid"].reshape(-1), won=m[:, 0], use=m[:, 1])


def ahead(it, pin: bool):
    return M.ahead(ready(b, start, pin) for b, start in it)


def step(net, x, parcel, h, dev, loss_weight):
    lp, c, _, _, y = net.score(x, parcel, h, dev)
    k = y["real"] * y["use"] * torch.where(y["won"] < 0, loss_weight, 1.0)
    n = k.sum().clamp(min=1)
    return -(lp * k).sum() / n, ((c.value - y["won"]) ** 2 * k).sum() / n, c.memory.detach()


@torch.no_grad()
def evaluate(net, files, cfg, dev, none_card, off=0.0) -> dict:
    net.eval()
    tot, h = torch.zeros(7, dtype=torch.float64, device=dev), None
    for x, parcel in ahead(windows(files, cfg["games"], cfg["window"], none_card, None, off), dev.type == "cuda"):
        lp, c, where, w, y = net.score(x, parcel, h, dev)
        h, own, tile = c.memory, where.argmax(-1), y["tile"]
        play = y["real"] & (y["what"] > 0)
        near = torch.maximum((own // 18 - tile // 18).abs(), (own % 18 - tile % 18).abs()) <= 2
        card = c.what[w.rows, 1:1 + M.SLOTS].argmax(-1) == w.slots
        tot += torch.stack([-(lp * y["real"]).sum(), y["real"].sum(), -(lp * play).sum(), play.sum(), card.sum(),
                            near.sum(), torch.tensor(len(tile), device=dev)]).double()
    net.train()
    tot = tot.tolist()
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
    compat.full_speed()
    cfg = yaml.safe_load(open(compat.ROOT / "configs" / f"{a.config}.yaml", encoding="utf-8"))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg["seed"])
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = False                         # the number of maps changes at every step
    if a.smoke:
        cfg |= {"games": 4, "stages": [{"sets": [cfg["test"]], "epochs": 1}]}
    env = E.make()
    net = M.compiled(M.build(env).to(dev))                       # with Triton; play is not compiled: it gains nothing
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
    opt = torch.optim.AdamW(net.parameters(), cfg["lr"], weight_decay=cfg["weight_decay"],
                            fused=dev.type == "cuda")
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
            t0, n, tot, h, skip = time.time(), 0, torch.zeros(2, device=dev), None, 0
            if old:
                skip, tot, h, old = old["n"], old["tot"], old["h"], None
            rng = random.Random(f"{cfg['seed']}-{done}")           # an epoch's order depends on nothing before it
            for g in opt.param_groups:
                g["lr"] = cfg["lr"] * (1 - 0.9 * done / max(1, epochs - 1))
            stream = windows(files, cfg["games"], cfg["window"], none_card, rng, cfg["early_off"])
            for x, parcel in ahead(stream, dev.type == "cuda"):
                if n < skip:                                       # already learned before the stop
                    n, t0 = n + 1, time.time()
                    continue
                pl, vl, h = step(net, x, parcel, h, dev, cfg["loss_weight"])
                opt.zero_grad(set_to_none=True)
                (pl + cfg["value_coef"] * vl).backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), cfg["clip"])
                opt.step()
                n += 1
                tot += torch.stack([pl.detach(), vl.detach()])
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
            r = {"epoch": done, "sets": stage["sets"], "train_nll": tot[0].item() / max(n, 1), **evaluate(net, test, cfg, dev, none_card),
                 "without_early": evaluate(net, test, cfg, dev, none_card, 1.0),
                 "minutes": round((time.time() - t0) / 60, 1)}
            log.append(r)
            print(json.dumps(r), flush=True)
            if best is None or r["nll"] < best:
                best = r["nll"]
                stamp = {**checkpoint.engine_info(), **env.stamp}
                path = checkpoint.save(out, cfg["family"], cfg["deck"], 0, net, stamp, {"kind": "imitation", "config": cfg, "log": log})
                print("saved", path, flush=True)
            keep(0, torch.zeros(2, device=dev), None)


if __name__ == "__main__":
    main()

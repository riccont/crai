"""python -m hog26.evaluate A-hog26-v500.pt [--baseline reports/A-hog26-v400.json] [--smoke]
python -m hog26.evaluate A-hog26-v400.pt A-hog26-v500.pt ... --games 200 --only meta --fair: a quick check of many versions


Plays a fixed number of battles per matchup, half on each side, and writes reports/<model>.json and .md: win rate with its
95% interval (a draw is not a win), crowns and tower health. The number of battles is set beforehand and every one is
finished, so short battles do not count more. ``defence`` is the tower health kept: the score against unseen ghosts, which
do not react, says more about defending a real player's attacks than their win rate does.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
import zlib
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
import yaml

from hog26 import checkpoint, compat, opponents
from hog26 import env as E
from hog26.arena import GHOST, Arena, Episode, Player, playing


def wilson(wins: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p, d = wins / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return mid - half, mid + half


def battles(name: str, m: dict, n: int, early: bool, seed: int, pool, scripts: list, net: int) -> list[Episode]:
    """The battle list of one matchup. Drawn from the matchup's own seed: the same for every model and condition."""
    rng, out = random.Random(seed ^ zlib.crc32(name.encode())), []
    me = replace(opponents.hog(), early=early)
    for i in range(n):
        kw, mine = {}, me
        if m["kind"] == "decks":                                    # each pair of decks four times: decks swapped, sides swapped
            if i % 4 == 0:
                pair = pool.draw(m["group"], rng), pool.draw(m["group"], rng)
            mine, foe = pair[::1 if i % 4 < 2 else -1]
            mine = replace(mine, early=early)
        elif m["kind"] == "specialist":                             # a sampled deck against the Hog 2.6 deck
            mine = replace(pool.draw(m["group"], rng), early=early) if i % 2 == 0 else out[-1].agent
            foe = opponents.hog()
        elif m["kind"] == "general":
            foe = pool.draw(m["group"], rng) if (i % 2 == 0) else out[-1].opponent        # each deck from both sides
        elif m["kind"] == "ghosts":
            s = scripts[(i // 2) % len(scripts)]
            mine, foe, kw = opponents.shuffled(me, rng), s.side, {"script": s}
        else:
            foe = opponents.hog()
        out.append(Episode(mine, replace(foe, early=False), i % 2, GHOST if m["kind"] == "ghosts" else net,
                           rng.randrange(2 ** 31), f"{name}|{'early' if early else 'fair'}", **kw))
    return out


def summary(rows: list[dict]) -> dict:
    n, won = len(rows), sum(r["outcome"] > 0 for r in rows)
    lo, hi = wilson(won, n)
    out = {"games": n, "win_rate": won / n, "ci95": [lo, hi], "draws": sum(r["outcome"] == 0 for r in rows) / n,
           "by_side": {s: float(np.mean([r["outcome"] > 0 for r in rows if r["team"] == t] or [0]))
                       for t, s in enumerate(("blue", "red"))},
           "crowns": [float(np.mean([r["crowns"][k] for r in rows])) for k in (0, 1)],
           "attack": 1 - float(np.mean([r["tower_hp"][1] for r in rows])),
           "defence": float(np.mean([r["tower_hp"][0] for r in rows])),
           "minutes": float(np.mean([r["tick"] for r in rows])) / 1200}
    if "ghost_made" in rows[0]:
        made, skipped = (sum(r[k] for r in rows) for k in ("ghost_made", "ghost_skipped"))
        out["script_played"] = made / max(1, made + skipped)
    return out


def compare(now: dict, base: dict, allowed: float) -> list[str]:
    """Matchups that got worse by more than ``allowed`` and by more than chance (two-proportion z of 1.96)."""
    bad = []
    for k, a in now.items():
        b = base.get(k)
        if b is None:
            continue
        drop = b["win_rate"] - a["win_rate"]
        sd = math.sqrt(sum(x["win_rate"] * (1 - x["win_rate"]) / x["games"] for x in (a, b)))
        if drop > allowed and drop > 1.96 * sd:
            bad.append(f"{k}: {b['win_rate']:.3f} -> {a['win_rate']:.3f}")
    return bad


def run(path: Path, cfg: dict, data: Path, ckpt: Path, greedy: bool) -> tuple[dict, dict]:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg["seed"])
    probe = E.make()
    net, saved = checkpoint.load(path, probe, dev)
    files = [cfg["generalist"]] + sorted({m["file"] for m in cfg["matchups"].values() if "file" in m})
    foes = [checkpoint.load(ckpt / f, probe, dev)[0].eval() for f in files]
    pool = opponents.pool(data)
    scripts = {m["split"]: opponents.ghosts(data, m["split"]) for m in cfg["matchups"].values() if m["kind"] == "ghosts"}
    todo = []
    for name, m in cfg["matchups"].items():
        k = files.index(m["file"]) if "file" in m else 0
        for early in cfg["early"]:
            todo += battles(name, m, cfg["games"], early, cfg["seed"], pool, scripts.get(m.get("split"), []), k)
    total = len(todo)
    random.Random(0).shuffle(todo)                                 # spreads the matchups over the run
    over, t0, told = [], time.time(), 0
    with Arena(cfg["workers"], cfg["per_group"], lambda i: todo.pop() if todo else None) as a, playing(dev):
        me = Player(net.eval(), a.n, dev, greedy)
        them = [Player(f, a.n, dev, greedy) for f in foes]
        sent = [False, False]
        while len(over) < total:
            for g in (0, 1):
                if sent[g]:
                    over += a.wait(g)
                s, v = a.group[g], a.v
                rows = np.arange(s.start, s.stop)[v["live"][s]]
                if len(rows):
                    v["action"][rows, 0] = me.act(a.obs(rows, 0), rows, v["start"][rows])[0]
                    for k, p in enumerate(them):
                        on = rows[v["net"][rows] == k]
                        if len(on):
                            v["action"][on, 1] = p.act(a.obs(on, 1), on, v["start"][on])[0]
                a.send(g)
                sent[g] = True
            if len(over) - told >= 500:
                told = len(over)
                print(f"{told}/{total} battles, {told / (time.time() - t0) * 60:.0f} a minute", flush=True)
        for g in (0, 1):
            a.wait(g)
    by = defaultdict(list)
    for r in over:
        by[r["label"]].append(r)
    return {k: summary(v) for k, v in sorted(by.items())}, saved


def markdown(rep: dict) -> str:
    out = [f"# {rep['model']}", "",
           f"Engine {rep['engine']['card_table']}, delay {rep['engine']['delay']} ticks for both sides, levels "
           f"{rep['levels'][0]}/{rep['levels'][1]}. {'First choice' if rep['greedy'] else 'Sampled'} actions. "
           f"Opponents never have early information."
           + (f" The model was trained on {rep['engine']['model_card_table']}."
              if rep["engine"].get("model_card_table", rep["engine"]["card_table"]) != rep["engine"]["card_table"] else ""), "",
           "| matchup | agent's information | met in training | games | win rate | 95% interval | draws | crowns | "
           "tower health kept | taken |", "|---|---|---|---|---|---|---|---|---|---|"]
    for k, r in rep["results"].items():
        name, cond = k.split("|")
        out.append(f"| {name} | {cond} | {'yes' if rep['in_training'][name] else 'no'} | {r['games']} | "
                   f"{r['win_rate']:.1%} | {r['ci95'][0]:.1%} to {r['ci95'][1]:.1%} | {r['draws']:.1%} | "
                   f"{r['crowns'][0]:.2f} : {r['crowns'][1]:.2f} | {r['defence']:.1%} | {r['attack']:.1%} |")
    out += ["", f"Gate: {'PASSED' if rep['gate']['passed'] else 'not passed'}. {rep['gate']['why']}", ""]
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model", nargs="+", help="files in checkpoints/, or paths")
    ap.add_argument("--baseline", help="an earlier report (.json) that no matchup may fall behind")
    ap.add_argument("--games", type=int)
    ap.add_argument("--greedy", action="store_true", help="always the first choice (of card, then of tile), for both players; default: sample")
    ap.add_argument("--only", help="comma-separated matchups (a quick check; the gate needs them all)")
    ap.add_argument("--fair", action="store_true", help="only with the agent's early information off")
    ap.add_argument("--config", help="another evaluation config, e.g. configs/eval_general.yaml for a generalist")
    ap.add_argument("--generalist", help="another generalist as the opponent: how much harder it is for this model")
    ap.add_argument("--seed", type=int, help="other battles than the evaluation's: pick a version on these, judge it on those")
    ap.add_argument("--out", help="folder for the reports, default reports/; e.g. one per engine version")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    compat.full_speed()
    cfg = yaml.safe_load(open(a.config or compat.ROOT / "configs" / "eval.yaml", encoding="utf-8"))
    cfg["generalist"] = a.generalist or cfg["generalist"]
    data, ckpt, out = compat.ROOT / "data", compat.ROOT / "checkpoints", Path(a.out or compat.ROOT / "reports")
    if a.smoke:
        data, ckpt = data / "smoke", data / "smoke" / "checkpoints"
        out = data / "reports"
        cfg |= {"games": 2, "early": [True], "workers": 2, "per_group": 3, "generalist": "A-hog26-v0.pt"}
        for m in cfg["matchups"].values():
            m["split"] = "train"                                   # the smoke data holds too few ghosts to hold any out
    cfg["games"], cfg["seed"] = a.games or cfg["games"], a.seed or cfg["seed"]
    if a.only:
        cfg["matchups"] = {k: cfg["matchups"][k] for k in a.only.split(",")}
    if a.fair:
        cfg["early"] = [False]
    quick = bool(a.only or a.fair or a.seed or a.generalist)
    for model in a.model:
        report(Path(model) if Path(model).exists() else ckpt / model, cfg, data, ckpt, out, a, quick)


def report(path: Path, cfg: dict, data: Path, ckpt: Path, out: Path, a, quick: bool) -> None:
    results, saved = run(path, cfg, data, ckpt, a.greedy)
    g, pins = cfg["gate"], compat.pins()
    played = saved["env"] | checkpoint.engine_info()             # the engine the battles ran on, not the model's
    played["model_card_table"] = saved["env"].get("card_table")
    main_rows = {k: r for k, r in results.items() if k.split("|")[0] == g["matchup"]} or results
    best = max(main_rows, key=lambda k: main_rows[k]["win_rate"])
    low = main_rows[best]["ci95"][0]
    worse = []
    if a.baseline:
        b = json.loads(Path(a.baseline).read_text(encoding="utf-8"))
        if b["engine"]["card_table_fnv1a64"] != played["card_table_fnv1a64"] or b["greedy"] != a.greedy:
            raise SystemExit("the baseline was played on another card table or with other action choice")
        worse = compare(results, b["results"], g["regression"])
    enough = all(r["games"] >= 1000 for r in results.values()) and not quick
    why = (f"{best}: the interval starts at {low:.1%}, {g['win_rate']:.0%} needed. "
           + (f"Worse than the baseline: {'; '.join(worse)}. " if worse else
              "No matchup fell behind the baseline. " if a.baseline else "No baseline given. ")
           + ("" if enough else "A quick check, or fewer than 1,000 games per matchup: not a valid evaluation."))
    rep = {"model": path.name, "engine": played, "levels": [pins["card_level"], pins["tower_level"]],
           "greedy": a.greedy, "config": cfg, "results": results,
           "in_training": {k: m["in_training"] for k, m in cfg["matchups"].items()},
           "gate": {"passed": enough and low >= g["win_rate"] and not worse, "why": why.strip()}}
    out.mkdir(parents=True, exist_ok=True)
    stem = path.stem + ("-greedy" if a.greedy else "") + ("-quick" if quick else "")
    (out / f"{stem}.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    (out / f"{stem}.md").write_text(markdown(rep), encoding="utf-8")
    print(markdown(rep))


if __name__ == "__main__":
    main()

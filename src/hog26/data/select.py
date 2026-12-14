"""Stage 2: pick the matches each set needs from the index, validate each by re-simulation, split by replay tag.

Writes ``data/sets/<set>.parquet`` (one row per kept perspective: where the match is, which side, split, weight, the
validation tier and its numbers), ``data/sets/<set>.rejects.jsonl`` and ``data/sets/report.json``.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import random
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import yaml

from hog26 import compat

TIERS = ("reject", "executed", "crowns", "exact")


def split_of(tag: str, salt: str, eval_fraction: float) -> str:
    h = int(hashlib.sha256(f"{salt}:{tag}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "eval" if h < eval_fraction else "train"


def deck_spec(path: Path | None = None) -> list[str]:
    deck = yaml.safe_load(open(path or compat.ROOT / "configs" / "deck.yaml", encoding="utf-8"))
    return sorted(f"{c['card']}:{c['form']}" for c in deck["cards"])


def candidates(index: list[dict], cfg: dict, exact: list[str]) -> dict[str, list[tuple[dict, int]]]:
    """(index row, side) per set, before validation."""
    cards = {x.split(":")[0] for x in exact}
    out: dict[str, list[tuple[dict, int]]] = {name: [] for name in cfg["sets"]}
    ghosts = []
    for r in index:
        for s in (0, 1):
            d = r[f"deck{s}"]
            if d == exact:
                out["specialist"].append((r, s))
            elif len(cards & {x.split(":")[0] for x in d}) >= cfg["sets"]["pretrain"]["min_overlap"]:
                out["pretrain"].append((r, s))
            elif r["dataset"] == cfg["sets"]["ghosts"]["dataset"]:
                ghosts.append((r, s))
    g = cfg["sets"]["ghosts"]
    random.Random(g["seed"]).shuffle(ghosts)
    out["ghosts"] = ghosts[: g["sample"]]
    if "general" in out:
        g, used = cfg["sets"]["general"], {r["tag"] for r, _ in out["ghosts"]}
        rows = [r for r in index if r["dataset"] == g["dataset"] and r["tag"] not in used]
        out["general"] = [(r, s) for r in random.Random(g["seed"]).sample(rows, min(g["matches"], len(rows)))
                          for s in (0, 1)]
    return out


def _check_file(job: tuple[str, list[int], int, int]) -> list[tuple[tuple[str, int], dict]]:
    """Some lines of one file, which is read once for them all."""
    file, lines, slack, offset = job
    from hog26.data import resim
    from hog26.data.unified import Replay
    want, out, cfg = set(lines), [], compat.check()
    with gzip.open(compat.here(file), "rt", encoding="utf-8") as fh:
        for i, text in enumerate(fh):
            if i in want:
                out.append(((file, i), _verdict(resim.resimulate(Replay.from_json(text), cfg, slack=slack, end_lag=offset))))
                want.discard(i)
                if not want:
                    break
    return out


def _verdict(v) -> dict:
    return {"executed": v.executed, "crowns_match": v.crowns_match, "hp_error": v.hp_error, "reason": v.reason,
            "slack_max": max(v.slack_ticks, default=0), "slack_plays": len(v.slack_ticks),
            "deal0": v.deal[0] if v.deal else None, "deal1": v.deal[1] if v.deal else None}


def run(data_dir: Path, workers: int = 10, limit: int | None = None, only: list[str] | None = None) -> dict:
    """``only``: redo these sets and keep the others (and their report) as they are."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    cfg = yaml.safe_load(open(compat.ROOT / "configs" / "data.yaml", encoding="utf-8"))
    index = pq.read_table(data_dir / "index.parquet").to_pylist()
    sets = {k: v for k, v in candidates(index, cfg, deck_spec()).items() if not only or k in only}
    # one re-simulation per match, whatever sets and sides it serves
    matches = {(r["file"], r["line"]) for rows in sets.values() for r, _ in rows[:limit]}
    by_file: dict[str, list[int]] = {}
    for f, ln in sorted(matches):
        by_file.setdefault(f, []).append(ln)
    # a job is some lines of one file, read once; about 4 jobs a worker in all keeps every worker busy to the end
    size = max(8, -(-len(matches) // (4 * workers)))
    jobs = [(f, lines[i:i + size], cfg["slack_ticks"], cfg["end_lag_ticks"]) for f, lines in by_file.items()
            for i in range(0, len(lines), size)]
    jobs.sort(key=lambda j: -len(j[1]))                             # the longest jobs first
    verdicts = {}
    with ProcessPoolExecutor(workers, initializer=compat.full_speed, initargs=(True,)) as pool:
        for part in pool.map(_check_file, jobs):
            verdicts.update(part)
    out_dir = data_dir / "sets"
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {"engine": compat.pins(), "config": cfg, "sets": {}}
    if only and (out_dir / "report.json").exists():
        old = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
        if old["engine"] != report["engine"]:
            raise RuntimeError("the other sets were validated on another engine: select them all again")
        report["sets"] = old["sets"]
    for name, rows in sets.items():
        need = TIERS.index(cfg["sets"][name]["tier"])
        kept, rejects, tiers = [], [], Counter()
        for r, side in rows[:limit]:
            v = verdicts[(r["file"], r["line"])]
            tier = "reject" if not v["executed"] else "executed" if not v["crowns_match"] else \
                "exact" if v["hp_error"] is not None and v["hp_error"] <= cfg["hp_tolerance"] else "crowns"
            tiers[tier] += 1
            if TIERS.index(tier) < need:
                rejects.append({"tag": r["tag"], "dataset": r["dataset"], "side": side, "tier": tier,
                                "reason": v["reason"]})
                continue
            won = r[f"crowns{side}"] > r[f"crowns{1 - side}"]
            kept.append({"dataset": r["dataset"], "file": r["file"], "line": r["line"], "tag": r["tag"],
                         "hash": r["hash"], "side": side, "won": won, "tier": tier, "hp_error": v["hp_error"],
                         "slack_max": v["slack_max"], "league": r["league"],
                         "opponent_deck": r[f"deck{1 - side}"],
                         "split": split_of(r["tag"], cfg["split_salt"], cfg["eval_fraction"]),
                         "weight": cfg["datasets"][r["dataset"]]["weight"],
                         "deal": v[f"deal{side}"], "opponent_deal": v[f"deal{1 - side}"]})
        if kept:
            pq.write_table(pa.Table.from_pylist(kept), out_dir / f"{name}.parquet")
        with open(out_dir / f"{name}.rejects.jsonl", "w", encoding="utf-8") as fh:
            for j in rejects:
                fh.write(json.dumps(j) + "\n")
        report["sets"][name] = {
            "candidates": len(rows[:limit]), "kept": len(kept), "tiers": dict(tiers),
            "split": dict(Counter(k["split"] for k in kept)), "by_dataset": dict(Counter(k["dataset"] for k in kept)),
            "win_rate_kept": round(sum(k["won"] for k in kept) / max(1, len(kept)), 3),
            "reject_reasons": dict(Counter(j["reason"].split(":")[0][:60] for j in rejects).most_common(12)),
        }
    (out_dir / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    return report

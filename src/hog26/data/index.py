"""Stage 1 of the data pipeline: adapt every match of both datasets, dedup by content hash, index it.

Writes, under ``data/``:
- ``unified/<dataset>/<part>.jsonl.gz``: every adapted match (one ``Replay`` JSON a line);
- ``index.parquet``: one row per adapted match (dataset, part, line, tag, content hash, decks, crowns, league, ...);
- ``rejects.jsonl``: every match an adapter refused, with its reason;
- ``index_report.json``: counts, reasons, duplicates.

Duplicates (same content hash) keep the first copy, IL_Replay_1115 first: it is the newer, weighted-up dataset.
"""
from __future__ import annotations

import gzip
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from hog26 import compat

DATASETS = ("IL_Replay_1115", "IL_Replay")          # dedup priority order


def _part(job: tuple[str, str, str]) -> tuple[list[dict], list[dict]]:
    dataset, part, out_dir = job
    import pyarrow.parquet as pq

    from hog26.data import adapters
    adapt = adapters.ADAPTERS[dataset]
    f = pq.ParquetFile(part)
    cols = [c for c in adapters.COLUMNS + ["ranked_league", "challenge_wins_after"] if c in f.schema_arrow.names]
    rows, rejects = [], []
    out = Path(out_dir) / dataset / (Path(part).stem + ".jsonl.gz")
    out.parent.mkdir(parents=True, exist_ok=True)
    line = 0
    with gzip.open(out, "wt", encoding="utf-8") as fh:
        for batch in f.iter_batches(columns=cols, batch_size=512):
            for row in batch.to_pylist():
                try:
                    r = adapt(row)
                except (KeyError, TypeError, ValueError) as err:
                    r = adapters.Reject(dataset, row.get("replay_tag", "?"), f"malformed: {type(err).__name__}")
                if isinstance(r, adapters.Reject):
                    rejects.append({"dataset": dataset, "tag": r.tag, "reason": r.reason})
                    continue
                fh.write(r.to_json() + "\n")
                rows.append({
                    "dataset": dataset, "file": compat.stored(out), "line": line, "tag": r.tag, "hash": r.content_hash,
                    "deck0": sorted(f"{d.card}:{d.form}" for d in r.decks[0]),
                    "deck1": sorted(f"{d.card}:{d.form}" for d in r.decks[1]),
                    "levels0": sorted(d.level for d in r.decks[0]), "levels1": sorted(d.level for d in r.decks[1]),
                    "tower0": r.tower_troops[0] or "", "tower1": r.tower_troops[1] or "",
                    "tower_level0": r.tower_levels[0], "tower_level1": r.tower_levels[1],
                    "crowns0": r.crowns[0], "crowns1": r.crowns[1], "league": r.league, "mode": r.mode,
                    "events": len(r.events), "duration_ticks": r.duration_ticks or -1,
                })
                line += 1
    return rows, rejects


def build(roots: dict[str, Path], out_dir: Path, workers: int = 10, limit_parts: int | None = None) -> dict:
    import pyarrow as pa
    import pyarrow.parquet as pq
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(ds, str(p), str(out_dir / "unified")) for ds in DATASETS
            for p in sorted(Path(roots[ds]).glob("replays/*.parquet"))[:limit_parts]]
    rows, rejects = [], []
    with ProcessPoolExecutor(workers) as pool:
        for r, j in pool.map(_part, jobs):               # map keeps job order: dedup priority is deterministic
            rows += r
            rejects += j
    seen, kept, dups = set(), [], 0
    for r in rows:
        if r["hash"] in seen:
            dups += 1
            continue
        seen.add(r["hash"])
        kept.append(r)
    pq.write_table(pa.Table.from_pylist(kept), out_dir / "index.parquet")
    with open(out_dir / "rejects.jsonl", "w", encoding="utf-8") as fh:
        for j in rejects:
            fh.write(json.dumps(j) + "\n")
    report = {
        "adapted": len(rows), "duplicates_dropped": dups, "kept": len(kept), "rejected": len(rejects),
        "by_dataset": dict(Counter(r["dataset"] for r in kept)),
        "reject_reasons": dict(Counter(f"{j['dataset']}: {j['reason']}" for j in rejects).most_common()),
        "levels": dict(Counter(lv for r in kept for lv in r["levels0"] + r["levels1"]).most_common()),
        "tower_levels": dict(Counter(r["tower_level0"] for r in kept).most_common()),
        "engine": compat.pins(),
    }
    (out_dir / "index_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    return report

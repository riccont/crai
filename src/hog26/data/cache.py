"""Stage 3: validated replays, played again in the TRAINING env, as (what the player saw, what they did) sequences.

The env has the command delay, so a play the replay shows on tick t is tapped a delay earlier: at the decision nearest
t - delay - 1. Every other decision is labelled "wait". A tap the env refuses is retried for ``RETRY`` decisions; after that
the battle no longer matches the replay, and the sequence ends there. One that ends before ``MIN_DONE`` of the recorded
plays is dropped, and counted.

One compressed file per game side under ``data/cache/<set>/``; ``report.json`` has the counts.
"""
from __future__ import annotations

import gc
import gzip
import json
import random
import zipfile
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from hog26 import compat
from hog26 import env as E
from hog26.data.unified import ABILITY, Replay
from hog26.quick import Bulk

RETRY, MIN_DONE = 4, 0.5
NAMES = ("blue", "red")
PER_JOB, LEVEL = 8, 1
_env = None


def _side(rep: Replay, s: int, deal: list[str]) -> E.Side:
    d = {x.card: x for x in rep.decks[s]}
    return E.Side(tuple(deal), tuple(d[c].form for c in deal), tuple(d[c].level or 16 for c in deal),
                  rep.tower_levels[s] or 16, rep.tower_troops[s])


def record(env: E.Env, rep: Replay, deals: list[list[str]], sides: tuple[int, ...]) -> tuple[dict, str, float]:
    """One battle, seen from each of ``sides``: ({side: sequence or None}, why it ended, share of the recorded plays made).
    ``env`` is a quick one (``hog26.env.make``)."""
    masks = env.env.action_parser
    masks.idle = frozenset({0, 1} - set(sides))                    # nobody reads the other side: no inputs, no legal moves
    obs, _ = env.reset(E.Matchup(_side(rep, 0, deals[0]), _side(rep, 1, deals[1]), shuffle=0), 1,
                       blind=tuple(NAMES[s] for s in masks.idle))
    queue = [deque(e for e in rep.events if e.side == s) for s in (0, 1)]
    total, tried, why = max(1, len(rep.events)), [0, 0], "end"
    steps, acts = {s: [] for s in sides}, ([], [])
    while env.env.agents and why == "end":
        st, act = env.env.battle_state, [0, 0]
        for s in (0, 1):
            if not queue[s] or queue[s][0].tick - env.delay - 1 > st.tick + 2:
                continue
            ev, mask, a = queue[s][0], masks.legal(st, s), None
            if ev.kind == ABILITY:
                rows = st.players[s].abilities
                ks = [k for k, r in enumerate(rows) if (r[3] == env.ids[ev.card] if ev.card else
                                                        mask[E.button_action(k)])]
                a = E.button_action(ks[0]) if len(ks) == 1 else None
            elif env.ids[ev.card] in st.players[s].hand:
                a = E.encode(st.players[s].hand.index(env.ids[ev.card]), *E.tile_of(ev.x, ev.y, s))
            if a is not None and mask[a]:
                act[s], tried[s] = a, 0
                queue[s].popleft()
            else:
                tried[s] += 1
                if tried[s] > RETRY:
                    why = f"{'ability' if ev.kind == ABILITY else 'play'} refused"
        if why != "end":
            break
        for s in sides:
            steps[s].append(obs[NAMES[s]])
            acts[s].append(act[s])
        obs, *_ = env.env.step({"blue": act[0], "red": act[1]})
    done, out = 1 - sum(map(len, queue)) / total, {}
    for s in sides:
        out[s] = None
        if done >= MIN_DONE and any(acts[s]):
            out[s] = Bulk(env.env.obs_builder).many(steps[s], trim=True)
            out[s]["action"] = np.array(acts[s], np.int16)
    return out, why, done


def _save(path: Path, arrays: dict) -> None:
    """An .npz like numpy's, compressed lightly: three times as quick to write, and as quick to read."""
    tmp = path.with_suffix(".tmp.npz")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=LEVEL) as z:
        for k, a in arrays.items():
            with z.open(f"{k}.npy", "w") as f:
                np.lib.format.write_array(f, a, allow_pickle=False)
    tmp.replace(path)


def _start() -> None:
    global _env
    compat.full_speed(helper=True)
    _env = E.make(quick=True, reward=E.NoReward())
    gc.freeze()                                                    # the card tables never go away: do not look at them again
    gc.set_threshold(50_000, 20, 100)


def _job(a: tuple[str, list[list[dict]], str]) -> list[tuple[str, int, int]]:
    """Some matches of one source file; each is a list of its wanted sides."""
    file, matches, out_dir = a
    want, done = {m[0]["line"]: m for m in matches}, []
    with gzip.open(compat.here(file), "rt", encoding="utf-8") as fh:
        for i, text in enumerate(fh):
            if i in want:
                done += _match(Replay.from_json(text), want.pop(i), Path(out_dir))
            if not want:
                break
    return done


def _match(rep: Replay, rows: list[dict], out_dir: Path) -> list[tuple[str, int, int]]:
    deals = [rows[0]["deal"], rows[0]["opponent_deal"]][:: 1 if rows[0]["side"] == 0 else -1]
    seqs, why, share = record(_env, rep, deals, tuple(r["side"] for r in rows))
    out = []
    for row in rows:
        s = row["side"]
        seq = seqs[s]
        if seq is None:
            out.append((f"dropped: {why}", 0, 0))
            continue
        seq["meta"] = np.array([np.sign(rep.crowns[s] - rep.crowns[1 - s]), row["weight"], row["split"] == "eval", share],
                               np.float32)
        _save(out_dir / f"{row['hash']}-{s}.npz", seq)
        out.append(("complete" if why == "end" else f"cut short: {why}", len(seq["action"]), int((seq["action"] > 0).sum())))
    return out


def jobs(rows: list[dict], out: Path) -> list[tuple[str, list[list[dict]], str]]:
    """Work of about equal size: both sides of a match together when they were dealt alike, matches of one file together."""
    matches: dict[tuple, list[dict]] = {}
    for r in rows:
        blue_first = (r["deal"], r["opponent_deal"])[:: 1 if r["side"] == 0 else -1]
        matches.setdefault((r["file"], r["line"], json.dumps(blue_first)), []).append(r)
    files: dict[str, list] = {}
    for (file, line, _), m in sorted(matches.items(), key=lambda x: x[0]):
        files.setdefault(file, []).append(m)
    work = []
    for file, ms in files.items():
        while ms:                                                  # a line is in a job once: it is read once
            lines, part, rest = set(), [], []
            for m in ms:
                fits = len(part) < PER_JOB and m[0]["line"] not in lines
                (part if fits else rest).append(m)
                lines.add(m[0]["line"])
            work.append((file, part, str(out)))
            ms = rest
    random.Random(0).shuffle(work)
    return work


def build(data_dir: Path, name: str, workers: int = 10, limit: int | None = None) -> dict:
    import pyarrow.parquet as pq
    rows = pq.read_table(data_dir / "sets" / f"{name}.parquet").to_pylist()
    random.Random(0).shuffle(rows)
    out = data_dir / "cache" / name
    out.mkdir(parents=True, exist_ok=True)
    have = {p.name for p in out.glob("*.npz")}
    todo = [r for r in rows[:limit] if f"{r['hash']}-{r['side']}.npz" not in have]
    c, steps, plays = Counter({"cached": len(rows[:limit]) - len(todo)}), 0, 0
    with ProcessPoolExecutor(workers, initializer=_start) as pool:
        for part in pool.map(_job, jobs(todo, out)):
            for why, n, p in part:
                c[why] += 1
                steps, plays = steps + n, plays + p
    rep = {"set": name, "games": {k: v for k, v in c.items() if v}, "decisions": steps, "plays": plays, "engine": compat.pins()}
    (out / "report.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    return rep

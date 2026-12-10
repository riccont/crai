"""Stage 3: validated replays, played again in the TRAINING env, as (what the player saw, what they did) sequences.

The env has the command delay, so a play the replay shows on tick t is tapped a delay earlier: at the decision nearest
t - delay - 1. Every other decision is labelled "wait". A tap the env refuses is retried for ``RETRY`` decisions; after that
the battle no longer matches the replay, and the sequence ends there. One that ends before ``MIN_DONE`` of the recorded
plays is dropped, and counted.

One compressed file per game side under ``data/cache/<set>/``; ``report.json`` has the counts.
"""
from __future__ import annotations

import gzip
import json
import random
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from hog26 import compat
from hog26 import env as E
from hog26.data.unified import ABILITY, Replay

RETRY, MIN_DONE = 4, 0.5
TRIM = ("ent", "spell", "shot", "event", "waiting", "foe", "deck")          # padded groups: stored at the game's own longest
_env = None


def _side(rep: Replay, s: int, deal: list[str]) -> E.Side:
    d = {x.card: x for x in rep.decks[s]}
    return E.Side(tuple(deal), tuple(d[c].form for c in deal), tuple(d[c].level or 16 for c in deal),
                  rep.tower_levels[s] or 16, rep.tower_troops[s])


def record(env: E.Env, rep: Replay, deals: list[list[str]], side: int) -> tuple[dict | None, str, float]:
    """(sequence or None, why it ended, share of the recorded plays made)."""
    from hog26.obs import Packer
    pack = Packer(env.env.obs_builder)
    obs, _ = env.reset(E.Matchup(_side(rep, 0, deals[0]), _side(rep, 1, deals[1]), shuffle=0), 1,
                       blind=(("red", "blue")[side],))
    queue = [[e for e in rep.events if e.side == s] for s in (0, 1)]
    total, tried, why = max(1, len(rep.events)), [0, 0], "end"
    steps, acts = [], []
    while env.env.agents and why == "end":
        st, act = env.env.battle_state, [0, 0]
        for s, name in enumerate(("blue", "red")):
            if not queue[s] or queue[s][0].tick - env.delay - 1 > st.tick + 2:
                continue
            ev, mask, a = queue[s][0], obs[name]["action_mask"], None
            if ev.kind == ABILITY:
                rows = st.players[s].abilities
                ks = [k for k, r in enumerate(rows) if (r[3] == env.ids[ev.card] if ev.card else
                                                        mask[E.button_action(k)])]
                a = E.button_action(ks[0]) if len(ks) == 1 else None
            elif env.ids[ev.card] in st.players[s].hand:
                a = E.encode(st.players[s].hand.index(env.ids[ev.card]), *E.tile_of(ev.x, ev.y, s))
            if a is not None and mask[a]:
                act[s], tried[s] = a, 0
                queue[s].pop(0)
            else:
                tried[s] += 1
                if tried[s] > RETRY:
                    why = f"{'ability' if ev.kind == ABILITY else 'play'} refused"
        if why != "end":
            break
        steps.append(pack(obs[("blue", "red")[side]]))
        acts.append(act[side])
        obs, *_ = env.env.step({"blue": act[0], "red": act[1]})
    done = 1 - sum(map(len, queue)) / total
    if done < MIN_DONE or not any(acts):
        return None, why, done
    out = {k: np.stack([s[k] for s in steps]) for k in steps[0]}
    for g in TRIM:
        m = max(1, int((out[g][..., 0] != 0).sum(1).max()))
        for k in [k for k in out if k == g or k.startswith(g + "_")]:
            out[k] = out[k][:, :m]
    out["action"] = np.array(acts, np.int16)
    return out, why, done


def _job(a: tuple[dict, str]) -> tuple[str, int, int]:
    global _env
    row, out_dir = a
    path = Path(out_dir) / f"{row['hash']}-{row['side']}.npz"
    if path.exists():
        return "cached", 0, 0
    _env = _env or E.make()
    with gzip.open(row["file"], "rt", encoding="utf-8") as fh:
        rep = Replay.from_json(next(t for i, t in enumerate(fh) if i == row["line"]))
    deals = [row["deal"], row["opponent_deal"]][:: 1 if row["side"] == 0 else -1]
    seq, why, done = record(_env, rep, deals, row["side"])
    if seq is None:
        return f"dropped: {why}", 0, 0
    mine, theirs = rep.crowns[row["side"]], rep.crowns[1 - row["side"]]
    seq["meta"] = np.array([np.sign(mine - theirs), row["weight"], row["split"] == "eval", done], np.float32)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **seq)
    tmp.replace(path)
    return "complete" if why == "end" else f"cut short: {why}", len(seq["action"]), int((seq["action"] > 0).sum())


def build(data_dir: Path, name: str, workers: int = 10, limit: int | None = None) -> dict:
    import pyarrow.parquet as pq
    rows = pq.read_table(data_dir / "sets" / f"{name}.parquet").to_pylist()
    random.Random(0).shuffle(rows)
    out = data_dir / "cache" / name
    out.mkdir(parents=True, exist_ok=True)
    c, steps, plays = Counter(), 0, 0
    with ProcessPoolExecutor(workers) as pool:
        for why, n, p in pool.map(_job, [(r, str(out)) for r in rows[:limit]], chunksize=4):
            c[why] += 1
            steps, plays = steps + n, plays + p
    rep = {"set": name, "games": dict(c), "decisions": steps, "plays": plays, "engine": compat.pins()}
    (out / "report.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    return rep

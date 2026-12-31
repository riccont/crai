"""The exam: the same battles for every version, against models that never change. It says which version is the best so far, and
whether the training is making it worse."""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from .game import HOG, matches, opens
from .gpus import FIRST, RANK, WORLD, total, wait
from .mastermind import FILE, compiled, load, save
from .models import Mastermind


PLAYS = .9                 # against itself, somebody plays within half a minute in at least so many battles


def compare(a, b) -> tuple[float, float]:
    """How much better ``b`` did in the same battles, and the 95% margin."""
    d = np.asarray(b, float) - np.asarray(a, float)
    d = d[~np.isnan(d)]
    return float(d.mean()), float(1.96 * d.std() / np.sqrt(len(d)))


def verdict(gain: float, margin: float, opens: float = 1., best_opens: float = 1.) -> str:
    """A version that waits for the other side to play first cannot be the best. One that plays takes the place of a best that waits,
    unless it is far weaker."""
    if opens < PLAYS:
        return "stalls"
    if best_opens < PLAYS:
        return "best" if gain > -.05 else "kept"
    return "best" if gain > 0 else "worse" if gain + margin < 0 else "kept"


class Exam:
    """Two papers of ``count`` battles each. The second is for a version that seems better than the best, or clearly worse."""

    def __init__(self, run: Path, rivals: list, decks: list[dict], weights: np.ndarray, count: int, threads: int, level: int):
        self.run, self.rivals, self.decks, self.weights, self.count, self.threads, self.level = run, rivals, decks, weights, count, threads, level
        self.best, self.file, self.net = run / "best.pt", run / "exams.json", None
        self.book = json.loads(self.file.read_text()) if self.file.exists() else {"best": {"round": 0, "papers": {}}, "start": {}, "history": []}
        same = hashlib.sha256(json.dumps([decks, np.round(weights, 6).tolist(), [r.name for r in rivals]], sort_keys=True).encode()).hexdigest()[:16]
        if self.book.get("decks") != same:                      # other decks or rivals, other battles: the best version has to sit its papers again
            self.book["decks"], self.book["best"]["papers"] = same, {}

    def paper(self, net, number: int) -> list[float]:
        rivals, count = self.rivals, self.count
        who = np.arange(count) // 2 % len(rivals)                       # in pairs, one battle from each side
        theirs = [self.decks[k] for k in np.repeat(np.random.default_rng(7000 + number).choice(len(self.decks), (count + 1) // 2, p=self.weights), 2)[:count]]
        mine = np.flatnonzero(np.arange(count) // 2 % WORLD == RANK)       # the GPUs share the pairs, and all know every result
        r = np.zeros(count)
        r[mine] = matches(Mastermind(net), rivals, [HOG] * len(mine), [theirs[i] for i in mine], 7000 + number, self.threads, self.level, who=who[mine], numbers=mine)
        return total(*r).tolist()

    def of_best(self, number: int) -> list[float]:
        """The best version's paper; it sits it only when it is needed."""
        papers = self.book["best"]["papers"]
        if str(number) not in papers:
            if not self.best.exists():
                if FIRST:
                    save(load(FILE), self.best)
                wait()
            papers[str(number)] = self.paper(compiled(load(self.best)), number)
            if self.book["best"]["round"] == 0:
                self.book["start"][str(number)] = papers[str(number)]
            self.write()
        return papers[str(number)]

    def plays(self, net) -> float:
        yes = opens(Mastermind(net), 64 // WORLD, 9000 + RANK, self.threads, self.level)
        return float(np.divide(*total(float(yes.sum()), float(len(yes)))))

    def write(self) -> None:
        if not FIRST:
            return
        new = self.file.with_suffix(".new")
        new.write_text(json.dumps(self.book))
        new.replace(self.file)

    def sit(self, net, done: int) -> str:
        t, torch_state = time.time(), torch.cuda.get_rng_state()
        torch.cuda.manual_seed(1)
        mine, theirs = self.paper(net, 1), self.of_best(1)
        gain, margin = compare(theirs, mine)
        open_, says = self.plays(net), "kept"
        if "opens" not in self.book["best"]:
            self.book["best"]["opens"] = self.plays(compiled(load(self.best)))
        old = self.book["best"]["opens"]
        if open_ < PLAYS:
            says = "stalls"
        if gain > 0 or gain < -.02 or old < PLAYS <= open_:
            two = self.paper(net, 2)
            theirs, mine = theirs + self.of_best(2), mine + two
            gain, margin = compare(theirs, mine)
            says = verdict(gain, margin, open_, old)
            if says == "best":
                if FIRST:
                    save(net, self.best)
                wait()
                self.book["best"] = {"round": done, "opens": open_, "papers": {"1": mine[:self.count], "2": two}}
        r, k = np.array(mine), np.arange(len(mine)) % self.count // 2 % len(self.rivals)
        line = dict(round=done, battles=len(mine), won=round(100 * float(np.nanmean(r)), 1), against={p.name: round(100 * float(np.nanmean(r[k == j])), 1) for j, p in enumerate(self.rivals)},
                    than_best=[round(100 * gain, 1), round(100 * margin, 1)], opens=round(100 * open_), verdict=says, minutes=round((time.time() - t) / 60, 1))
        self.book["history"].append(line)
        self.write()
        if FIRST:
            print("exam", json.dumps(line), flush=True)
        torch.cuda.set_rng_state(torch_state)
        torch.cuda.empty_cache()
        return says

"""The exam: the same battles for every version, against models that never change. It says which version is the best so far, and
whether the training is making it worse."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from .game import HOG, matches
from .mastermind import FILE, compiled, load, save
from .models import Mastermind


def compare(a, b) -> tuple[float, float]:
    """How much better ``b`` did in the same battles, and the 95% margin."""
    d = np.asarray(b, float) - np.asarray(a, float)
    d = d[~np.isnan(d)]
    return float(d.mean()), float(1.96 * d.std() / np.sqrt(len(d)))


def verdict(gain: float, margin: float) -> str:
    return "best" if gain > 0 else "worse" if gain + margin < 0 else "kept"


class Exam:
    """Two papers of ``count`` battles each. The second is for a version that seems better than the best, or clearly worse."""

    def __init__(self, run: Path, rivals: list, decks: list[dict], weights: np.ndarray, count: int, threads: int, level: int, apart=None):
        self.run, self.rivals, self.decks, self.weights, self.count, self.threads, self.level = run, rivals, decks, weights, count, threads, level
        self.apart = apart                                  # a rival whose result is written down but does not count: the old papers do not have it
        self.best, self.file, self.net = run / "best.pt", run / "exams.json", None
        self.book = json.loads(self.file.read_text()) if self.file.exists() else {"best": {"round": 0, "papers": {}}, "start": {}, "history": []}

    def paper(self, net, number: int, rivals: list | None = None, count: int | None = None) -> list[float]:
        rivals, count = rivals or self.rivals, count or self.count
        who = np.arange(count) // 2 % len(rivals)                       # in pairs, one battle from each side
        theirs = [self.decks[k] for k in np.repeat(np.random.default_rng(7000 + number).choice(len(self.decks), (count + 1) // 2, p=self.weights), 2)[:count]]
        return matches(Mastermind(net), rivals, [HOG] * count, theirs, 7000 + number, self.threads, self.level, who=who).tolist()

    def of_best(self, number: int) -> list[float]:
        """The best version's paper; it sits it only when it is needed."""
        papers = self.book["best"]["papers"]
        if str(number) not in papers:
            if not self.best.exists():
                save(load(FILE), self.best)
            papers[str(number)] = self.paper(compiled(load(self.best)), number)
            if self.book["best"]["round"] == 0:
                self.book["start"][str(number)] = papers[str(number)]
            self.write()
        return papers[str(number)]

    def write(self) -> None:
        new = self.file.with_suffix(".new")
        new.write_text(json.dumps(self.book))
        new.replace(self.file)

    def sit(self, net, done: int) -> str:
        t, torch_state = time.time(), torch.cuda.get_rng_state()
        torch.cuda.manual_seed(1)
        mine, theirs = self.paper(net, 1), self.of_best(1)
        gain, margin = compare(theirs, mine)
        says = "kept"
        if gain > 0 or gain < -.02:
            two = self.paper(net, 2)
            theirs, mine = theirs + self.of_best(2), mine + two
            gain, margin = compare(theirs, mine)
            says = verdict(gain, margin)
            if says == "best":
                save(net, self.best)
                self.book["best"] = {"round": done, "papers": {"1": mine[:self.count], "2": two}}
        r, k = np.array(mine), np.arange(len(mine)) % self.count // 2 % len(self.rivals)
        line = dict(round=done, battles=len(mine), won=round(100 * float(np.nanmean(r)), 1), against={p.name: round(100 * float(np.nanmean(r[k == j])), 1) for j, p in enumerate(self.rivals)},
                    than_best=[round(100 * gain, 1), round(100 * margin, 1)], verdict=says, minutes=round((time.time() - t) / 60, 1))
        self.book["history"].append(line)
        self.write()                                            # first the verdict: the new best version is already saved
        if self.apart and says == "best":                       # it is slow, so only for a new best version
            r = self.paper(net, 3, [self.apart], self.count // 4)
            line["apart"] = {self.apart.name: round(100 * float(np.nanmean(r)), 1)}
        self.write()
        print("exam", json.dumps(line), flush=True)
        torch.cuda.set_rng_state(torch_state)
        torch.cuda.empty_cache()
        return says

"""Our Mastermind against its own bot, and what it learns from against what it played. It needs the models, the simulator and a GPU."""
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip("no GPU", allow_module_level=True)
from hog26.game import HOG, pool, simulator, start  # noqa: E402
from hog26.train import LOUD  # noqa: E402
from hog26.mastermind import FILE, HALF, PATHS, Critic, Seats, compiled, in_line, lesson_part, load, rope, widths  # noqa: E402

FIRM = dict(gate=1., card=1e-5, tile=1e-5, top=1.)


@pytest.fixture(scope="module")
def net():
    return compiled(load())


def battles(n=20, seed=0):
    decks, _ = pool()
    v, theirs, ours = simulator(n, 4), [decks[i % len(decks)] for i in range(n)], [HOG if i % 2 else decks[(3 * i + 5) % len(decks)] for i in range(n)]
    start(v, ours, theirs, np.arange(n) + 100 * seed)
    return v, ours, theirs


def test_the_same_moves_as_masterminds_own_bot(net, monkeypatch):
    """Both play as soon as playing is worth 1 in 10, always the best card in the best place."""
    pytest.importorskip("towerbench")
    sys.path.insert(0, str(PATHS["mastermind"]))
    import bot
    v, ours, theirs = battles()
    n, luck = len(ours), SimpleNamespace(random=lambda: .9)
    monkeypatch.setattr(torch, "rand", lambda k, device: torch.full((k,), .1, device=device))
    mine = [Seats(net, v, np.arange(n), np.full(n, s), d, how=FIRM) for s, d in ((0, ours), (1, theirs))]
    its = bot.make(gate_temp=1., cand_temp=0., tile_temp=0., cand_top_p=1., tile_top_p=1.)
    its.bind(v)
    for s, d in ((0, ours), (1, theirs)):
        for i in range(n):
            its.begin(i, s, SimpleNamespace(deck=d[i]["cards"], slots=[{"normal": 0, "evo": 1, "hero": 2}[x] for x in d[i]["slots"]], card_level=16, rng=luck))
    same, moves, on = 0, 0, np.ones((n, 2), bool)               # a battle is followed until the first different move, or its end
    for t in range(700):
        a = np.stack([m.act(np.full(n, t == 0)) for m in mine], 1)
        e, s = np.nonzero(on)
        if not len(e):
            break
        b = np.full((n, 2), -1)
        b[e, s] = its.act(e, s)
        moves += (on & ((a > 0) | (b > 0))).sum()
        same += (on & (a > 0) & (a == b)).sum()
        on &= a == b
        v.actions[:] = a
        v.step()
        on &= (v.dones == 0)[:, None]
    v.close()
    print(f"{same} of {moves} moves the same")
    assert moves > 300 and same / moves > .93                   # after half precision, two choices of the same worth may swap


def test_a_lesson_sees_what_was_seen_in_play(net):
    v, ours, theirs = battles(8, 1)
    n = 8
    critic = Critic().cuda()
    torch.nn.init.normal_(critic.say[2].weight, std=.1)
    seats, other = Seats(net, v, np.arange(n), np.zeros(n, int), ours, critic=critic), Seats(net, v, np.arange(n), np.ones(n, int), theirs)
    new, kept, T, before, number = np.ones(n, bool), [], 24, 150, np.zeros(n, int)
    for t in range(before + T):
        if t == before + 9:                                    # some of the battles begin again in the middle of the round
            for i in (1, 4):
                v.reset_env(i, 77 + i)
                new[i] = True
        if t == before:
            memory, time0 = [tuple(x.clone() for x in r) for r in seats.rings], torch.from_numpy(seats.time.copy()).cuda()
        number += new
        a, k = seats.act(new, keep=True)
        k["battle"] = number.copy()
        kept.append(k)
        v.actions[:, 0], v.actions[:, 1] = a, other.act(new)
        new = np.zeros(n, bool)
        v.step()
        assert not v.dones.any()
    v.close()
    kept = kept[before:]
    at = [(i, t) for i in range(n) for t in range(T) if kept[t]["can"][i]]
    s, t = (torch.tensor(x).cuda() for x in zip(*at))
    wide = max(k["x"]["role"].shape[1] for k in kept)
    pad = lambda a: np.pad(a, [(0, wide - a.shape[0])] + [(0, 0)] * (a.ndim - 1))
    x = {k: torch.from_numpy(np.stack([pad(kept[t]["x"][k][i]) if k in ("role", "identity", "buff_ids", "nums") else kept[t]["x"][k][i] for i, t in at])).cuda() for k in kept[0]["x"]}
    x["wide"] = widths(x["role"].cpu().numpy())
    line = lambda k: torch.from_numpy(np.stack([y[k] for y in kept], 1)).cuda()
    with torch.no_grad(), torch.autocast("cuda", HALF):
        out = lesson_part(net, critic, x, s, t, torch.stack([k["token"] for k in kept], 1), torch.stack([k["scene"] for k in kept], 1), line("time"), line("battle"), in_line(memory, time0), *rope())
    gate, card = torch.log_softmax(out["gate"], 1), torch.log_softmax(out["card"].masked_fill(~x["legal_cand"], -torch.inf) / .25, 1)
    value = torch.stack([k["value"] for k in kept], 1)[s, t]
    c, lp = torch.from_numpy(np.stack([k["card"] for k in kept], 1)).cuda()[s, t], torch.stack([k["logp"] for k in kept], 1)[s, t]
    waits = c < 0
    print("waits", (gate[waits, 0] - lp[waits]).abs().max().item(), "values", (value - out["value"]).abs().max().item())
    assert waits.sum() > 50 and (gate[waits, 0].exp() - lp[waits].exp()).abs().max() < .05
    assert (value - out["value"]).abs().max() < .05 and value.std() > .01
    assert torch.isfinite(card[~waits]).any()
    few = torch.arange(24).cuda()                               # and the lesson leaves gradients that are numbers, in FP16 too
    x = {k: y[few] if torch.is_tensor(y) else y[:24] for k, y in x.items()}
    with torch.autocast("cuda", HALF):
        out = lesson_part(net, critic, x, s[few], t[few], torch.stack([k["token"] for k in kept], 1), torch.stack([k["scene"] for k in kept], 1), line("time"), line("battle"), in_line(memory, time0), *rope())
        lp = torch.log_softmax(out["gate"].float(), 1)[:, 0]
    ((-lp.mean() + ((out["value"] - 1) ** 2).mean()) * LOUD[0]).backward()
    grads = [p.grad / LOUD[0] for p in [*net.parameters(), *critic.parameters()] if p.grad is not None]
    size = torch.stack(torch._foreach_norm(grads)).norm().item()
    print("gradients", len(grads), "size", size, HALF)
    net.zero_grad(set_to_none=True)
    assert len(grads) > 50 and np.isfinite(size) and size > 0


def test_the_file_is_the_one_that_was_checked():
    import hashlib
    assert hashlib.sha256(FILE.read_bytes()).hexdigest() == "b6cdfdbeb722ad5202749f63187d874ef12c1113d7c7d38af689fc4946186514"

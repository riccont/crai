"""The league's arithmetic and bookkeeping."""
import random

import numpy as np

from hog26 import opponents
from hog26.decks import Pool
from hog26.league import PAST, Matchmaker, gae


def test_advantages_stop_at_the_end_of_a_battle():
    rew = np.array([[0.0, 1.0, 0.0, 0.0]])
    done = np.array([[0.0, 1.0, 0.0, 0.0]])
    val = np.array([[0.5, 0.25, 0.1, 0.2]])
    g, lam = 0.9, 0.8
    a = gae(rew, done, val, np.array([0.3]), g, lam)[0]
    d = [g * 0.25 - 0.5, 1 - 0.25, g * 0.2 - 0.1, g * 0.3 - 0.2]
    assert np.allclose(a, [d[0] + g * lam * d[1], d[1], d[2] + g * lam * d[3], d[3]])


def deck(*first):
    rest = ("Knight", "Archer", "Giant", "Musketeer", "Fireball", "Arrows", "MiniPekka", "Minions")
    return list(first) + [f"{c}:base" for c in rest[: 8 - len(first)]]


def pool():
    rows = [{"dataset": "IL_Replay_1115", "deck0": deck("ArcherQueen:base", "Bats:evolution", "Zap:base"),
             "deck1": deck(), "tower0": "", "tower1": "Cannoneer"}] * 5
    return Pool(rows, {"ArcherQueen"})


def test_the_pool_builds_december_decks_and_keeps_their_share():
    p, rng = pool(), random.Random(0)
    assert "BarbarianKing:base" in p.new["barbarian_king"][0][0][0]
    assert {"ArcherQueen:evolution", "Bats:evolution"} <= set(p.new["evo_archer_queen"][0][0][0])
    groups = [p.sample(rng)[0] for _ in range(4000)]
    share = sum(g in p.new for g in groups) / len(groups)
    assert abs(share - 0.25) < 0.03


def test_the_matchmaker_keeps_the_configured_shares_and_meets_hard_rounds_more():
    cfg = dict(opponents=dict(general=.5, past=.15, mirror=.15, ghosts=.2), past_slots=2, agent_early_off=.3,
               opponent_early_off=.5, hard=.4, hard_keep=200)
    m = Matchmaker(cfg, pool(), [], random.Random(1))
    assert not any(m(0).label.startswith(("past", "ghosts")) for _ in range(200))        # none available yet
    for name, out in (("a", 1), ("b", -1)):
        m.note([{"label": f"past/{name}", "outcome": out, "loaded": 0}] * 50)
    picks = [m.pick_past(["a", "b", "c"]) for _ in range(200)]
    assert all(p[0] == "c" for p in picks) and sum(p[1] == "b" for p in picks) > 150
    m.past = ["b"]
    eps = [m(0) for _ in range(4000)]
    assert abs(sum(e.net == PAST for e in eps) / 4000 - 0.15 / 0.8) < 0.03
    assert abs(sum(not e.agent.early for e in eps) / 4000 - 0.3) < 0.03
    assert abs(sum(e.agent_team for e in eps) / 4000 - 0.5) < 0.04
    m.loaded += 1
    n = len(m.recent["past/b"])
    m.note([{"label": "past/b", "outcome": 1, "loaded": 0}])                             # played across a slot change
    assert len(m.recent["past/b"]) == n


def test_the_imitation_model_keeps_its_own_share_and_slot():
    cfg = dict(opponents=dict(general=.8, past=.1, imitation=.1), past_slots=2, agent_early_off=.3, opponent_early_off=.5,
               hard=.4, hard_keep=5)
    m = Matchmaker(cfg, pool(), [], random.Random(3))
    m.past = ["b"]
    eps = [m(0) for _ in range(4000)]
    assert abs(sum(e.label == "imitation" for e in eps) / 4000 - 0.1) < 0.02
    assert all((e.label == "imitation") == (e.net == PAST + 2) for e in eps)


def test_a_generalist_in_training_plays_pool_decks_and_meets_the_specialist():
    cfg = dict(opponents=dict(general=.5, mirror=.25, specialist=.25), agent="pool", past_slots=2, agent_early_off=.3,
               opponent_early_off=.5, hard=0.0, hard_keep=5)
    m, hog = Matchmaker(cfg, pool(), [], random.Random(4)), opponents.hog().cards
    eps = [m(0) for _ in range(2000)]
    assert all(e.agent.cards != hog for e in eps)
    assert all((e.label == "specialist") == (e.net == PAST + 3) == (e.opponent.cards == hog) for e in eps)
    assert abs(sum(e.label == "specialist" for e in eps) / 2000 - 0.25) < 0.04


def test_the_trained_generalist_has_its_own_share_and_slot_and_gives_back_lost_decks():
    cfg = dict(opponents=dict(general=.25, sparring=.75), sparring=["x", "y"], past_slots=2, agent_early_off=.3, opponent_early_off=.5,
               hard=.4, hard_keep=5)
    m, hog = Matchmaker(cfg, pool(), [], random.Random(5)), opponents.hog().cards
    first = [m(0) for _ in range(20)]
    i = next(i for i, e in enumerate(first) if e.label.startswith("sparring/"))
    m.note([{"label": first[i].label, "outcome": -1, "deck": first[i].tags["deck"], "loaded": 0}])
    eps = [m(0) for _ in range(4000)]
    assert all(e.agent.cards == hog for e in eps)
    assert all(e.label.startswith("sparring") == (e.net in (PAST + 4, PAST + 5)) for e in eps)
    assert all(abs(sum(e.net == PAST + k for e in eps) / 4000 - 0.375) < 0.03 for k in (4, 5))      # shared equally
    hard = [e for e in eps if e.label.startswith("sparring-hard/")]
    assert abs(len(hard) / 4000 - 0.3) < 0.03 and all(e.opponent.cards == first[i].opponent.cards for e in hard)


def test_decks_that_beat_the_agent_come_back():
    cfg = dict(opponents=dict(general=1.0), past_slots=2, agent_early_off=.3, opponent_early_off=.5, hard=.4, hard_keep=5)
    m = Matchmaker(cfg, pool(), [], random.Random(2))
    first = [m(0) for _ in range(20)]
    assert all(e.label.startswith("general/") for e in first)                             # nothing lost yet
    m.note([{"label": e.label, "outcome": -1 if i == 3 else 1, "deck": e.tags["deck"], "loaded": 0}
            for i, e in enumerate(first)])
    assert [(g, d.cards) for g, d in m.lost] == [(first[3].label.split("/")[1], first[3].opponent.cards)] and not m.out
    eps = [m(0) for _ in range(2000)]
    hard = [e for e in eps if e.label.startswith("hard/")]
    assert abs(len(hard) / 2000 - 0.4) < 0.04
    assert all(e.opponent.cards == first[3].opponent.cards for e in hard)


def test_a_ghost_plays_only_its_opening():
    from hog26.arena import Script
    from hog26 import opponents
    s = Script(opponents.hog(), 0, ((100, "card", "HogRider", 1, 1), (1199, "card", "Log", 1, 1), (2000, "card", "Cannon", 1, 1)))
    cfg = dict(opponents=dict(ghosts=1.0), past_slots=2, agent_early_off=.3, opponent_early_off=.5, hard=.4, hard_keep=5)
    for ticks, n in ((1200, 2), (0, 3)):
        m = Matchmaker(cfg | {"ghost_ticks": ticks}, pool(), [s], random.Random(3))
        e = m(0)
        assert len(e.script.events) == n and e.then_net is not None

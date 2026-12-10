"""``hog26.quick`` gives the same bits as ``hog26.obs``: inputs, legal moves and rewards, on many decks and whole battles."""
from dataclasses import replace

import msgspec
import numpy as np
import pytest
from royalegym.reward import CombinedReward, CrownReward, ElixirTradeReward, TowerHPReward, WinLossReward

from hog26 import env as E
from hog26.catalog import catalogue
from hog26.obs import Packer
from hog26.quick import Bulk
from test_env import HOG


@pytest.fixture(scope="module")
def pair():
    plain = CombinedReward([(WinLossReward(), 1.0), (CrownReward(), .25), (TowerHPReward(), .5), (ElixirTradeReward(), .02)])
    return E.make(quick=True), E.make(reward=plain)


def decks(ids, n):
    """Every card of the engine at least once, in random company, then the decks that stress a rule each."""
    rng, names, out = np.random.default_rng(0), sorted(ids), []
    rng.shuffle(names)
    names += names[: -len(names) % 8]
    out = [names[i:i + 8] for i in range(0, len(names), 8)]
    hard = ["SkeletonArmy", "Bats", "Graveyard", "Mirror", "Clone", "Rage", "GoblinDrill", "Miner", "Tesla", "Cannon", "Witch",
            "Tombstone", "ElixirCollector", "BarbarianKing", "LavaHound", "BarbLog"]
    hard = [c for c in hard if c in ids] + [c for c in names if c not in hard]
    return [hard[:8], hard[8:16], *out][:n]


def forms(deck, cards):
    """One evolution and one hero, where the cards have them; never an evolved champion, which has slot rules of its own."""
    out = ["base"] * 8
    champions = sum(bool(cards[c].get("champion")) for c in deck)
    for form, key in (("hero", "hero"), ("evolution", "evo_cycle")):
        can = [i for i, c in enumerate(deck) if cards[c].get(key) and not cards[c].get("champion") and out[i] == "base"]
        if can and champions < 2:
            out[can[0]] = form
    return tuple(out)


def test_inputs_moves_and_rewards_are_bit_identical(pair):
    fast, plain = pair
    bulk, pack, rng = Bulk(fast.env.obs_builder), Packer(plain.env.obs_builder), np.random.default_rng(3)
    checked = slow = 0
    cards = catalogue(fast.env.engine._battle)
    for seed, deck in enumerate(decks(fast.ids, 22)):
        foe = E.Side(tuple(deck), forms(deck, cards), (14,) * 8, 15, (None, "Cannoneer", "DaggerDuchess", "ChefTower")[seed % 4],
                     early=seed % 3 > 0)
        sides = (replace(HOG, early=seed % 2 == 0), foe)
        m = E.Matchup(*sides[:: 1 if seed % 4 < 2 else -1])
        (a, _), (b, _) = fast.reset(m, seed), plain.reset(m, seed)
        kept = []
        while fast.env.agents:
            for who in a:
                assert np.array_equal(a[who]["action_mask"], b[who]["action_mask"]), (deck, who)
                kept.append((a[who], pack(b[who])))
                slow += a[who]["raw"].packed is not None
            act = {w: int(rng.choice(np.flatnonzero(a[w]["action_mask"]))) if rng.random() < .35 else 0 for w in a}
            (a, ra, *_), (b, rb, *_) = fast.env.step(act), plain.env.step(act)
            assert ra == rb, (deck, ra, rb)
        for k, x in bulk.many([o for o, _ in kept]).items():
            y = np.stack([p[k] for _, p in kept])
            assert x.dtype == y.dtype and x.shape == y.shape and x.tobytes() == y.tobytes(), (k, deck, np.argwhere(x != y)[:5])
        checked += len(kept)
    assert checked > 15000 and slow < .1 * checked


def test_trimming_only_cuts_empty_rows(pair):
    fast, _ = pair
    bulk, obs = Bulk(fast.env.obs_builder), []
    o, _ = fast.reset(E.Matchup(HOG, HOG), 1)
    rng = np.random.default_rng(0)
    for _ in range(200):
        obs.append(o["blue"])
        o, *_ = fast.env.step({w: int(rng.choice(np.flatnonzero(o[w]["action_mask"]))) if rng.random() < .3 else 0 for w in o})
    full, cut = bulk.many(obs), bulk.many(obs, trim=True)
    for g in bulk.GROUPS:
        m = max(1, int((full[g][..., 0] != 0).sum(1).max()))
        for k in [k for k in full if k == g or k.startswith(g + "_")]:
            assert np.array_equal(full[k][:, :m], cut[k])


def test_two_living_units_with_one_uid():
    """The engine does this now and then. Their movement must still come out as RoyaleGym's."""
    envs = E.make(quick=True), E.make()
    for e in envs:
        def state(real=e.env.engine.state):
            s = real()
            units = [x for x in s.entities if x.kind == 0]
            if len(units) < 2:
                return s
            twin = msgspec.structs.replace(units[-1], uid=units[0].uid)
            return msgspec.structs.replace(s, entities=[twin if x is units[-1] else x for x in s.entities])
        e.env.engine.state = state
    bulk, pack, rng, twins = Bulk(envs[0].env.obs_builder), Packer(envs[1].env.obs_builder), np.random.default_rng(1), 0
    a, b = (e.reset(E.Matchup(HOG, HOG), 2)[0] for e in envs)
    while envs[0].env.agents:
        uids = [x.uid for x in envs[0].env.battle_state.entities]
        twins += len(uids) > len(set(uids))
        for who in a:
            x, y = bulk.many([a[who]]), pack(b[who])
            assert all(x[k].tobytes() == y[k].tobytes() for k in y)
        act = {w: int(rng.choice(np.flatnonzero(a[w]["action_mask"]))) if rng.random() < .4 else 0 for w in a}
        a, b = (e.env.step(act)[0] for e in envs)
    assert twins > 50

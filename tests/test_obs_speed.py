"""The fast way to build the model's input gives the same bits as the plain way, on many decks and whole battles."""
import random

import numpy as np

from hog26 import env as E
from hog26.obs import Packer
from test_env import HOG

DECKS = [
    ("SkeletonArmy", "Bats", "GoblinGang", "Graveyard", "Tornado", "BarbLog", "Tombstone", "Witch"),
    ("Miner", "GoblinDrill", "Tesla", "Mirror", "Rage", "Lightning", "Prince", "DarkPrince"),
    ("BarbarianKing", "LavaHound", "Balloon", "MinionHorde", "Zap", "Freeze", "Poison", "ElectroWizard"),
    ("RoyalGiant", "RoyalHogs", "GoblinBarrel", "Princess", "BattleRam", "Bandit", "Ghost", "Earthquake"),
]


def test_the_fast_input_is_bit_identical():
    fast, plain = E.make(), E.make()
    plain.env.obs_builder.compact = False
    assert fast.env.obs_builder.compact
    pack = [Packer(x.env.obs_builder) for x in (fast, plain)]
    rng, checked, quick, names = np.random.default_rng(3), 0, 0, list(fast.ids)
    decks = [[c if c in fast.ids else None for c in d] for d in DECKS]
    for seed, deck in enumerate(decks):
        fill = random.Random(seed)
        spare = [c for c in ("Knight", "Archer", "Giant", "Arrows", "Minions", "Valkyrie", "Wizard", "Bomber")
                 if c in names and c not in deck]
        foe = E.Side(tuple(c or spare.pop(fill.randrange(len(spare))) for c in deck), ("base",) * 8, (16,) * 8)
        a, _ = fast.reset(E.Matchup(HOG, foe), seed)
        b, _ = plain.reset(E.Matchup(HOG, foe), seed)
        while fast.env.agents:
            for who in a:
                x, y = pack[0](a[who]), pack[1](b[who])
                quick += "units" in a[who]
                checked += 1
                assert x.keys() == y.keys()
                for k in x:
                    assert x[k].dtype == y[k].dtype and x[k].tobytes() == y[k].tobytes(), (k, deck, checked)
            act = {w: int(rng.choice(np.flatnonzero(a[w]["action_mask"]))) if rng.random() < .3 else 0 for w in a}
            a, *_ = fast.env.step(act)
            b, *_ = plain.env.step(act)
    assert checked > 3000 and quick > .9 * checked              # the fast way is really the one in use

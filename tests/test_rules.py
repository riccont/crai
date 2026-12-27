"""The arithmetic of the training, without the simulator's battles or the models."""
import numpy as np
import torch

from hog26.game import ABILITY, HOG, TILES, log_probs, open_masks, pool, sample
from hog26.train import advantages, chosen, distance


def some(n=64, seed=0):
    g = torch.Generator().manual_seed(seed)
    m = torch.rand(n, ABILITY + 2, generator=g) < .2
    m[:, 0] = True
    m[:, 1 + TILES:1 + 2 * TILES] = False                     # a card that cannot be paid
    first = torch.log_softmax(torch.randn(n, 7, generator=g), 1)
    o = torch.zeros(n, 4, dtype=torch.int32)
    o[:, 2] = torch.randint(0, 100000, (n,), generator=g)
    return o, first, torch.log_softmax(torch.randn(n, 4, TILES, generator=g), 2), m


def test_every_choice_adds_up_to_one():
    o, first, tile, m = some()
    wait, act, pick, tl = log_probs(o, first, tile, m, .5)
    whole = wait.exp() + act.exp() * ((pick[:, :4].exp() * (tl.exp() * m[:, 1:ABILITY].view(-1, 4, TILES)).sum(2)).sum(1) + (pick[:, 4:].exp() * m[:, ABILITY:]).sum(1))
    assert torch.allclose(whole, torch.ones(len(o)), atol=1e-4)


def test_a_sample_is_legal_and_its_probability_is_the_one_learned_from():
    o, first, tile, m = some()
    for _ in range(20):
        a, lp = sample(o, first, tile, m, .5)
        assert m[torch.arange(len(a)), a].all()
        assert torch.allclose(lp, chosen(o, first, tile, m, a, .5)[0], atol=1e-5)


def test_no_distance_from_itself_and_some_from_another():
    o, first, tile, m = some()
    a, _ = sample(o, first, tile, m, .5)
    p, q = chosen(o, first, tile, m, a, .5)[1], chosen(o, first.roll(1, 0), tile.roll(1, 0), m, a, .5)[1]
    assert distance(p, p, a > 0).abs().max() < 1e-5
    assert distance(p, q, a > 0).mean() > .01


def test_an_ability_on_its_way_cannot_be_asked_again():
    o, m = np.zeros((2, 224), np.int32), np.ones((2, ABILITY + 2), np.uint8)
    o[1, 106] = 15
    assert open_masks(o, m)[:, ABILITY].tolist() == [True, False]


def test_the_result_belongs_to_the_choices_of_its_battle():
    """Two battles: the first ends with a win at step 3 and another begins; the second is still open at the end."""
    paid, ended = np.zeros((6, 2), np.float32), np.zeros((6, 2), bool)
    paid[3, 0], ended[3, 0] = 1, True
    d = dict(a=np.zeros(5, int), env=np.array([0, 1, 0, 0, 1]), step=np.array([0, 0, 2, 5, 4]), value=np.array([.2, .1, .4, .3, .5], np.float32), paid=paid, ended=ended)
    adv, target, known = advantages(d, 1., 1.)
    assert known.tolist() == [True, True, True, False, False]
    assert np.allclose(target[[0, 2]], 1) and np.isclose(target[1], .5)
    adv, target, _ = advantages(d, .9, 0.)
    assert np.isclose(target[0], .9 ** 2 * .4) and np.isclose(target[1], .9 ** 4 * .5)


def test_the_deck_is_the_one_of_the_ranking():
    decks, w = pool()
    same = next(d for d in decks if d["slug"] == "hog-rider")
    assert sorted(zip(same["cards"], same["slots"])) == sorted(zip(HOG["cards"], HOG["slots"])) and np.isclose(w.sum(), 1)

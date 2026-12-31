"""The arithmetic of the training, without battles; it needs the paths but no GPU."""
import numpy as np
import torch

from hog26.game import ABILITY, HOG, full, open_masks, pool
from hog26.mastermind import cold, cost, draw, widths
from hog26.exam import Exam, compare, verdict
from hog26.train import advantages, apart, parcels


def test_a_choice_is_always_allowed_and_among_the_likeliest():
    g = torch.Generator().manual_seed(0)
    x, m = torch.randn(400, 576, generator=g), torch.rand(400, 576, generator=g) < .3
    lp = cold(x, m, .5)
    assert torch.allclose(lp.exp().sum(1), torch.ones(400), atol=1e-4)
    for top in (1., .9, .3):
        i = draw(lp, top)
        assert m[torch.arange(400), i].all()
        likelier = torch.where(lp > lp.gather(1, i[:, None]), lp.exp(), 0.).sum(1)
        assert (likelier < top + 1e-4).all()


def test_an_ability_on_its_way_cannot_be_asked_again():
    o, m = np.zeros((2, 224), np.int32), np.ones((2, ABILITY + 2), np.uint8)
    o[1, 106] = 15
    assert open_masks(o, m)[:, ABILITY].tolist() == [True, False]


def test_the_result_belongs_to_the_moments_of_its_battle():
    """Two battles: the first ends with a win at moment 3, takes moment 4 to begin again, and is open at the end like the second."""
    value = np.array([[.1, .2, .3, .4, 9, .6, .7], [.1] * 7], np.float32)
    paid, ended, over = np.zeros((2, 7), np.float32), np.zeros((2, 7), bool), np.zeros((2, 7), bool)
    paid[0, 3], ended[0, 3], over[0, 4] = 1, True, True
    adv, target, known = advantages(value, paid, ended, over, 1., 1.)
    assert known[0].tolist() == [True, True, True, True, False, True, False] and known[1].tolist() == [True] * 6 + [False]
    assert np.allclose(target[0, :4], 1) and np.isclose(target[0, 5], .7) and np.allclose(target[1, :6], .1)
    adv, target, _ = advantages(value, paid, ended, over, .9, 0.)
    assert np.isclose(target[0, 2], .9 * .4) and np.isclose(target[0, 3], 1)


def test_only_a_full_elixir_bar_is_waste():
    o = np.zeros((3, 224), np.int32)
    o[:, 2] = 50000, 98000, 100000
    assert full(o).tolist() == [False, False, True]


def test_a_version_that_waits_cannot_be_the_best():
    assert verdict(.1, .02, .5, .1) == verdict(-.1, .02, .5, 1.) == "stalls"
    assert verdict(-.04, .02, 1., .1) == "best" and verdict(-.06, .02, 1., .1) == "kept"
    assert verdict(.01, .02) == "best" and verdict(-.01, .02) == "kept" and verdict(-.03, .02) == "worse"


def test_no_unit_is_cut_off_behind_an_empty_place():
    role = np.zeros((2, 64), np.uint8)
    role[0, :5], role[1, 40] = 1, 5
    assert widths(role).tolist() == [40, 64]


def test_every_row_is_in_one_parcel_and_none_is_too_big():
    rng = np.random.default_rng(0)
    counts, plays, rows = rng.integers(0, (50, 8, 2), (200, 3)), rng.integers(0, 20, 200), rng.permutation(200)[:150]
    parts = list(parcels(rows, counts, plays, 256))
    assert sum(parts, []) == list(rows)
    assert all(len(p) == 1 or cost(counts[p].sum(0)) <= 256 and plays[p].sum() <= 64 for p in parts)
    assert cost((64, 0, 0)) == 64 and cost((1, 0, 0)) == 64 and cost((0, 1, 0)) == 16 * 1.6 ** 2 and cost((257, 0, 0)) == 320


def test_the_distance_from_the_original():
    m = torch.rand(50, 576) < .3
    m[:, 0] = True
    a, b = torch.randn(50, 576, requires_grad=True), torch.randn(50, 576)
    far = apart(cold(a, m, .5), cold(b, m, .5))
    far.sum().backward()
    assert (far > 0).all() and torch.isfinite(a.grad).all() and a.grad.abs().sum() > 0
    assert apart(cold(b, m, .5), cold(b, m, .5)).abs().max() < 1e-5
    p, q = torch.tensor([[.5, .5]]).log(), torch.tensor([[.9, .1]]).log()
    assert np.isclose(apart(p, q).item(), .5 * np.log(.5 / .9) + .5 * np.log(.5 / .1))


def test_the_exam_tells_better_from_worse_and_from_luck():
    a = np.tile([1., 0.], 500)
    assert compare(a, a)[0] == 0 and verdict(*compare(a, np.r_[np.ones(100), a[100:]])) == "best"
    worse, luck = a.copy(), a.copy()
    worse[:200], luck[0] = 0, 0
    assert verdict(*compare(a, worse)) == "worse" and verdict(*compare(a, luck)) == "kept"
    assert compare([1., np.nan, 0.], [1., 1., 1.])[0] == .5


def test_other_decks_make_the_best_version_sit_its_papers_again(tmp_path):
    decks, w = pool()
    book = lambda d, p: Exam(tmp_path, [], d, p, 4, 1, 16).book
    e = Exam(tmp_path, [], decks, w, 4, 1, 16)
    e.book["best"] = {"round": 480, "papers": {"1": [1., 0.]}}
    e.write()
    assert book(decks, w)["best"] == {"round": 480, "papers": {"1": [1., 0.]}}
    assert book(decks[:20], w[:20] / w[:20].sum())["best"] == {"round": 480, "papers": {}}


def test_every_deck_is_whole():
    decks, _ = pool()
    assert len({d["slug"] for d in decks}) == len(decks)
    assert all(len(set(d["cards"])) == len(d["slots"]) == 8 and set(d["slots"]) <= {"normal", "evo", "hero"} for d in decks)


def test_the_deck_is_the_one_of_the_ranking():
    decks, w = pool()
    same = next(d for d in decks if d["slug"] == HOG["slug"])
    assert sorted(zip(same["cards"], same["slots"])) == sorted(zip(HOG["cards"], HOG["slots"])) and np.isclose(w.sum(), 1)

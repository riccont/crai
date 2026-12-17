"""The report's numbers and gates."""
from hog26.evaluate import battles, compare, summary, wilson
from test_league import pool


def test_interval():
    lo, hi = wilson(650, 1000)
    assert abs(lo - 0.6199) < 1e-3 and abs(hi - 0.6790) < 1e-3
    assert wilson(0, 0) == (0.0, 1.0)


def row(outcome, team):
    return dict(outcome=outcome, team=team, crowns=(1, 0), tower_hp=(0.9, 0.5), tick=3600)


def test_a_draw_is_not_a_win():
    s = summary([row(1, 0), row(0, 0), row(-1, 1), row(1, 1)])
    assert s["win_rate"] == 0.5 and s["draws"] == 0.25 and s["by_side"] == {"blue": 0.5, "red": 0.5}
    assert abs(s["attack"] - 0.5) < 1e-9 and s["minutes"] == 3.0


def test_only_a_real_drop_counts_as_a_regression():
    r = lambda p, n=1000: {"win_rate": p, "games": n}  # noqa: E731
    assert compare({"x": r(.60)}, {"x": r(.70)}, 0.03)
    assert not compare({"x": r(.68)}, {"x": r(.70)}, 0.03)
    assert not compare({"x": r(.60, 50)}, {"x": r(.70, 50)}, 0.03)        # within the noise


def test_every_model_and_condition_meets_the_same_battles_from_both_sides():
    p, m = pool(), {"kind": "general", "group": "meta"}
    a, b = (battles("meta", m, 20, early, 7, p, [], 0) for early in (True, False))
    assert [(x.seed, x.opponent, x.agent_team) for x in a] == [(x.seed, x.opponent, x.agent_team) for x in b]
    assert all(x.agent.early and not y.agent.early and not x.opponent.early for x, y in zip(a, b))
    assert all(x.opponent == y.opponent and x.agent_team != y.agent_team for x, y in zip(a[::2], a[1::2]))


def test_a_generalist_plays_each_pair_of_decks_both_ways_round():
    out = battles("frozen", {"kind": "decks", "group": "meta"}, 40, False, 7, pool(), [], 0)
    for i in range(0, 40, 4):
        a, b, c, d = out[i:i + 4]
        assert a.agent.cards == b.agent.cards == c.opponent.cards == d.opponent.cards
        assert a.opponent.cards == b.opponent.cards == c.agent.cards == d.agent.cards
        assert [x.agent_team for x in (a, b, c, d)] == [0, 1, 0, 1]

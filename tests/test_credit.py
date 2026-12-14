"""Play credits: each card play is paid, on the decision that made it, for what it did."""
from types import SimpleNamespace

import numpy as np
import pytest

from hog26 import env as E, opponents
from hog26.credit import PlayCredit
from hog26.league import Rollout


@pytest.fixture(scope="module")
def env():
    return E.make(quick=True)


def battle(e, plan: dict[str, tuple[int, int]], steps: int, seed: int = 0):
    """Blue plays the first card in hand once it has 7 elixir, at ``plan[card]`` or else the first tile it may; red waits.
    Returns the card of each play by decision, the credits by decision, those paid at the tap and the last state."""
    obs, _ = e.reset(E.Matchup(opponents.hog(), opponents.hog(), shuffle=0), seed)
    names = {v: k for k, v in e.ids.items()}
    pc = PlayCredit(e.env.engine, 0.01, 0.25)
    pc.reset(0)
    made, got, at_tap = {}, {}, {}
    for k in range(steps):
        s = e.env.battle_state
        card = s.players[0].hand[0]
        act = 0
        if card >= 0 and s.players[0].elixir_milli >= 7000:
            mask = obs["blue"]["action_mask"]
            free = np.flatnonzero(mask[1:1 + 18 * 32]) + 1
            act = E.encode(0, *plan[names[card]]) if names[card] in plan else 0
            if not (act and mask[act]):
                act = int(free[0]) if len(free) else 0
        prev = s
        obs, *_ = e.env.step({"blue": act, "red": 0})
        for r in e.env.last_results:
            if r.team == 0 and r.status == 0:
                made[k] = names[r.card_id]
        for kk, v in pc.see(k, prev, e.env.battle_state, e.env.last_results):
            got[kk] = got.get(kk, 0.0) + v
            if kk == k:
                at_tap[k] = v
        if not e.env.agents:
            break
    return made, got, at_tap, e.env.battle_state


def test_units_are_priced_at_the_fixed_level(env):
    env.reset(E.Matchup(opponents.hog(), opponents.hog(), shuffle=0), 0)
    trade = E.ElixirTrade()
    trade.bind(env.env.engine)
    for _ in range(200):
        env.env.step({"blue": E.encode(0, 9, 10) if env.env.battle_state.players[0].elixir_milli >= 7000 else 0, "red": 0})
    units = [u for u in env.env.battle_state.entities if u.team == 0 and u.card_id >= 0 and u.kind not in (2, 3)]
    assert units and all(float(trade.unit_value(u)) > 0 for u in units)


def test_a_spell_is_charged_on_its_own_decision_and_a_hog_is_paid_for_tower_damage(env):
    made, got, at_tap, last = battle(env, {"HogRider": (3, 13), "Fireball": (3, 27), "Log": (3, 18)}, 900)
    spells = [k for k, c in made.items() if c in ("Fireball", "Log")]
    hogs = [k for k, c in made.items() if c == "HogRider"]
    assert spells and hogs
    for k in spells:                                               # its cost when tapped; what it hits comes later
        assert at_tap[k] == pytest.approx(-0.01 * (4 if made[k] == "Fireball" else 2))
    assert any(got.get(k, 0) > 0 for k in hogs)
    assert set(got) <= set(made)                                   # only decisions that played a card are paid
    assert sum(last.players[1].tower_hp) < sum(last.players[1].tower_max_hp)


def test_credits_go_to_their_decision_in_this_rollout_or_the_one_before():
    arena = SimpleNamespace(n=2, keys=[], v={})
    old, new = Rollout(arena, 4, None), Rollout(arena, 4, None)
    old.where[0] = [(1, 10), (1, 11), (1, 12), (2, 0)]
    new.where[0] = [(2, 1), (2, 2), (2, 3), (2, 4)]
    left = new.credit([(0, 2, 2, 0.5), (0, 1, 11, 0.25), (0, 2, 4, 1.0), (0, 1, 3, 9.0)], upto=2)
    assert new.rew[0, 1] == 0.5 and new.rew.sum() == 0.5          # decision (2, 4) is not played yet: not here
    left = old.credit(left, upto=4)
    assert old.rew[0, 1] == 0.25 and old.rew.sum() == 0.25
    assert left == [(0, 2, 4, 1.0), (0, 1, 3, 9.0)]

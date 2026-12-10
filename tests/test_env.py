"""The training env: December's cards and every tower troop play, and the policy sees what a player can see."""
import json
from dataclasses import replace

import numpy as np
import pytest

from hog26 import env as E
from hog26.obs import TOWER_TROOPS, Packer, hide_early

HOG = E.Side(("HogRider", "Musketeer", "IceGolemite", "IceSpirits", "Skeletons", "Cannon", "Fireball", "Log"),
             ("base", "hero", "base", "base", "evolution", "evolution", "base", "base"), (16,) * 8)
REST = ("Knight", "Bats", "Zap", "DarkMagic", "GiantBuffer", "MergeMaiden", "Pekka")


def play(e, matchup, seed=0, limit=900, rate=0.4):
    """Random legal play; returns every (obs, state) seen."""
    rng = np.random.default_rng(seed)
    obs, _ = e.reset(matchup, seed)
    seen = [(obs, e.env.battle_state)]
    while e.env.agents and len(seen) < limit:
        acts = {a: int(rng.choice(np.flatnonzero(obs[a]["action_mask"]))) if rng.random() < rate else 0
                for a in e.env.agents}
        obs, *_ = e.env.step(acts)
        seen.append((obs, e.env.battle_state))
    return seen


@pytest.fixture(scope="module")
def env():
    return E.make()


@pytest.mark.parametrize("card,form", [("BarbarianKing", "base"), ("ArcherQueen", "evolution")])
def test_december_cards_come_down_and_use_their_ability(env, card, form):
    """Red saves for the card, plays it whenever it can, and presses its button whenever it is ready."""
    foe = E.Side((card, *REST), (form,) + ("base",) * 7, (16,) * 8)
    cid = env.ids[card]
    obs, _ = env.reset(E.Matchup(HOG, foe), 2)
    on_board = evolved = pressed = False
    while env.env.agents:
        st, mask, act = env.env.battle_state, obs["red"]["action_mask"], 0
        me = st.players[1]
        button = np.flatnonzero(mask[E.N_TILE_ACTIONS:])
        slot = me.hand.index(cid) if cid in me.hand else None
        if len(button):
            act, pressed = E.button_action(int(button[0])), True
        elif slot is not None or me.elixir_milli >= 9000:              # the card, or cycle toward it at 9 elixir
            k = slot if slot is not None else 0
            legal = np.flatnonzero(mask[1 + k * 576: 1 + (k + 1) * 576])
            act = 1 + k * 576 + int(legal[0]) if len(legal) else 0
        obs, *_ = env.env.step({"blue": 0, "red": act})
        units = [x for x in env.env.battle_state.entities if x.team == 1 and x.card_id == cid]
        on_board |= bool(units)
        evolved |= any(x.status_flags >> 3 & 1 for x in units)         # STATUS_BITS[3] is "evolved"
    assert on_board and pressed
    assert evolved == (form == "evolution")


@pytest.mark.parametrize("troop", TOWER_TROOPS)
def test_tower_troops_reach_the_engine_and_the_observation(env, troop):
    foe = E.Side(HOG.cards, HOG.forms, HOG.levels, 16, troop)
    obs, _ = env.reset(E.Matchup(HOG, foe), 1)
    assert obs["blue"]["towers"][5 + TOWER_TROOPS.index(troop)] == 1
    assert obs["red"]["towers"][TOWER_TROOPS.index(troop)] == 1
    types = json.loads(env.env.engine._battle.unit_types_json())
    names = [t if isinstance(t, str) else t["name"] for t in types]
    flank = {names[x.unit_type] for x in env.env.battle_state.entities if x.team == 1} - {"KingTower"}
    assert flank == {troop or "PrincessTower"}


def test_nothing_is_dropped_and_rows_line_up(env):
    b = env.env.obs_builder
    shots = events = 0
    for obs, st in play(env, E.Matchup(HOG, HOG), 3):
        for o in obs.values():
            n = int(o["entities"][:, 0].sum())
            assert n == len(st.entities) and (o["entity_ids"][:n, 0] > 0).all() and not o["entity_ids"][n:].any()
            shots, events = shots + o["shots"][:, 0].sum(), events + o["events"][:, 0].sum()
    assert shots and events
    assert not any(b.entities_dropped.values()) and not any(b.spells_dropped.values())


@pytest.mark.parametrize("early", [False, True])
def test_a_waiting_enemy_play_shows_only_with_early_information(env, early):
    """Compare two battles that differ only in one enemy tap, while that play waits out the delay."""
    me, seen = replace(HOG, early=early), []
    for tap in (False, True):
        obs, _ = env.reset(E.Matchup(me, HOG, shuffle=0), 5)
        for _ in range(30):
            obs, *_ = env.env.step({"blue": 0, "red": 0})
        act = int(np.flatnonzero(obs["red"]["action_mask"])[1]) if tap else 0
        for k in range(3):                                          # 15 ticks: past the latest arrival, before it lands
            obs, *_ = env.env.step({"blue": 0, "red": act if k == 0 else 0})
        assert bool(env.env.battle_state.players[1].pending) == tap
        seen.append(obs["blue"])
    moved = {k for k in seen[0] if not k.startswith("critic_") and not np.array_equal(seen[0][k], seen[1][k])}
    assert moved == ({"foe", "foe_cards"} if early else set())
    assert not np.array_equal(seen[0]["critic_scalars"], seen[1]["critic_scalars"])


def test_hiding_early_information_in_stored_games_equals_playing_without_it(env):
    pack = Packer(env.env.obs_builder)
    runs = [[pack(o["blue"]) for o, _ in play(env, E.Matchup(replace(HOG, early=x), HOG), 7, limit=300)]
            for x in (True, False)]
    on, off = ({k: np.stack([s[k] for s in r]) for k in r[0]} for r in runs)
    assert on["foe"].any() and not off["foe"].any()
    hide_early(on, slice(None), env.num_cards)
    assert all(np.array_equal(on[k], off[k]) for k in on)

"""The arena: what the networks are fed is exactly what a single env shows, results add up, ghosts follow their script."""
import random

import numpy as np

from hog26 import env as E
from hog26.arena import GHOST, Arena, Episode, Script
from hog26.obs import Packer
from test_env import HOG


def test_the_arena_feeds_what_a_single_env_shows():
    """Same decks, seed and actions, for each side: the packed input, reward and result must be identical."""
    for team in (0, 1):
        def source(i, left=[0] * 2):
            return Episode(HOG, HOG, team, 0, 11 + i, "mirror")
        with Arena(1, 1, source) as a:
            solo = E.make()
            pack = Packer(solo.env.obs_builder)
            obs, _ = solo.reset(E.Matchup(HOG, HOG), 11)
            who = ("blue", "red") if team == 0 else ("red", "blue")
            rng, over, steps = np.random.default_rng(0), [], 0
            while not over:
                for seat in (0, 1):
                    for k, x in pack(obs[who[seat]]).items():
                        assert np.array_equal(a.v[f"o_{k}"][0, seat], x), (k, seat, steps)
                act = [int(rng.choice(np.flatnonzero(obs[w]["action_mask"]))) if rng.random() < .2 else 0 for w in who]
                a.v["action"][0] = act
                a.send(0)
                over = a.wait(0)
                obs, rew, _, _, info = solo.env.step(dict(zip(who, act)))
                assert np.isclose(a.v["reward"][0], rew[who[0]])
                steps += 1
            assert not solo.env.agents and over[0]["outcome"] == info[who[0]]["outcome"]
            assert over[0]["crowns"] == (info[who[0]]["own_crowns"], info[who[0]]["enemy_crowns"])
            assert a.v["start"][0] and a.v["live"][0]                    # the next battle is already up


def test_a_ghost_plays_its_script_on_either_side_and_idle_envs_stay_idle():
    solo = E.make()
    for team in (0, 1):
        solo.reset(E.Matchup(HOG, HOG, shuffle=0), 1)
        hand = [c for c in HOG.cards if solo.ids[c] in solo.env.battle_state.players[0].hand]
        t = 18000
        events = tuple((200 + 160 * k, "card", c, 4 * t + t // 2, 10 * t + t // 2) for k, c in enumerate(hand[:3]))
        todo = [Episode(HOG, HOG, team, GHOST, 1, "ghost", Script(HOG, 0, events))]
        with Arena(1, 1, lambda i: todo.pop() if todo and i == 0 else None) as a:
            assert a.v["live"].tolist() == [True, False]
            over = []
            while not over:
                a.v["action"][:] = 0
                a.send(0)
                over = a.wait(0)
            assert (over[0]["ghost_made"], over[0]["ghost_skipped"]) == (3, 0)
            assert not a.v["live"].any()


def test_workers_do_not_load_pytorch():
    """Ten workers with it would need 5 GB more memory."""
    import subprocess
    import sys
    code = "import sys, hog26.arena; sys.exit('torch' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0

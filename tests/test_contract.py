"""Training and playing use the same data: nothing the policy reads may come from a value only the simulator has."""
import msgspec
import numpy as np
import pytest

from hog26 import env as E
from hog26.obs import Packer
from hog26.quick import Bulk
from test_env import HOG

#: Entity values a live view of a match does not supply, and what "unknown" looks like for each.
SIM_ONLY = dict(stun_ticks=0, knockback_ticks=0, target_uid=-1, shield=0, buffs=[], charge=0, dest_x=-1, dest_y=-1,
                spawn_ms=0, spawn_wave_left=0, dash_state=0, dash_ticks=0, speed_pct=100, hit_speed_pct=100)
SIM_ONLY_BITS = ("invisible", "clone", "ability_windup", "charged", "grounded")
FOE = E.Side(("BarbarianKing", "DarkPrince", "Guards", "Prince", "Zap", "Freeze", "Miner", "IceWizard"),
             ("base",) * 8, (16,) * 8)


def blanked(engine):
    """The engine, with every simulator-only value wiped from the state it reports."""
    import royalesim
    real, off = engine.state, sum(1 << royalesim.STATUS_BITS.index(b) for b in SIM_ONLY_BITS)

    def state():
        s = real()
        return msgspec.structs.replace(s, entities=[
            msgspec.structs.replace(e, **SIM_ONLY, status_flags=e.status_flags & ~off) for e in s.entities])
    engine.state = state


@pytest.mark.parametrize("wide", [True, False])
def test_the_policys_input_does_not_move_when_simulator_only_values_are_wiped(wide):
    a, b = E.make(quick=not wide), E.make(quick=not wide)
    foe = FOE if "Guards" in a.ids else E.Side(("BarbarianKing", "DarkPrince", "SkeletonWarriors", "Prince", "Zap",
                                                "Freeze", "Miner", "IceWizard"), ("base",) * 8, (16,) * 8)
    blanked(b.env.engine)
    packs = [Packer(x.env.obs_builder) if wide else lambda o, k=Bulk(x.env.obs_builder): k.many([o]) for x in (a, b)]
    rng, steps, differed = np.random.default_rng(4), 0, False
    for seed in range(3):
        oa, _ = a.reset(E.Matchup(HOG, foe), seed)
        ob, _ = b.reset(E.Matchup(HOG, foe), seed)
        while a.env.agents:
            for who in a.env.agents:
                pa, pb = packs[0](oa[who]), packs[1](ob[who])
                for k in pa:
                    if not k.startswith("critic_"):
                        assert np.array_equal(pa[k], pb[k]), f"{k} reads a simulator-only value"
                differed |= wide and not np.array_equal(oa[who]["entities"], ob[who]["entities"])
            act = {w: int(rng.choice(np.flatnonzero(oa[w]["action_mask"]))) if rng.random() < .3 else 0
                   for w in a.env.agents}
            oa, *_ = a.env.step(act)
            ob, *_ = b.env.step(act)
            steps += 1
    assert steps > 500 and (differed or not wide)            # the wipe did change the raw observation, so the check means something


def test_stored_data_paths_follow_the_project_when_it_moves():
    from pathlib import PureWindowsPath
    from hog26 import compat
    moved = PureWindowsPath("C:/elsewhere/old place") / compat.ROOT.name / "data" / "unified" / "a.jsonl.gz"
    assert compat.here(str(moved)) == compat.ROOT / "data" / "unified" / "a.jsonl.gz"
    assert compat.here("data/unified/a.jsonl.gz") == compat.ROOT / "data" / "unified" / "a.jsonl.gz"
    assert compat.stored(compat.ROOT / "data" / "x.gz") == "data/x.gz"


def test_a_model_from_another_card_table_loads_only_when_its_card_ids_are_the_same(tmp_path):
    import torch

    from hog26 import checkpoint, compat
    from hog26.model import Policy
    src = next((compat.ROOT / "checkpoints").glob("*.pt"), None)
    if src is None:
        pytest.skip("no model here")
    c = torch.load(src, map_location="cpu", weights_only=False)
    for table, ok in ((compat.pins()["same_card_ids"][0], True), ("0000000000000000", False)):
        c["env"]["card_table_fnv1a64"] = table
        torch.save(c, tmp_path / "m.pt")
        if ok:
            assert isinstance(checkpoint.load(tmp_path / "m.pt", None)[0], Policy)
        else:
            with pytest.raises(compat.EngineMismatch):
                checkpoint.load(tmp_path / "m.pt", None)

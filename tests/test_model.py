"""The packed observation and the policy: valid probabilities, memory that matches step by step, no critic leak."""
import numpy as np
import pytest
import torch

from hog26 import env as E
from hog26 import model as M
from hog26.obs import Packer
from test_env import HOG, play


@pytest.fixture(scope="module")
def setup():
    torch.manual_seed(0)
    e = E.make()
    pack = Packer(e.env.obs_builder)
    seen = [pack(o["blue"]) for o, _ in play(e, E.Matchup(HOG, HOG), 1, limit=60)]
    o = {k: torch.as_tensor(np.stack([s[k] for s in seen]))[None] for k in seen[0]}
    return M.build(e).eval(), o


def test_probabilities_are_legal_and_sum_to_one(setup):
    net, o = setup
    logp, v, _ = net(o)
    mask = M.unpack_mask(o["mask"])
    assert torch.allclose(logp.exp().sum(-1), torch.ones(logp.shape[:2]), atol=1e-4)
    assert (logp[~mask] < -1e8).all() and torch.isfinite(logp[mask]).all() and torch.isfinite(v).all()


def test_memory_step_by_step_equals_the_whole_sequence(setup):
    net, o = setup
    whole, _, _ = net(o)
    h, out = None, []
    for t in range(o["scalars"].shape[1]):
        lp, _, h = net({k: x[:, t:t + 1] for k, x in o.items()}, h)
        out.append(lp)
    assert torch.allclose(whole.exp(), torch.cat(out, 1).exp(), atol=1e-4)


def test_the_policy_ignores_the_critic_only_inputs(setup):
    net, o = setup
    p = dict(o, critic_scalars=o["critic_scalars"] + 1, critic_cards=torch.zeros_like(o["critic_cards"]))
    (a, va, _), (b, vb, _) = net(o), net(p)
    assert torch.equal(a, b) and not torch.equal(va, vb)

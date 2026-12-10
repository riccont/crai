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


def test_the_quick_score_equals_the_full_one(setup):
    """Training scores only what was played; ``forward`` works out every action. Across a battle's start, too."""
    net, o = setup
    o = {k: x.numpy() for k, x in o.items()}
    rng, t = np.random.default_rng(0), o["scalars"].shape[1]
    legal = np.unpackbits(o["mask"][0], axis=1)[:, :M.N_ACTIONS]
    act = np.array([[rng.choice(np.flatnonzero(m)) if rng.random() < .7 else 0 for m in legal]])
    start = np.zeros((1, t), bool)
    start[0, [0, 23]] = True
    h = torch.randn(1, 1, net.hp["core"])
    assert (act > 0).sum() > 10
    with torch.no_grad():
        logp, v, _ = net(o, h, start)
        lp, c, *_ = net.score(*M.ready(o, start, act, np.ones_like(start), False), h, torch.device("cpu"))
    want = logp[0].gather(-1, torch.from_numpy(act[0])[:, None])[:, 0]
    assert torch.allclose(lp, want, atol=1e-4) and torch.allclose(c.value, v[0], atol=1e-5)


def test_a_players_choice_has_the_probability_it_reports(setup):
    from hog26.arena import Player
    net, o = setup
    obs = {k: x[0].numpy() for k, x in o.items()}                  # 60 positions, as 60 battles
    n = len(obs["scalars"])
    with torch.no_grad():
        logp, v, _ = net({k: x[:, None] for k, x in obs.items()})
    played = 0
    for seed in range(5):
        torch.manual_seed(seed)
        a, lp, val = Player(net, n, "cpu").act(obs, np.arange(n), np.ones(n, bool))
        assert np.allclose(lp, logp[np.arange(n), 0, a].numpy(), atol=1e-4) and np.allclose(val, v[:, 0].numpy(), atol=1e-5)
        played += (a > 0).sum()
    assert played > 20


def test_batches_made_ahead_keep_their_order_and_their_errors():
    def broken():
        yield from range(20)
        raise ValueError("bad file")
    got = []
    with pytest.raises(ValueError, match="bad file"):
        for x in M.ahead(broken()):
            got.append(x)
    assert got == list(range(20))

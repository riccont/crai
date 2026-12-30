"""The network against the files it comes from, on positions of real battles. It needs the models, the simulator and a GPU."""
import numpy as np
import pytest
import torch

from hog26.game import log_probs, open_masks, pool, simulator, start

ort = pytest.importorskip("onnxruntime")
if not torch.cuda.is_available():
    pytest.skip("no GPU", allow_module_level=True)


@pytest.fixture(scope="module")
def positions():
    decks, _ = pool()
    v, rng, o, m = simulator(20, 2), np.random.default_rng(0), [], []
    start(v, decks[:20], decks[-20:], range(20))
    for t in range(600):
        for i, s in np.ndindex(20, 2):
            v.actions[i, s] = rng.choice(np.flatnonzero(v.masks[i, s])) if rng.random() < .08 else 0
        v.step()
        if t % 30 == 29:
            k = rng.integers(2, size=4), rng.permutation(20)[:4]
            o.append(v.observations[k[1], k[0]].copy()), m.append(v.masks[k[1], k[0]].copy())
    v.close()
    o = np.concatenate(o)
    m = open_masks(o, np.concatenate(m))
    w = m[:, 1:].any(1)
    return o[w], m[w]


@pytest.fixture(scope="module")
def engine_and_players():
    from hog26.models import family
    return family()


@pytest.mark.parametrize("name", ["v2", "v3", "Ss"])
def test_the_same_answers_as_the_original_file(positions, engine_and_players, name):
    from hog26.models import SS, V2, V3
    (o, m), (engine, players) = positions, engine_and_players
    q = ort.InferenceSession(str({"v2": V2, "v3": V3, "Ss": SS}[name]), providers=["CPUExecutionProvider"])
    p = players[name]
    who = p.choose(o) if p.choose else np.zeros(len(o), int)
    for k, w in enumerate(p.weights):
        i = np.flatnonzero(who == k)
        if not len(i):
            continue
        engine.use(w, None)
        first, tile = engine(o[i], m[i])[:2]
        got = log_probs(torch.from_numpy(o[i, :4]).cuda(), first, tile, torch.from_numpy(m[i]).cuda(), 1., p.sharp)
        want = [np.concatenate(x) for x in zip(*[q.run(["first_logp", "tile_logp"], {"observations": o[j:j + 1], "masks": m[j:j + 1]}) for j in i])]
        off = np.abs(got[0].exp().cpu().numpy() - np.exp(want[0][:, 0]))
        assert np.quantile(off, .95) < .02                 # half precision, and v3's last rule for a defence that is left out
        assert np.abs(got[3].exp().cpu().numpy() - np.where(m[i, 1:2305].reshape(-1, 4, 576), np.exp(want[1]), 0)).max() < .05


def test_the_recorded_network_is_the_plain_one(positions, engine_and_players):
    (o, m), (engine, players) = positions, engine_and_players
    engine.use(players["v2"].weights[0], None)
    with torch.no_grad():
        plain = engine.net(torch.from_numpy(o[:32]).cuda(), torch.from_numpy(m[:32]).cuda())
    for k, (a, b) in enumerate(zip(engine(o[:32], m[:32]), plain)):
        a, b = a.exp().clamp(max=3), b.float().exp().clamp(max=3)
        assert (a - b).abs().max() < (.05 if k < 2 else .1)      # the first two choose the moves; the others are not used in play

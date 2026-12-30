"""CRYPtonite against its own file, along whole battles, with its memory. It needs the model, the simulator and a GPU."""
import numpy as np
import pytest
import torch

ort = pytest.importorskip("onnxruntime")
if not torch.cuda.is_available():
    pytest.skip("no GPU", allow_module_level=True)

from hog26.cryptonite import FILE, MEMORY, Cryptonite, choose  # noqa: E402
from hog26.game import pool, simulator, start  # noqa: E402

if not FILE.exists():
    pytest.skip("CRYPtonite is not here", allow_module_level=True)


@pytest.mark.parametrize("half", [False, True])
def test_the_same_answers_and_memory_as_its_file(half):
    decks, _ = pool()
    v, e, side = simulator(6, 2), np.arange(12) // 2, np.arange(12) % 2
    start(v, decks[:6], decks[6:12], range(6))
    file, net = ort.InferenceSession(str(FILE), providers=["CPUExecutionProvider"]), Cryptonite(half=half)
    theirs, ours = np.zeros((12, MEMORY), np.int32), torch.zeros(12, MEMORY, dtype=torch.int32, device="cuda")
    last, plays, far, same = np.zeros(12, np.int64), 0, [], []
    torch.manual_seed(0)
    for _ in range(90):
        o, m = v.observations[e, side].astype(np.int32), v.masks[e, side].astype(bool)
        first, tile, theirs = file.run(None, {"observations": o, "masks": m, "memory": theirs, "last_action": last})
        f, t = net(o, m, ours, torch.from_numpy(last).cuda())
        for a, b in ((first, f), (tile, t)):
            b = b.cpu().numpy()
            far.append(float(np.abs(np.exp(a) - np.exp(b)).sum(-1).mean() / 2))
        same.append(float((theirs == ours.cpu().numpy()).mean()))
        last = choose(f, t).cpu().numpy()
        assert m[np.arange(12), last].all()
        plays += int((last > 0).sum())
        v.actions[e, side] = last
        v.step()
    v.close()
    print("half" if half else "full", "probability that goes elsewhere", round(float(np.mean(far)), 6), "at most", round(max(far), 6), "memory the same", min(same), "plays", plays)
    assert plays > 10 and np.mean(far) < (.005 if half else .0005) and min(same) == 1

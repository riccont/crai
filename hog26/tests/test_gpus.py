"""Two programs that share a training learn the same as one. It needs a GPU, and one is enough for both."""
import os
import subprocess
import sys

import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip("no GPU", allow_module_level=True)

CODE = """
import torch
from hog26 import gpus
gpus.begin()
r = gpus.RANK
assert gpus.WORLD == 2 and gpus.total(r + 1, 10.)[0] == 3 and gpus.total(r + 1, how="MIN")[0] == 1 and gpus.gather([r]) == [0, 1]
torch.manual_seed(r)
a, b, c = (torch.nn.Parameter(torch.randn(3, device="cuda")) for _ in range(3))
gpus.same([a, b, c])
x = torch.tensor([1., 2., 3.], device="cuda")
((a * x).sum() * (r + 1) + (b.sum() if r else 0.)).backward()          # b only on the second, c on none
gpus.add_gradients([a, b, c])
assert torch.equal(a.grad, 3 * x) and torch.equal(b.grad, torch.ones_like(b)) and c.grad is None
assert len(set(gpus.gather([tuple(a.tolist())]))) == 1
gpus.end()
print("agreed")
"""


def test_two_programs_agree():
    env = dict(os.environ, MASTER_ADDR="127.0.0.1", MASTER_PORT="29517", WORLD_SIZE="2", LOCAL_RANK="0", USE_LIBUV="0")
    both = [subprocess.Popen([sys.executable, "-c", CODE], env=dict(env, RANK=str(r)), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) for r in range(2)]
    out = [p.communicate(timeout=100)[0] for p in both]
    assert all("agreed" in x for x in out), out

"""Checks that this computer has what the project needs, and that the published models load."""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> int:
    import torch

    from hog26.paths import PATHS
    missing = [f"CR_{n.upper()}: {p} does not exist" for n, p in PATHS.items() if not p.exists()]
    if missing:
        print(*missing, sep="\n")
        return 1
    print("Simulator, tables, Java and models: found")

    from hog26.mastermind import load
    models = json.loads((ROOT / "checkpoints/manifest.json").read_text(encoding="utf-8"))["models"]
    for m in models:
        file = ROOT / "checkpoints" / m["path"]
        if hashlib.sha256(file.read_bytes()).hexdigest() != m["sha256"]:
            print(f"Changed: {m['path']}")
            return 1
        load(file)
        print(f"Loads: {m['path']}")
    print(f"Ready: {len(models)} published models; PyTorch {torch.__version__}; CUDA {torch.cuda.is_available()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

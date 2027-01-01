"""Puts a run's best version in checkpoints/ and writes its size and SHA-256 in the manifest."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

FOLDER = Path(__file__).resolve().parents[1] / "checkpoints"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path, help="the run's folder, with best.pt and exams.json")
    p.add_argument("--to", default="2_6hog_expert/hog26-specialist-v0.3.pt")
    args = p.parse_args()
    data = torch.load(args.run / "best.pt", map_location="cpu", weights_only=True)
    assert set(data) == {"config", "state_dict"}, "best.pt does not have the form of Mastermind's file"
    number = json.loads((args.run / "exams.json").read_text())["best"]["round"]
    b = (args.run / "best.pt").read_bytes()
    (FOLDER / args.to).parent.mkdir(parents=True, exist_ok=True)
    (FOLDER / args.to).write_bytes(b)
    book = json.loads((FOLDER / "manifest.json").read_text(encoding="utf-8"))
    book["models"] = [m for m in book["models"] if m["path"] != args.to] + [{"path": args.to, "round": number, "sha256": hashlib.sha256(b).hexdigest(), "bytes": len(b)}]
    (FOLDER / "manifest.json").write_text(json.dumps(book, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"round {number} is now {args.to}")


if __name__ == "__main__":
    main()

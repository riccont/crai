"""Checks what git would publish: the models of the manifest and no others, no local settings, no game files."""
import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NEEDED = ("LICENSE", "NOTICE", "README.md", ".env.example", "hog26/data/decks.json", "hog26/data/hog26.json")


def main() -> int:
    out = subprocess.check_output(["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"], cwd=ROOT)
    names = sorted({n for n in out.decode().split("\0") if n and (ROOT / n).is_file()})
    models = {"checkpoints/" + m["path"]: m for m in json.loads((ROOT / "checkpoints/manifest.json").read_text(encoding="utf-8"))["models"]}
    wrong = [f"missing: {n}" for n in (*NEEDED, *models) if n not in names]
    for n in names:
        if n in models:
            b = (ROOT / n).read_bytes()
            if len(b) != models[n]["bytes"] or hashlib.sha256(b).hexdigest() != models[n]["sha256"]:
                wrong.append(f"not the model of the manifest: {n}")
        elif Path(n).suffix in {".pt", ".onnx", ".apk", ".so", ".csv"}:
            wrong.append(f"not to be published: {n}")
        elif Path(n).name.startswith(".env") and n != ".env.example":
            wrong.append(f"local settings: {n}")
    for line in (ROOT / ".env.example").read_text(encoding="utf-8").splitlines():
        if not line.startswith("#") and line.partition("=")[2].strip():
            wrong.append(f".env.example is not blank: {line}")
    print(*wrong, f"{len(names)} files, {len(wrong)} errors", sep="\n")
    return bool(wrong)


if __name__ == "__main__":
    raise SystemExit(main())

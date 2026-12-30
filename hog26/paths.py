"""Where the simulator and the downloaded models are on this computer: ``.env``, which stays out of git."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAMES = ("crforge", "tables", "java", "models", "mastermind")


def read(file: Path = ROOT / ".env") -> dict[str, Path]:
    lines = file.read_text(encoding="utf-8").splitlines() if file.exists() else []
    here = {k.strip(): v.strip() for k, _, v in (x.partition("=") for x in lines if not x.lstrip().startswith("#"))}
    found = {n: os.environ.get(f"CR_{n.upper()}") or here.get(f"CR_{n.upper()}") for n in NAMES}
    if missing := [f"CR_{n.upper()}" for n, v in found.items() if not v]:
        raise FileNotFoundError(f"{file} does not say where these are: {', '.join(missing)}. Copy .env.example and fill it in")
    return {n: (ROOT / v).resolve() for n, v in found.items()}


PATHS = read()

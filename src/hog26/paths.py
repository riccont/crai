"""Where the simulator and the downloaded models are on this computer: ``paths.toml``, which stays out of git."""
from __future__ import annotations

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def read(file: Path = ROOT / "paths.toml") -> dict[str, Path]:
    if not file.exists():
        raise FileNotFoundError(f"{file} is missing: copy paths.example.toml and write where things are")
    return {k: (ROOT / v).resolve() for k, v in tomllib.loads(file.read_text(encoding="utf-8")).items()}


PATHS = read()

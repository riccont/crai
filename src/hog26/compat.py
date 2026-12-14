"""The version adapter: the one place that knows which RoyaleSim / RoyaleGym this project runs on.

Every run calls ``check()`` first. It compares the installed packages with the pins in ``configs/engine.yaml`` and
stops with a clear message on any mismatch (RoyaleSim and RoyaleGym are upgraded together: see
``docs/UPGRADE_ENGINE.md``). ``engine_stamp()`` is what every checkpoint and eval report records, so a number is
always tied to the engine, the card table and its hash it was measured on.
"""
from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import asdict, dataclass
from importlib import metadata
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def here(path: str | Path) -> Path:
    """A path the data index stored, for this copy of the project: relative ones are under ROOT, and absolute ones made
    in a copy that has since moved are found again by their part inside the project."""
    p = Path(path)
    if not p.is_absolute():
        return ROOT / p
    if p.exists():
        return p
    parts = p.parts
    for k in range(len(parts) - 1, -1, -1):
        if parts[k] == ROOT.name:
            return ROOT.joinpath(*parts[k + 1:])
    return p


def stored(path: Path) -> str:
    """How the data index keeps a path: relative to ROOT when inside it, so the project can move."""
    try:
        return Path(path).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)
ENGINE_CONFIG = ROOT / "configs" / "engine.yaml"
PACKAGES = ("royalesim", "royalegym", "royalelearn", "royaleimitate")


class EngineMismatch(RuntimeError):
    """The installed engine is not the one this project is pinned to."""


def pins(path: Path = ENGINE_CONFIG) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def installed() -> dict[str, str | None]:
    out = {}
    for name in PACKAGES:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    return out


def check(path: Path = ENGINE_CONFIG) -> dict:
    """Fail fast if the installed packages are not the pinned ones; returns the pins."""
    cfg = pins(path)
    have = installed()
    wrong = [f"{name}: pinned {want}, installed {have.get(name) or 'none'}"
             for name, want in cfg["packages"].items() if have.get(name) != want]
    if wrong:
        raise EngineMismatch(
            "the installed engine is not the pinned one:\n  " + "\n  ".join(wrong)
            + "\nUpgrade RoyaleSim and RoyaleGym together and re-pin with the upgrade-engine procedure "
              "(docs/UPGRADE_ENGINE.md), or install the pinned versions:\n  pip install "
            + " ".join(f"{n}=={v}" for n, v in cfg["packages"].items()))
    return cfg


@dataclass(frozen=True)
class EngineStamp:
    """What a checkpoint or a report records about the engine it was made on."""
    packages: dict
    client: str
    card_table: str
    card_table_fnv1a64: str
    catalogue_sha256: str
    command_delay_ticks: tuple
    card_level: int
    tower_level: int

    def to_dict(self) -> dict:
        return asdict(self)


def engine_stamp(battle, client: str) -> EngineStamp:
    """The stamp of a live ``royalesim.Battle`` (made by ``hog26.engine``)."""
    catalogue = battle.catalogue_json()
    return EngineStamp(
        packages=installed(),
        client=client,
        card_table=battle.card_table(),
        card_table_fnv1a64=battle.card_table_fnv1a64(),
        catalogue_sha256=hashlib.sha256(catalogue.encode() if isinstance(catalogue, str) else catalogue).hexdigest(),
        command_delay_ticks=tuple(battle.command_delay_ticks()),
        card_level=int(battle.card_level()),
        tower_level=int(battle.tower_level()),
    )


def stamp_json(stamp: EngineStamp) -> str:
    return json.dumps(stamp.to_dict(), sort_keys=True)


def full_speed(helper: bool = False) -> None:
    """Windows 11 moves a process without a window to the slow cores. That costs training a quarter of its speed, so the
    process says it is not background work. A ``helper`` also lets the main process go first. No effect elsewhere."""
    if sys.platform != "win32":
        return
    import ctypes
    from ctypes import wintypes

    class Throttling(ctypes.Structure):
        _fields_ = [("version", wintypes.ULONG), ("control", wintypes.ULONG), ("state", wintypes.ULONG)]
    k = ctypes.WinDLL("kernel32")
    k.GetCurrentProcess.restype = wintypes.HANDLE
    k.SetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    x = Throttling(1, 1, 0)
    k.SetProcessInformation(k.GetCurrentProcess(), 4, ctypes.byref(x), ctypes.sizeof(x))
    if helper:
        k.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        k.SetPriorityClass(k.GetCurrentProcess(), 0x4000)          # below normal

"""Checkpoints: weights, the model's shape, and everything needed to know what they were trained on."""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import torch

from hog26 import compat
from hog26.catalog import model_file_name


def save(path_dir: Path, family: str, deck: str, round_: int, net, stamp: dict, info: dict, name: str | None = None) -> Path:
    """Written to a temporary file first, so a crash never leaves half a checkpoint."""
    path_dir.mkdir(parents=True, exist_ok=True)
    path = path_dir / (name or model_file_name(family, deck, round_))
    tmp = path.with_suffix(".tmp")
    torch.save({"model": net.state_dict(), "hp": net.hp, "env": stamp, "info": info, "round": round_}, tmp)
    tmp.replace(path)
    return path


def engine_info() -> dict:
    from hog26 import engine
    st = engine.make_battle(["Knight"]).stamp
    return asdict(st)


def load(path, env, device="cpu"):
    """Refuses a checkpoint made on another card table, whose card ids would mean other cards, unless configs/engine.yaml
    lists that table under ``same_card_ids``."""
    from hog26.model import Policy
    c = torch.load(path, map_location="cpu", weights_only=False)
    now = engine_info()
    same = {now["card_table_fnv1a64"], *compat.pins().get("same_card_ids", [])}
    if c["env"].get("card_table_fnv1a64") not in same:
        raise compat.EngineMismatch(f"{path} was trained on {c['env'].get('card_table')}, this engine runs "
                                    f"{now['card_table']}; see docs/UPGRADE_ENGINE.md")
    hp = dict(c["hp"])
    net = Policy(hp.pop("sizes"), c["model"]["stats"], hp.pop("n_units"), **hp)
    net.load_state_dict(c["model"])
    return net.to(device), c

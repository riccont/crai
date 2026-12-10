"""Data-driven card features: each card's stats from the pinned engine's card table, by the env's card ids.

The model sees a card as (these stats) + (a learned embedding). A card the engine adds later gets sensible stats on
day one and an embedding that fine-tuning learns; nothing in the model is keyed to a card name.
"""
from __future__ import annotations

import json
import math

import numpy as np
import royalesim

KINDS = ("troop", "building", "spell")


def _num(v, scale: float, log: bool = False) -> float:
    if v is None or isinstance(v, (dict, list, str)):
        return 0.0
    v = float(v)
    return math.log1p(max(v, 0.0)) / scale if log else v / scale


def _flag(v) -> float:
    return 0.0 if v in (None, False, 0, "", [], {}) else 1.0


def card_row(c: dict) -> list[float]:
    return [
        _num(c.get("elixir"), 10), *[float(c.get("kind") == k) for k in KINDS],
        _num(c.get("hitpoints"), 10, True), _num(c.get("damage"), 8, True), _num(c.get("hit_speed_ms"), 3000),
        _num(c.get("speed"), 120), _num(c.get("range_milli"), 12000), _num(c.get("sight_range_milli"), 12000),
        _flag(c.get("attacks_air")), _flag(c.get("attacks_ground")), _flag(c.get("target_only_buildings")),
        float(_num(c.get("flying_height"), 1) > 0), _num(c.get("count"), 15),
        _num(c.get("area_damage_radius_milli"), 5000), _num(c.get("deploy_time_ms"), 3000),
        _num(c.get("lifetime_ms"), 60000), _num(c.get("death_damage"), 8, True),
        _num(c.get("crown_tower_damage_percent"), 100), _num(c.get("shield_hitpoints"), 8, True),
        _flag(c.get("spawner")), _flag(c.get("charge")), _flag(c.get("dash")), _flag(c.get("jump")),
        _flag(c.get("kamikaze")), _num(c.get("collision_radius_milli"), 2000), _num(c.get("mass"), 20),
        float(c.get("rarity") == "Champion"), _flag(c.get("death_spawn")),
    ]


N_FEATURES = len(card_row({}))


def table(card_table: str) -> dict[str, dict]:
    """The embedded card table (e.g. ``cards-172612006-20261207.1``) by card name."""
    code = card_table.split("-")[1:3]
    attr = f"EMBEDDED_CARDS_{code[0]}_{code[1].split('.')[0]}_JSON"
    return {c["name"]: c for c in json.loads(getattr(royalesim, attr))["cards"]}


def card_matrix(ids: dict[str, int], card_table: str) -> np.ndarray:
    """[num_cards + 1, N_FEATURES]: row id = the env's card id; the last row is "no card" (zeros)."""
    t = table(card_table)
    m = np.zeros((len(ids) + 1, N_FEATURES), np.float32)
    for name, i in ids.items():
        if name in t:
            m[i] = card_row(t[name])
    return np.clip(m, -4, 4)

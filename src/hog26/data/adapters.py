"""One adapter per dataset schema, both into ``hog26.data.unified.Replay``.

- VanguardX101/IL_Replay, replay table ``royaleapi-replay-parquet.v1`` (payload ``royaleapi-battle-actions.v1``).
- A1A2CV3/IL_Replay_1115, replay table ``Clash-royale-replay-parquet.v1`` (payload ``royaleapi-battle-replay.v1``).

Unlike ``royaleimitate.from_replays`` (which plays every card in its base form), the forms are KEPT: a deck entry's
``-ev1`` suffix is the evolution, ``-hero`` the hero form. Card keys map to engine names through RoyaleImitate's
table (``replay_cards.json``, matched by key, never by display name). An adapter never guesses: a record it cannot
read is returned as a ``Reject`` with the reason, and the caller logs it.
"""
from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import royalesim
from royaleimitate.replays import CARD_NAMES

from hog26.data.unified import ABILITY, CARD, DeckEntry, Event, Replay

MILLITILE = royalesim.SUBTILE_PER_MILLITILE      # dataset units are 1/1000 tile; the engine's 18 per millitile
SIDES = {"team": 0, "opponent": 1}
FORM_SUFFIXES = {"-ev1": "evolution", "-hero": "hero"}
TOWER_TROOPS = {"tower-princess": None, "cannoneer": "Cannoneer", "dagger-duchess": "DaggerDuchess",
                "royal-chef": "ChefTower"}
TICKS_PER_SECOND = 20
#: Replay keys missing from RoyaleImitate's table, by the engine's internal names. Void, Rune Giant and Spirit Empress
#: were checked on decks where they are the only unmapped card: the recorded average elixir fits exactly one cost, 5, 4
#: and 6, the engine's (5,884 decks of 5,884). The Barbarian King (December 2026) is in neither dataset yet.
EXTRA_KEYS = {"minion-giant": "MinionGiant", "void": "DarkMagic", "rune-giant": "GiantBuffer",
              "spirit-empress": "MergeMaiden", "barbarian-king": "BarbarianKing"}
KEYS = {"minion-giant": "MinionGiant"}
KEYS = {**CARD_NAMES, **EXTRA_KEYS}


def champions(client: str | None = None) -> frozenset[str]:
    """The pinned card table's champions (their ability button is pressed like a hero's)."""
    import json as _json
    from hog26 import compat
    client = client or compat.pins()["client"]
    raw = royalesim.Battle(card_names=["Knight"], slot_of_k=[[0, 1, 2]] * 2,
                           calibration_overrides=royalesim.client_arms(client))
    code = raw.card_table().split("-")[1:3]                        # cards-172612006-20261207.1
    attr = f"EMBEDDED_CARDS_{code[0]}_{code[1].split('.')[0]}_JSON"
    table = _json.loads(getattr(royalesim, attr))
    return frozenset(c["name"] for c in table["cards"] if c.get("rarity") == "Champion")


CHAMPIONS = champions()


@dataclass(frozen=True)
class Reject:
    source: str
    tag: str
    reason: str


def card_and_form(key: str) -> tuple[str | None, str]:
    form = "base"
    for suffix, name in FORM_SUFFIXES.items():
        if key.endswith(suffix):
            key, form = key[: -len(suffix)], name
    return KEYS.get(key), form


def _deck(entries: list[dict]) -> list[DeckEntry] | str:
    deck = []
    for e in entries:
        name, form = card_and_form(e["card_key"])
        if name is None:
            return f"unknown card key {e['card_key']}"
        deck.append(DeckEntry(name, form, int(e.get("level") or 0)))
    if len(deck) != 8 or len({d.card for d in deck}) != 8:
        return "not an eight-card deck"
    return deck


def _ability_card(event: dict, deck: list[DeckEntry]) -> str:
    """The card whose ability was pressed: the dataset's candidate when it names exactly one of the deck's heroes and
    champions, else the deck's only one; "" when that is still ambiguous."""
    able = {d.card for d in deck if d.form == "hero" or d.card in CHAMPIONS}
    cands = {card_and_form(c)[0] for c in (event.get("ability_source_candidates") or [])} & able
    if len(cands) == 1:
        return cands.pop()
    return next(iter(able)) if len(able) == 1 else ""


def _events(payload: dict, decks: list[list[DeckEntry]]) -> list[Event] | str:
    out = []
    for e in sorted(payload["events"], key=lambda e: (e["replay_tick_20hz"], e["source_index"])):
        side = SIDES.get(e["side"])
        if side is None:
            return f"unknown side {e['side']}"
        tick = int(e["replay_tick_20hz"])
        if e["kind"] == "play_card":
            name, _ = card_and_form(e["card_key"] or "")
            if name not in {d.card for d in decks[side]}:
                return "play of a card not in the deck"
            c = (e.get("coordinates") or {}).get("native_world_units")
            if not c or not (e["coordinates"].get("inside_18x32_arena", True)):
                return "play without arena coordinates"
            out.append(Event(tick, side, CARD, name, int(c["x"]) * MILLITILE, int(c["y"]) * MILLITILE))
        elif e["kind"] == "activate_ability":
            out.append(Event(tick, side, ABILITY, _ability_card(e, decks[side])))
        else:
            return f"unknown event kind {e['kind']}"
    return out


def _tower(card: dict) -> tuple[str | None, int] | str:
    key = card.get("card_key")
    if key not in TOWER_TROOPS:
        return f"unknown tower troop {key}"
    return TOWER_TROOPS[key], int(card.get("level") or 0)


def _common(source: str, row: dict, payload: dict, hp_keys: tuple[str, str, str, str]) -> Replay | Reject:
    tag = row["replay_tag"]
    battle = payload["battle"]
    decks, towers, hps = [], [], []
    for side in SIDES:
        players = battle[side]["players"]
        if len(players) != 1:
            return Reject(source, tag, "not one player a side")
        p = players[0]
        deck = _deck(p["deck"])
        if isinstance(deck, str):
            return Reject(source, tag, deck)
        tower = _tower(p.get("tower_card") or {})
        if isinstance(tower, str):
            return Reject(source, tag, tower)
        hp = p.get(hp_keys[0]) or {}
        if any(k not in hp for k in hp_keys[1:]):
            return Reject(source, tag, "no final tower hitpoints")
        decks.append(deck)
        towers.append(tower)
        hps.append([int(hp[k] or 0) for k in hp_keys[1:]])
    events = _events(payload, decks)
    if isinstance(events, str):
        return Reject(source, tag, events)
    secs = ((payload.get("replay") or {}).get("duration") or {}).get("timeline_seconds")
    return Replay(source=source, tag=tag, mode=row.get("game_mode") or "", league=row.get("ranked_league") or "",
                  decks=decks, tower_troops=[t[0] for t in towers], tower_levels=[t[1] for t in towers],
                  crowns=[int(row["team_crowns"]), int(row["opponent_crowns"])], tower_hp=hps, events=events,
                  duration_ticks=None if secs is None else round(float(secs) * TICKS_PER_SECOND),
                  challenge_wins=row.get("challenge_wins_after"))


def il_replay(row: dict) -> Replay | Reject:
    """VanguardX101/IL_Replay, ``royaleapi-replay-parquet.v1``."""
    if row["schema_version"] != "royaleapi-replay-parquet.v1":
        return Reject("IL_Replay", row["replay_tag"], f"schema {row['schema_version']}")
    return _common("IL_Replay", row, json.loads(row["payload_json"]),
                   ("final_tower_hitpoints", "king", "princess_left", "princess_right"))


def il_replay_1115(row: dict) -> Replay | Reject:
    """A1A2CV3/IL_Replay_1115, ``Clash-royale-replay-parquet.v1``."""
    if row["schema_version"] != "Clash-royale-replay-parquet.v1":
        return Reject("IL_Replay_1115", row["replay_tag"], f"schema {row['schema_version']}")
    return _common("IL_Replay_1115", row, json.loads(row["payload_json"]),
                   ("source_final_tower_hp", "king", "princess0", "princess1"))


ADAPTERS = {"IL_Replay": il_replay, "IL_Replay_1115": il_replay_1115}
COLUMNS = ["schema_version", "replay_tag", "game_mode", "team_crowns", "opponent_crowns", "payload_json"]


def read(root: str | Path, dataset: str, limit_parts: int | None = None) -> Iterator[Replay | Reject]:
    """Every match of a dataset directory (``replays/*.parquet``), adapted."""
    import pyarrow.parquet as pq
    adapt = ADAPTERS[dataset]
    parts = sorted(Path(root).glob("replays/*.parquet"))[:limit_parts]
    for part in parts:
        f = pq.ParquetFile(part)
        cols = [c for c in COLUMNS + ["ranked_league", "challenge_wins_after"] if c in f.schema_arrow.names]
        for batch in f.iter_batches(columns=cols, batch_size=512):
            for row in batch.to_pylist():
                try:
                    yield adapt(row)
                except (KeyError, TypeError, ValueError) as err:          # a malformed record, never a crash
                    yield Reject(dataset, row.get("replay_tag", "?"), f"malformed: {type(err).__name__} {err}")

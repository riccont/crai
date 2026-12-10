"""Adapters (both schemas -> one format, forms kept), content hash, split, and re-simulation, on synthetic records."""
import json

from hog26.data import adapters, resim, select
from hog26.data.unified import ABILITY, CARD, Replay

HOG = ["hog-rider", "musketeer-hero", "ice-golem", "ice-spirit", "skeletons-ev1", "cannon-ev1", "fireball", "the-log"]


def _event(i, tick, side, key, x, y, schema):
    e = {"source_index": i, "replay_tick_20hz": tick, "side": side, "kind": "play_card", "card_key": key,
         "form_at_play": "unknown",
         "coordinates": {"native_world_units": {"x": x, "y": y}, "inside_18x32_arena": True}}
    if schema == "il":
        e["deck_card_key_candidates"] = [key]
    return e


def payload(schema: str, events=None, crowns=(0, 0)):
    hp_key, hp = ("final_tower_hitpoints", {"king": 7728, "princess_left": 4302, "princess_right": 4302}) \
        if schema == "il" else ("source_final_tower_hp", {"king": 7728, "princess0": 4302, "princess1": 4302})
    side = lambda c: {"crowns": c, "players": [{"deck": [{"card_key": k, "level": 16} for k in HOG],
                                                "tower_card": {"card_key": "tower-princess", "level": 16},
                                                hp_key: dict(hp)}]}
    return {"battle": {"team": side(crowns[0]), "opponent": side(crowns[1])},
            "events": events or [], "replay": {"duration": {"timeline_seconds": 200.0}}}


def row(schema: str, p: dict, crowns=(0, 0)):
    return {"schema_version": "royaleapi-replay-parquet.v1" if schema == "il" else "Clash-royale-replay-parquet.v1",
            "replay_tag": "t1", "game_mode": "Ranked", "team_crowns": crowns[0], "opponent_crowns": crowns[1],
            "payload_json": json.dumps(p), "ranked_league": "Ultimate Champion"}


def test_both_schemas_adapt_to_the_same_replay_with_forms():
    ev = [_event(0, 300, "team", "hog-rider", 3500, 17500, "il"), _event(1, 320, "opponent", "ice-golem", 9000, 20000, "il")]
    a = adapters.il_replay(row("il", payload("il", ev)))
    b = adapters.il_replay_1115(row("1115", payload("1115", ev)))
    assert isinstance(a, Replay) and isinstance(b, Replay)
    forms = {d.card: d.form for d in a.decks[0]}
    assert forms["Musketeer"] == "hero" and forms["Skeletons"] == forms["Cannon"] == "evolution"
    assert forms["HogRider"] == "base"
    assert a.events[0] == b.events[0] and a.events[0].x == 3500 * 18 and a.events[0].kind == CARD
    assert a.content_hash == b.content_hash                 # same battle, whatever the packaging
    assert Replay.from_json(a.to_json()).content_hash == a.content_hash


def test_unknown_cards_and_off_deck_plays_are_rejected_with_a_reason():
    p = payload("il")
    p["battle"]["team"]["players"][0]["deck"][0]["card_key"] = "no-such-card"
    r = adapters.il_replay(row("il", p))
    assert isinstance(r, adapters.Reject) and "no-such-card" in r.reason
    bad = adapters.il_replay(row("il", payload("il", [_event(0, 300, "team", "knight", 3500, 5000, "il")])))
    assert isinstance(bad, adapters.Reject) and "not in the deck" in bad.reason


def test_an_ability_press_resolves_to_the_decks_only_hero():
    ev = [{"source_index": 0, "replay_tick_20hz": 900, "side": "team", "kind": "activate_ability",
           "ability_source_candidates": []}]
    r = adapters.il_replay_1115(row("1115", payload("1115", ev)))
    assert r.events[0].kind == ABILITY and r.events[0].card == "Musketeer"


def test_split_keeps_a_tag_together_and_is_stable():
    s = {select.split_of(f"tag{i}", "salt", 0.1) for i in range(2000)}
    assert s == {"train", "eval"}
    assert select.split_of("abc", "salt", 0.1) == select.split_of("abc", "salt", 0.1)
    share = sum(select.split_of(f"tag{i}", "salt", 0.1) == "eval" for i in range(5000)) / 5000
    assert 0.08 < share < 0.12


def test_resimulation_executes_legal_plays_and_rejects_illegal_ones():
    # a Hog on the bridge lane and an Ice Golem on the opponent's own side: both legal
    ev = [_event(0, 300, "team", "hog-rider", 3500, 14500, "il"),
          _event(1, 330, "opponent", "ice-golem", 14500, 20500, "il")]
    rep = adapters.il_replay(row("il", payload("il", ev)))
    rep.duration_ticks = 400                                  # end the battle early: the check is the plays
    v = resim.resimulate(rep, end_lag=0)
    assert v.executed, v.reason
    # the same Ice Golem dropped deep on the enemy side is refused by the engine, and the replay with it
    ev[1] = _event(1, 330, "opponent", "ice-golem", 14500, 5000, "il")
    bad = adapters.il_replay(row("il", payload("il", ev)))
    bad.duration_ticks = 400
    v = resim.resimulate(bad, end_lag=0)
    assert not v.executed and "OUT_OF_TERRITORY" in v.reason


def test_void_rune_giant_spirit_empress_and_the_barbarian_king_map_to_engine_cards():
    names = {k: adapters.card_and_form(k)[0] for k in ("void", "rune-giant", "spirit-empress", "barbarian-king")}
    assert names == {"void": "DarkMagic", "rune-giant": "GiantBuffer", "spirit-empress": "MergeMaiden",
                     "barbarian-king": "BarbarianKing"}
    assert adapters.card_and_form("archer-queen-ev1") == ("ArcherQueen", "evolution")

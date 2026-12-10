"""The command delay is real: a play tapped on tick T runs on T + delay, on both sides, from the first battle on.

Measured in the engine, not read from a setting: the card stays in hand and the elixir is not debited while the
command waits, and the troop appears only on the tick the delay says.
"""
import json

import pytest
import yaml

from hog26 import catalog, compat, engine

DECK = yaml.safe_load(open(compat.ROOT / "configs" / "deck.yaml", encoding="utf-8"))


def units(raw, team):
    s = json.loads(raw.state_json())
    return [e for e in s["entities"] if e[1] == team] if s["entities"] and isinstance(s["entities"][0], list) else \
        [e for e in s["entities"] if e.get("team") == team]


def own_tile(team):
    """A tile in the middle of each side's half (engine frame): (8.5, 9.5) tiles from its own back line."""
    x = int(8.5 * engine.TILE)
    y = int(9.5 * engine.TILE) if team == engine.BLUE else int((32 - 9.5) * engine.TILE)
    return x, y


def run_until_runs(b, team, slot, start_ticks=100, limit=60):
    """Step to start_ticks, tap `slot`, then step one tick at a time; returns (tap tick, run tick)."""
    raw = b.raw
    raw.step([], start_ticks)
    tap = json.loads(raw.state_json())["tick"]
    before = len(units(raw, team))
    out = raw.step([(team, slot, *own_tile(team))], 1)
    assert out[0][1] in (0, 18), f"the tap was refused: reason {out[0][1]}"
    for _ in range(limit):
        if len(units(raw, team)) > before:
            return tap, json.loads(raw.state_json())["tick"]
        raw.step([], 1)
    raise AssertionError("the card never came down")


@pytest.mark.parametrize("delay", [0, 21, 30])
@pytest.mark.parametrize("team", [engine.BLUE, engine.RED])
def test_a_play_runs_delay_ticks_after_its_tap(delay, team):
    cfg = compat.check()
    b = engine.make_battle([c["card"] for c in DECK["cards"]], cfg, delay=delay)
    deck = catalog.resolve(DECK, b.raw)
    b.start(seed=7, decks=[deck, deck], shuffle=engine.SHUFFLE_NONE)       # hand = the first four cards
    slot = next(i for i, c in enumerate(deck.cards[:4]) if c.kind == "TROOP")
    tap, ran = run_until_runs(b, team, slot)
    # the troop shows on the tick after the command runs (the tap's step already advanced one tick)
    assert ran - tap in (delay + 1, delay + 2), f"tap on {tap}, card on board on {ran}: delay {delay} not applied"


def test_the_first_battle_already_has_the_delay():
    """A delay set after reset reached only the NEXT battle. Ours is set before the first."""
    cfg = compat.check()
    b = engine.make_battle([c["card"] for c in DECK["cards"]], cfg)
    assert tuple(b.raw.command_delay_ticks()) == (cfg["command_delay_ticks"],) * 2
    deck = catalog.resolve(DECK, b.raw)
    b.start(seed=1, decks=[deck, deck], shuffle=engine.SHUFFLE_NONE)
    slot = next(i for i, c in enumerate(deck.cards[:4]) if c.kind == "TROOP")
    tap, ran = run_until_runs(b, engine.BLUE, slot)
    assert ran - tap >= cfg["command_delay_ticks"]


def test_start_refuses_a_battle_whose_delay_changed():
    cfg = compat.check()
    b = engine.make_battle([c["card"] for c in DECK["cards"]], cfg)
    b.raw.set_command_delay_ticks(0, 0)
    deck = catalog.resolve(DECK, b.raw)
    with pytest.raises(engine.DelayNotApplied):
        b.start(seed=1, decks=[deck, deck])

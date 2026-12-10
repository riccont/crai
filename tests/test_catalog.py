"""The deck resolves from the live catalogue, forms included, and checkpoint names follow the scheme."""
import pytest
import yaml

from hog26 import catalog, compat, engine

DECK = yaml.safe_load(open(compat.ROOT / "configs" / "deck.yaml", encoding="utf-8"))


def battle():
    return engine.make_battle([c["card"] for c in DECK["cards"]], compat.check())


def test_engine_matches_the_pins():
    cfg = compat.check()
    assert compat.installed()["royalesim"] == cfg["packages"]["royalesim"]


def test_hog26_resolves_with_its_forms():
    b = battle()
    deck = catalog.resolve(DECK, b.raw)
    by_name = {c.name: c for c in deck.cards}
    assert by_name["Musketeer"].form == "hero"
    assert by_name["Skeletons"].form == by_name["Cannon"].form == "evolution"
    assert round(deck.avg_elixir, 1) == 2.6
    assert by_name["Cannon"].kind == "BUILDING" and by_name["Fireball"].kind == "SPELL"


def test_a_form_the_card_lacks_is_refused():
    b = battle()
    spec = {"name": "bad", "cards": [dict(c) for c in DECK["cards"]]}
    spec["cards"][0]["form"] = "hero"               # Hog Rider has no hero form
    with pytest.raises(catalog.DeckError):
        catalog.resolve(spec, b.raw)


def test_stamp_records_table_and_hash():
    st = battle().stamp
    assert st.card_table.startswith("cards-") and len(st.card_table_fnv1a64) == 16
    assert st.command_delay_ticks == (compat.pins()["command_delay_ticks"],) * 2


def test_model_names():
    assert catalog.model_file_name("A", "hog26", 0) == "A-hog26-v0.pt"
    assert catalog.model_file_name("B", "general", 275) == "B-general-v275.pt"
    with pytest.raises(ValueError):
        catalog.model_file_name("ab", "hog26", 1)

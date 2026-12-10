"""Validation by re-simulation: a replay is replayed in the pinned engine and kept only if the engine agrees with it.

How a match is replayed:
- Decks with their forms, each card at its own level, tower troops and tower levels from the record.
- The deal: the datasets do not say which four cards a player opened with, so each deck is dealt (unshuffled) in an
  order under which every card play was in hand (``royaleimitate.replays.deal_order``); none fits -> reject.
- Time: events are on the engine's clock (a play recorded on tick t is commanded on t - 1 at delay 0 and lands on t;
  shifting them makes the opening plays TOO_EARLY). The recorded END is not: it is a marker ``end_lag`` (91) ticks
  after the battle's last tick (regulation ends on replay tick 3691 in both datasets, the mode of every decided,
  non-3-crown match's length, and on engine tick 3600), so the engine runs to duration - 91. A play
  the engine refuses only for want of elixir is retried each tick for up to ``slack`` ticks (the replay's 20 Hz marker
  and the engine's elixir clock disagree by a tick or two); the slack used is recorded.
- An ability press goes to the side's button for that card; an unresolved press goes to the side's only button that
  is ready, if exactly one is.
- After the last event the battle runs to the replay's recorded end (or its own game over).

Checks (the spec: executed actions, crowns, final tower HP), reported as a tier (``Verdict.tier``):
- reject: an event the engine refused (with the reason), no deal fits, or the battle ended before the replay did;
- executed: every event ran, but the outcome diverged (an open-loop replay of a real match drifts: the datasets carry
  no seed, opening hand, king levels or continuous state);
- crowns: and the crowns agree;
- exact: and every tower's final HP is within a tolerance of the record (king, and the two princesses as a pair:
  the datasets' left/right is not stated in a frame).
The data config picks the tier each set needs. Nothing is fixed up silently.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import msgspec
import royalesim
from royaleimitate.replays import deal_order

from hog26 import compat
from hog26.catalog import FORMS
from hog26.data.unified import ABILITY, Replay

HAND = royalesim.HAND_SIZE
OK, NOT_ENOUGH_ELIXIR, CARD_PENDING = 0, 4, 18
REASONS = royalesim.DEPLOY_REASONS


class _Player(msgspec.Struct):
    hand: list[int]
    abilities: list[list]
    crowns: int
    tower_hp: list[int]


class _State(msgspec.Struct):
    """The few values of the engine's state read here: decoding only these is several times quicker."""
    tick: int
    game_over: bool
    players: list[_Player]


_decode = msgspec.json.Decoder(_State).decode


@dataclass
class Verdict:
    tag: str
    executed: bool                                          # every event ran in the engine, at its tick (+ slack)
    reason: str = ""                                        # why not executed, or how the outcome differs
    slack_ticks: list[int] = field(default_factory=list)   # per delayed play: ticks waited for elixir
    crowns: list[int] | None = None
    tower_hp: list[list[int]] | None = None
    hp_error: int | None = None                             # largest |engine - record| over the towers
    deal: list[list[str]] | None = None                     # the opening order used, per side
    end_tick: int | None = None
    crowns_match: bool = False

    def tier(self, hp_tolerance: int) -> str:
        """reject | executed (actions ran, outcome diverged) | crowns (and crowns agree) | exact (and tower HP)."""
        if not self.executed:
            return "reject"
        if not self.crowns_match:
            return "executed"
        return "exact" if self.hp_error is not None and self.hp_error <= hp_tolerance else "crowns"


def _hp_error(engine: list[list[int]], record: list[list[int]]) -> int:
    worst = 0
    for e, r in zip(engine, record):
        worst = max(worst, abs(e[0] - r[0]))
        a, b = sorted(e[1:3]), sorted(r[1:3])
        worst = max(worst, abs(a[0] - b[0]), abs(a[1] - b[1]))
    return worst


def resimulate(rep: Replay, cfg: dict | None = None, slack: int = 10, overrun: int = 40,
               end_lag: int = 91) -> Verdict:
    cfg = cfg or compat.check()
    v = Verdict(rep.tag, executed=False)
    plays = [[e.card for e in rep.events if e.side == s and e.kind != ABILITY] for s in (0, 1)]
    deal = []
    for s in (0, 1):
        order = deal_order([d.card for d in rep.decks[s]], plays[s])
        if order is None:
            v.reason = "no deal order fits the plays"
            return v
        deal.append(order)
    v.deal = deal
    names = list(dict.fromkeys(deal[0] + deal[1]))
    try:
        raw = royalesim.Battle(card_names=names, slot_of_k=[[0, 1, 2]] * 2,
                               calibration_overrides=royalesim.client_arms(cfg["client"]))
    except Exception as err:                                 # a card the engine refuses
        v.reason = f"engine refused the cards: {err}"
        return v
    raw.set_command_delay_ticks(0, 0)
    by_card = [{d.card: d for d in rep.decks[s]} for s in (0, 1)]
    try:
        raw.reset(1, [[names.index(c) for c in deal[s]] for s in (0, 1)], 0, 0, None, None, [],
                  forms=[[FORMS[by_card[s][c].form] for c in deal[s]] for s in (0, 1)],
                  levels=[[by_card[s][c].level for c in deal[s]] for s in (0, 1)],
                  tower_levels=list(rep.tower_levels), tower_troops=list(rep.tower_troops))
    except Exception as err:
        v.reason = f"engine refused the setup: {err}"
        return v

    def state() -> _State:
        return _decode(raw.state_json())

    now = 0
    for ev in rep.events:
        target = max(ev.tick - 1, now)
        if target > now:
            raw.step([], target - now)
            now = target
        s = state()
        if s.game_over:
            v.reason = f"battle over at {s.tick} before an event on {ev.tick}"
            return v
        if ev.kind == ABILITY:
            rows = s.players[ev.side].abilities
            ks = [k for k, r in enumerate(rows) if ev.card and r[3] == names.index(ev.card)] if ev.card else \
                [k for k, r in enumerate(rows) if r[0] and not r[1]]
            if len(ks) != 1:
                v.reason = "ability press with no single button"
                return v
            cmd = (ev.side, HAND + ks[0], 0, 0)
        else:
            hand = s.players[ev.side].hand
            cid = names.index(ev.card)
            if cid not in hand:
                v.reason = "card not in hand"          # cannot happen under the deal order, checked anyway
                return v
            cmd = (ev.side, hand.index(cid), ev.x, ev.y)
        waited = 0
        while True:
            out = raw.step([cmd], 1)
            now += 1
            reason = out[0][1]
            if reason == OK:
                break
            if reason in (NOT_ENOUGH_ELIXIR, royalesim.DEPLOY_REASONS.index("ABILITY_NOT_READY")) and waited < slack:
                waited += 1
                continue
            v.reason = f"{ev.kind} {ev.card} refused: {REASONS[reason] if 0 <= reason < len(REASONS) else reason}"
            return v
        if waited:
            v.slack_ticks.append(waited)
    v.executed = True
    end = rep.duration_ticks - end_lag if rep.duration_ticks is not None else now
    s = state()
    while not s.game_over and now < end + overrun:
        step = max(1, min(end - now, 600)) if now < end else 1
        raw.step([], step)
        now += step
        s = state()
    v.end_tick = s.tick
    v.crowns = [p.crowns for p in s.players]
    v.tower_hp = [list(p.tower_hp) for p in s.players]
    # the record's HP is "own towers"; the engine's tower_hp is each side's own too
    v.hp_error = _hp_error(v.tower_hp, rep.tower_hp)
    v.crowns_match = v.crowns == list(rep.crowns)
    if not v.crowns_match:
        v.reason = f"crowns {v.crowns} != recorded {rep.crowns}"
    return v

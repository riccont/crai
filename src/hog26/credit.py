"""Credit for each card play: what that play did, paid on the decision that made it.

A battle's reward arrives late and mixed: a Cannon's worth is known when a Hog Rider walks into it seconds later, a
Fireball's when what it hit dies. Paid when it happens, it lands on whatever the policy is doing then, mostly waiting.
This module follows each play of one seat and reports, as they happen, what it gained and lost, tagged with the decision
that made the play, so the league can write it there.

A play gains the elixir of enemy units it helps kill and a share of the tower damage it helps deal, and loses the elixir
of its own units that die and, for a spell, the elixir it cost. Who helped is read from the engine: the units of a play
that were attacking the enemy that died (``target_uid``), the unit the enemy was attacking (a tank, or a building that
pulled it), and the spells of the seat that landed near it moments before.
A kill or a tower hit with several helpers is split equally between their plays. Units a play makes later (a hut's, an
Evo Skeletons' new skeletons) belong to the live play of the same card nearest to them.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from royalegym.protocol import EntityKind

from hog26.engine import TILE
from hog26.env import ElixirTrade

TOWERS = (EntityKind.KING_TOWER, EntityKind.PRINCESS_TOWER)
CLAIM_TICKS = 100           # a play's units appear within this many ticks of the tap (the command delay is 21)
SPELL_TICKS = 80            # a spell's kills and tower damage are its own for this long after the tap
SPELL_REACH = 3.5 * TILE    # from where it was aimed
NEAR = 2.5 * TILE           # a unit made later joins a live play of its card this close


@dataclass(eq=False)
class Play:
    k: int                  # the decision that made it
    card: int
    x: int
    y: int
    tick: int
    spell: bool
    units: set = field(default_factory=set)


class PlayCredit:
    """One per battle seat. ``see`` takes each step's states and returns [(decision, value)] for the plays it touched."""

    def __init__(self, engine, elixir: float, tower: float):
        self.trade = ElixirTrade(scale=1.0)
        self.trade.bind(engine)
        self.w_elixir, self.w_tower = elixir, tower
        self.reset(0)

    def reset(self, team: int) -> None:
        self.team, self.plays, self.owner = team, [], {}

    def _dist(self, a, b) -> float:
        return ((a.x - b.x) ** 2 + (a.y - b.y) ** 2) ** 0.5

    def see(self, k: int, prev, state, results) -> list[tuple[int, float]]:
        me, out = self.team, {}

        def pay(play: Play, v: float) -> None:
            out[play.k] = out.get(play.k, 0.0) + v

        for r in results:                                      # new plays: a spell is paid for at the tap
            if r.team != me or r.status != 0 or r.hand_slot >= 4:
                continue
            spell = r.card_id in self.trade.cast
            p = Play(k, r.card_id, r.x, r.y, prev.tick, spell)
            self.plays.append(p)
            if spell:
                pay(p, -self.w_elixir * float(self.trade._paid(prev, r, self.trade.cast[r.card_id])))
        now = state.tick
        self.plays = [p for p in self.plays if p.units or now - p.tick <= max(CLAIM_TICKS, SPELL_TICKS)]
        before = {e.uid for e in prev.entities}
        pos = {e.uid: e for e in state.entities}
        for e in state.entities:                               # units that appeared: whose play made them
            if e.team != me or e.uid in before or e.kind in TOWERS or e.uid in self.owner:
                continue
            same = [p for p in self.plays if p.card == e.card_id and not p.spell]
            fresh = [p for p in same if now - p.tick <= CLAIM_TICKS]
            if fresh:
                p = fresh[0]
            else:                                              # made later by a live play of its card, close by
                near = [(self._dist(e, pos[u]), p) for p in same for u in p.units if u in pos]
                best = min(near, key=lambda t: t[0], default=None)
                p = best[1] if best and best[0] <= NEAR else None
            if p is not None:
                p.units.add(e.uid)
                self.owner[e.uid] = p
        alive = {e.uid for e in state.entities}
        spells = [p for p in self.plays if p.spell and now - p.tick <= SPELL_TICKS]

        def helpers(target) -> list:
            """The plays whose units attacked ``target``, or that it was attacking (a tank, a building that pulled it), and
            the spells that landed by it."""
            hit = {id(self.owner[e.uid]): self.owner[e.uid] for e in prev.entities
                   if e.team == me and e.uid in self.owner and e.target_uid == target.uid}
            if target.target_uid in self.owner:
                hit[id(self.owner[target.target_uid])] = self.owner[target.target_uid]
            for p in spells:
                if (p.x - target.x) ** 2 + (p.y - target.y) ** 2 <= SPELL_REACH ** 2:
                    hit[id(p)] = p
            return list(hit.values())

        for e in prev.entities:
            if e.kind in TOWERS:
                continue
            if e.uid not in alive:
                v = float(self.trade.unit_value(e))
                if e.team == me:
                    p = self.owner.pop(e.uid, None)
                    if p is not None:
                        p.units.discard(e.uid)
                        pay(p, -self.w_elixir * v)
                elif v:
                    who = helpers(e)
                    for p in who:
                        pay(p, self.w_elixir * v / len(who))
        now_hp = {e.uid: e.hp for e in state.entities if e.kind in TOWERS}
        for e in prev.entities:                                # tower damage the seat's plays dealt
            if e.kind not in TOWERS or e.team == me:
                continue
            lost = e.hp - now_hp.get(e.uid, 0)
            if lost > 0:
                who = helpers(e)
                for p in who:
                    pay(p, self.w_tower * lost / e.max_hp / len(who))
        return [(kk, v) for kk, v in out.items() if v]

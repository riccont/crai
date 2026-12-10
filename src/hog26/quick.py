"""The same inputs as ``hog26.obs``, made several times faster: for the arena and for building training files.

``hog26.obs`` is the definition: one decision at a time, through RoyaleGym's tables. Here each decision only leaves plain
Python values (``Raw``), and ``Bulk`` turns hundreds of them into arrays at once. Legal placements are remembered: they depend
on the buildings, the towers and the card, which rarely change from one decision to the next.

tests/test_quick.py plays whole battles both ways and compares every array bit by bit. A change in ``hog26.obs`` needs the
same change here, and that test says so.
"""
from __future__ import annotations

import math
from array import array

import numpy as np
from royalegym import TileActionParser
from royalegym.obs import (COOLDOWN_SCALE, HP_SCALE, LEAK_SCALE, MOTION_BIT, PLAY_GAP_TICKS, PLAYS_SCALE,
                           STATUS_BIT_NAMES, VELOCITY_CLIP_MILLI, VELOCITY_TICKS, WAIT_TICKS_SCALE, WAITING_PLAYS)
from royalegym.protocol import STATUS_GROUNDED, DeployCommand, DeployStatus, EntityKind, Placement, SpellMotion

from hog26.obs import (ENTITY_COLUMNS, MAX_DECK, MAX_EVENTS, MAX_SHOTS, MAX_WAITING, TOWER_TROOPS, FullObs, Packer,
                       arrival)

#: The columns of a unit row: the whitelist, then attacking, ability busy and age.
UNIT_SIZE = len(ENTITY_COLUMNS) + 3
STATUS_SHIFT = tuple(STATUS_BIT_NAMES.index(c[7:]) for c in ENTITY_COLUMNS if c.startswith("status_"))
UNIT_LOW = np.array([-1 if c in ("dx", "dy", "facing_x", "facing_y") else 0 for c in ENTITY_COLUMNS] + [0] * 3, np.float32)
TROOP, FUSE, HAND = int(EntityKind.TROOP), int(SpellMotion.FUSE), 4
TOWERS = (int(EntityKind.KING_TOWER), int(EntityKind.PRINCESS_TOWER))
NEVER = 2 ** 40                                  # a play that has not happened: after any tick, so its time is cut to 0
REMEMBERED = 4096                                # boards; then the memory starts over
#: RoyaleGym's vector as this file writes it: the order of the per-slot, per-card and single values. Checked when it starts.
SLOTS = ("own_hand_cards", "own_next_card", "own_cycle_6_8", "own_last_card", "own_button_cards", "enemy_queue_5_8")
CARDS = ("own_deck", "enemy_cards_seen", "enemy_possible_hand", "own_deck_all", "own_deck_evo", "own_deck_hero",
         "own_evo_progress", "own_evo_next", "own_button", "own_button_available", "own_button_spent", "own_button_cooldown",
         "enemy_seen_evolved", "enemy_seen_hero", "enemy_evo_progress", "enemy_evo_next", "enemy_button_spent",
         "enemy_button_cooldown", "enemy_card_cycle")
SINGLE = ("own_elixir", "enemy_elixir", "own_hand_cost", "own_hand_affordable", "own_hand_pending", "own_pending_cost",
          "own_ticks_since_play", "own_elixir_leaked", "enemy_plays", "own_tower_hp", "enemy_tower_hp", "crowns",
          "king_active", "clock", "elixir_rate", "own_hand_evolved", "own_next_evolved", "own_hand_evo_progress",
          "own_hand_evo", "own_hand_hero", "own_next_form", "own_button_available_by_index", "own_button_spent_by_index",
          "own_button_cooldown_by_index", "own_button_pending", "own_waiting_plays")


class Masks(TileActionParser):
    """RoyaleGym's action mask, remembered. ``idle`` teams get an empty mask; ask ``legal`` when one is needed."""

    def __init__(self) -> None:
        super().__init__(ability_buttons=True)
        self.idle: frozenset[int] = frozenset()

    def bind(self, engine) -> None:
        super().bind(engine)
        self._forget()
        self._at: tuple = (None, 0)
        self.nothing = np.zeros(self.n_actions, np.int8)
        self.nothing[0] = 1
        self.nothing.flags.writeable = False
        self.last = [(None, None), (None, None)]                   # the mask each team got, and its bits
        self._no_bits = np.packbits(self.nothing.astype(bool))

    def _forget(self) -> None:
        self._boards: dict = {}
        self._slots: dict = {}
        self._whole: dict = {}

    def _board(self, state) -> int:
        """A number for everything a placement depends on but the card: bodies, towers standing, bottles."""
        if self._at[0] is not state:
            key = (tuple([(e.x, e.y, e.radius, e.kind, e.team, e.hp > 0, e.footprint or ()) for e in state.entities
                          if e.kind != TROOP]),
                   tuple([h > 0 for p in state.players for h in p.tower_hp]),
                   tuple([(s.team, s.x, s.y, s.delay_ticks > 0) for s in state.spells if s.motion == FUSE]))
            if len(self._boards) >= REMEMBERED:
                self._forget()
            self._at = (state, self._boards.setdefault(key, len(self._boards)))
        return self._at[1]

    def _slot(self, state, team: int, slot: int, card_id: int, board: int) -> np.ndarray:
        key = (team, card_id, board)
        got = self._slots.get(key)
        if got is None:
            card = self.cards[card_id]
            grid = self.oracle.point_grid(state, team, card, self.pitch_div)
            if team == 1:
                grid = grid[::-1, ::-1]
            if self._engine is not None and self.oracle._building_like(card):
                grid = self.buildable(state, team, card, grid)
            if self._judge is not None and self.oracle._moved_off_own_tower(card):
                grid = self.moved_taps_that_land(state, team, slot, card, grid)
            got = self._slots[key] = grid.reshape(-1).astype(np.int8)
        return got

    def action_mask(self, state, team: int) -> np.ndarray:
        if team in self.idle:
            self.last[team] = (self.nothing, self._no_bits)
            return self.nothing
        return self.legal(state, team)

    def legal(self, state, team: int) -> np.ndarray:
        rules = self.oracle.rules
        if state.game_over or state.tick < rules.deploy_lockout_ticks or rules.plays_stopped(state):
            self.last[team] = (self.nothing, self._no_bits)
            return self.nothing
        me = state.players[team]
        bar = me.elixir_milli - 1000 * me.pending_cost
        waiting = {(r[0], r[1]) for r in me.pending}
        buttons = []
        for k, (available, spent, cost, *_) in enumerate(me.abilities[: self.n_buttons]):
            ok = available and not spent and bar >= cost * 1000 and (1, HAND + k) not in waiting
            buttons.append(bool(ok) and (self._button_judge is None or self._button_judge(
                DeployCommand(team, HAND + k, 0, 0)) == DeployStatus.OK))
        hand = []
        for slot, c in enumerate(me.hand):
            cost = -1 if c < 0 else me.hand_costs[slot]
            if cost < 0 or bar < cost * 1000 or (0, c) in waiting:
                hand.append(-1)
            elif self.cards[c].placement == Placement.MIRROR:
                hand.append(me.mirror_target)                      # placed as the card it copies; -1 when there is none
            else:
                hand.append(c)
        board = self._board(state)
        key = (team, board, *hand, *buttons)
        got = self._whole.get(key)
        if got is None:
            mask, per = self.nothing.copy(), self.nx * self.ny
            for slot, c in enumerate(hand):
                if c >= 0:
                    mask[1 + slot * per:1 + (slot + 1) * per] = self._slot(state, team, slot, c, board)
            mask[self.n_tile_actions:self.n_tile_actions + len(buttons)] = buttons
            mask.flags.writeable = False
            if len(self._whole) >= REMEMBERED:
                self._whole.clear()
            got = self._whole[key] = (mask, np.packbits(mask.astype(bool)))
        self.last[team] = got
        return got[0]


class Raw:
    """One decision as plain values, row after row. ``packed`` instead: the arrays, where the slow way was needed.
    ``event`` and ``deck`` are shared by the decisions between two changes; only the time since each play moves, and it is
    worked out at the end from ``now`` and the ticks in ``event_tick`` and ``deck_tick``."""
    __slots__ = ("unit", "unit_ids", "spell", "spell_card", "shot", "shot_card", "event", "event_card", "event_tick", "now", "waiting",
                 "waiting_card", "foe", "foe_card", "deck", "deck_card", "deck_tick", "slots", "scalars", "towers", "critic_cards",
                 "critic_scalars", "mask", "packed")


class QuickObs(FullObs):
    """Its observations are ``{"action_mask": ..., "raw": Raw}``: for ``Bulk``."""

    def bind(self, engine, action_parser=None) -> None:
        super().bind(engine, action_parser)
        n, want = self.num_cards, (*SLOTS, *CARDS, *SINGLE)
        layout = self.vector_layout() if callable(self.vector_layout) else self.vector_layout
        kinds = {k: SLOTS if size % (n + 1) == 0 else CARDS if size % n == 0 else SINGLE for k, size, *_ in layout}
        for group in (SLOTS, CARDS, SINGLE):
            if tuple(k for k in kinds if kinds[k] is group) != group:
                raise RuntimeError("RoyaleGym's vector changed; see docs/UPGRADE_ENGINE.md")
        assert len(kinds) == len(want)
        self.masks: Masks = action_parser
        self.packer = Packer(self)

    def _clear(self) -> None:
        super()._clear()
        self._events: list = [(None,), (None,)]                    # per team: what it was made from, then the rows
        self._deck: list = [(None,), (None,)]
        self._hand: list = [(None,), (None,)]
        self._towers: dict = {}

    def mask_only(self, action_mask) -> dict:
        return {"action_mask": action_mask}

    def build(self, state, team, action_mask) -> dict:
        mask, bits = self.masks.last[team]
        assert mask is action_mask
        raw = Raw()
        raw.mask, raw.packed, raw.now = bits, None, state.tick
        units = self._sorted(state, team)
        if units is None:                                          # two units equal in all the first columns: the plain way
            raw.packed = self.packer(super().build(state, team, action_mask))
            return {"action_mask": action_mask, "raw": raw}
        self._remember(state, team)
        self._note_plays(state)
        self._unit_rows(state, team, units, raw)
        self._spells(state, team, raw)
        self._plays(state, team, raw)
        self._cards(state, team, raw)
        return {"action_mask": action_mask, "raw": raw}

    def _sorted(self, state, team):
        """The units in RoyaleGym's row order, or None when two rows tie on what is compared here."""
        rows, n = [], self.num_cards
        if team:
            w, h = self.arena.width, self.arena.height
            for e in state.entities:
                rows.append((e.team != 1, h - e.y, w - e.x, e.kind, e.card_id if e.card_id >= 0 else n, e.hp, e.max_hp,
                             e.radius, e.uid, e))
        else:
            for e in state.entities:
                rows.append((e.team != 0, e.y, e.x, e.kind, e.card_id if e.card_id >= 0 else n, e.hp, e.max_hp, e.radius,
                             e.uid, e))
        rows.sort()
        last = (None, None)
        for r in rows:
            if r[2] == last[1] and r[1] == last[0]:
                return None if self._tied(rows) else rows
            last = (r[1], r[2])
        return rows

    @staticmethod
    def _tied(rows) -> bool:
        return any(p[:8] == q[:8] for p, q in zip(rows, rows[1:]))

    def _remember(self, state, team) -> None:
        memory, given = self.memory[team], {}
        if self.presses is not None:
            given["presses"] = self.presses
        if self.runs is not None:
            given["runs"] = self.runs
        memory.observe(state, team, **given)
        self.enemy_forms[team].see(state, team, memory)

    def _unit_rows(self, state, team, rows, raw) -> None:
        track, a = self._tracks[team], self.arena
        w, h = a.width, a.height
        if track.tick >= 0 and state.tick > track.tick:            # UnitTrack.see
            track.prev_tick, track.prev = track.tick, track.at
        elif track.tick < 0 or state.tick < track.tick:
            track.prev_tick, track.prev = -1, {}
        track.tick = now = state.tick
        # In the engine's order: it can give two living units one uid, and then RoyaleGym's track holds the last of them.
        at = track.at = {e.uid: (w - e.x, h - e.y) if team else (e.x, e.y) for e in state.entities if e.kind not in TOWERS}
        gap = now - track.prev_tick
        prev = track.prev if gap > 0 and track.prev_tick >= 0 else {}
        den, sub, born, said = gap * a.subtile, a.subtile, self._born, self.grounded_said
        s0, s1, s2, s3 = STATUS_SHIFT
        out, ids = raw.unit, raw.unit_ids = [], []
        self.entities_dropped[team] = max(0, len(rows) - self.max_entities)
        for enemy, y, x, kind, card, hp, max_hp, radius, uid, e in rows[: self.max_entities]:
            seen, dx, dy = 0, 0.0, 0.0
            then = prev.get(uid)
            if then is not None and uid in at:
                seen, here = 1, at[uid]
                if then[0] != here[0]:
                    num = (here[0] - then[0]) * VELOCITY_TICKS * 1000
                    m = min((2 * abs(num) + den) // (2 * den), VELOCITY_CLIP_MILLI)
                    dx = (m if num > 0 else -m) / VELOCITY_CLIP_MILLI
                if then[1] != here[1]:
                    num = (here[1] - then[1]) * VELOCITY_TICKS * 1000
                    m = min((2 * abs(num) + den) // (2 * den), VELOCITY_CLIP_MILLI)
                    dy = (m if num > 0 else -m) / VELOCITY_CLIP_MILLI
            fx, fy = e.facing
            norm = math.hypot(fx, fy)
            if norm > 0:
                fx, fy = (-fx / norm, -fy / norm) if team else (fx / norm, fy / norm)
            bits, deploy = e.status_flags, e.deploy_ticks
            out += (1, not enemy, enemy, kind == 0, kind == 1, kind == 2, kind == 3, x / w, y / h,
                    hp / (max_hp if max_hp > 1 else 1), hp / HP_SCALE, radius / sub,
                    e.flying and not (said and bits >= 0 and bits & STATUS_GROUNDED), deploy > 0, deploy / 100.0, seen, dx, dy,
                    math.log1p(max_hp if max_hp > 0 else 0) / 16.0, bits >> s0 & 1, bits >> s1 & 1, bits >> s2 & 1,
                    bits >> s3 & 1, fx, fy, e.jumping, e.attack_phase in (1, 2), e.ability_ticks > 0, (now - born[uid]) / 600)
            ids += (card, e.unit_type + 1, e.level if e.level > 0 else 0)

    def _spells(self, state, team, raw) -> None:
        a, n, early = self.arena, self.num_cards, self.early[team]
        w, h = a.width, a.height
        out, cards = raw.spell, raw.spell_card = [], []
        if state.spells:
            rows = []
            for s in state.spells:
                x, y, ax, ay = (w - s.x, h - s.y, w - s.aim_x, h - s.aim_y) if team else (s.x, s.y, s.aim_x, s.aim_y)
                rows.append((s.team != team, y, x, s.motion, s.card_id, s.delay_ticks, s.travelled, s.length, s.hits, ay, ax))
            rows.sort()
            self.spells_dropped[team] = max(0, len(rows) - self.max_spells)
            for enemy, y, x, motion, card, delay, trav, length, _, ay, ax in rows[: self.max_spells]:
                bit = MOTION_BIT[motion]
                out += (1, not enemy, enemy, bit == 0, bit == 1, bit == 2, bit == 3, x / w, y / h, 0 if enemy else ax / w,
                        0 if enemy else ay / h, delay / 100.0, trav / length if length > 0 else 0.0,
                        ax / w if enemy and early else 0, ay / h if enemy and early else 0)
                cards.append(card if 0 <= card < n else n)
        else:
            self.spells_dropped[team] = 0
        out, cards = raw.shot, raw.shot_card = [], []
        if state.projectiles:
            rows = []
            for p in state.projectiles:
                x, y, tx, ty = (w - p.x, h - p.y, w - p.aim_x, h - p.aim_y) if team else (p.x, p.y, p.aim_x, p.aim_y)
                d = max(1.0, float(np.hypot(tx - x, ty - y)))
                rows.append((int(p.team != team), y, x, n if p.firer_card_id < 0 else p.firer_card_id, (tx - x) / d,
                             (ty - y) / d, p.splash))
            rows.sort()
            for enemy, y, x, card, dx, dy, splash in rows[:MAX_SHOTS]:
                out += (1, 1 - enemy, enemy, x / w, y / h, dx, dy, splash / a.subtile / 4)
                cards.append(card)

    def _plays(self, state, team, raw) -> None:
        a, n, now = self.arena, self.num_cards, state.tick
        w, h = a.width, a.height
        if self._events[team][0] != self.noted:
            out, cards, ticks = [], [], []
            for tick, who, card, x, y, ability, evolved, hero in reversed(self.plays):
                px, py = (0, 0) if ability else (w - x, h - y) if team else (x, y)
                out += (1, who == team, px / w, py / h, 0, ability, evolved, hero)
                cards.append(card if card >= 0 else n)
                ticks.append(tick)
            self._events[team] = (self.noted, out, cards, ticks)
        _, raw.event, raw.event_card, raw.event_tick = self._events[team]
        me, foe = state.players[team], state.players[1 - team]
        out, cards = raw.waiting, raw.waiting_card = [], []
        for kind, what, x, y, left, cost in me.pending[:MAX_WAITING]:
            px, py = (0, 0) if kind else (w - x, h - y) if team else (x, y)
            out += (1, kind, px / w, py / h, left / 32, cost / 10)
            cards.append(me.abilities[what - 4][3] if kind else what)
        out, cards = raw.foe, raw.foe_card = [], []
        for kind, what, x, y, left, cost in foe.pending if self.early[team] else ():
            if len(cards) == MAX_WAITING or self.command_delay[1 - team] - left < arrival(now + left, what):
                continue
            px, py = (0, 0) if kind else (w - x, h - y) if team else (x, y)
            out += (1, kind, px / w, py / h, left / 32, cost / 10)
            cards.append(foe.abilities[what - 4][3] if kind else what)

    def _cards(self, state, team, raw) -> None:
        """What RoyaleGym's vector holds: ``build_vector`` and the functions it calls, value by value."""
        n, now, memory, mana = self.num_cards, state.tick, self.memory[team], self.max_mana
        me, foe = state.players[team], state.players[1 - team]
        hand, nxt, plays = me.hand, me.next_card, [r for r in me.pending if r[0] == 0]
        held, waiting = sum([r[5] for r in me.pending]), {r[1] for r in plays}
        queue, cycle = memory.enemy_queue(), memory.own_cycle[1:4]
        made_from = (hand, nxt, cycle, memory.own_last_card, queue, me.abilities, me.evo)
        if self._hand[team][0] != made_from:
            self._hand[team] = (made_from, *self._hand_parts(me, *made_from))
        _, raw.slots, evolved, pressable, form, evo = self._hand[team]
        bar = me.elixir_milli - 1000 * held
        cost, afford, flags = [], [], [c >= 0 and c in waiting for c in hand]
        for c, price, wait in zip(hand, me.hand_costs, flags):
            cost.append(0 if c < 0 else (price if price >= 0 else self.cards[c].elixir) / mana)
            afford.append(c >= 0 and price >= 0 and bar >= price * 1000 and not wait)
        regular, extra = state.regular_ticks, state.overtime_ticks
        rate = state.elixir_rate
        w, h = self.arena.width, self.arena.height
        soon = []
        for ticks, _, x, y, price in sorted([(r[4], r[1], r[2], r[3], r[5]) for r in plays])[:WAITING_PLAYS]:
            x, y = (w - x, h - y) if team else (x, y)
            soon += (1.0, x / w, y / h, ticks / WAIT_TICKS_SCALE, price / mana)
        pressed = [False] * 3
        for r in me.pending:
            if r[0] == 1 and 0 <= r[1] - HAND < 3:
                pressed[r[1] - HAND] = True
        raw.scalars = [
            me.elixir_milli / (1000 * mana), memory.enemy_elixir_milli() / (1000 * mana), *cost, *afford, *flags, held / mana,
            memory.ticks_since_own_play(now) / PLAY_GAP_TICKS, memory.leaked_elixir() / LEAK_SCALE,
            memory.foe_plays / PLAYS_SCALE, *[p / max(1, q) for p, q in zip(me.tower_hp, me.tower_max_hp)],
            *[p / max(1, q) for p, q in zip(foe.tower_hp, foe.tower_max_hp)], me.crowns / 3.0, foe.crowns / 3.0,
            me.king_active, foe.king_active, max(0, regular - now) / max(1, regular), state.overtime,
            max(0, regular + extra - now) / max(1, extra) if state.overtime else 0.0, rate == 1, rate == 2, rate == 3,
            *evolved, *pressable, *pressed, *soon, *[0] * (5 * WAITING_PLAYS - len(soon))]

        own_deck = memory.own_deck.tobytes()
        forms = self.enemy_forms[team]
        made_from = (self.noted, queue, tuple(memory.foe_recent), memory.foe_seen.tobytes(), forms.seen_evolved.tobytes(),
                     forms.seen_hero.tobytes(), forms.basic_since.tobytes(), own_deck, me.evo, me.abilities, foe.abilities)
        if self._deck[team][0] != made_from:
            self._deck[team] = (made_from, *self._deck_rows(team, me, foe, queue, own_deck, form, evo))
        _, raw.deck, raw.deck_card, raw.deck_tick = self._deck[team]

        key = (self.early[team], self.tower_info[team], self.tower_info[1 - team])
        tw = self._towers.get(key)                                 # set once a battle: the same list for every step
        if tw is None:
            tw = self._towers[key] = [0] * 11
            tw[10] = key[0]
            for k, (troop, level) in enumerate(key[1:]):
                tw[k * 5 + TOWER_TROOPS.index(troop)] = 1
                tw[k * 5 + 4] = level / 16
        raw.towers = tw
        cards = [*foe.hand, foe.next_card, *[r[1] for r in foe.pending if r[0] == 0][:2]]
        raw.critic_cards = [c if c >= 0 else n for c in cards] + [n] * (7 - len(cards))
        raw.critic_scalars = (foe.elixir_milli / 10000, foe.pending_cost / 10)

    def _hand_parts(self, me, hand, nxt, cycle, last, queue, abilities, rows) -> tuple:
        n, buttons = self.num_cards, abilities[:3]
        slots = [c if c >= 0 else n for c in (*hand, nxt, *cycle, *[-1] * (3 - len(cycle)), last, *[b[3] for b in buttons],
                                              *[-1] * (3 - len(buttons)), *queue)]
        form, evo = dict(zip(me.deck, me.forms or [0] * len(me.deck))), {r[0]: r for r in rows}
        fh, fn = [form.get(c, 0) if c >= 0 else 0 for c in hand], form.get(nxt, 0) if nxt >= 0 else 0
        eh, en = [evo.get(c) if c >= 0 else None for c in hand], evo.get(nxt) if nxt >= 0 else None
        evolved = [*[r is not None and r[2] != 0 for r in eh], en is not None and en[2] != 0,
                   *[0.0 if r is None else r[1] / r[3] for r in eh], *[f == 1 for f in fh], *[f == 2 for f in fh],
                   fn == 1, fn == 2]
        none = [0] * (3 - len(buttons))
        pressable = [*[b[0] != 0 for b in buttons], *none, *[b[1] != 0 for b in buttons], *none,
                     *[max(0, b[4]) / COOLDOWN_SCALE for b in buttons], *none]
        return slots, evolved, pressable, form, evo

    def _deck_rows(self, team, me, foe, queue, own_deck, form, evo) -> tuple[list, list, list]:
        memory, forms = self.memory[team], self.enemy_forms[team]
        seen, recent = memory.foe_seen.tobytes(), memory.foe_recent
        shown_evo, shown_hero, since = forms.seen_evolved.tobytes(), forms.seen_hero.tobytes(), forms.basic_since
        theirs = memory.foe_seen.nonzero()[0].tolist()
        behind, known = recent[-HAND:], len(theirs) >= 8
        place = {c: (q + 1) / HAND for q, c in enumerate(queue) if c >= 0}
        order = {c: (len(recent) - i) / 8 for i, c in enumerate(recent)}
        mine_b = {b[3]: b for b in me.abilities}
        foe_b = {b[3]: b for b in foe.abilities if b[3] >= 0}
        levels, logs = dict(zip(me.deck, self.levels[team])), (self._log[team], self._log[1 - team])
        ids = sorted(form)
        own, ids = len(ids), (ids + theirs)[:MAX_DECK]
        out, ticks = [], []
        for k, c in enumerate(ids):
            mine = k < own
            f = form.get(c)
            r, b, fb = evo.get(c), mine_b.get(c), foe_b.get(c)
            count, turns = int(since[c]), self.cards[c].evo_cycle or 0
            times, last = logs[0 if mine else 1].get(c, (0, None))
            out += (1 if mine else -1, own_deck[c], seen[c], (seen[c] or not known) and c not in behind, f is not None, f == 1,
                    f == 2, min(1.0, r[1] / r[3]) if r else 0, r[2] != 0 if r else 0, b is not None, b[0] != 0 if b else 0,
                    b[1] != 0 if b else 0, min(1.0, max(0, b[4]) / COOLDOWN_SCALE) if b else 0, shown_evo[c], shown_hero[c],
                    min(1.0, count / turns) if turns > 0 else 0, count >= turns if turns > 0 and count else 0,
                    fb[1] != 0 if fb else 0, min(1.0, max(0, fb[4]) / COOLDOWN_SCALE) if fb else 0, place.get(c, 0),
                    order.get(c, 1.0 if seen[c] else 0), levels[c] / 16 if mine else 0, min(1.0, times / 12), 0)
            ticks.append(NEVER if last is None else last)
        return out, ids, ticks


def _single(values: list) -> np.ndarray:
    """As RoyaleGym stores them: each Python number rounded to float32."""
    return np.frombuffer(array("d", values), np.float64).astype(np.float32)


def _rows(count: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For lists of these lengths, end to end: which list each item is in, and its place there."""
    r = np.repeat(np.arange(len(count)), count)
    return r, np.arange(len(r)) - np.repeat(np.cumsum(count) - count, count)


class Bulk:
    """``many`` gives what ``Packer`` gives, for a list of observations: every array has one more axis in front."""
    #: name -> (most rows, columns, lowest value or None where nothing is clipped)
    GROUPS = {"ent": (None, UNIT_SIZE, UNIT_LOW), "spell": (None, 15, 0.0), "shot": (MAX_SHOTS, 8, None),
              "event": (MAX_EVENTS, 8, None), "waiting": (MAX_WAITING, 6, None), "foe": (MAX_WAITING, 6, None),
              "deck": (MAX_DECK, len(CARDS) + 5, None)}

    AGES = {"event": (4, 600), "deck": (-1, 1200)}                 # the column with the time since a play, and its scale

    def __init__(self, builder: QuickObs):
        self.n = builder.num_cards
        self.most = {g: m for g, (m, _, _) in self.GROUPS.items()} | {"ent": builder.max_entities, "spell": builder.max_spells}
        assert builder.packer.sizes["card"] == self.GROUPS["deck"][1]

    def many(self, obs: list[dict], trim: bool = False) -> dict[str, np.ndarray]:
        """``trim``: cut each group to the longest one here, at least 1."""
        raws = [o["raw"] for o in obs]
        plain = [(i, r.packed) for i, r in enumerate(raws) if r.packed is not None]
        quick = [r for r in raws if r.packed is None]
        n, f16 = len(raws), np.float16
        at = np.array([i for i, r in enumerate(raws) if r.packed is None], np.int64)
        out = {}
        for g, (_, width, low) in self.GROUPS.items():
            name = "unit" if g == "ent" else g
            values = [getattr(r, name) for r in quick]
            count = np.array([len(v) for v in values], np.int64) // width
            most = self.most[g]
            if trim:
                most = max(1, count.max(initial=0), *[np.count_nonzero(p[g][:, 0]) for _, p in plain])
            table, card = np.zeros((n, most, width), f16), np.full((n, most), self.n, np.int16)
            ids = np.zeros((n, most, 2), np.int16) if g == "ent" else None
            if count.sum() and g in self.AGES:                     # shared rows: each different list once, then its copies
                first: dict[int, int] = {}
                which = np.array([first.setdefault(id(v), len(first)) for v in values])
                once = [quick[i] for i in np.unique(which, return_index=True)[1]]
                size = np.array([len(getattr(q, f"{g}_card")) for q in once])
                flat = [x for q in once for x in getattr(q, name)]
                r, k = _rows(size)
                a, c = np.zeros((len(once), most, width), np.float32), np.full((len(once), most), self.n, np.int16)
                ticks = np.full((len(once), most), NEVER)
                a[r, k], c[r, k] = _single(flat).reshape(-1, width), [x for q in once for x in getattr(q, f"{g}_card")]
                ticks[r, k] = [x for q in once for x in getattr(q, f"{g}_tick")]
                column, scale = self.AGES[g]
                a = a[which]
                a[..., column] = np.clip((np.array([q.now for q in quick])[:, None] - ticks[which]) / scale, 0.0, 1.0)
                table[at], card[at] = a.astype(f16), c[which]
            elif count.sum():
                flat: list = []
                for v in values:
                    flat += v
                x = _single(flat).reshape(-1, width)
                if low is not None:
                    x = np.clip(x, low, 1.0)
                r, k = _rows(count)
                r = at[r]
                table[r, k] = x.astype(f16)
                flat = []
                for q in quick:
                    flat += q.unit_ids if g == "ent" else getattr(q, f"{g}_card")
                y = np.array(flat, np.int16)
                if g == "ent":
                    y = y.reshape(-1, 3)
                    ids[r, k] = y[:, 1:]
                    y = y[:, 0]
                card[r, k] = y
            out[g], out[f"{g}_card"] = table, card
            if ids is not None:
                out["ent_ids"] = ids

        def put(key, values, kind):
            a = out[key] = np.zeros((n, values.shape[1]), kind)
            a[at] = values
        m = len(quick)
        put("slots", np.array([r.slots for r in quick], np.int16).reshape(m, 16), np.int16)
        s = np.array([r.scalars for r in quick], np.float64).astype(np.float32).reshape(m, -1 if m else 75)
        t = np.array([r.towers for r in quick], np.float64).astype(np.float32).reshape(m, 11)
        put("scalars", np.concatenate([np.clip(s, 0.0, 1.0), t], 1).astype(f16), f16)
        put("critic_cards", np.array([r.critic_cards for r in quick], np.int16).reshape(m, 7), np.int16)
        put("critic_scalars", np.array([r.critic_scalars for r in quick], np.float64).reshape(m, 2).astype(np.float32).astype(f16), f16)
        out["mask"] = np.stack([r.mask for r in raws])
        for i, p in plain:
            for k, x in p.items():
                out[k][i] = x[: out[k].shape[1]]
        return out


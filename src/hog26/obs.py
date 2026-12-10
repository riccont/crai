"""What the model sees: every fair input RoyaleGym offers, plus the public facts its builder leaves out.

ONE CONTRACT FOR TRAINING AND PLAYING. The policy only gets values a live view of a match can also supply: positions,
motion, height, hitpoints, level, unit type, behaviour state, deploy time, heading, ability state, own hand / queue /
elixir / waiting plays, towers, crowns, the clock, and what can be counted from plays seen. The simulator knows more
(buffs, shields, exact targets, charge, stun, spawn and dash clocks): the policy never reads it (``ENTITY_COLUMNS`` is
the whitelist; tests/test_contract.py blanks the rest and checks that the policy's input does not move).

ACTOR:
- RoyaleGym's fair vector: the counted opponent elixir, the deduced opponent hand and cycle, evolutions, buttons, clock.
- ``entities``: the whitelisted columns; ``entity_ids`` [N, 2]: exact unit type and level; ``entity_age`` [N].
- ``shots`` + ``shot_cards``: units' and towers' projectiles in flight, with the direction they fly.
- ``events`` + ``event_cards``: the last 16 plays of both sides: whose, where, how long ago, evolved, hero.
- ``waiting`` + ``waiting_cards``: the own plays tapped and not yet down (up to 4).
- ``card_log`` [2, cards, 3]: per side and card: own level, times played, time since its last play.
- ``towers`` [11]: both sides' tower troop and tower level, and whether early information is on.

EARLY INFORMATION (a switch per side, ``Side.early``): the opponent's plays from shortly after their tap, before they are
on the board (``foe``, ``foe_cards``), and where its spells will land. This is NOT something a player can see. The model
is trained with it on and off (``hide_early``) and told which, so evaluation can measure what it is worth.

CRITIC ONLY (``critic_*``): the opponent's true elixir, hand, next card and waiting plays. It is used while training to
judge positions, never by the policy head, so it is never needed to play.
"""
from __future__ import annotations

import math
from collections import deque

import numpy as np
from royalegym import EntityListObsBuilder, Reveal, to_own
from royalegym.obs import (ABILITY_TICKS_SCALE, ENTITY_EXTRA_COLUMNS, ENTITY_FEATURE_NAMES, HP_SCALE,
                           STATUS_BIT_NAMES, VELOCITY_CLIP_MILLI, VELOCITY_TICKS, in_the_air)

OBS_KW = dict(max_entities=96, max_spells=24, unit_motion=True, unit_stats=True, unit_status=True, unit_actions=True,
              evolutions=True, evolution_progress=True, card_status=True, button_index=True, enemy_queue=True,
              elixir_income=True, own_button_pending=True, own_waiting_plays=True, enemy_card_cycle=True,
              unit_extras=True)
MAX_SHOTS, MAX_EVENTS, MAX_WAITING = 32, 16, 4
TOWER_TROOPS = (None, "Cannoneer", "DaggerDuchess", "ChefTower")
CRITIC_KEYS = ("critic_cards", "critic_scalars")


def arrival(run_tick: int, what: int) -> int:
    """Ticks from an enemy tap until it is known, 1 to 10, fixed per command (a network's delay, not a constant)."""
    return 1 + (run_tick * 7919 + what * 104729) % 10


#: The entity columns the policy reads (RoyaleGym's names). ``attacking`` and ``ability_busy`` are made below.
ENTITY_COLUMNS = ("present", "own", "enemy", "kind_troop", "kind_building", "kind_king", "kind_princess", "x_own", "y_own",
                  "hp_frac", "hp", "radius", "flying", "deploying", "deploy_ticks", "has_prev", "dx", "dy", "log_max_hp",
                  "status_underground", "status_hidden", "status_evolved", "status_hero", "facing_x", "facing_y", "jumping")


#: The columns of a compact unit row: the whitelist, then attacking, ability busy and age.
UNIT_SIZE = len(ENTITY_COLUMNS) + 3
STATUS_SHIFT = tuple(STATUS_BIT_NAMES.index(c[7:]) for c in ENTITY_COLUMNS if c.startswith("status_"))
UNIT_LOW = np.array([-1 if c in ("dx", "dy", "facing_x", "facing_y") else 0 for c in ENTITY_COLUMNS] + [0] * 3, np.float32)


class FullObs(EntityListObsBuilder):
    #: Write the whitelisted unit columns directly (``units``, ``unit_cards``). Off: RoyaleGym's wide ``entities`` table,
    #: which the Packer cuts down to the same values (tests/test_obs_speed.py compares them bit by bit).
    compact = True

    def __init__(self) -> None:
        super().__init__(reveal=Reveal(enemy_spell_aim=True), **OBS_KW)
        self.tower_info = [(None, 16), (None, 16)]        # set by the env at each reset: (troop, level) per side
        self.levels = [[16] * 8, [16] * 8]                # each side's card levels in its deck order, set with them
        self.early = [True, True]                         # which seats get the early information
        self._clear()

    def _clear(self) -> None:
        self.plays: deque = deque(maxlen=MAX_EVENTS)      # (tick, team, card, x, y, is ability, evolved, hero)
        self._waiting: list[list[tuple]] = [[], []]
        self._seen_tick = -1
        self._born: dict[int, int] = {}                   # entity uid -> the tick it was first seen
        self._evolves: list[dict] = [{}, {}]              # card -> its next play is evolved, at the last observation
        self._log: list[dict] = [{}, {}]                  # card -> (times played, tick of the last play)

    def reset(self, state) -> None:
        super().reset(state)
        self._clear()

    def _note_plays(self, state) -> None:
        """A play becomes public when it RUNS (one refused at that moment never does). The engine's run report says
        which and when; where it was tapped comes from the waiting list of the observation before."""
        if state.tick == self._seen_tick:
            return
        self._seen_tick = state.tick
        for tick, team, kind, what, reason in self.runs or []:
            code = 0 if kind == "deploy" else 1
            at = next((w for w in self._waiting[team] if w[0] == code and w[1] == what), None)
            if reason == 0:
                card = what if code == 0 else state.players[team].abilities[what - 4][3]
                x, y = (at[2], at[3]) if at else (0, 0)
                p = state.players[team]
                hero = card in p.deck and p.forms[p.deck.index(card)] == 2
                self.plays.append((tick, team, card, x, y, code, not code and self._evolves[team].get(card, 0), hero))
                if not code:
                    self._log[team][card] = (self._log[team].get(card, (0, 0))[0] + 1, tick)
        self._waiting = [[tuple(w) for w in p.pending] for p in state.players]
        self._evolves = [{r[0]: r[2] for r in p.evo} for p in state.players]
        self._born = {e.uid: self._born.get(e.uid, state.tick) for e in state.entities}

    def build(self, state, team, action_mask):
        units = self._units(state, team) if self.compact else None
        if units is None:
            out = super().build(state, team, action_mask)
        else:
            out = {"spells": self._spell_rows(state, team), "vector": self._vector(state, team),
                   **self._mask_entries(action_mask)}
        self._note_plays(state)
        a, n = self.arena, self.num_cards
        if units is None:
            self._wide_ids(state, team, out)
        else:
            self._compact_rows(state, units, out)
        return self._rest(state, team, out)

    def _units(self, state, team):
        """The units in RoyaleGym's row order, or None when two rows tie on what is compared here: its order then depends
        on values only the wide table has."""
        w, h, n, flip = self.arena.width, self.arena.height, self.num_cards, team == 1
        rows = []
        for i, e in enumerate(state.entities):
            x, y = (w - e.x, h - e.y) if flip else (e.x, e.y)
            rows.append((int(e.team != team), y, x, int(e.kind), n if e.card_id < 0 else e.card_id, e.hp, e.max_hp,
                         e.radius, i))
        rows.sort()
        if any(p[:8] == q[:8] for p, q in zip(rows, rows[1:])):
            return None
        track = self._tracks[team]
        track.see(state, team, self.arena)
        self.entities_dropped[team] = max(0, len(rows) - self.max_entities)
        return rows[: self.max_entities], track, flip

    def _compact_rows(self, state, units, out) -> None:
        rows, track, flip = units
        a, gap = self.arena, track.tick - track.prev_tick
        prev = track.prev if gap > 0 and track.prev_tick >= 0 else {}
        den, table, said = gap * a.subtile, [], self.grounded_said
        cards, ids = np.full(self.max_entities, self.num_cards, np.int16), np.zeros((self.max_entities, 2), np.int16)
        for k, (enemy, y, x, kind, card, hp, max_hp, radius, i) in enumerate(rows):
            e = state.entities[i]
            then, seen, dx, dy = prev.get(e.uid), 0, 0.0, 0.0
            if then is not None and e.uid in track.at:
                seen = 1
                move = []
                for d in (x - then[0], y - then[1]):
                    num = d * VELOCITY_TICKS * 1000
                    m = min((2 * abs(num) + den) // (2 * den), VELOCITY_CLIP_MILLI)
                    move.append((m if num > 0 else -m) / VELOCITY_CLIP_MILLI)
                dx, dy = move
            fx, fy = e.facing
            norm = math.hypot(fx, fy)
            if norm > 0:
                fx, fy = (-fx / norm, -fy / norm) if flip else (fx / norm, fy / norm)
            bits, deploy = int(e.status_flags), e.deploy_ticks
            table.append((1, 1 - enemy, enemy, kind == 0, kind == 1, kind == 2, kind == 3, x / a.width, y / a.height,
                          hp / max(1, max_hp), min(1.0, hp / HP_SCALE), radius / a.subtile, in_the_air(e, said),
                          deploy > 0, min(1.0, deploy / 100.0), seen, dx, dy,
                          min(1.0, math.log1p(max(max_hp, 0)) / 16.0), *[bits >> b & 1 for b in STATUS_SHIFT], fx, fy,
                          min(1, e.jumping), e.attack_phase in (1, 2), min(1.0, e.ability_ticks / ABILITY_TICKS_SCALE) > 0,
                          min(1.0, (state.tick - self._born[e.uid]) / 600)))
            cards[k] = card
            ids[k] = e.unit_type + 1, max(e.level, 0)
        full = np.zeros((self.max_entities, UNIT_SIZE), np.float32)
        if table:
            full[: len(table)] = np.clip(np.array(table, np.float32), UNIT_LOW, 1.0)
        out["units"], out["unit_cards"], out["entity_ids"] = full, cards, ids

    def _wide_ids(self, state, team, out) -> None:
        a, n, rows = self.arena, self.num_cards, []
        for e in state.entities:
            ox, oy = to_own(a, team, e.x, e.y)
            rows.append((int(e.team != team), oy, ox, int(e.kind), n if e.card_id < 0 else e.card_id, e.hp, e.max_hp,
                         e.radius, e.unit_type, e.level, state.tick - self._born[e.uid]))
        rows.sort()                                       # the builder's own order, by its leading key fields
        ids = np.zeros((self.max_entities, 2), np.int16)  # 0 = empty row, unit type + 1 otherwise
        age = np.zeros(self.max_entities, np.float32)
        for i, r in enumerate(rows[: self.max_entities]):
            ids[i], age[i] = (r[8] + 1, max(r[9], 0)), min(1.0, r[10] / 600)
        out["entity_ids"], out["entity_age"] = ids, age

    def _rest(self, state, team, out) -> dict:
        a, n = self.arena, self.num_cards
        shots = []
        for p in state.projectiles:
            (x, y), (tx, ty) = to_own(a, team, p.x, p.y), to_own(a, team, p.aim_x, p.aim_y)
            d = max(1.0, float(np.hypot(tx - x, ty - y)))
            shots.append((int(p.team != team), y, x, n if p.firer_card_id < 0 else p.firer_card_id,
                          (tx - x) / d, (ty - y) / d, p.splash))
        shots.sort()
        s, sc = np.zeros((MAX_SHOTS, 8), np.float32), np.full(MAX_SHOTS, n, np.int16)
        for i, (enemy, y, x, card, dx, dy, splash) in enumerate(shots[:MAX_SHOTS]):
            s[i] = 1, 1 - enemy, enemy, x / a.width, y / a.height, dx, dy, splash / a.subtile / 4
            sc[i] = card
        out["shots"], out["shot_cards"] = s, sc

        ev, ec = np.zeros((MAX_EVENTS, 8), np.float32), np.full(MAX_EVENTS, n, np.int16)
        for i, (tick, who, card, x, y, ability, evolved, hero) in enumerate(reversed(self.plays)):
            px, py = (0, 0) if ability else to_own(a, team, x, y)
            ev[i] = (1, who == team, px / a.width, py / a.height, min(1.0, (state.tick - tick) / 600), ability, evolved,
                     hero)
            ec[i] = card if card >= 0 else n
        out["events"], out["event_cards"] = ev, ec

        me = state.players[team]
        wt, wc = np.zeros((MAX_WAITING, 6), np.float32), np.full(MAX_WAITING, n, np.int16)
        for i, (kind, what, x, y, left, cost) in enumerate(me.pending[:MAX_WAITING]):
            px, py = (0, 0) if kind else to_own(a, team, x, y)
            wt[i] = 1, kind, px / a.width, py / a.height, left / 32, cost / 10
            wc[i] = me.abilities[what - 4][3] if kind else what
        out["waiting"], out["waiting_cards"] = wt, wc

        early = self.early[team]
        fw, fc, k = np.zeros((MAX_WAITING, 6), np.float32), np.full(MAX_WAITING, n, np.int16), 0
        foe = state.players[1 - team]
        for kind, what, x, y, left, cost in foe.pending if early else ():
            if k == MAX_WAITING or self.command_delay[1 - team] - left < arrival(state.tick + left, what):
                continue
            px, py = (0, 0) if kind else to_own(a, team, x, y)
            fw[k] = 1, kind, px / a.width, py / a.height, left / 32, cost / 10
            fc[k] = foe.abilities[what - 4][3] if kind else what
            k += 1
        out["foe"], out["foe_cards"] = fw, fc
        if not early:
            out["spells"][:, -2:] = 0

        log = np.zeros((2, n, 3), np.float32)
        log[0, list(me.deck), 0] = np.array(self.levels[team]) / 16
        for k, side in enumerate((team, 1 - team)):
            for card, (times, last) in self._log[side].items():
                log[k, card, 1:] = min(1.0, times / 12), min(1.0, (state.tick - last) / 1200)
        out["card_log"] = log

        tw = np.zeros(11, np.float32)
        tw[10] = early
        for k, side in enumerate((team, 1 - team)):
            troop, level = self.tower_info[side]
            tw[k * 5 + TOWER_TROOPS.index(troop)] = 1
            tw[k * 5 + 4] = level / 16
        out["towers"] = tw

        cards = [*foe.hand, foe.next_card, *[w[1] for w in foe.pending if w[0] == 0][:2]]
        cards = [c if c >= 0 else n for c in cards] + [n] * (7 - len(cards))
        out["critic_cards"] = np.array(cards, np.int16)
        out["critic_scalars"] = np.array([foe.elixir_milli / 10000, foe.pending_cost / 10], np.float32)
        return out


# ---------------------------------------------------------------- the packed form: what is stored and fed to the model
N_BASE = 18                     # entity columns before the card one-hot
MAX_DECK = 20                   # card tokens: the own eight and the enemy cards seen so far


class Packer:
    """Turns one observation into small arrays: one-hots become card ids, and the per-card blocks of RoyaleGym's vector
    become one row per card that matters (own deck, enemy cards seen). Nothing a player could use is dropped."""

    def __init__(self, builder: FullObs):
        n = self.n = builder.num_cards
        layout = builder.vector_layout() if callable(builder.vector_layout) else builder.vector_layout
        at, self.scalar_at, self.slot_at, self.card_at, self.names = 0, [], [], [], {}
        for key, size, *_ in layout:
            self.names[key] = at
            if size % (n + 1) == 0:
                self.slot_at += [at + k * (n + 1) for k in range(size // (n + 1))]
            elif size % n == 0:
                self.card_at += [at + k * n for k in range(size // n)]
            else:
                self.scalar_at += range(at, at + size)
            at += size
        self.scalar_at, self.card_at = np.array(self.scalar_at), np.array(self.card_at)
        self.slot_window = np.array(self.slot_at)[:, None] + np.arange(n + 1)
        names = list(ENTITY_FEATURE_NAMES[:N_BASE])
        names[9:11] = "hp_frac", "hp"                                  # RoyaleGym: hp / max_hp, hp / 1000
        names[11:15] = "radius", "flying", "deploying", "deploy_ticks"
        extra = [c[0] for flag in ENTITY_EXTRA_COLUMNS if OBS_KW.get(flag) for c in ENTITY_EXTRA_COLUMNS[flag]]
        at = {c: i for i, c in enumerate(names)} | {c: N_BASE + n + 1 + i for i, c in enumerate(extra)}
        if N_BASE + n + 1 + len(extra) != builder.features:
            raise RuntimeError("RoyaleGym's entity columns changed; see docs/UPGRADE_ENGINE.md")
        self.ent_at = np.array([at[c] for c in ENTITY_COLUMNS])
        self.attack_at, self.busy_at = [at["attack_windup"], at["attack_fire"]], at["ability_ticks"]
        self.sizes = dict(num_cards=n, entity=len(ENTITY_COLUMNS) + 3, spell=15,
                          card=len(self.card_at) + 4, slots=len(self.slot_at), scalars=len(self.scalar_at) + 11)

    def __call__(self, o: dict) -> dict:
        n, v = self.n, o["vector"]
        sp = o["spells"]
        if "units" in o:
            ent, ent_card = o["units"], o["unit_cards"]
        else:
            e = o["entities"]
            ent_card = np.where(e[:, 0] > 0, e[:, N_BASE:N_BASE + n + 1].argmax(1), n)
            ent = np.concatenate([e[:, self.ent_at], e[:, self.attack_at].max(1, keepdims=True),
                                  e[:, self.busy_at, None] > 0, o["entity_age"][:, None]], 1)
        sp_card = np.full(len(sp), n, np.int16)
        live = int(np.count_nonzero(sp[:, 0]))                                        # spells fill the first rows
        if live:
            hot = sp[:live, 14:14 + n]
            sp_card[:live] = np.where(hot.any(1), hot.argmax(1), n)
        mine, seen = v[self.names["own_deck_all"]:][:n] > 0, v[self.names["enemy_cards_seen"]:][:n] > 0
        ids = np.concatenate([np.flatnonzero(mine), np.flatnonzero(seen)])[:MAX_DECK]      # a shared card: two rows
        own = np.arange(len(ids)) < mine.sum()
        rows = np.zeros((MAX_DECK, len(self.card_at) + 4), np.float32)
        rows[: len(ids), 0] = np.where(own, 1, -1)
        rows[: len(ids), 1:-3] = v[ids[:, None] + self.card_at]
        rows[: len(ids), -3:] = o["card_log"][np.where(own, 0, 1), ids]
        deck_card = np.full(MAX_DECK, n, np.int16)
        deck_card[: len(ids)] = ids
        hot = v[self.slot_window]
        slots = np.where(hot.any(1), hot.argmax(1), n).astype(np.int16)
        f16 = np.float16
        return {
            "ent": ent.astype(f16),
            "ent_card": ent_card.astype(np.int16),
            "ent_ids": o["entity_ids"],
            "spell": np.concatenate([sp[:, :13], sp[:, -2:]], 1).astype(f16), "spell_card": sp_card,
            "shot": o["shots"].astype(f16), "shot_card": o["shot_cards"],
            "event": o["events"].astype(f16), "event_card": o["event_cards"],
            "waiting": o["waiting"].astype(f16), "waiting_card": o["waiting_cards"],
            "foe": o["foe"].astype(f16), "foe_card": o["foe_cards"],
            "deck": rows.astype(f16), "deck_card": deck_card, "slots": slots,
            "scalars": np.concatenate([v[self.scalar_at], o["towers"]]).astype(f16),
            "critic_cards": o["critic_cards"], "critic_scalars": o["critic_scalars"].astype(f16),
            "mask": np.packbits(o["action_mask"].astype(bool)),
        }


def hide_early(o: dict, rows, none_card: int) -> None:
    """Switch early information off in packed arrays, in place, for ``rows`` (an index of the first axis)."""
    o["foe"][rows], o["foe_card"][rows] = 0, none_card
    o["spell"][rows, ..., 13:15] = 0
    o["scalars"][rows, ..., -1] = 0

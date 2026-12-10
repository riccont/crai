"""The README's animation: recorded matches played again in RoyaleSim, drawn from the engine's state (no game art).

python scripts/make_battle_gif.py export FRAMES.json        (project environment)
python scripts/make_battle_gif.py render FRAMES.json OUT.gif   (any Python with Pillow)
"""
import json
import sys

BOARDS, FRAMES, STEP, FIRST = 6, 110, 2, 2300               # STEP decisions (250 ms each) per frame, from tick FIRST


def export(out):
    import gzip

    import pyarrow.parquet as pq

    from hog26 import env as E
    from hog26.arena import Ghost, Script
    from hog26.data.unified import Replay
    rows = [r for r in pq.read_table("data/sets/specialist.parquet").to_pylist()
            if r["tier"] == "exact" and r["won"] and r["dataset"] == "IL_Replay_1115" and r["split"] == "train"]
    env, boards, decks = E.make(), [], set()
    for r in sorted(rows, key=lambda r: (r["hp_error"], r["hash"])):
        if tuple(r["opponent_deck"]) in decks:
            continue
        with gzip.open(r["file"], "rt", encoding="utf-8") as fh:
            rep = Replay.from_json(next(t for i, t in enumerate(fh) if i == r["line"]))
        me, deals = r["side"], [r["deal"], r["opponent_deal"]][:: 1 if r["side"] == 0 else -1]
        sides, ghosts = [], []
        for s in (0, 1):
            d = {x.card: x for x in rep.decks[s]}
            sides.append(E.Side(tuple(deals[s]), tuple(d[c].form for c in deals[s]), tuple(d[c].level for c in deals[s]),
                                rep.tower_levels[s] or 16, rep.tower_troops[s]))
            ev = tuple((e.tick, e.kind, e.card, e.x or 0, e.y or 0) for e in rep.events if e.side == s)
            ghosts.append(Ghost(Script(sides[s], s, ev), env.ids, env.delay))
        obs, _ = env.reset(E.Matchup(*sides, shuffle=0), 1)
        frames, n = [], 0
        while env.env.agents:
            st = env.env.battle_state
            if st.tick >= FIRST and n % STEP == 0 and len(frames) < FRAMES:
                flip = me == 1
                p = lambda x, y: [round((18 - x / 18000) if flip else x / 18000, 2),       # noqa: E731
                                  round((y / 18000) if flip else 32 - y / 18000, 2)]
                frames.append({"tick": st.tick, "crowns": [st.players[me].crowns, st.players[1 - me].crowns],
                               "units": [[*p(e.x, e.y), int(e.team == me), int(e.kind), round(e.radius / 18000, 2),
                                          round(e.hp / max(1, e.max_hp), 2)] for e in st.entities],
                               "shots": [[*p(s.x, s.y), int(s.team == me)] for s in st.projectiles]})
            n += 1
            act = {w: ghosts[s].act(st, s, obs[w]["action_mask"]) for s, w in enumerate(("blue", "red"))}
            obs, *_ = env.env.step(act)
        got = [p.crowns for p in env.env.battle_state.players]
        same = got == list(rep.crowns) and not any(g.skipped or g.todo for g in ghosts)
        print(r["hash"], "same result" if same else "differs", got, rep.crowns, len(frames))
        if same and len(frames) == FRAMES:
            decks.add(tuple(r["opponent_deck"]))
            boards.append(frames)
            if len(boards) == BOARDS:
                break
    json.dump(boards, open(out, "w"))


def render(src, out):
    from PIL import Image, ImageDraw
    boards, z, k = json.load(open(src)), 3, 8                                # supersampling, pixels per tile
    u, gap = k * z, 12 * z
    w, h = 18 * u, 32 * u
    blue, red = ((76, 154, 255), (28, 72, 140)), ((255, 98, 92), (140, 34, 40))
    images = []
    for f in range(len(boards[0])):
        im = Image.new("RGB", (len(boards) * (w + gap) + gap, h + 2 * gap), (13, 17, 23))
        d = ImageDraw.Draw(im)
        for b, frames in enumerate(boards):
            ox, oy, fr = gap + b * (w + gap), gap, frames[f]
            for ty in range(32):
                for tx in range(18):
                    c = (34, 49, 43) if (tx + ty) % 2 else (38, 55, 48)
                    d.rectangle([ox + tx * u, oy + ty * u, ox + (tx + 1) * u, oy + (ty + 1) * u], fill=c)
            d.rectangle([ox, oy + 15 * u, ox + w, oy + 17 * u], fill=(27, 72, 104))
            for bx in (3.5, 14.5):
                d.rectangle([ox + (bx - 1) * u, oy + 14.7 * u, ox + (bx + 1) * u, oy + 17.3 * u], fill=(112, 91, 66))
            for x, y, mine, kind, r, hp in sorted(fr["units"], key=lambda e: e[1]):
                fill, dark = blue if mine else red
                x, y, r = ox + x * u, oy + y * u, max(r, .42) * u
                if kind == 0:
                    d.ellipse([x - r, y - r, x + r, y + r], fill=fill, outline=dark, width=z)
                else:
                    r = max(r, (1.9 if kind == 2 else 1.4 if kind == 3 else .9) * u)
                    d.rounded_rectangle([x - r, y - r, x + r, y + r], 2 * z, fill=dark, outline=fill, width=z)
                    d.rectangle([x - r, y - r - 3 * z, x - r + 2 * r * hp, y - r - z], fill=fill)
            for x, y, mine in fr["shots"]:
                x, y = ox + x * u, oy + y * u
                d.ellipse([x - 1.5 * z, y - 1.5 * z, x + 1.5 * z, y + 1.5 * z], fill=(255, 221, 120))
        images.append(im.resize((im.width // z, im.height // z), Image.LANCZOS))
    pal = images[len(images) // 2].quantize(64)
    flat = [i.quantize(palette=pal, dither=Image.Dither.NONE) for i in images]
    flat[0].save(out, save_all=True, append_images=flat[1:], duration=90, loop=0, optimize=True)
    images[40].save(out.replace(".gif", "-frame.png"))
    print(images[0].size, len(images))


if __name__ == "__main__":
    {"export": export, "render": render}[sys.argv[1]](*sys.argv[2:])

import collections, random
import pyarrow.parquet as pq
from hog26 import env as E
from hog26.data.adapters import CHAMPIONS
from hog26.decks import Pool
HOG = E.Side(("HogRider","Musketeer","IceGolemite","IceSpirits","Skeletons","Cannon","Fireball","Log"),
             ("base","hero","base","base","evolution","evolution","base","base"), (16,)*8)
t = pq.read_table("data/index.parquet", columns=["dataset","deck0","deck1","tower0","tower1"]).to_pylist()
p = Pool(t, CHAMPIONS); e = E.make(); bad = collections.Counter(); n = 0
from hog26.decks import _side
for g, rows in (("meta", p.meta), *p.new.items()):
    ok = 0
    for (d, tr), c in rows:
        try: e.reset(E.Matchup(HOG, _side(d, tr, 16)), 1); ok += 1
        except Exception as x: bad[(g, str(x)[:160])] += 1
    print(g, "decks", len(rows), "accepted", ok, "games behind them", sum(c for _, c in rows))
print(bad.most_common(5))
rng = random.Random(0); c = collections.Counter(); cards = collections.Counter(); tr = collections.Counter()
for _ in range(20000):
    g, s = p.sample(rng); c[g] += 1; tr[s.tower_troop] += 1
    for x, f in zip(s.cards, s.forms): cards[(x, f)] += 1
print(c, tr)
have = {x for x, _ in cards}
allreal = {x.split(":")[0] for r in t for s in (0, 1) for x in r[f"deck{s}"]}
print("cards in real play", len(allreal), "met in 20k battles", len(have), "never met", sorted(allreal - have))
print({k: v for k, v in cards.items() if k[0] in ("BarbarianKing","ArcherQueen","DarkMagic","GiantBuffer","MergeMaiden","MinionGiant","Ronin")})
forms_all = {x for r in t for s in (0,1) for x in r[f"deck{s}"]}
print("card+form seen in data but never met", sorted(forms_all - {f"{a}:{b}" for a, b in cards}))

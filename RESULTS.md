# Results

The best model is **A-hog26-v1750**. It passes the gate: 65% against the generalist on meta decks at the bottom of
the 95% interval, and no matchup behind the baseline, v300. Full report:
[reports/engine-0.1.71/A-hog26-v1750.md](reports/engine-0.1.71/A-hog26-v1750.md).

## Slower training from v1750 (19 December 2026)

Generalist v700 is kept out of training. On 1,000 new battles against it (meta decks, fair information), v1750's lead over
v1600 holds: 60.7% (57.6% to 63.7%) against 45.0% (41.9% to 48.1%).

Training on from v1750 lost that (next section), so the same training was run again with the learning rate cut from 3e-5 to
1e-5 (`configs/league_sparring3.yaml`, 300 updates). It kept v1750's level. Quick checks against v700, 400 games each, the
same battles:

| Learning rate | v1750 | v1800 | v1850 | v1900 | v1950 | v2000 | v2050 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 3e-5 | 63.5% | 55.5% | 45.0% | 52.0% | 51.5% | 49.5% | 51.5% |
| 1e-5 | 63.5% | 56.0% | 61.5% | 56.0% | 59.2% | 63.7% | 63.5% |

v2000, picked on these, then played the battles v1750 had already been tested on, 1,000 per matchup, fair information:

| Against | v1750 | v2000 | 95% interval of v2000 |
| --- | --- | --- | --- |
| Generalist v700, meta decks | 60.7% | 64.5% | 61.5% to 67.4% |
| Generalist v0, meta decks | 75.9% | 83.8% | 81.4% to 86.0% |
| A-hog26-v0 (imitation) | 89.6% | 94.0% | 92.4% to 95.3% |

The gains against v0 and the imitation model are clear; the one against v700 is within the noise. v2000 still lacks the rest
of the full evaluation (December decks, unseen recorded players, early information), so v1750 stays published until then.

## What did not improve on v1750 (19 December 2026)

- **Training on against three trained generalists** (v450, v550 and v750, `configs/league_sparring2.yaml`), about 400 updates
  from v1750. Every version did worse than v1750 against generalist v700, which is kept out of training. Quick checks, meta
  decks, fair information, 400 games each, the same battles:

  | v1750 | v1800 | v1850 | v1900 | v1950 | v2000 | v2050 | v2100 |
  | --- | --- | --- | --- | --- | --- | --- | --- |
  | 63.5% | 55.5% | 45.0% | 52.0% | 51.5% | 49.5% | 51.5% | 55.5% |

- **Averaging the weights** of saved versions. The same check: 59.5% for v1700 to v1800 of the run that made v1750, 53.8% for
  all six of that run, 54.5% for those and the seven above.
- **A second league for the generalist** (`configs/league_general2.yaml`): level with its start over 200 updates, then stopped.

## A-hog26-v1750, trained against the stronger generalist (18 December 2026)

300 updates from v1600 with 40% of the battles against B-general-v550 (next section) and 25% against the frozen v0
(`configs/league_sparring.yaml`). Quick checks, fair information, 400 games each, the same battles for every version:

| Against | v1600 | v1650 | v1700 | v1750 | v1800 | v1850 | v1900 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Generalist v550, meta decks | 33.8% | 45.5% | 52.0% | 53.2% | 41.0% | 44.5% | 48.2% |
| Generalist v0, meta decks | 72.0% | 69.5% | 73.5% | 76.5% | 69.2% | 73.5% | 73.5% |
| A-hog26-v0 (imitation) | 93.2% | 84.5% | 92.2% | 88.5% | 81.2% | 79.0% | 92.8% |

v1750 was picked on these. It also beats generalist v700, which neither specialist trained against, more often: 63.5%
(58.7% to 68.1%), against 45.2% (40.4% to 50.1%) for v1600. v700 comes from the same run as v550, so it is not a fully
independent opponent. Over 1,000 games per matchup:

| Against | Information | v1600 | v1750 | 95% interval of v1750 |
| --- | --- | --- | --- | --- |
| Generalist v0, meta decks | fair | 72.9% | 75.9% | 73.2% to 78.4% |
| Generalist v0, meta decks | early | 74.0% | 80.8% | 78.2% to 83.1% |
| Generalist v0, Barbarian King decks | fair | 77.4% | 85.5% | 83.2% to 87.5% |
| Generalist v0, Evo Archer Queen decks | fair | 66.0% | 73.4% | 70.6% to 76.0% |
| Unseen recorded players | fair | 97.1% | 96.8% | 95.5% to 97.7% |
| A-hog26-v0 (imitation) | fair | 90.5% | 89.6% | 87.6% to 91.3% |
| A-hog26-v0 (imitation) | early | 90.3% | 90.6% | 88.6% to 92.3% |

Gate: passed. The gains against December decks are clear; on meta decks with fair information the 3 points are within the
noise. Versions still move by several points every 50 updates.

## A stronger generalist to train against (17 December 2026)

The generalist the specialist trains against had been frozen since imitation. It now has a league of its own
(`configs/league_general.yaml`): 700 updates on sampled decks against its frozen start, A-hog26-v1600, earlier versions and
itself. Quick checks, fair information, 400 games each. Against its start, meta decks are played both ways round, so 50% is
level:

| The generalist's win rate against | v0 (start) | v550 | v600 | v700 |
| --- | --- | --- | --- | --- |
| Its start, both on meta decks | 52.5% | 72.0% | 64.0% | 71.0% |
| A-hog26-v1600 on Hog 2.6 | 26.8% | 64.5% | 55.0% | 56.8% |

It met both opponents in training, so these rows can overstate its general strength. v550, the best in this check, is far
harder for the specialist. A-hog26-v1600, fair information (400 games against v550, 1,000 against v0, on other battles):

| A-hog26-v1600 against | Generalist v0 | Generalist v550 | 95% interval |
| --- | --- | --- | --- |
| Meta decks | 72.9% | 39.2% | 34.6% to 44.1% |
| Barbarian King decks | 77.4% | 43.2% | 38.5% to 48.1% |
| Evo Archer Queen decks | 66.0% | 29.0% | 24.8% to 33.6% |

So v1600's win rates describe play against an imitation model, not against strong play. The gate stays measured against v0,
to compare with earlier versions. Next, the specialist trains against v550 (`configs/league_sparring.yaml`).

## A-hog26-v1600, always meeting the imitation model (15 December 2026)

v1200 and v1350 cleared the meta bar but fell behind v300 against the imitation model. The league picks past opponents by how
little the agent beats them, so that model was hardly met. It now has its own share, 10% of the battles. 300 updates from
v1350, everything else as before, on RoyaleSim 0.1.71.

Quick checks, fair information, 400 games per matchup, on other battles than the full evaluation's (`--seed 77`):

| Against | v1400 | v1450 | v1500 | v1550 | v1600 | v1650 |
| --- | --- | --- | --- | --- | --- | --- |
| Generalist, meta decks | 64.0% | 72.0% | 67.2% | 73.2% | 72.0% | 74.2% |
| A-hog26-v0 (imitation) | 89.5% | 90.0% | 86.2% | 89.0% | 93.2% | 88.8% |

v1600 had the best two together. Over 1,000 games per matchup on 0.1.71:

| Against | Information | v300 | v1350 | v1600 | 95% interval |
| --- | --- | --- | --- | --- | --- |
| Generalist, meta decks | fair | 57.5% | 72.2% | 72.9% | 70.1% to 75.6% |
| Generalist, meta decks | early | 57.7% | 72.6% | 74.0% | 71.2% to 76.6% |
| Generalist, Barbarian King decks | fair | 64.3% | 79.1% | 77.4% | 74.7% to 79.9% |
| Generalist, Evo Archer Queen decks | fair | 45.2% | 65.4% | 66.0% | 63.0% to 68.9% |
| Unseen recorded players | fair | 88.2% | 95.6% | 97.1% | 95.9% to 98.0% |
| A-hog26-v0 (imitation) | fair | 83.4% | 81.1% | 90.5% | 88.5% to 92.2% |
| A-hog26-v0 (imitation) | early | 85.2% | 81.0% | 90.3% | 88.3% to 92.0% |

Gate: passed. What it does not show: the generalist and the imitation model were both met in training, the second now on
purpose, so those rows can overstate general strength. Only the recorded players were not, and they do not react. Against
the generalist v1600 is level with v1350; the gain is against the imitation model.

## On RoyaleSim 0.1.71, with the 8 December balance update (14 December 2026)

The engine moved to RoyaleSim 0.1.71 (docs/UPGRADE_ENGINE.md): P.E.K.K.A and Ram Rider gained hit points, and the Hog 2.6
cards did not change. v1200, unchanged, kept its level on the new engine. A 200-update fine-tune from it, everything else
as below, kept it too. Quick checks on 0.1.71, meta decks, fair information, 400 games each:

| v1200 (unchanged) | v1250 | v1300 | v1350 | v1400 |
| --- | --- | --- | --- | --- |
| 70.8% | 70.5% | 66.5% | 72.8% | 71.8% |

v1350, picked by that check, over 1,000 games per matchup on 0.1.71 (15 December), with v300 played again there as the
baseline ([v1350](reports/engine-0.1.71/A-hog26-v1350.md), [v300](reports/engine-0.1.71/A-hog26-v300.md)):

| Against | Information | v300 | v1350 | 95% interval |
| --- | --- | --- | --- | --- |
| Generalist, meta decks | fair | 57.5% | 72.2% | 69.3% to 74.9% |
| Generalist, meta decks | early | 57.7% | 72.6% | 69.8% to 75.3% |
| Generalist, Barbarian King decks | fair | 64.3% | 79.1% | 76.5% to 81.5% |
| Generalist, Evo Archer Queen decks | fair | 45.2% | 65.4% | 62.4% to 68.3% |
| Unseen recorded players | fair | 88.2% | 95.6% | 94.1% to 96.7% |
| A-hog26-v0 (imitation) | fair | 83.4% | 81.1% | 78.6% to 83.4% |
| A-hog26-v0 (imitation) | early | 85.2% | 81.0% | 78.5% to 83.3% |

Gate: not passed. The meta bar is cleared, but with early information the imitation model is beaten less often than v300
beats it (85.2% to 81.0%). The recorded players' scripts were validated on 0.1.68. Every full evaluation below was played
on 0.1.68; this v1350 is the 0.1.71 fine-tune of v1200, not the v1350 of the quick checks below.

## A-hog26-v1200, each card play paid on its own decision (14 December 2026)

The league's shaping reached a play only through the value estimate: a Cannon's worth arrives seconds later, when a Hog
Rider walks into it, and the reward then lands on whatever the policy is doing, mostly waiting. Now each play is paid, on the
decision that made it, for what its units and spells did: the elixir of enemy units they helped kill, the elixir of its own
units lost, a spell's cost, and its share of the tower damage it helped deal (`hog26.credit`). Since a play's worth can
arrive a rollout later, the league trains one rollout behind. These terms replace the whole-board elixir trade and half the
tower term.

Building it showed that RoyaleGym's elixir trade had paid nothing for kills: it prices a unit only when its hit points
match the catalogue, which lists another level, and at level 16 none matched (35,489 of 35,489 units in 12 random battles).
It charged every spell and paid for nothing, which fits the Fireball falling from 2.6 a game to 0.1 to 0.6 in the league.
Units are now priced at their level.

400 updates from v1000, everything else as before. Quick checks, meta decks, fair information, 400 games each:

| v1000 (start) | v1050 | v1100 | v1150 | v1200 | v1250 | v1300 | v1350 | v1400 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 54.0% | 64.2% | 60.2% | 67.5% | 70.2% | 63.2% | 69.2% | 68.0% | 65.2% |

v1200 over 1,000 games per matchup, against v300:

| Against | Information | v300 | v1200 | 95% interval |
| --- | --- | --- | --- | --- |
| Generalist, meta decks | fair | 54.9% | 69.5% | 66.6% to 72.3% |
| Generalist, meta decks | early | 56.7% | 72.0% | 69.1% to 74.7% |
| Generalist, Barbarian King decks | fair | 65.7% | 75.5% | 72.7% to 78.1% |
| Generalist, Evo Archer Queen decks | fair | 47.4% | 67.3% | 64.3% to 70.1% |
| Unseen recorded players | fair | 88.7% | 93.1% | 91.4% to 94.5% |
| A-hog26-v0 (imitation) | fair | 82.4% | 76.2% | 73.5% to 78.7% |
| A-hog26-v0 (imitation) | early | 84.2% | 83.1% | 80.7% to 85.3% |

Gate: not passed. Every matchup against the generalist and the unseen players is ahead beyond the noise, but the imitation
model, met in training, is beaten less often without early information. The generalist's decks were met in training too.

v1300, 100 updates later ([report](reports/A-hog26-v1300.md)), misses the other way: no matchup behind v300, but weaker
than v1200 on meta decks.

| Against | Information | v300 | v1200 | v1300 |
| --- | --- | --- | --- | --- |
| Generalist, meta decks | fair | 54.9% | 69.5% | 63.5% |
| Generalist, meta decks | early | 56.7% | 72.0% | 67.3% (64.3% to 70.1%) |
| Generalist, Barbarian King decks | fair | 65.7% | 75.5% | 74.4% |
| Generalist, Evo Archer Queen decks | fair | 47.4% | 67.3% | 62.6% |
| Unseen recorded players | fair | 88.7% | 93.1% | 90.7% |
| A-hog26-v0 (imitation) | fair | 82.4% | 76.2% | 87.2% |

Gate for v1300: not passed, the meta interval starts at 64.3%, 65% needed.

## A-hog26-v300, league (11 December 2026)

1,000 games per matchup and condition, half on each side, sampled actions, the 21-tick delay for both sides, levels 16.
"Early" means the agent sees the opponent's play during the delay; the opponents never do. The generalist's decks were met
in training; the recorded players were not.

| Against | Agent's information | Win rate | 95% interval | Crowns | Tower health kept |
| --- | --- | --- | --- | --- | --- |
| Generalist, meta decks | fair | 54.9% | 51.8% to 58.0% | 1.20 : 0.87 | 54.6% |
| Generalist, meta decks | early | 56.7% | 53.6% to 59.7% | 1.17 : 0.80 | 56.7% |
| Generalist, Barbarian King decks | fair | 65.7% | 62.7% to 68.6% | 1.44 : 0.73 | 58.5% |
| Generalist, Evo Archer Queen decks | fair | 47.4% | 44.3% to 50.5% | 1.05 : 0.99 | 50.3% |
| Unseen recorded players | fair | 88.7% | 86.6% to 90.5% | 2.63 : 0.66 | 61.9% |
| A-hog26-v0 (imitation) | fair | 82.4% | 79.9% to 84.6% | 1.33 : 0.23 | 76.5% |

Gate: not passed (53.6% at the bottom of the interval, 65% needed). No matchup fell behind A-hog26-v200.

### How the league got here

Versions only 100 updates apart play very differently, so every version is checked against the generalist on meta decks and
the best one is kept. Quick checks, fair information (200 to 400 games each, so about ±5 to 7 points):

| Version | Run | Meta decks |
| --- | --- | --- |
| v0 | imitation | 33% to 36% |
| v200 | first run | 38% to 41% |
| v450 | first run | 30% to 36% |
| v300 | second run, from v200 | 55.7% |
| v500 to v570 | second run | 35% to 36% |
| v350 | third run, from v300 | 56.8% |
| v400 / v450 | third run | 48.0% / 50.5% |
| v500 / v550 / v599 | third run | 41.0% / 38.5% / 42.5% |

Every run improves for 100 to 150 updates, then loses ground against the generalist while still beating recorded players
about 80% of the time. A lower learning rate and a lasting pull towards the imitation policy did not stop it. The versions
that decline give up the Fireball (2.6 per game for v0, 0.1 for v599) and play more cheap cards (Skeletons and Ice Spirit
11 per game for v0, about 17 later). Rewarding the move that played a card, rather than the moment its effect ends, is the
next change.

### Ablation: the league without recorded players (11 December 2026)

300 updates from v300 with no ghost games (their 20% went to the generalist), the rest unchanged
(`python -m hog26.league --config ... --keep-apart`). Against the generalist on meta decks, fair information:

| Updates | With ghosts, training games | Without ghosts, training games | With ghosts, quick check | Without ghosts, quick check |
| --- | --- | --- | --- | --- |
| 300 to 375 | 56% | 56% | | |
| 375 to 450 | 56% | 56% | 48.0% (v400) | |
| 450 to 525 | 48% | 56% | 50.5% (v450) | 62.7% (v450) |
| 525 to 600 | 44% | 58% | 41.0% / 38.5% (v500 / v550) | 58.0% / 53.5% (v500 / v550) |
| at 600 | | | 42.5% (v599) | 58.8% (v600) |

Quick checks are 400 games each (about ±5 points). The decline is gone without the recorded players: they do not react,
so beating them rewards habits that a reacting opponent punishes. The ghosts stay in the evaluation (unseen ones) and will
come back in a form that does not pull the policy this way.

The no-ghost v450 over 1,000 games per matchup (fair information only), next to v300:

| Against | v300 | No-ghost v450 |
| --- | --- | --- |
| Generalist, meta decks | 54.9% | 56.9% (53.8% to 59.9%) |
| Generalist, Barbarian King decks | 65.7% | 66.8% |
| Generalist, Evo Archer Queen decks | 47.4% | 49.3% |
| Unseen recorded players | 88.7% | 89.9% |
| A-hog26-v0 (imitation) | 82.4% | 85.2% |

Slightly ahead everywhere, but within the noise: without ghosts the league holds its level instead of losing it, and does
not yet climb. Its 62.7% quick check was on the lucky side.

Recordings that play only their first minute, the generalist reacting after it, still lose ground (12 December 2026,
300 updates from v300, quick checks of 400 games on meta decks):

| Version | Full recordings | First minute only | None |
| --- | --- | --- | --- |
| v450 | 50.5% | 57.2% | 62.7% |
| v500 | 41.0% | 50.0% | 58.0% |
| v550 | 38.5% | 50.7% | 53.5% |
| v600 | 42.5% (v599) | 45.5% | 58.8% |

So the league runs without them, and they are met in the ghost review after it. The versions trained with recordings
also give up the Fireball; without them v600 still plays 0.6 a game, as v300 did.

### A tighter pull towards imitation (12 December 2026)

Without recorded players the league still lost ground after about 600 updates (56% to 43% in training against the
generalist), once the pull towards imitation fell to its old floor of 0.001 and the distance to it grew past 0.18. The
pull now holds the distance near 0.15 and never drops under 0.01. A 400-update run from the no-ghost v600 with it held
steady instead of collapsing, but did not climb. Quick checks, meta decks, fair information, 400 games each:

| v600 (start) | v650 | v700 | v750 | v800 | v850 | v900 | v950 | v1000 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 58.8% | 55.2% | 52.5% | 55.5% | 49.5% | 50.0% | 50.2% | 50.5% | 54.0% |

The no-ghost v600 over 1,000 games per matchup, against v300 ([report](reports/A-hog26-v600.md)):

| Against | Information | v300 | v600 |
| --- | --- | --- | --- |
| Generalist, meta decks | fair | 54.9% | 56.0% |
| Generalist, meta decks | early | 56.7% | 54.2% |
| Generalist, Barbarian King decks | fair | 65.7% | 62.8% |
| Generalist, Evo Archer Queen decks | fair | 47.4% | 45.5% |
| Unseen recorded players | fair | 88.7% | 87.9% |
| A-hog26-v0 (imitation) | fair | 82.4% | 79.6% |

Level on meta decks, and behind v300 beyond the noise in three matchups with early information (Barbarian King 68.3% to
64.0%, unseen players 90.0% to 86.8%, imitation 84.2% to 77.2%). **v300 stays the best model.** The league now keeps its
level; making it climb is the next problem.

## A-hog26-v0, imitation (10 December 2026)

Nine epochs: three on the specialist and pretrain sets together, then six on the specialist set. Measured on the held-out
specialist matches, at every human play: how often the model's first choice is the same card, and how often its tile is
within 2 tiles of the human's.

| Epoch | Same card | Tile within 2 | Same card, no early information |
| --- | --- | --- | --- |
| 1 | 60.8% | 57.3% | 60.9% |
| 3 | 64.5% | 62.8% | 64.5% |
| 6 | 66.2% | 64.5% | 66.0% |
| 9 | 67.0% | 65.3% | 67.0% |

Early information (the opponent's play during the command delay) changes these numbers by at most 0.2 points.

## B-general-v0, imitation (11 December 2026)

The generalist, the league's frozen sparring partner. Six epochs: four on the general, pretrain and specialist sets together,
then two on the general set. Measured on the held-out general matches (any deck):

| Epoch | Same card | Tile within 2 |
| --- | --- | --- |
| 1 | 56.9% | 52.1% |
| 3 | 61.2% | 58.5% |
| 5 | 63.2% | 60.2% |
| 6 | 63.5% | 60.7% |

Without early information: 63.5% and 60.8%.

## Replay validation (10 December 2026)

Every candidate match is played again in RoyaleSim 0.1.68. A side is kept when the engine accepts every recorded play; ghosts
must also end with the recorded crowns.

| Set | Used for | Candidates | Kept | Training | Held out |
| --- | --- | --- | --- | --- | --- |
| specialist | the exact deck, forms included | 13,550 | 6,181 | 5,558 | 623 |
| pretrain | at least 6 of the 8 cards | 11,914 | 5,336 | 4,816 | 520 |
| ghosts | recorded opponents | 6,000 | 1,823 | 1,650 | 173 |
| general | both sides of meta matches, any deck (11 December) | 20,000 | 9,464 | 8,574 | 890 |

More than half are rejected: without the original random state, a replayed battle can drift from the real one until a
recorded play is no longer possible. The split is by match, so a held-out match is held out of every set.

## How models will be judged

| Matchup | Opponent | Met in training |
| --- | --- | --- |
| meta | the generalist on meta decks | yes |
| barbarian_king, evo_archer_queen | the generalist on December decks | yes |
| imitation | `A-hog26-v0` | yes |
| ghosts_unseen | held-out recorded players | no |

- 1,000 games per matchup, half on each side, each with and without early information. Opponents never have it.
- Win rate with a 95% Wilson interval (a draw is not a win), crowns, and tower health kept and taken.
- Numbers against opponents met in training can overstate general strength.

# Results

The best model so far is **A-hog26-v300**: 300 league updates from imitation. It does not pass the gate yet (65% against
the generalist on meta decks, at the bottom of the 95% interval). Full report: [reports/A-hog26-v300.md](reports/A-hog26-v300.md).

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

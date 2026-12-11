# Results

No model has played its full evaluation (1,000 games per matchup) yet. This page has the data numbers and the imitation
results now, and gets a section per model once its evaluation is done.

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

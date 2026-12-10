# Results

No trained model has been evaluated yet. This page has the data numbers now, and gets a section per model once its full
evaluation (1,000 games per matchup) is done.

## Replay validation (10 December 2026)

Every candidate match is played again in RoyaleSim 0.1.68. A side is kept when the engine accepts every recorded play; ghosts
must also end with the recorded crowns.

| Set | Used for | Candidates | Kept | Training | Held out |
| --- | --- | --- | --- | --- | --- |
| specialist | the exact deck, forms included | 13,550 | 6,181 | 5,558 | 623 |
| pretrain | at least 6 of the 8 cards | 11,914 | 5,336 | 4,816 | 520 |
| ghosts | recorded opponents | 6,000 | 1,823 | 1,650 | 173 |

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

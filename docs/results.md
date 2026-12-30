# Results

All battles are played in the crforge simulator, with Hog 2.6 on one side and the ladder's decks on the other, at level 16.
Margins are at 95%.

## Exams

### Round 400, 30 December 2026: new best

2,048 battles, the same for both. This version is [included](../checkpoints/README.md).

| Opponent | Mastermind v1 | CRAI | Difference |
| --- | --- | --- | --- |
| Mastermind v1 | 30.4% | **48.5%** | +18.1 ± 4.2 |
| Ss-babaaini | 37.6% | **47.7%** | +10.1 ± 4.3 |
| GolemSmash v3 | 52.0% | **86.0%** | +34.0 ± 4.2 |
| **All** | 40.0% | **60.7%** | **+20.7 ± 2.5** |

The gain is larger than the margin against every opponent. A good part of it comes from GolemSmash v3, the weakest of the three.

### Every exam so far

| Round | Battles | vs Mastermind | vs Ss-babaaini | vs GolemSmash v3 | All | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| 0 (Mastermind v1) | 2,048 | 30.4% | 37.6% | 52.0% | 40.0% | start |
| 80 | 2,048 | 37.1% | 40.1% | 55.6% | 44.2% | best |
| 160 | 2,048 | 41.8% | 43.7% | 62.1% | 49.2% | best |
| 240 | 1,024 | 45.9% | 41.7% | 53.2% | 46.9% | kept |
| 320 | 2,048 | 45.9% | 49.9% | 77.4% | 57.7% | best |
| **400** | 2,048 | **48.5%** | **47.7%** | **86.0%** | **60.7%** | best |

Round 240 sat only the first half of the battles, so its numbers do not compare directly with the others.

## Choosing where to start

Before training, 256 battles against each opponent with Hog 2.6:

| Starting model | vs GolemSmash v3 | vs Ss-babaaini |
| --- | --- | --- |
| **Mastermind v1** | **52.5%** ± 6 | **39.1%** ± 6 |
| GolemSmash v3 | 44.5% ± 6 | 17.8% ± 5 |
| GolemSmash v2 | 21.5% ± 5 | 7.4% ± 3 |

## Known limits

- **It is about even, not ahead,** against the two strongest opponents.
- **It trained against these same opponents.** A model it has never met is not tried yet.
- **Level 11 is not tried yet.** [TowerBench](https://ofthevalley.cc/towerbench/), a public ranking on the same simulator, plays at that level.
- **Results come from a simulator.** They say nothing about live players.
- **One deck.** With any other, use the model it starts from.

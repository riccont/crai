# Results

All battles are played in the crforge simulator, with Hog 2.6 on one side and the ladder's decks on the other, at level 16.
Margins are at 95%.

## Exams

### Round 80, 29 December 2026: new best

2,048 battles, the same for both. This version is [included](../checkpoints/README.md).

| Opponent | Mastermind v1 | CRAI | Difference |
| --- | --- | --- | --- |
| Mastermind v1 | 30.4% | **37.1%** | +6.7 ± 4.3 |
| Ss-babaaini | 37.6% | **40.1%** | +2.5 ± 4.5 |
| GolemSmash v3 | 52.0% | **55.6%** | +3.6 ± 4.4 |
| **All** | 40.0% | **44.2%** | **+4.3 ± 2.5** |

The gain is larger than the margin overall and against Mastermind. Against the other two it is not certain yet.

## Choosing where to start

Before training, 256 battles against each opponent with Hog 2.6:

| Starting model | vs GolemSmash v3 | vs Ss-babaaini |
| --- | --- | --- |
| **Mastermind v1** | **52.5%** ± 6 | **39.1%** ± 6 |
| GolemSmash v3 | 44.5% ± 6 | 17.8% ± 5 |
| GolemSmash v2 | 21.5% ± 5 | 7.4% ± 3 |

## Known limits

- **It still loses more than it wins** against the two strongest opponents.
- **Level 11 is not tried yet.** [TowerBench](https://ofthevalley.cc/towerbench/), a public ranking on the same simulator, plays at that level.
- **Results come from a simulator.** They say nothing about live players.
- **One deck.** With any other, use the model it starts from.

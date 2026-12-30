# Training history

[English home](../README.md) · [Italiano](../README.it.md) · [Models](../checkpoints/README.md) · [Training commands](training.md)

All battles are played in the crforge simulator, with Hog 2.6 on one side and the ladder's decks on the other, at level 16.
Margins are at 95%.

```mermaid
flowchart TD
    M[Mastermind v1] -->|weights| H[Hog 2.6 specialist 1]
    M -.->|opponent| H
    S[Ss-babaaini] -.->|opponent| H
    G[GolemSmash v3] -.->|opponent| H
```

## 1. Choose where to start

Before training, 256 battles against each opponent with Hog 2.6:

| Starting model | vs GolemSmash v3 | vs Ss-babaaini |
| --- | --- | --- |
| **Mastermind v1** | **52.5%** ± 6 | **39.1%** ± 6 |
| GolemSmash v3 | 44.5% ± 6 | 17.8% ± 5 |
| GolemSmash v2 | 21.5% ± 5 | 7.4% ± 3 |

Mastermind v1 was the strongest with this deck, although it was never trained for it alone, so training starts from there.

## 2. Teach only the critic, then the model

Mastermind's file has no critic, the part that judges how a battle is going. In the first 20 rounds only a new critic learns and the model does not
change. Its learning rate then grows over 20 more rounds. Only the result of the battle is rewarded: there is no bonus for playing the Hog Rider.

## 3. Every exam so far

| Round | Battles | vs Mastermind | vs Ss-babaaini | vs GolemSmash v3 | All | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| 0 (Mastermind v1) | 2,048 | 30.4% | 37.6% | 52.0% | 40.0% | start |
| 80 | 2,048 | 37.1% | 40.1% | 55.6% | 44.2% | best |
| 160 | 2,048 | 41.8% | 43.7% | 62.1% | 49.2% | best |
| 240 | 1,024 | 45.9% | 41.7% | 53.2% | 46.9% | kept |
| 320 | 2,048 | 45.9% | 49.9% | 77.4% | 57.7% | best |
| 400 | 2,048 | 48.5% | 47.7% | 86.0% | 60.7% | best |
| **480** | 2,048 | **48.3%** | **49.0%** | **89.5%** | **62.2%** | best |

Round 240 sat only the first half of the battles, so its numbers do not compare directly with the others. Round 480 beat round 400 by 1.5 ± 2.4 points, less than the margin.

## 4. The best version so far: round 480

2,048 battles, the same for both. It is the best version so far; training goes on, and no model is [published](../checkpoints/README.md) yet.

| Opponent | Mastermind v1 | CRAI | Difference |
| --- | --- | --- | --- |
| Mastermind v1 | 30.4% | **48.3%** | +17.9 ± 4.3 |
| Ss-babaaini | 37.6% | **49.0%** | +11.4 ± 4.4 |
| GolemSmash v3 | 52.0% | **89.5%** | +37.5 ± 4.0 |
| **All** | 40.0% | **62.2%** | **+22.2 ± 2.5** |

The gain is larger than the margin against every opponent. A good part of it comes from GolemSmash v3, the weakest of the three.

## 5. A new opponent

[CRYPtonite v0.6](https://huggingface.co/crip-torium/CRYPtonite) by crip-torium came out on 30 December 2026. Version 0.5 leads TowerBench's
generalists, and it was trained from zero, so it plays unlike the others. The program can now train against it. Every exam above is from before:
the model has not met it yet.

## Known limits

- **It is about even, not ahead,** against the two strongest opponents.
- **It trained against these same opponents.** A model it has never met is not tried yet.
- **Level 11 is not tried yet.** [TowerBench](https://ofthevalley.cc/towerbench/), a public ranking on the same simulator, plays at that level.
- **Results come from a simulator.** They say nothing about live players.
- **One deck.** With any other, use the model it starts from.

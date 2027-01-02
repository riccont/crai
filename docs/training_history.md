# Training history

[Home](../README.md) · [Models](../checkpoints/README.md) · [Training commands](training.md)

CRAI has one model of its own: **Hog 2.6 Specialist**. The current version, **v0.3**, comes from round 1030; v0.2 from round 700, and v0.1 from round 480. It starts from Mastermind v1, a strong model for every deck, and learns to play one deck better by meeting strong opponents.

## The models

| Model | Character | Role |
| --- | --- | --- |
| **[Mastermind v1](https://github.com/Mr-Badass2/mastermind-v1)** | Strong with every deck | Starting point and opponent |
| **[Hog 2.6 Specialist v0.3](../checkpoints/2_6hog_expert/hog26-specialist-v0.3.pt)** | Plays Hog 2.6 only | The model of this project |
| **[Ss-babaaini](https://github.com/Ssbban/CR_Ss-bban)** | Strong with every deck | Opponent |
| **[GolemSmash v3](https://huggingface.co/willyy5/GolemSmash)** | The weakest of the opponents | Opponent |
| **[CRYPtonite v0.6](https://huggingface.co/crip-torium/CRYPtonite)** | Trained from zero, unlike the others | New opponent, met after v0.1 |

```mermaid
flowchart TD
    M[Mastermind v1] -->|Initialize weights| H[Hog 2.6 Specialist]
    M -.->|Frozen opponent| H
    S[Ss-babaaini] -.->|Frozen opponent| H
    G[GolemSmash v3] -.->|Frozen opponent| H
    C[CRYPtonite v0.6] -.->|After v0.1| H
```

All battles are played in the crforge simulator at level 16, with Hog 2.6 on one side and the ladder's decks on the other. Margins are at 95%.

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
change. Its learning rate then grows over 20 more rounds. Up to round 818 only the result of the battle is rewarded, and there is still no bonus for playing the Hog Rider.

## 3. Meet strong opponents

Half of the battles are against the model itself or one of its older versions. In the other half, up to round 493, it met Mastermind v1 and Ss-babaaini in 20% of the battles each, and GolemSmash v3 in 10%. The ladder's twenty decks of that time are on the other side.

Every 80 rounds, and every 70 from round 641, an exam compares the model with its best version on the same battles. Up to round 640, five of the eight made it the new best; at rounds 240, 560 and 640 it did not improve, and the older version stayed.

## 4. Make the weakest opponent rarer

By round 480 the model won 89.5% against GolemSmash v3 and had little left to learn from it, while it was still even with the other two. GolemSmash v3 went down to 4% of the battles, and Mastermind v1 and Ss-babaaini up to 23% each.

## 5. Add a new opponent

CRYPtonite v0.6 came out on 30 December 2026. Version 0.5 leads TowerBench's generalists, and it was trained from zero, so it plays unlike the others. From round 614 to round 640 the model met it in 12.5% of the battles. v0.1 is from round 480, so it has never met it.

## 6. More decks to face

On 30 December 2026 TowerBench went from 20 to 45 decks. From round 641 the training uses all 45, and the exam too, so v0.1 sat it again. In that exam CRYPtonite v0.6 takes the place of GolemSmash v3, the weakest of the three.

Before going on, CRYPtonite v0.5 was tried as another place to start. Both models played Hog 2.6 in the same 192 battles against each opponent, with the new decks:

| Opponent | Hog 2.6 Specialist v0.1 | CRYPtonite v0.5 |
| --- | --- | --- |
| Mastermind v1 | **52.6%** | 45.8% |
| Ss-babaaini | **51.6%** | 45.3% |
| CRYPtonite v0.6 | **44.8%** | 31.8% |

CRYPtonite v0.5 was not trained for this deck, but v0.1 was ahead against all three, so the training goes on from our own model.

## 7. Stop waiting for the other side

On 31 December 2026 the author of TowerBench noticed that v0.1 and v0.2 hardly play against each other until the last half minute. We found the same in 48 battles for each row, 32 for Ss-babaaini and CRYPtonite v0.6, at level 11:

| Battle | First card of the side named first (median) | Its cards in a battle |
| --- | --- | --- |
| v0.2 against v0.1, both with Hog 2.6 | 274 s | 14 |
| Mastermind v1 against itself, both with Hog 2.6 | 10 s | 74 |
| v0.2 against Mastermind v1, ladder decks | 13 s | 66 |
| v0.2 against Ss-babaaini, ladder decks | 12 s | 64 |
| v0.2 against CRYPtonite v0.6, ladder decks | 15 s | 67 |

The model had learned to let the other side play first: against Ss-babaaini and CRYPtonite v0.6 it never opened. That is a fair choice, but when both sides wait nobody plays. Round 80 did not do it, round 300 did. Only the result was rewarded, so waiting was free, and the exam looked only at who won.

From round 818 a moment with a full elixir bar costs a little, and with a full bar the model is pulled towards the moments when the original Mastermind would play. The exam refuses a version that waits against itself. Against itself the bar was full 96% of the time at round 819, and from round 823 on it stayed under 6%. At round 1030 somebody plays in the first 30 seconds of all its 64 battles against itself, where v0.2 never does. This is v0.3, and it did not get weaker: see the results below. **v0.1 and v0.2 still wait.**

## 8. Keep the first versions as opponents

On 1 January 2027 the author of TowerBench found that v0.3 lost to v0.1 when both play Hog 2.6, 24.5 to 35.5. It was not luck. We played 512 battles of each, at level 11:

| v0.3 against, both with Hog 2.6 | Won |
| --- | --- |
| v0.1 | 43.8% ± 4.3 |
| v0.2 | 52.9% ± 4.3 |

In training the opponents play the ladder's 45 decks, so the model seldom meets its own deck. The older versions it met were only the last ten. That is our guess at the reason, not something we have shown. From round 1050 v0.1 and v0.2 are opponents in 6% of the battles, always with Hog 2.6. Whether this helps is not known yet.

## Results and practical play

### With the ladder's 45 decks

| Round | Battles | vs Mastermind | vs Ss-babaaini | vs CRYPtonite v0.6 | All | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| 480 (v0.1) | 1,536 | | | | 49.7% | start |
| 700 (v0.2) | 1,536 | 57.4% | 58.7% | 49.6% | 55.2% | best |
| 770 | 1,536 | 54.1% | 58.0% | 52.3% | 54.8% | kept |
| **1030 (v0.3)** | 1,536 | **58.2%** | **59.6%** | **53.1%** | **57.0%** | best |

v0.3 did 1.7 ± 2.8 points better than v0.2 in the same battles. That is less than the margin: it may be a little stronger, and it is not clearly weaker. What surely changed is that it no longer waits.

v0.2 did 5.5 ± 2.9 points better than v0.1 in the same battles, more than the margin. Round 770 did 0.4 ± 2.8 points worse than v0.2, which is even. The exam kept only the total of v0.1.

The same 192 battles against each opponent as in the comparison above, which are not the exam's:

| Opponent | v0.1 | v0.2 |
| --- | --- | --- |
| Mastermind v1 | 52.6% | **54.7%** |
| Ss-babaaini | 51.6% | **59.4%** |
| CRYPtonite v0.6 | 44.8% | 43.8% |
| **All** | 49.7% | **52.6%** |

The margin of each row is about 8 points, so they only say that v0.2 is not worse. Against CRYPtonite v0.6 there is no gain here.

### With the older 20 decks

| Round | Battles | vs Mastermind | vs Ss-babaaini | vs GolemSmash v3 | All | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| 0 (Mastermind v1) | 2,048 | 30.4% | 37.6% | 52.0% | 40.0% | start |
| 80 | 2,048 | 37.1% | 40.1% | 55.6% | 44.2% | best |
| 160 | 2,048 | 41.8% | 43.7% | 62.1% | 49.2% | best |
| 240 | 1,024 | 45.9% | 41.7% | 53.2% | 46.9% | kept |
| 320 | 2,048 | 45.9% | 49.9% | 77.4% | 57.7% | best |
| 400 | 2,048 | 48.5% | 47.7% | 86.0% | 60.7% | best |
| **480 (v0.1)** | 2,048 | **48.3%** | **49.0%** | **89.5%** | **62.2%** | best |
| 560 | 1,024 | 48.2% | 42.7% | 86.6% | 59.1% | kept |
| 640 | 2,048 | 49.7% | 52.5% | 82.8% | 61.6% | kept |

Rounds 240 and 560 sat only the first half of the battles, so their numbers do not compare directly with the others. Round 480 beat round 400 by 1.5 ± 2.4 points, less than the margin. In the battles they share, round 560 did 2.0 ± 3.3 points worse than round 480. Round 640 did 0.6 ± 2.4 points worse, which is even: it won a little more against the two strongest opponents and less against GolemSmash v3.

Compared with the model it starts from, on the same 2,048 battles, v0.1:

| Opponent | Mastermind v1 | Hog 2.6 Specialist v0.1 | Difference |
| --- | --- | --- | --- |
| Mastermind v1 | 30.4% | **48.3%** | +17.9 ± 4.3 |
| Ss-babaaini | 37.6% | **49.0%** | +11.4 ± 4.4 |
| GolemSmash v3 | 52.0% | **89.5%** | +37.5 ± 4.0 |
| **All** | 40.0% | **62.2%** | **+22.2 ± 2.5** |

The gain is larger than the margin against every opponent. A good part of it comes from GolemSmash v3, the weakest of the three.

These results have limits:

- **It loses to v0.1 when both play Hog 2.6:** 43.8% in 512 battles.
- **It is not clearly ahead of CRYPtonite v0.6:** 53.1% in 512 battles, with a margin of about 4 points.
- **It trained against these same opponents.** v0.3 has not met a model that was not in its training.
- **These exams are at level 16.** [TowerBench](https://ofthevalley.cc/towerbench/), a public ranking on the same simulator, plays at level 11.
- **Results come from a simulator.** They say nothing about live players.
- **One deck.** With any other, use the model it starts from.

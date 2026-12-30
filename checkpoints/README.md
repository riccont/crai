# Models

[Home](../README.md) · [Training](../docs/training.md) · [Training history](../docs/training_history.md)

CRAI trains a **specialist for one deck, 2.6 Hog Cycle**. The first version, v0.1, is still being trained and is not in this folder yet.

## Checkpoint selection

| Model | Use | File |
| --- | --- | --- |
| Hog 2.6 Specialist v0.1 | Hog 2.6 Cycle only | In training: best version so far from round 480 |

It is published when it wins more than half of its exam battles against each of Mastermind v1, Ss-babaaini and GolemSmash v3. The [training history](../docs/training_history.md) has every exam.

Its deck is Hog Rider, Hero Musketeer, Evolved Cannon, Fireball, The Log, Evolved Skeletons, Ice Golem, and Ice Spirit. For any other deck, use [Mastermind v1](https://github.com/Mr-Badass2/mastermind-v1), the model it starts from.

## Local inference

```powershell
.\.venv\Scripts\python.exe tools/check_install.py
$env:HOG26_MODEL = "runs/hog/best.pt"
```

`hog26.bot:make` then plays that version, one decision at a time. See the [TowerBench bot](../docs/towerbench_bot.md) for complete commands.

## Evaluation

```powershell
.\.venv\Scripts\python.exe -m hog26.evaluate runs/hog/best.pt Mastermind --games 256
```

Each version plays Hog 2.6 against strong models with the ladder's decks. All versions play the same battles, half from each side.

| Option | Contents |
| --- | --- |
| `--against` | Opponents: `Mastermind`, `Ss`, `v3`, `CRYPtonite` |
| `--games` | Battles against each one |
| `--level` | Level of cards and towers |
| `--seed` | Which battles |

Compare versions only with the same battles, level and opponents. Report the number of battles and the opponent with any win rate.

## Training

Follow the [training guide](../docs/training.md). To put the best version of a run in this folder:

```powershell
.\.venv\Scripts\python.exe tools/export_checkpoint.py runs/hog
```

Published files are identified by SHA-256 in [manifest.json](manifest.json). They have the form of Mastermind's file and load with `weights_only=True`, so opening one runs no code. Like Mastermind v1, © Mr-Badass2, they are under [AGPL-3.0](../LICENSE).

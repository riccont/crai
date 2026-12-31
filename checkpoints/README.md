# Models

[Home](../README.md) · [Training](../docs/training.md) · [Training history](../docs/training_history.md)

CRAI trains a **specialist for one deck, 2.6 Hog Cycle**. The current version, v0.2, is included. It plays with the code and the tables of Mastermind v1, which are downloaded apart: see the [installation guide](../docs/getting_started.md).

## Checkpoint selection

| Model | Use | File |
| --- | --- | --- |
| Hog 2.6 Specialist v0.2 | Hog 2.6 Cycle only | [2_6hog_expert/hog26-specialist-v0.2.pt](2_6hog_expert/hog26-specialist-v0.2.pt) |

It comes from round 700. In its exam of 1,536 battles at level 16, with the ladder's 45 decks, it won 57.4% against Mastermind v1, 58.7% against Ss-babaaini and 49.6% against CRYPtonite v0.6. It waits for the other side to play first: against a model that also waits, hardly anything happens until the last half minute.

The file of v0.1, from round 480, stays in the folder for now, because TowerBench was given its address. The [training history](../docs/training_history.md) has every exam.

Its deck is Hog Rider, Hero Musketeer, Evolved Cannon, Fireball, The Log, Evolved Skeletons, Ice Golem, and Ice Spirit. For any other deck, use [Mastermind v1](https://github.com/Mr-Badass2/mastermind-v1), the model it starts from.

## Local inference

```powershell
.\.venv\Scripts\python.exe tools/check_install.py
$env:HOG26_MODEL = "checkpoints/2_6hog_expert/hog26-specialist-v0.2.pt"
```

`hog26.bot:make` then plays it, one decision at a time. See the [TowerBench bot](../docs/towerbench_bot.md) for complete commands.

## Evaluation

```powershell
.\.venv\Scripts\python.exe -m hog26.evaluate checkpoints/2_6hog_expert/hog26-specialist-v0.2.pt Mastermind --games 256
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

# Models

[English home](../README.md) · [Italiano](../README.it.md) · [Training](../docs/training.md) · [Training history](../docs/training_history.md)

CRAI includes one model, the best version so far. Training goes on.

## Checkpoint selection

| Model | Use | File |
| --- | --- | --- |
| Hog 2.6 specialist 1 | Hog 2.6 Cycle only, from round 400 | [2_6hog_expert/hog26-specialist1.pt](2_6hog_expert/hog26-specialist1.pt) |

**Its deck:** Hog Rider, Musketeer (Hero), Cannon (Evo), Skeletons (Evo), Ice Golem, Ice Spirit, Fireball, The Log. With any other deck, use
[Mastermind v1](https://github.com/Mr-Badass2/mastermind-v1), the model it starts from.

## Evaluation

After the [installation](../docs/getting_started.md), from the repository root:

```powershell
.\.venv\Scripts\python.exe -m hog26.evaluate checkpoints/2_6hog_expert/hog26-specialist1.pt Mastermind --games 256
```

It plays Hog 2.6 against strong models with the ladder's decks, and then Mastermind plays the same battles.

| Option | What it sets |
| --- | --- |
| `--against` | The opponents: `Mastermind`, `Ss`, `v3` |
| `--games` | Battles against each one |
| `--level` | Level of cards and towers |
| `--seed` | Which battles |

Compare versions only with the same battles, level and opponents, and give the number of battles with any win rate.

## Training

To put the best version of a run here, with its size and SHA-256 in the manifest:

```powershell
.\.venv\Scripts\python.exe tools/export_checkpoint.py runs/hog
```

## The file

It has the same form as Mastermind's: `config` and `state_dict`, 19.4 million parameters. It loads with `weights_only=True`, so opening it runs
no code. Its SHA-256 is in [manifest.json](manifest.json).

## License

[AGPL-3.0](../LICENSE), like Mastermind v1, © Mr-Badass2, which it was trained from. The code that trained it is in this repository.

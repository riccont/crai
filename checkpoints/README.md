# Models

[Home](../README.md) · [Training](../docs/training.md) · [Results](../docs/results.md)

| Model | Use | File |
| --- | --- | --- |
| CRAI, round 80 | Hog 2.6 Cycle only | [hog26-round-00080.pt](hog26-round-00080.pt) |

Only the best version so far is here. It is an early one: training goes on.

**Its deck:** Hog Rider, Musketeer (Hero), Cannon (Evo), Skeletons (Evo), Ice Golem, Ice Spirit, Fireball, The Log. With any other deck, use
[Mastermind v1](https://github.com/Mr-Badass2/mastermind-v1), the model it starts from.

## Evaluate it

After the [installation](../docs/getting_started.md), from the repository root:

```powershell
.\.venv\Scripts\python.exe -m hog26.evaluate checkpoints/hog26-round-00080.pt Mastermind --games 256
```

It plays Hog 2.6 against strong models with the ladder's decks, and then Mastermind plays the same battles. Use `--against` for the opponents,
`--level` for the card level and `--seed` for the battles.

## The file

It has the same form as Mastermind's: `config` and `state_dict`, 19.4 million parameters. It loads with `weights_only=True`, so opening it runs
no code. [manifest.json](manifest.json) has its size and SHA-256:

```powershell
Get-FileHash checkpoints/hog26-round-00080.pt
```

## License

[AGPL-3.0](../LICENSE), like Mastermind v1, © Mr-Badass2, which it was trained from. The code that trained it is in this repository.

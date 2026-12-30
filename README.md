<p align="center">
  <img src="docs/assets/logo.png" width="240" alt="CRAI logo: golden letters on a blue shield, with a crown and crossed hammers">
</p>
<h1 align="center">CRAI</h1>
<p align="center"><strong>One deck, played as well as it can be.</strong></p>
<p align="center">Train a Clash Royale model on Hog 2.6 Cycle, offline, with PPO self-play from a strong starting model.</p>
<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-AGPL_3.0-blue.svg" alt="AGPL 3.0"></a>
  <img src="https://img.shields.io/badge/Python-3.12-3776AB.svg" alt="Python 3.12">
  <img src="https://img.shields.io/badge/Learning-PPO-EE4C2C.svg" alt="PPO">
  <a href="https://github.com/voonhous/crforge"><img src="https://img.shields.io/badge/Simulator-crforge-2ea44f.svg" alt="Simulator: crforge"></a>
</p>
<p align="center">
  <a href="docs/getting_started.md">Installation</a> ·
  <a href="docs/training.md">Training</a> ·
  <a href="docs/results.md">Results</a> ·
  <a href="checkpoints/README.md">Models</a> ·
  <a href="docs/architecture.md">Architecture</a>
</p>

> **Status, 30 December 2026: 461 rounds in, best version from round 400**
>
> With Hog 2.6 it plays much better than the model it starts from. Training goes on, and the best version so far is
> [included](checkpoints/README.md).

## The model

**CRAI plays one deck:** Hog Rider · Musketeer (Hero) · Ice Golem · Ice Spirit · Skeletons (Evo) · Cannon (Evo) · Fireball · The Log

It starts from [Mastermind v1](https://github.com/Mr-Badass2/mastermind-v1) by Mr-Badass2, which plays every deck and remembers the last
minute of the battle, and goes on training it with Hog 2.6 only. Both played the same 2,048 battles at level 16:

| Playing Hog 2.6 | vs Mastermind | vs Ss-babaaini | vs GolemSmash v3 | All |
| --- | --- | --- | --- | --- |
| Mastermind v1 | 30.4% | 37.6% | 52.0% | 40.0% |
| **CRAI, round 400** | **48.5%** | **47.7%** | **86.0%** | **60.7%** |

The overall gain is **+20.7 ± 2.5 points**. See the [results](docs/results.md) for the margins and what is not certain yet, and
the [model guide](checkpoints/README.md) for the file.

## Features

- **Specialised training.** One side always plays Hog 2.6; the other plays the ladder's twenty decks.
- **Strong opponents.** The model itself, its older versions, Mastermind, Ss-babaaini and GolemSmash v3.
- **Memory while learning.** Lessons take whole stretches of battles, with the memory as it was in play.
- **An exam every 80 rounds.** The same battles for every version. The best one is kept, and a clearly worse one is undone.
- **Runs on modest GPUs.** 768 battles at a time in 6 GB, with BF16, or FP16 on cards such as the T4.
- **Only what a player can see.** The other side's elixir and hand are not in the input.

**1 included model · 1 deck · 20 ladder decks to face · 19.4M parameters · 768 battles at a time**

## Training flow

```mermaid
flowchart LR
    M[Mastermind v1] --> P[Hog 2.6 policy]
    P --> S[Battles in crforge]
    O[Older versions + strong models] --> S
    D[20 ladder decks] --> S
    S --> C[Critic]
    C --> PPO[PPO]
    PPO --> P
    P --> E[Exam every 80 rounds]
    E -->|better| B[Best version]
    E -->|clearly worse| R[Back to the best]
    R --> P
```

See the [architecture guide](docs/architecture.md) for where each part is in the code.

## Quick start

For a fresh machine, follow the [installation guide](docs/getting_started.md). The steps below are a summary.

**You need:** Python 3.12, a CUDA GPU, Java 21, [crforge](https://github.com/voonhous/crforge) built with its card tables, and Mastermind v1.
The card tables, which come from the game, and the other models are not in this repository.

Run from the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -e .[dev]
Copy-Item paths.example.toml paths.toml
```

Write in `paths.toml` where the simulator and the models are, then check that everything works:

```powershell
.\.venv\Scripts\python.exe -m pytest
```

## Train and evaluate

```powershell
.\.venv\Scripts\python.exe -m hog26.train --run runs/hog
```

Started again, it goes on from the last round. The [training guide](docs/training.md) covers the options, the log and how to stop it.

To compare the included model with Mastermind on the same battles:

```powershell
.\.venv\Scripts\python.exe -m hog26.evaluate checkpoints/hog26-round-00400.pt Mastermind --games 256
```

Use `--against` for the opponents, `--level` for the card level and `--seed` for the battles.

## Documentation

| Guide | Contents |
| --- | --- |
| [Getting started](docs/getting_started.md) | Requirements, simulator, models and `paths.toml` |
| [Training](docs/training.md) | Rounds, opponents, exams, options and the log |
| [Results](docs/results.md) | Exams, margins and known limits |
| [Models](checkpoints/README.md) | The included model, how to evaluate it, and its file |
| [Architecture](docs/architecture.md) | Source map, network, critic and lessons |

## License

CRAI is an independent offline project under [AGPL-3.0](LICENSE), like Mastermind v1, © Mr-Badass2, whose code
`src/hog26/mastermind.py` follows. GolemSmash, an opponent, is © willyy5, MIT; crforge is Apache-2.0; the ladder decks and the evaluation kit
are from [TowerBench](https://ofthevalley.cc/towerbench/), MIT. See [NOTICE](NOTICE).

For research only: it never plays the real game. This content is not affiliated with, endorsed, sponsored, or specifically approved by Supercell.

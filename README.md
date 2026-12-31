<p align="center">
  <img src="docs/assets/crai.png" width="240" alt="CRAI logo: golden letters on a blue shield, with a crown and crossed hammers">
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
  <a href="docs/training_history.md">Training history</a> ·
  <a href="checkpoints/README.md">Models</a> ·
  <a href="docs/architecture.md">Architecture</a> ·
  <a href="docs/towerbench_bot.md">TowerBench bot</a>
</p>

<p align="center">
  <img src="docs/assets/battle-montage.gif" width="960" alt="18 battle clips in a six-column, three-row montage at 12 times speed">
</p>

## Pretrained models

The current model, [**Hog 2.6 Specialist v0.2**](checkpoints/2_6hog_expert/hog26-specialist-v0.2.pt), is the best version of the training so far, from round 700. Training goes on.

**Hog 2.6 Specialist is a model for one deck. Playing Hog 2.6, v0.2 won 55.2% of its exam against Mastermind v1, Ss-babaaini and CRYPtonite v0.6. In the same 1,536 battles v0.1 won 49.7%.** It is ahead of the first two, but not of CRYPtonite v0.6. It waits for the other side to play first, which the training now [corrects](docs/training_history.md#7-stop-waiting-for-the-other-side).

The [training history](docs/training_history.md) covers how the model is trained and evaluated.

Choose **Hog 2.6 Specialist** for Hog Cycle, or [Mastermind v1](https://github.com/Mr-Badass2/mastermind-v1) for different decks. The specialist is included in the repository. See the [model guide](checkpoints/README.md) for checkpoint details and evaluation.

## Features

- **Specialised training.** One side always plays Hog 2.6; the other plays the ladder's 45 decks.
- **Strong opponents.** The model itself, its older versions, CRYPtonite, Mastermind, Ss-babaaini and GolemSmash v3.
- **Memory while learning.** Lessons take whole stretches of battles, with the memory as it was in play.
- **An exam every 80 rounds.** The same battles for every version. The best one is kept, a clearly worse one is undone, and one that only waits is refused.
- **Runs on modest GPUs.** 768 battles at a time in 6 GB, with BF16, or FP16 on cards such as the T4.
- **One GPU or more.** With `torchrun` they share the battles, the lessons and the exam.
- **Only what a player can see.** The other side's elixir and hand are not in the input.

**1 deck · 2 included checkpoints · 45 ladder decks to face · 19.4M parameters · 768 battles at a time**

See the [deck data](hog26/data/README.md) for the decks and how often they are met.

## Training flow

```mermaid
flowchart LR
    M[Mastermind v1] --> P[Hog 2.6 policy]
    P --> S[Battles in crforge]
    O[Older versions + strong models] --> S
    D[45 ladder decks] --> S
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
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Write in `.env` where the simulator and the models are, then check that everything is in place:

```powershell
.\.venv\Scripts\python.exe tools/check_install.py
```

## Train and evaluate

```powershell
.\.venv\Scripts\python.exe -m hog26.train --run runs/hog
```

Started again, it goes on from the last round. The [training guide](docs/training.md) covers the options, the log and how to stop it.

To compare the included model with Mastermind on the same battles:

```powershell
.\.venv\Scripts\python.exe -m hog26.evaluate checkpoints/2_6hog_expert/hog26-specialist-v0.2.pt Mastermind --games 256
```

Use `--against` for the opponents, `--level` for the card level, and `--seed` for the battles. See [model evaluation](checkpoints/README.md#evaluation) for how to read the results. To play a model in TowerBench, use the [TowerBench bot](docs/towerbench_bot.md).

## Documentation

| Guide | Contents |
| --- | --- |
| [Getting started](docs/getting_started.md) | Requirements, simulator, models and `.env` |
| [Training history](docs/training_history.md) | The models, every exam, results and known limits |
| [Training](docs/training.md) | Rounds, opponents, exams, options, and the log |
| [Architecture](docs/architecture.md) | Source map, network, critic and lessons |
| [Models](checkpoints/README.md) | Model selection, loading, and evaluation |
| [Deck data](hog26/data/README.md) | The specialist's deck, the ladder decks, and their source |
| [TowerBench bot](docs/towerbench_bot.md) | The official check and a local evaluation at level 11 |
| [Checks](docs/validation.md) | Installation checks, tests and repository files |

## Credits

| Project | Author | License | Use here |
| --- | --- | --- | --- |
| [Mastermind v1](https://github.com/Mr-Badass2/mastermind-v1) | Mr-Badass2 | AGPL-3.0 | The model it starts from, and an opponent |
| [CRYPtonite](https://huggingface.co/crip-torium/CRYPtonite) | crip-torium | CC BY-NC 4.0 | Opponent |
| [Ss-babaaini](https://github.com/Ssbban/CR_Ss-bban) | Ssbban | CC BY-NC 4.0 | Opponent |
| [GolemSmash](https://huggingface.co/willyy5/GolemSmash) | willyy5 | MIT | Opponent |
| [crforge](https://github.com/voonhous/crforge) | voonhous | Apache-2.0 | The simulator |
| [TowerBench](https://ofthevalley.cc/towerbench/) | ofthevalley | MIT | The ladder decks and the evaluation kit |

Thanks to Mr-Badass2 and crip-torium for their advice on training. The opponents' files are not included, and their weights do not go into the model.

## License

CRAI is an independent offline project under [AGPL-3.0](LICENSE), like Mastermind v1, © Mr-Badass2, whose weights the model starts from and whose
code `hog26/mastermind.py` follows. See [NOTICE](NOTICE) for every licence.

For research only: training and exams run offline, in the simulator. This content is not affiliated with, endorsed, sponsored, or specifically approved by Supercell.

<p align="center">
  <img src="docs/assets/logo.png" width="260" alt="CRAI logo: golden letters on a blue shield, with a crown and crossed hammers">
</p>
<h1 align="center">CRAI</h1>
<p align="center"><strong>One deck, played as well as it can be.</strong></p>
<p align="center">A Clash Royale model for Hog 2.6 Cycle, trained and played entirely offline in a simulator.</p>
<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-AGPL_3.0-blue.svg" alt="AGPL 3.0"></a>
  <img src="https://img.shields.io/badge/Python-3.12-3776AB.svg" alt="Python 3.12">
  <img src="https://img.shields.io/badge/Learning-PPO-EE4C2C.svg" alt="PPO">
  <img src="https://img.shields.io/badge/Simulator-crforge-2ea44f.svg" alt="crforge">
  <img src="https://img.shields.io/badge/Play-offline_only-critical.svg" alt="Offline only">
</p>

> [!NOTE]
> **Status, 29 December 2026: 81 rounds in, and past its first exam.** With Hog 2.6 it already plays a little better than the model it
> starts from. The training goes on, and no model file is published yet.

**The deck:** Hog Rider · Musketeer (Hero) · Ice Golem · Ice Spirit · Skeletons (Evo) · Cannon (Evo) · Fireball · The Log

## Where it starts from

This model does not start from zero. It starts from **[Mastermind v1](https://github.com/Mr-Badass2/mastermind-v1)** by Mr-Badass2 (AGPL-3.0),
a model that already plays every deck and remembers the last minute of the battle, and goes on training it with Hog 2.6 only. What is
added here is the specialisation: the trainer, a critic, the opponents and the tests.

With Hog 2.6 at level 16, 256 battles against each opponent with the ladder's decks:

| Starting model | against GolemSmash v3 | against Ss-babaaini |
| --- | --- | --- |
| **Mastermind v1** | **52.5%** ± 6 | **39.1%** ± 6 |
| GolemSmash v3 | 44.5% ± 6 | 17.8% ± 5 |
| GolemSmash v2 | 21.5% ± 5 | 7.4% ± 3 |

```mermaid
flowchart LR
    M[Mastermind, any deck] --> T[Battles with Hog 2.6]
    O[Strong models, 20 ladder decks] --> T
    T -->|PPO| T
    T --> E[Tests on battles never trained on]
```

- **Battles.** Always Hog 2.6 on one side, at level 16. On the other, half of the time the model itself (35%) or one of its older versions (15%),
  and half Mastermind (20%), Ss-babaaini (20%) and GolemSmash v3 (10%), with the twenty decks of the ladder: half of the time as often as the
  ladder meets them, half all alike.
- **Learning.** PPO in small steps. A lesson takes whole stretches of battles, with Mastermind's memory as it was in play.
  The original Mastermind looks at some of the battles too, and going far from what it would do costs a little.
- **The exam.** Every 80 rounds the same 1,024 battles against the three strong models, and 1,024 more when it matters. The best version is kept;
  when a new one is clearly worse, the training goes back to the best and takes smaller steps.
- **The critic.** Mastermind's file has none, so a new one learns first, alone, to tell who is winning with this deck.
- **Only what a player can see.** The other side's elixir and hand are not in the input.
- **The way it is judged.** The local kit of [TowerBench](https://ofthevalley.cc/towerbench/), a public ranking on the same simulator, at level 11.

## How it is going

The first exam, after 80 rounds: the same 2,048 battles at level 16 for both, against each opponent with the ladder's decks.

| Playing Hog 2.6 | against Mastermind | against Ss-babaaini | against GolemSmash v3 | all |
| --- | --- | --- | --- | --- |
| Mastermind v1, where it starts | 30.4% | 37.6% | 52.0% | 40.0% |
| **CRAI, round 80** | **37.1%** | **40.1%** | **55.6%** | **44.2%** |
| Difference | +6.7 ± 4.3 | +2.5 ± 4.5 | +3.6 ± 4.4 | **+4.3 ± 2.5** |

The gain is certain only on the whole and against Mastermind; against the other two it is still within the margin. It has not been tried at
TowerBench's level 11 yet.

## Quick start

You need Python 3.12, a CUDA GPU (BF16, or FP16 on older ones), Java 21, and [crforge](https://github.com/voonhous/crforge) built with its card tables, as its own guide says.
Mastermind goes in a folder of its own, as it is downloaded. Neither the card tables, which come from the game, nor any model file is in this
repository.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -e .[dev]
copy paths.example.toml paths.toml      # then write where the simulator and the models are
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m hog26.train --run runs/hog
```

Training goes on from where it was when it is started again. A file named `stop` in the run's folder ends it at the end of the round.

## What is here

| Path | What it is |
| --- | --- |
| `src/hog26/mastermind.py` | Mastermind played in large batches, its memory, the critic, and the pass that learns |
| `src/hog26/train.py`, `exam.py` | The training, and the exam that keeps the best version |
| `src/hog26/game.py`, `models.py` | The battles and the players |
| `src/hog26/network.py` | The GolemSmash family in PyTorch, as opponents |
| `src/hog26/evaluate.py`, `bot.py` | Tests against strong models, and the TowerBench adapter |
| `data/` | The deck, and the ladder's twenty decks with how often they are met (from TowerBench) |

## Known limits

- **Results come from a simulator.** They say nothing about live players.
- **One deck.** With any other, use the model it starts from.

## Licence and thanks

The code is [AGPL-3.0](LICENSE), like the starting model, Mastermind v1, © Mr-Badass2, whose code
`src/hog26/mastermind.py` follows; GolemSmash, an opponent, is © willyy5, MIT; the simulator is crforge, Apache 2.0; the decks and the
evaluation kit are TowerBench's, MIT. [NOTICE](NOTICE) has the details.

For research only: it never plays the real game. This content is not affiliated with, endorsed, sponsored, or specifically approved by Supercell.

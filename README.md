<p align="center">
  <img src="docs/assets/logo.png" width="260" alt="CRAI logo: golden letters on a blue shield, with a crown and crossed hammers">
</p>
<h1 align="center">CRAI</h1>
<p align="center"><strong>One deck, played as well as it can be.</strong></p>
<p align="center">A Clash Royale model for Hog 2.6 Cycle, trained and played entirely offline in a simulator.</p>
<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-blue.svg" alt="Apache 2.0"></a>
  <img src="https://img.shields.io/badge/Python-3.12-3776AB.svg" alt="Python 3.12">
  <img src="https://img.shields.io/badge/Learning-PPO-EE4C2C.svg" alt="PPO">
  <img src="https://img.shields.io/badge/Simulator-crforge-2ea44f.svg" alt="crforge">
  <img src="https://img.shields.io/badge/Play-offline_only-critical.svg" alt="Offline only">
</p>

> [!NOTE]
> **Status, 27 December 2026: just begun, and paused.** The starting model plays, the trainer has only been tried for a few rounds, and there is
> no result to show yet.

**The deck:** Hog Rider · Musketeer (Hero) · Ice Golem · Ice Spirit · Skeletons (Evo) · Cannon (Evo) · Fireball · The Log

## Where it starts from

This model does not start from zero. It starts from **[GolemSmash](https://huggingface.co/willyy5/GolemSmash)** by willyy5 (MIT licence), a model
that already plays every deck, and goes on training it with Hog 2.6 only. What is added here is the specialisation: the network
rebuilt in PyTorch so that it can learn again, the trainer, the opponents and the tests.

```mermaid
flowchart LR
    G[GolemSmash, any deck] --> P[The same network in PyTorch]
    P --> T[Battles with Hog 2.6]
    O[Strong models, 20 ladder decks] --> T
    T -->|PPO| T
    T --> E[Tests on battles never trained on]
```

- **Battles.** Always Hog 2.6 on one side, at level 16. On the other, strong models with the twenty decks of the ladder: half of the time as often
  as the ladder meets them, half all alike.
- **Learning.** PPO in small steps, with a light pull towards the starting model.
- **Only what a player can see.** The other side's elixir and hand are not in the input.
- **The way it is judged.** The local kit of [TowerBench](https://ofthevalley.cc/towerbench/), a public ranking on the same simulator.

## Quick start

You need Python 3.12, a CUDA GPU, Java 21, and [crforge](https://github.com/voonhous/crforge) built with its card tables, as its own guide says.
Neither the card tables, which come from the game, nor any model file is in this repository.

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
| `src/hog26/network.py` | GolemSmash's network in PyTorch, and the engine that plays with it |
| `src/hog26/game.py`, `models.py` | The battles, the choice of a move, the models of the family |
| `src/hog26/train.py` | The training |
| `src/hog26/evaluate.py`, `bot.py` | Tests against strong models, and the TowerBench adapter |
| `data/` | The deck, and the ladder's twenty decks with how often they are met (from TowerBench) |

## Known limits

- **Results come from a simulator.** They say nothing about live players.
- **One deck.** With any other, use the model it starts from.

## Licence and thanks

The code is [Apache 2.0](LICENSE). The starting model is GolemSmash, © willyy5, MIT; the simulator is crforge, Apache 2.0; the decks and the
evaluation kit are TowerBench's, MIT. [NOTICE](NOTICE) has the details.

For research only: it never plays the real game. This content is not affiliated with, endorsed, sponsored, or specifically approved by Supercell.

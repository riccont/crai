<p align="center">
  <img src="docs/assets/logo.png" width="260" alt="CRAI logo: golden letters on a blue shield, with a crown and crossed hammers">
</p>
<h1 align="center">CRAI</h1>
<p align="center"><strong>One deck, learned from real matches and sharpened in self-play.</strong></p>
<p align="center">A Hog 2.6 Cycle specialist for Clash Royale, trained and played entirely offline in a simulator.</p>
<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-blue.svg" alt="Apache 2.0"></a>
  <img src="https://img.shields.io/badge/Python-3.12-3776AB.svg" alt="Python 3.12">
  <img src="https://img.shields.io/badge/Learning-IL_%2B_PPO_league-EE4C2C.svg" alt="Imitation learning and a PPO league">
  <img src="https://img.shields.io/badge/Engine-RoyaleSim_0.1.71-2ea44f.svg" alt="RoyaleSim 0.1.71">
  <img src="https://img.shields.io/badge/Play-offline_only-critical.svg" alt="Offline only">
</p>
<p align="center">
  <a href="docs/getting_started.md">Installation</a> ·
  <a href="docs/training.md">Training</a> ·
  <a href="RESULTS.md">Results</a> ·
  <a href="checkpoints/README.md">Models</a> ·
  <a href="docs/architecture.md">Architecture</a> ·
  <a href="PROGRESS.md">Progress</a>
</p>

<p align="center">
  <img src="docs/assets/battles.gif" width="948" alt="Six battles side by side, drawn as simple shapes from the simulator's state">
</p>
<p align="center"><sub>A-hog26-v1750 (blue) against the frozen generalist on six meta decks in RoyaleSim, the 21-tick delay for both sides and no early information,<br>
the same 45 seconds of each battle at 2x speed. The first six battles of a fixed seed, not picked: the model won five. A battle that is over stays on its last frame.
Whole battles: <a href="docs/assets/battles/battle1.mp4">1</a> · <a href="docs/assets/battles/battle2.mp4">2</a> ·
<a href="docs/assets/battles/battle3.mp4">3</a> · <a href="docs/assets/battles/battle4.mp4">4</a> ·
<a href="docs/assets/battles/battle5.mp4">5</a> · <a href="docs/assets/battles/battle6.mp4">6</a></sub></p>

> [!NOTE]
> **Status, 18 December 2026: `A-hog26-v1750` is the best model and passes the gate.** Over 1,000 games per matchup
> without early information it beats the generalist 75.9% of the time on meta decks (95% interval from 73.2%; the gate asks
> for 65%), unseen recorded players 96.8%, and its own imitation start 89.6%. No matchup fell behind v300. Against stronger
> generalists trained in a league of their own it wins 53% to 64% of quick checks, where v1600 won 34% to 45%. These
> are simulator results against this project's own opponents, not against live players. Full numbers in
> [RESULTS.md](RESULTS.md).

**The deck:** Hog Rider · Musketeer (Hero) · Ice Golem · Ice Spirit · Skeletons (Evo) · Cannon (Evo) · Fireball · The Log

## Models

| File | Role | Learns from | Status |
| --- | --- | --- | --- |
| [`A-hog26-v1750.pt`](checkpoints/A-hog26-v1750.pt) | Hog 2.6 specialist, the best so far | imitation of 10,374 validated match sides, then the league | published, evaluated, gate passed |

Names are `<family>-<deck>-v<update>.pt`. See the [model guide](checkpoints/README.md).

## Features

- **Validated replays.** Two public datasets become one format. A match is used only if its plays can be carried out again in the engine.
- **The real delay.** A card lands 21 ticks (about 1 second) after the tap, for both sides. It is set before every battle, and a test measures it.
- **One input format.** Training, evaluation and play build the model's input with the same code, and tests compare them value by value.
- **December's cards.** The Barbarian King and the Evo Archer Queen appear in a quarter of the battles against the generalist.
- **A league.** PPO against the generalist, earlier versions, itself, and recorded human players.
- **Evaluation with gates.** 1,000 games per matchup, half on each side, with 95% intervals. Opponents met in training are marked.

**408,398 replays indexed · 144 cards in the engine · 1.5M parameters · 58 tests**

## Training flow

```mermaid
flowchart LR
    R[Replay datasets] --> V[Validation in RoyaleSim]
    V --> S[What the player saw and did]
    S --> A0[Imitation: A-hog26-v0]
    S --> B[Generalist: B-general-v0]
    A0 --> L[PPO league]
    B --> L
    G[Recorded players] --> L
    D[Meta and December decks] --> L
    L -->|a new version| L
    L --> E[Evaluation and gates]
```

1. **Imitation.** A recurrent policy learns from near variants of the deck, then from the exact deck.
2. **League.** It plays the generalist (50%), recorded players (20%), earlier versions (15%) and itself (15%). The reward is the result and the crowns, with small terms for tower damage and elixir trades.
3. **Evaluation.** A version passes when the 95% interval against the generalist on meta decks starts at 65% or higher, and no matchup has fallen behind an earlier report.

## Quick start

You need Python 3.12; a CUDA GPU is strongly recommended. From the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -e .[dev,fast]
.\.venv\Scripts\python.exe -m pytest
```

The [installation guide](docs/getting_started.md) covers the datasets and a small end-to-end run. The
[training guide](docs/training.md) has every command in order.

## What is here

| Path | What it is |
| --- | --- |
| `src/hog26/data/` | Dataset adapters, validation by re-simulation, set selection, training cache |
| `src/hog26/obs.py`, `quick.py`, `env.py`, `arena.py` | The model's input, the same input made fast in bulk, the battle environment, many battles at once |
| `src/hog26/model.py`, `il.py`, `league.py` | The recurrent policy, imitation, the PPO league |
| `src/hog26/evaluate.py` | Matchups, intervals, gates and reports |
| `configs/` | Engine pins, deck, data, training and evaluation settings |
| `tests/` | Delay, catalogue, data, input format, model, league and evaluation checks |

## Documentation

| Guide | Contents |
| --- | --- |
| [Getting started](docs/getting_started.md) | Requirements, datasets, first run |
| [Training](docs/training.md) | Every stage, its command and its output |
| [Architecture](docs/architecture.md) | Input, policy, league and source map |
| [Results](RESULTS.md) | Data numbers now, model evaluations when they exist |
| [Models](checkpoints/README.md) | Names, contents and loading |
| [Upgrading the engine](docs/UPGRADE_ENGINE.md) | Moving to a new RoyaleSim, and what it still lacks |

## Known limits

- **Early information.** By default the model is also trained to use enemy plays shortly before they land and where enemy
  spells will hit. No player can see that. Reports give results with it (`early`) and without it (`fair`); only `fair`
  compares with human play.
- **Balance.** RoyaleSim 0.1.71 has the hit points of the 8 December 2026 balance update. The Evo Cannon's new 0.75 s barrage
  delay has not been checked in it.
- **Recorded players do not react.** They repeat what they did in their own match, so they test defence more than strategy.

## Offline only

> [!CAUTION]
> **CRAI is a research project and must not be used in the real game**: not on ladder, not in tournaments, not on any
> account. It plays only in a local simulator. Letting an AI play online for you is cheating and breaks Supercell's Terms of
> Service. This repository has no game client, no game files and no tools to control a device.

## License

[Apache-2.0](LICENSE). Data sources are in [NOTICE](NOTICE). Not affiliated with or endorsed by Supercell.

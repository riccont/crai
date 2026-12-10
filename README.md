# Hog 2.6 Cycle Specialist (offline, RoyaleSim)

A specialist agent for Hog 2.6 Cycle (Hog Rider, Hero Musketeer, Ice Golem, Ice Spirit, Evo Skeletons, Evo Cannon,
Fireball, The Log), trained 100% offline in the public RoyaleSim engine. Research only: no game client, no emulator,
no online play, no game binaries.

Status: early. See `PROGRESS.md`.

## Setup
Python 3.12, then:
```
python -m venv .venv
.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\python -m pip install -e .[dev]
.venv\Scripts\python -m pytest
```

## Engine
Pinned in `configs/engine.yaml` (RoyaleSim 0.1.68, RoyaleGym 0.1.36, client 17.456-20261207). `hog26.compat.check()`
refuses to run on other versions; `docs/UPGRADE_ENGINE.md` is the upgrade procedure. The command delay (21 ticks) is set
before every reset and `tests/test_delay.py` measures it in the engine.

## Reproduce
Each step takes `--smoke` for a tiny end-to-end run (run them in this order).
```
python -m hog26.data index
python -m hog26.data select
python -m hog26.data cache --sets specialist pretrain general
python -m hog26.il                          # A-hog26-v0.pt, imitation
python -m hog26.il --config il_general      # B-general-v0.pt, the frozen generalist
python -m hog26.league                      # A-hog26-v1.pt, v2, ...; --resume to go on
python -m hog26.league --scratch            # the ablation without imitation
python -m hog26.evaluate A-hog26-v1.pt      # reports/A-hog26-v1.md
```
Early information: by default the agent is trained to use enemy plays shortly before they land, which no player can see.
Reports list results with it ("early") and without it ("fair"); only "fair" compares with human play.

## Models
Named `<family>-<deck>-v<round>.pt`: `A-hog26-v<round>.pt` (the specialist; imitation warm start = v0) and
`B-general-v<round>.pt` (the frozen generalist). Full metadata (engine stamp, card-table hash, delay, levels, data) is
inside each checkpoint.

## License
Apache-2.0. See `NOTICE` for the data sources.

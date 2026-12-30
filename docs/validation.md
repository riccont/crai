# Checks

[English home](../README.md) · [Italiano](../README.it.md) · [Training](training.md)

Use these after installing, after changing the simulator or a model, and before a long training.

## Installation and models

```powershell
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe tools/check_install.py
```

The second checks the paths in `.env` and the model's SHA-256, loads it, and ends with `Ready: 1 model`.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest
```

They cover the choice of a move, the arithmetic of PPO and of the exam, the opponents' answers, and that the model answers the same in play and in
lessons. They play real battles and take a few minutes. Without a CUDA device, those that need one are skipped.

## Training

| Step | What to look at |
| --- | --- |
| A round | `faults` and `lost` stay at 0 in the log |
| Learning | `kl` stays small, and `explained` is near 1 once the critic has learned |
| An exam | Its line in `exams.json`, with the margin |

## Repository files

Before publishing changes:

```powershell
.\.venv\Scripts\python.exe tools/check_release.py
```

It checks that the only model is the one in the manifest, and that no local settings or game files are there. It ends with `0 errors`. GitHub runs it
at every push.

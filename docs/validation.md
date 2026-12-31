# Checks

[Home](../README.md) · [Training](training.md)

Use these after installing, after changing the simulator or a model, and before a long training.

## Python and models

```powershell
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe tools/check_install.py
```

The second checks the paths in `.env` and any published model, and ends with `Ready`.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest
```

They cover the choice of a move, the arithmetic of PPO and of the exam, the opponents' answers, and that the model answers the same in play and in
lessons. They play real battles and take a few minutes. Without a CUDA device, those that need one are skipped.

## TowerBench

Run the official check of the [TowerBench bot](towerbench_bot.md) before evaluating a version there. It ends with `Result: PASS`.

## Training

| Step | What to look at |
| --- | --- |
| A round | `faults` and `lost` stay at 0 in the log |
| Learning | `kl` stays small, and `explained` is near 1 once the critic has learned |
| Waiting | `full` is the share of time with a full elixir bar, in %: against itself (`Self`) it stays low |
| An exam | Its line in `exams.json`, with the margin |

## Repository files

Before publishing changes:

```powershell
.\.venv\Scripts\python.exe tools/check_release.py
```

It checks that there is no model outside the manifest, and that no local settings or game files are there. It ends with `0 errors`. GitHub runs it
at every push.

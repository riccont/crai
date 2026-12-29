# Getting started

## Requirements

| What | Notes |
| --- | --- |
| Python 3.12 | Other versions are not supported |
| CUDA GPU | 6 GB are enough. BF16 is used where the card has it, FP16 otherwise |
| Java 21 | The simulator runs on it |
| [crforge](https://github.com/voonhous/crforge) | The simulator, built from source |
| [Mastermind v1](https://github.com/Mr-Badass2/mastermind-v1) | The starting model, with its own code |
| GolemSmash v2 and v3, Ss-babaaini | The other opponents, as `.onnx` files |

Each model has its own licence: read it before using or sharing the file.

## 1. Build the simulator

In crforge's folder, following its own guide:

```powershell
./gradlew :env:installDist
./gradlew :tables:dataVersionTables
```

The card tables come from the game. They stay on your computer and are not in this repository.

## 2. Install

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -e .[dev]
```

## 3. Say where things are

```powershell
Copy-Item paths.example.toml paths.toml
```

| Key | What it points to |
| --- | --- |
| `crforge` | The simulator's source folder, already built |
| `tables` | The card tables of one game version |
| `java` | The Java 21 folder |
| `models` | The folder with `golemsmash_v2.onnx`, `golemsmash_s90.onnx` and `Ss-babaaini.onnx` |
| `mastermind` | Mastermind's folder, as it is downloaded |

Relative paths start at the repository root. `paths.toml` stays out of git.

## 4. Check

```powershell
.\.venv\Scripts\python.exe -m pytest
```

The tests play real battles on the GPU and take a few minutes. When they pass, go on to the [training guide](training.md).

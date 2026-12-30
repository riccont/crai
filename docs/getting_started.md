# Getting started

[English home](../README.md) · [Italiano](../README.it.md) · [Training](training.md)

## Requirements

| What | Notes |
| --- | --- |
| Python 3.12 | Other versions are not supported |
| CUDA GPU | 6 GB are enough. BF16 is used where the card has it, FP16 otherwise |
| Java 21 | The simulator runs on it |
| [crforge](https://github.com/voonhous/crforge) | The simulator, built from source |
| [Mastermind v1](https://github.com/Mr-Badass2/mastermind-v1) | The starting model, with its own code |
| GolemSmash v2 and v3, Ss-babaaini, [CRYPtonite v0.6](https://huggingface.co/crip-torium/CRYPtonite) | The other opponents, as `.onnx` files |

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
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## 3. Say where things are

```powershell
Copy-Item .env.example .env
```

| Key | What it points to |
| --- | --- |
| `CR_CRFORGE` | The simulator's source folder, already built |
| `CR_TABLES` | The card tables of one game version |
| `CR_JAVA` | The Java 21 folder |
| `CR_MODELS` | The folder with `golemsmash_v2.onnx`, `golemsmash_s90.onnx`, `Ss-babaaini.onnx` and `CRYPtonite-v0.6.onnx` |
| `CR_MASTERMIND` | Mastermind's folder, as it is downloaded |

Relative paths start at the repository root. `.env` stays out of git.

## 4. Check

```powershell
.\.venv\Scripts\python.exe tools/check_install.py
```

It ends with `Ready`. The [checks guide](validation.md) has the tests too. Then go on to the [training guide](training.md).

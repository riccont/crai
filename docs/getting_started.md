# Getting started

## Requirements
- Python 3.12 (RoyaleSim and RoyaleGym are pinned in `configs/engine.yaml`; other versions are refused).
- A CUDA GPU for training. The project is developed on an 8-core laptop with 16 GB of memory and a 6 GB GPU.
- A few GB of disk for the datasets and the training cache.

## Install
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -e .[dev,fast]
.\.venv\Scripts\python.exe -m pytest
```

`fast` adds Triton on Windows, which makes imitation learning about 10% quicker. Everything also works without it.

## Datasets
Download both from Hugging Face into a `downloads` folder NEXT TO the repository, one folder each:

| Folder | Source | Matches |
| --- | --- | --- |
| `downloads/IL_Replay` | [VanguardX101/IL_Replay](https://huggingface.co/datasets/VanguardX101/IL_Replay) | 252,238 |
| `downloads/IL_Replay_1115` | [A1A2CV3/IL_Replay_1115](https://huggingface.co/datasets/A1A2CV3/IL_Replay_1115) | 156,160 |

They keep their own terms and are not redistributed here.

## First run
A tiny run through every stage, to check the setup. Its models mean nothing as players.
```powershell
python -m hog26.data index --smoke
python -m hog26.data select --smoke
python -m hog26.data cache --smoke
python -m hog26.il --smoke --out data/smoke/checkpoints
python -m hog26.league --smoke
python -m hog26.evaluate A-hog26-v0.pt --smoke
```
Then go on to [training](training.md).

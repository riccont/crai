# Training

Run the stages in this order, with the project's environment active.

| Stage | Command | Output |
| --- | --- | --- |
| 1. Index | `python -m hog26.data index` | `data/index.parquet`: every match in one format, duplicates removed |
| 2. Select | `python -m hog26.data select` | `data/sets/`: matches validated by re-simulation |
| 3. Cache | `python -m hog26.data cache --sets specialist pretrain general` | `data/cache/`: what the player saw, and did |
| 4. Specialist | `python -m hog26.il` | `checkpoints/A-hog26-v0.pt` |
| 5. Generalist | `python -m hog26.il --config il_general` | `checkpoints/B-general-v0.pt` |
| 6. League | `python -m hog26.league` | `checkpoints/A-hog26-v1.pt`, `v2`, ... |
| 7. Evaluate | `python -m hog26.evaluate A-hog26-v1.pt` | `reports/A-hog26-v1.md` and `.json` |

## Imitation (`configs/il.yaml`)
Recurrent behaviour cloning on 16-second windows, with memory carried through each match. Near variants of the deck and the
exact deck first, then the exact deck alone. The newer dataset counts double, lost games half.

## League (`configs/league.yaml`)
Recurrent PPO, 120 battles at once. The value head trains alone for the first updates, and a pull towards the imitation policy
fades out over 400 updates, so early mistakes do not erase what was learned from players.

| Opponent | Share | Notes |
| --- | --- | --- |
| Generalist | 50% | meta decks; 25% of them with a December card, 5% covering every card and form |
| Recorded players | 20% | the generalist takes over when the recording ends |
| Earlier rounds | 15% | the ones beaten least come up most |
| Itself | 15% | |

A round is saved every 100 updates. Training win rates in `runs/league/log.jsonl` are only a guide. `--resume` continues a run.

## Ablation
`python -m hog26.league --scratch` trains the same league from random weights, to measure what imitation is worth.

## Evaluation (`configs/eval.yaml`)
Every model meets the same decks and seeds. `--baseline reports/<earlier>.json` adds the check that no matchup got worse.

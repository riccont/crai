# Training and simulation

[Home](../README.md) · [Installation](getting_started.md) · [Training history](training_history.md)

Run commands from the repository root after the [installation](getting_started.md).

## 1. Start and stop

```powershell
.\.venv\Scripts\python.exe -m hog26.train --run runs/hog
```

Started again with the same folder, it goes on from the last round. To end it, make a file named `stop` in that folder: it finishes the round
and saves first. Remove the file before starting again.

## 2. A round

1. **Play.** Two groups of 384 battles go on for 128 decisions each.
2. **Judge.** A critic says how good each moment was. The result of the battle is rewarded, +1 or -1, and every moment with a full elixir
   bar costs 0.001. Without this cost the model learned to wait for the other side to play first.
3. **Learn.** One pass of PPO in small steps. Going far from what the original Mastermind would do costs a little; waiting
   with a full elixir bar when it would play costs more.

Mastermind's file has no critic. In the first 20 rounds only the new critic learns; the model's learning rate then grows over 20 more.

## 3. Opponents

| Opponent | Battles |
| --- | --- |
| The model itself | 30% |
| Mastermind v1 | 20% |
| Ss-babaaini | 20% |
| CRYPtonite v0.6 | 18% |
| One of its last ten saved versions | 10% |
| GolemSmash v3 | 2% |

They play the ladder's 45 decks: half of the time as often as the ladder meets them, half all alike.

Versions saved in the run's folder as `rival_*.pt` become one more opponent, in 6% of the battles, and the others get a little less. They take turns
and always play Hog 2.6. Ours are v0.1 and v0.2: v0.3 had trouble against v0.1 in this match-up.

## 4. The exam

Every 80 rounds the model plays 768 battles against Mastermind, Ss-babaaini and CRYPtonite v0.6, and 768 more if it seems better, or clearly
worse. The battles are the same for every version.

The model also plays 64 battles against itself. In at least 90% of them somebody has to play a card within 30 seconds: a version that waits
longer cannot become the best. A best version from before this rule that waits gives its place to one that does not, unless that one wins 5
points less or worse.

If the decks or the opponents change, the best version sits its battles again before the next verdict.

| Verdict | What happens |
| --- | --- |
| `best` | It becomes `best.pt` |
| `kept` | Training goes on, and `best.pt` stays as it was |
| `stalls` | It waits too long to play: `best.pt` stays as it was |
| `worse` | Training goes back to `best.pt` and halves the learning rate |

## 5. Several GPUs

```powershell
torchrun --nproc_per_node=2 -m hog26.train --run runs/hog --games 1536 --groups 1 --watched 256 --threads 2
```

Each GPU plays its part of the battles, they put their lessons together at every step, and they share the exam. On two T4 this is about 1.8 times the
battles of one in the same time.

## 6. Options

| Option | Default | What it does |
| --- | --- | --- |
| `--games`, `--groups` | 384, 2 | Battles in a group, and groups |
| `--threads` | 6 | Processor threads for the simulator |
| `--level` | 16 | Level of cards and towers |
| `--lr` | 1e-5 | Learning rate |
| `--stay` | 0.02 | Cost of going away from Mastermind |
| `--save`, `--exam` | 20, 80 | Rounds between saved versions, and between exams |

With few processor cores, one group of 768 was about 15% faster in our tests, but it needs a larger GPU:
`--games 768 --groups 1 --watched 128`.

## 7. The run's folder

| File | What it is |
| --- | --- |
| `latest.pt` | Everything needed to go on |
| `best.pt` | The best version so far, in the form of Mastermind's file |
| `round_*.pt` | Versions saved along the way |
| `rival_*.pt` | Optional: older versions that stay as opponents |
| `log.jsonl` | One line per round |
| `exams.json` | The exams and their battles |

In the log, `won` is the share of recent battles won against each opponent, `kl` how much the model changed in the round, `drift` how far it
is from Mastermind, `explained` how well the critic understands the battles, and `faults` the battles the simulator could not finish.

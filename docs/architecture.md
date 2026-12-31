# Architecture

[Home](../README.md)

The simulator plays the battles, the model looks at them and chooses the moves, and the trainer turns the results into lessons. Everything runs on one computer, with the simulator built by the user.

## Source map

| Path | What it is |
| --- | --- |
| [hog26/train.py](../hog26/train.py) | The training: battles, lessons and saving |
| [hog26/mastermind.py](../hog26/mastermind.py) | Mastermind played in large batches, its memory, the critic, and the pass that learns |
| [hog26/gpus.py](../hog26/gpus.py) | What several GPUs agree on |
| [hog26/exam.py](../hog26/exam.py) | The exam that keeps the best version |
| [hog26/game.py](../hog26/game.py) | The simulator, and the choice of a move for the GolemSmash family |
| [hog26/models.py](../hog26/models.py) | The players: Mastermind, our versions and the opponents |
| [hog26/network.py](../hog26/network.py) | The GolemSmash family in PyTorch |
| [hog26/evaluate.py](../hog26/evaluate.py) | Tests against strong models |
| [hog26/bot.py](../hog26/bot.py) | The TowerBench adapter |
| [hog26/data/](../hog26/data/) | The deck, and the ladder's 45 decks with how often they are met |
| [hog26/tests/](../hog26/tests/) | The rules, the opponents' answers, and the same answers in play and in lessons |
| [tools/](../tools/) | Checks of the installation and of the repository, and the export of a model |

## One decision

1. crforge gives one side's view of the battle. The other side's elixir and hand are not in it.
2. The model's inputs are built from that view and from what it remembers of the last minute.
3. The network, the one of Mastermind v1 with its 19.4 million parameters, looks at units, towers and cards, and answers three questions in turn: whether to play now, what, and where.
4. The move goes to the simulator, which carries it out 20 ticks (one second) later.

There is a decision every five ticks, a quarter of a second. Because the network is unchanged, a saved version has the same form as Mastermind's file, and Mastermind's own bot can play it.

## The critic

It is new, and only used in training. It reads what Mastermind has already understood of the battle and says who is winning. Its lessons do not
change Mastermind.

## Lessons with memory

A move depends on what the model remembers, so moments cannot be shuffled one by one. A lesson takes a whole stretch of a battle, with the
memory from before it, and a row may go from one battle to the next. A test checks that the model gives the same answers there as it gave in play.

## Speed

- While the simulator moves one group of battles on, the GPU decides for the other.
- Battles are put together by how crowded they are, so that the quiet ones do not wait for the busy ones.
- Lessons are sized by what they cost, so that they fit in 6 GB.
- The progress is saved in the background.

## Research artifacts

| Artifact | Used by |
| --- | --- |
| `best.pt` | Evaluation, TowerBench, and publishing |
| `latest.pt` | Going on with a training |
| `round_*.pt` | Older versions, as opponents |
| `exams.json` | Comparing versions on the same battles |
| `log.jsonl` | Following a training, round by round |

A model goes with one version of the simulator's observations and of the card tables. After changing either, run the [checks](validation.md) again.

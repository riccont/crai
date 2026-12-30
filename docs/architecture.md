# Architecture

[English home](../README.md) · [Italiano](../README.it.md) · [Training](training.md)

## Source map

| Path | What it is |
| --- | --- |
| `hog26/train.py` | The training: battles, lessons and saving |
| `hog26/mastermind.py` | Mastermind played in large batches, its memory, the critic, and the pass that learns |
| `hog26/exam.py` | The exam that keeps the best version |
| `hog26/game.py` | The simulator, and the choice of a move for the GolemSmash family |
| `hog26/models.py` | The players: Mastermind, our versions and the opponents |
| `hog26/network.py` | The GolemSmash family in PyTorch |
| `hog26/evaluate.py` | Tests against strong models |
| `hog26/bot.py` | The TowerBench adapter |
| `hog26/data/` | The deck, and the ladder's twenty decks with how often they are met |
| `hog26/tests/` | The rules, the opponents' answers, and the same answers in play and in lessons |
| `tools/` | Checks of the installation and of the repository, and the export of a model |

## The network

It is Mastermind v1's own, unchanged: 19.4 million parameters. It looks at units, towers and cards, remembers the last minute, and answers three
questions in turn: whether to play now, what, and where. Its input holds only what a player can see.

Because the network is unchanged, a saved version has the same form as Mastermind's file, and Mastermind's own bot can play it.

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

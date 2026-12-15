# Models

## Published

Only the best model is published. It is about 6 MB. Win rates are over 1,000 games per matchup without early information;
full report in [reports/](../reports/A-hog26-v1200.md).

| File | Generalist, meta decks | Unseen recorded players | Imitation start | Gate |
| --- | --- | --- | --- | --- |
| `A-hog26-v1200.pt` | 69.5% | 93.1% | 76.2% | not passed: behind v300 against the imitation start |

The evaluation also needs its opponents, `A-hog26-v0.pt` and `B-general-v0.pt`. They are not published;
[docs/training.md](../docs/training.md) has the steps that make them.

## Names
`<family>-<deck>-v<update>.pt`

| Name | Meaning |
| --- | --- |
| `A-hog26-v0.pt` | the Hog 2.6 specialist after imitation |
| `A-hog26-v<n>.pt` | the specialist after n league updates, kept every 50 |
| `A-hog26-latest.pt` | the specialist after the newest update |
| `B-general-v0.pt` | the generalist, frozen as a sparring partner |

## Inside a file
The weights, the network's shape, the engine versions and card-table hash, the delay, the training settings, and for league
versions the models it came from.

## Loading
```python
from hog26 import checkpoint, env

net, info = checkpoint.load("checkpoints/A-hog26-v1200.pt", env.make())
```
A model made on another card table is refused, because its card numbers could mean other cards, unless
`configs/engine.yaml` lists that table under `same_card_ids`.

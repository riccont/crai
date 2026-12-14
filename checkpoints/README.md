# Models

## Published

Each is about 6 MB. Win rates are over 1,000 games per matchup without early information; full reports in
[reports/](../reports).

| File | What it is | Generalist, meta decks | Unseen recorded players | Imitation start | Gate |
| --- | --- | --- | --- | --- | --- |
| `A-hog26-v1200.pt` | the specialist, strongest against the generalist | 69.5% | 93.1% | 76.2% | not passed: behind v300 against the imitation start |
| `A-hog26-v1300.pt` | the specialist, ahead of v300 everywhere | 63.5% | 90.7% | 87.2% | not passed: meta interval starts at 64.3%, 65% needed |
| `A-hog26-v0.pt` | the specialist after imitation, the league's start and anchor | | | | |
| `B-general-v0.pt` | the generalist that plays any deck, frozen as the sparring partner | | | | |

The last two are the evaluation's opponents, so its numbers can be checked:
`python -m hog26.evaluate A-hog26-v1200.pt` (the recorded players also need the data set; see the main README).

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

net, info = checkpoint.load("checkpoints/A-hog26-v0.pt", env.make())
```
A model made on another card table is refused, because its card numbers would mean other cards.

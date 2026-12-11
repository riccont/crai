# Models

No model is published yet: the first one is being prepared. Files will be listed here with their evaluation.

## Names
`<family>-<deck>-v<update>.pt`

| Name | Meaning |
| --- | --- |
| `A-hog26-v0.pt` | the Hog 2.6 specialist after imitation |
| `A-hog26-v<n>.pt` | the specialist after n league updates, kept every 100 |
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

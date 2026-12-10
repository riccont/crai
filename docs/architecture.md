# Architecture

## Environment
RoyaleGym's two-player environment on the RoyaleSim engine, with one decision every 250 ms (5 ticks). There are 2,308 actions:
wait, four hand slots on 18 x 32 tiles, and three ability buttons. Illegal ones are masked. Levels are fixed at 16.

## Input (`obs.py`)
Units, spells, shots in flight, the last 16 plays, the own waiting plays, cards, towers and the clock. Opponent elixir is
counted and its hand deduced from the plays seen, never read.

- Values only a simulator has (buffs, shields, exact targets, internal clocks) are kept from the policy. A test wipes them and
  checks that its input does not change.
- **Early information** (enemy plays 1 to 10 ticks after the tap, and enemy spell targets) is a switch per side. It is off in
  30% of the agent's training games, and the model is told which.
- The opponent's true hand and elixir go only to the value head, which is used in training and never to choose an action.

## Policy (`model.py`)
```mermaid
flowchart LR
    I[Objects as tokens] --> T[Transformer, 3 layers]
    T --> M[GRU memory, 256]
    M --> W[What: wait, a card, an ability]
    W --> P[Where: 18 x 32 map]
    M --> V[Value, training only]
    H[Hidden opponent state] --> V
```
1.5M parameters. A card is its stats from the engine's table plus a learned part, so a new card starts from what its numbers
say.

## Source map
| File | Job |
| --- | --- |
| `compat.py`, `catalog.py` | engine pins and their check; deck, ids and forms from the engine's catalogue |
| `data/adapters.py`, `unified.py` | two dataset formats into one |
| `data/resim.py`, `select.py`, `cache.py` | validation, sets, training sequences |
| `env.py`, `obs.py`, `quick.py`, `features.py` | battles, the model's input, the same input made fast in bulk, card stats |
| `arena.py` | worker processes step battles while the networks answer in batches |
| `decks.py`, `opponents.py` | meta and December decks, recorded players |
| `il.py`, `league.py`, `evaluate.py` | the training stages and the judge |
| `checkpoint.py` | saves with the engine's stamp; refuses a model made on another card table |

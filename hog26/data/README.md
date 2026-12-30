# Deck data

[Home](../../README.md) · [Training](../../docs/training.md) · [Architecture](../../docs/architecture.md)

These files say which decks are played in training and in the exams.

## File map

| File | Purpose |
| --- | --- |
| [hog26.json](hog26.json) | The specialist's deck, in crforge's form: cards, Evolution and Hero slots, and tower troop |
| [decks.json](decks.json) | The ladder's 45 decks, and how often each one is met |

`decks.json` comes from [TowerBench](https://ofthevalley.cc/towerbench/) (MIT), snapshot 17.456.261213-20261230. Before 30 December 2026 it had 20 decks: v0.1 was trained and examined with those.

## Version maintenance

The decks' names for cards must exist in the card tables that `CR_TABLES` points to. To compare two versions of the model, keep the same
`decks.json`: changing it changes the battles of the exam, so the best version then sits its papers again.

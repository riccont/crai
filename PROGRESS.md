# Progress

## 2026-12-08
- Old attempt archived (`lab\retired-code\hog26-attempt-2026-11-28`). New repo.
- Python 3.12.10 (PSF NuGet package; the MSI installer fails on this PC), torch 2.11 cu128, royalesim 0.1.68,
  royalegym 0.1.36, royalelearn 0.5.27, royaleimitate 0.2.18.
- Data on disk: `lab\downloads\IL_Replay` (252,238 replays, checksums OK), `lab\downloads\IL_Replay_1115` (156,160).
- `hog26.compat` (pins, fail-fast check, engine stamp), `hog26.catalog` (deck from the live catalogue, forms checked,
  model names), `hog26.engine` (delay before reset, checked at every start).
- Delay measured in the engine: a tap on tick 100 lands on 101 / 122 / 131 with delay 0 / 21 / 30, both sides,
  first battle included. 13 tests pass.

## Next
1. Dataset adapters (two schemas -> one internal format), with forms; validation by re-simulation; dedup by content
   hash; split by replay tag.
2. Observation (RoyaleGym's fair builders + our features), recurrent policy, imitation warm start, `--smoke`.
3. Generalist B, PPO league, ghosts, eval gates.

## 2026-12-10
- Correction: Void, Rune Giant and Spirit Empress are in the engine (DarkMagic, GiantBuffer, MergeMaiden). 42,282 matches
  had been rejected for a missing name; all 408,398 now load.
- December: the engine has the Barbarian King and the Evo Archer Queen (tested on the board, abilities used). No replay
  has them, so 25% of league battles use decks built around them (`hog26.decks`); 5% cover every card and form.
  The 8 December balance update is NOT in RoyaleSim 0.1.68 (`python -m hog26.balance`).
- Observation: every fair RoyaleGym block, plus unit types and levels, shots in flight, the last 8 plays, tower troops.
  The critic alone sees the opponent's hidden state. Tower troops now reach the engine.
- Recurrent policy, imitation cache and training; smoke run passes end to end.
- One input contract for training and play: simulator-only values (buffs, shields, exact targets, clocks) are kept from the
  policy, and a test wipes them to prove it. Early information (enemy plays before they land, enemy spell aim) is a switch
  per side, on in 70% of training games; it is not something a player can see, so every evaluation reports on AND off.
- Sets selected again on the corrected index: specialist 6,181, pretrain 5,336, ghosts 1,823 (173 held out).
- `hog26.arena` (many battles at once, shared by training and evaluation), `hog26.league` (PPO), `hog26.evaluate`
  (1,000 games per matchup, intervals, gates). Smoke runs pass; no trained model yet.

## 2026-12-15
- RoyaleSim 0.1.71, with the 8 December balance update. v300 played again on it as the gate's baseline.
- The imitation model has its own 10% of the league's battles. `A-hog26-v1600` passes the gate: the first model to do so.

## 2026-12-18
- The generalist has its own league (`configs/league_general.yaml`); its v550 beat v1600 in most battles.
- The specialist trained against it (`configs/league_sparring.yaml`). `A-hog26-v1750` passes the gate and replaces v1600.

## 2026-12-19
- More training from v1750 at the same learning rate made it worse; at a third of it, `A-hog26-v2000` came out ahead of
  v1750 in the matchups tested so far. Its full evaluation is next.

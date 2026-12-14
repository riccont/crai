# upgrade-engine: moving to a new RoyaleSim / RoyaleGym

RoyaleSim and RoyaleGym are upgraded together, never one alone.

1. In a fresh venv: `pip install --upgrade royalesim "royalegym[all]" "royalelearn[torch]" "royaleimitate[replays]"`.
2. Put the new versions in `configs/engine.yaml` (`packages`), and the new client in `client` if the engine adds one
   (`royalesim.client_arms`). Keep the old pins in git history: old evals stay reproducible with them.
3. Run the regression suite: `pytest` (engine pins, catalogue and forms, delay before reset, and, once they exist,
   replay reconstruction and observation schema).
4. If the catalogue or the card table changed (`card_table_fnv1a64` in the stamp), rebuild the imitation caches, refresh
   the ghost pool, and fine-tune from the last checkpoint. Every checkpoint and report records the stamp it was made on.

## 14 December 2026: RoyaleSim 0.1.71, RoyaleGym 0.1.37, RoyaleLearn 0.5.28
0.1.68 lacked the balance update of 8 December (P.E.K.K.A 3760 HP at level 11, live 3891; Ram Rider 1766, live 1861).
0.1.71 has it: `python -m hog26.balance` prints the values. The card table moved from `cards-172612006-20261207.1` to
`.3` with the same 144 card ids, so the earlier table is listed under `same_card_ids` in `configs/engine.yaml` and the
models made on it still load. Every number in RESULTS.md up to v1300 was measured on 0.1.68.

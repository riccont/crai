# upgrade-engine: moving to a new RoyaleSim / RoyaleGym

RoyaleSim and RoyaleGym are upgraded together, never one alone.

1. In a fresh venv: `pip install --upgrade royalesim "royalegym[all]" "royalelearn[torch]" "royaleimitate[replays]"`.
2. Put the new versions in `configs/engine.yaml` (`packages`), and the new client in `client` if the engine adds one
   (`royalesim.client_arms`). Keep the old pins in git history: old evals stay reproducible with them.
3. Run the regression suite: `pytest` (engine pins, catalogue and forms, delay before reset, and, once they exist,
   replay reconstruction and observation schema).
4. If the catalogue or the card table changed (`card_table_fnv1a64` in the stamp), rebuild the imitation caches, refresh
   the ghost pool, and fine-tune from the last checkpoint. Every checkpoint and report records the stamp it was made on.

## Known gap: the 8 December 2026 balance update
RoyaleSim 0.1.68 (released 7 December) has the season's new cards, the Barbarian King and the Evo Archer Queen, but not
the balance update of 8 December. Measured at level 11: P.E.K.K.A 3760 HP (live 3891), Ram Rider 1766 (live 1861), and the
Evo Cannon's barrage has no 0.75 s delay. `python -m hog26.balance` prints which values the installed engine has. When a
release carries them, upgrade and fine-tune.

"""python -m hog26.balance: does the pinned engine carry the 8 December 2026 balance update? (level-11 hitpoints)"""
import json

import royalesim

from hog26 import compat

LIVE = {"Pekka": (3760, 3891), "RamRider": (1766, 1861)}          # before, after (Supercell's notes, 2026-12-08)


def status() -> dict[str, str]:
    b = royalesim.Battle(card_names=list(LIVE), slot_of_k=[[0, 1, 2]] * 2, level=11,
                         calibration_overrides=royalesim.client_arms(compat.pins()["client"]))
    hp = {r[0]: r[royalesim.CATALOGUE_FIELDS.index("hitpoints")] for r in json.loads(b.catalogue_json())}
    return {n: f"{hp[n]} ({'updated' if hp[n] == new else 'BEFORE the update' if hp[n] == old else 'other'})"
            for n, (old, new) in LIVE.items()}


if __name__ == "__main__":
    print(status())

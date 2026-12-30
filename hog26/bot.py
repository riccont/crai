"""The model as a TowerBench bot: ``towerbench eval --bot hog26.bot:make --deck hog26/data/hog26.json``. A version of ours is saved in
the form of Mastermind's file, so Mastermind's own bot plays it. The version is in the variable HOG26_MODEL; without it, Mastermind plays."""
from __future__ import annotations

import importlib.util
import os
import sys

from .paths import PATHS


def make(**how):
    sys.path.insert(0, str(PATHS["mastermind"]))
    spec = importlib.util.spec_from_file_location("mastermind_bot", PATHS["mastermind"] / "bot.py")
    bot = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = bot
    spec.loader.exec_module(bot)
    return bot.make(os.environ.get("HOG26_MODEL"), **how)

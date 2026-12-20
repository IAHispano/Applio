"""Gradio uses the same settings and atomic writes as the engine."""

import os
from pathlib import Path

from frontend.applio_engine import query


def read_preferences():
    return query("preferences")["settings"]


def save_preferences(**changes):
    query("preferences", changes=changes)


def initialize_preferences():
    if not os.environ.get("APPLIO_CONFIG_FILE"):
        directory = Path(os.environ.get("APPLIO_CONFIG_DIR") or "assets")
        os.environ["APPLIO_CONFIG_FILE"] = str(directory.absolute() / "config.json")
    query("preferences", initialize=True)

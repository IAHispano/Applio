"""Applio boundary for the standalone HSVC engine."""

from importlib import import_module


def is_hsvc_checkpoint(checkpoint):
    """Detect the checkpoint format before importing the synthesis engine."""
    return isinstance(checkpoint, dict) and checkpoint.get("architecture") in (
        "hsvc",
        "harmonix",
    )


def require_hsvc():
    try:
        return import_module("hsvc")
    except ModuleNotFoundError as error:
        if error.name != "hsvc":
            raise
        raise RuntimeError(
            "HSVC is missing. Install Applio's engine dependencies with "
            "python -m pip install -r requirements-engine.txt."
        ) from error

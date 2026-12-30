"""Applio boundary for the standalone HSVC engine."""

from importlib import import_module
import re

MIN_HSVC_VERSION = (5, 2, 4)
_warned_outdated_hsvc = False


def _parse_version_tuple(version_str):
    parts = [int(p) for p in re.findall(r"\d+", str(version_str or ""))[:3]]
    while len(parts) < 3:
        parts.append(0)
    return tuple(parts)


def is_hsvc_checkpoint(checkpoint):
    """Detect the checkpoint format before importing the synthesis engine."""
    return isinstance(checkpoint, dict) and checkpoint.get("architecture") in (
        "hsvc",
        "harmonix",
    )


def require_hsvc():
    global _warned_outdated_hsvc
    try:
        mod = import_module("hsvc")
    except ModuleNotFoundError as error:
        if error.name != "hsvc":
            raise
        raise RuntimeError(
            "HSVC is missing. Install Applio's engine dependencies with "
            "python -m pip install -r requirements-engine.txt."
        ) from error
    if not _warned_outdated_hsvc:
        installed = getattr(mod, "__version__", "")
        if installed and _parse_version_tuple(installed) < MIN_HSVC_VERSION:
            _warned_outdated_hsvc = True
            min_str = ".".join(str(x) for x in MIN_HSVC_VERSION)
            print(
                f"[HSVC] Installed hsvc {installed} is older than recommended {min_str}. "
                f'Upgrade with: pip install -U "hsvc[train,faiss,tts]>={min_str},<6.0.0"'
            )
    return mod

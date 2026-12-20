"""One atomic read-modify-write path for concurrent Gradio callbacks."""

import json
import os
from pathlib import Path
import tempfile
import threading

_ASSETS = Path(__file__).resolve().parents[1] / "assets"
_PATH = Path(
    os.environ.get("APPLIO_CONFIG_FILE")
    or Path(os.environ.get("APPLIO_CONFIG_DIR") or Path.cwd() / "assets")
    / "config.json"
)
_TEMPLATE = (_ASSETS / "config_template.json").read_text(encoding="utf-8")
_LOCK = threading.Lock()


def _merge(data, changes):
    for key, value in changes.items():
        if isinstance(value, dict) and isinstance(data.get(key), dict):
            data[key].update(value)
        else:
            data[key] = value
    return data


def _read_file():
    try:
        data = json.loads(_PATH.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object in {_PATH}")
    return data


def read_preferences():
    # Match the engine's defaults when opening an older or partial config.
    overrides = _read_file()
    overrides.pop("version", None)
    return _merge(json.loads(_TEMPLATE), overrides)


def save_preferences(**changes):
    with _LOCK:
        data = _merge(_read_file(), changes)
        payload = json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False)
        _PATH.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=_PATH.parent) as stage:
            pending = Path(stage) / _PATH.name
            pending.write_text(payload, encoding="utf-8")
            pending.replace(_PATH)


def initialize_preferences():
    os.environ["APPLIO_CONFIG_FILE"] = str(_PATH.absolute())
    if not _PATH.exists():
        save_preferences(**json.loads(_TEMPLATE))

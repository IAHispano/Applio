"""Per-user settings without importing ML dependencies."""

import copy
import json
import os
from pathlib import Path
import sys
import tempfile


def config_path():
    """Resolve settings storage, including headless and portable overrides."""
    file_override = os.environ.get("APPLIO_CONFIG_FILE")
    if file_override:
        return Path(file_override).resolve()
    override = os.environ.get("APPLIO_CONFIG_DIR")
    if override:
        directory = Path(override).resolve()
    elif sys.platform == "win32":
        directory = (
            Path(os.environ.get("APPDATA") or Path.home() / "AppData" / "Roaming")
            / "Applio"
        )
    elif sys.platform == "darwin":
        directory = Path.home() / "Library" / "Application Support" / "Applio"
    else:
        directory = (
            Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
            / "Applio"
        )
    return directory / "config.json"


def _app_root():
    return Path(
        os.environ.get("APPLIO_ROOT") or Path(__file__).resolve().parents[2]
    ).resolve()


def _resolve_env_dir(name):
    override = (os.environ.get(name) or "").strip()
    if not override:
        return None
    path = Path(override)
    if not path.is_absolute() and os.environ.get("APPLIO_ROOT"):
        path = Path(os.environ["APPLIO_ROOT"]) / path
    return str(path.resolve())


def get_logs_dir():
    """Resolve model and training storage, with an optional caller override."""
    override = _resolve_env_dir("APPLIO_LOGS_DIR")
    if override:
        return override
    config = load_config()
    # A saved move is applied by the host at its next startup. Standalone Python
    # and currently running sessions keep using the source until that commits.
    configured = config.get("logs_move_from") or config.get("logs_dir")
    root = _app_root()
    return str(Path(configured).resolve() if configured else root / "logs")


def get_models_dir():
    """Resolve voice model storage, falling back to logs_dir when unset."""
    return _resolve_env_dir("APPLIO_MODELS_DIR") or get_logs_dir()


def get_train_dir():
    """Resolve training workspace storage, falling back to logs_dir when unset."""
    return _resolve_env_dir("APPLIO_TRAIN_DIR") or get_logs_dir()


def get_weights_dir():
    """Resolve shared engine weights storage, falling back to <root>/rvc/models."""
    return _resolve_env_dir("APPLIO_WEIGHTS_DIR") or str(_app_root() / "rvc" / "models")


def get_outputs_dir():
    """Resolve output audio storage, falling back to <root>/assets/audios."""
    return _resolve_env_dir("APPLIO_OUTPUTS_DIR") or str(
        _app_root() / "assets" / "audios"
    )


def _resolve_confined(root_dir, rel, label, raw_value):
    root = Path(root_dir).resolve()
    resolved = (root / rel).resolve()
    if not resolved.is_relative_to(root):
        raise ValueError(f"Path escapes {label} folder: {raw_value}")
    return resolved


def resolve_logs_path(value):
    """Resolve logical storage-prefixed paths for model and asset loading."""
    if not value or Path(value).is_absolute():
        return value
    normalized = value.replace("\\", "/")
    for prefix, getter in (
        ("models", get_models_dir),
        ("training", get_train_dir),
        ("weights", get_weights_dir),
        ("outputs", get_outputs_dir),
    ):
        if normalized == prefix or normalized.startswith(f"{prefix}/"):
            rel = normalized[len(prefix) + 1 :] if normalized != prefix else ""
            return str(_resolve_confined(getter(), rel, prefix, value))
    if normalized == "logs" or normalized.startswith("logs/"):
        rel = normalized[5:] if normalized != "logs" else ""
        resolved = _resolve_confined(get_logs_dir(), rel, "logs", value)
        if rel and not resolved.exists():
            for alt_getter in (get_models_dir, get_train_dir):
                alt_root = Path(alt_getter()).resolve()
                alt_resolved = (alt_root / rel).resolve()
                if alt_resolved.is_relative_to(alt_root) and alt_resolved.exists():
                    return str(alt_resolved)
        return str(resolved)
    return value


def _read_object(file):
    with file.open(encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a settings object in {file}")
    return value


def _merge(base, overrides):
    for key, value in overrides.items():
        if key in ("__proto__", "constructor", "prototype"):
            continue
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _merge(base[key], value)
        else:
            base[key] = copy.deepcopy(value)
    return base


def load_config():
    root = Path(os.environ.get("APPLIO_ROOT") or Path(__file__).resolve().parents[2])
    code = Path(os.environ.get("APPLIO_CODE_ROOT") or root)
    defaults = _read_object(code / "assets" / "config_template.json")
    file = config_path()
    if not file.exists():
        legacy = root / "assets" / "config.json"
        preferences = _read_object(legacy) if legacy.exists() else {}
        preferences.pop("version", None)
        file.parent.mkdir(parents=True, exist_ok=True)
        temp = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=file.parent, delete=False
            ) as stream:
                temp = Path(stream.name)
                json.dump(preferences, stream, indent=2)
                stream.write("\n")
            try:
                # Publish atomically; an existing per-user file always wins.
                os.link(temp, file)
            except FileExistsError:
                pass
        finally:
            if temp is not None:
                temp.unlink(missing_ok=True)
    preferences = _read_object(file)
    preferences.pop("version", None)
    return _merge(defaults, preferences)

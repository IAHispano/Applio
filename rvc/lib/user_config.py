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


def get_code_root() -> Path:
    """Engine/repo root (templates, shipped weights). Separate from user data."""
    override = os.environ.get("APPLIO_CODE_ROOT")
    if override:
        return Path(override).resolve()
    return Path(__file__).resolve().parents[2]


def get_data_root() -> Path:
    """User-data root (models/logs/assets). Code root stays separate."""
    override = os.environ.get("APPLIO_ROOT")
    if override:
        return Path(override).resolve()
    return get_code_root()


def data_path(*parts: str) -> str:
    """Join paths under the user-data root."""
    return str(get_data_root().joinpath(*parts))


def get_logs_dir():
    """Resolve model and training storage, with an optional caller override."""
    override = os.environ.get("APPLIO_LOGS_DIR")
    if override:
        return str(Path(override).resolve())
    config = load_config()
    # A saved move is applied by the host at its next startup. Standalone Python
    # and currently running sessions keep using the source until that commits.
    configured = config.get("logs_move_from") or config.get("logs_dir")
    root = get_data_root()
    return str(Path(configured).resolve() if configured else root / "logs")


def ui_path(path, base=None) -> str:
    """Relative to base when inside it, else absolute (for UI choices/walkers)."""
    path = os.path.abspath(path)
    base = os.path.abspath(base or os.getcwd())
    try:
        if os.path.commonpath([path, base]) == base:
            return os.path.relpath(path, base)
    except ValueError:
        pass
    return path


def resolve_logs_path(value):
    """Resolve the UI's logical logs/ paths for realtime model loading."""
    normalized = (value or "").replace("\\", "/")
    if normalized == "logs" or normalized.startswith("logs/"):
        root = Path(get_logs_dir()).resolve()
        resolved = (root / normalized[5:]).resolve()
        if not resolved.is_relative_to(root):
            raise ValueError(f"Path escapes logs folder: {value}")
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
    root = get_data_root()
    code = get_code_root()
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

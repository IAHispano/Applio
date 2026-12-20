import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile

import gradio as gr

from frontend.i18n.i18n import I18nAuto
from frontend.preferences import read_preferences, save_preferences
from frontend.tabs.settings.sections.restart import restart_applio

i18n = I18nAuto()

plugins_path = Path(__file__).parent / "installed"
plugins_path.mkdir(parents=True, exist_ok=True)
current_folders = sorted(
    entry.name for entry in plugins_path.iterdir() if (entry / "plugin.py").is_file()
)


def install_requirements(folder):
    requirements = folder / "requirements.txt"
    if not requirements.is_file():
        return
    if "APPLIO_OFFLINE" in os.environ:
        raise RuntimeError("Plugin dependencies cannot be installed in offline mode")
    if importlib.util.find_spec("pip"):
        command = [sys.executable, "-m", "pip", "install"]
    else:
        command = ["uv", "pip", "install", "--python", sys.executable]
    subprocess.run([*command, "-r", str(requirements)], check=True)


def save_plugin_dropbox(dropbox):
    if not dropbox or Path(dropbox).suffix.lower() != ".zip":
        raise gr.Error(
            i18n("The file you dropped is not a valid plugin.zip. Please try again.")
        )

    # Unpack outside the import path. A malformed archive or failed dependency
    # installation must leave the previous version and other plugins untouched.
    with tempfile.TemporaryDirectory(dir=plugins_path.parent) as tmp:
        stage = Path(tmp)
        unpacked = stage / "unpacked"
        unpacked.mkdir()
        with zipfile.ZipFile(dropbox) as archive:
            archive.extractall(unpacked)
        if (unpacked / "plugin.py").is_file():
            source = unpacked
            name = Path(dropbox).stem
        else:
            candidates = list(unpacked.glob("*/plugin.py"))
            if len(candidates) != 1 or not candidates[0].is_file():
                raise gr.Error("Expected one plugin folder containing plugin.py.")
            source = candidates[0].parent
            name = source.name
        target = plugins_path / name
        if not name.strip(". ") or "." in name or target.is_symlink():
            raise gr.Error("Invalid plugin folder name.")
        if target.exists():
            if not (target / "plugin.py").is_file():
                raise gr.Error("A different folder already uses that name.")
            # Keep settings and data added since the previous installation.
            pending = stage / "updated"
            shutil.copytree(target, pending, symlinks=True)
            if any(path.is_symlink() for path in pending.rglob("*")):
                raise gr.Error("Cannot update a plugin containing symbolic links.")
            shutil.copytree(source, pending, dirs_exist_ok=True)
            install_requirements(source)
            # Keep the backup outside temporary cleanup if rollback also fails.
            recovery = Path(tempfile.mkdtemp(dir=plugins_path.parent))
            backup = recovery / name
            target.rename(backup)
            try:
                pending.rename(target)
            except OSError:
                backup.rename(target)
                recovery.rmdir()
                raise
            shutil.rmtree(recovery)
        else:
            install_requirements(source)
            source.rename(target)
    installed = read_preferences().get("plugins", [])
    save_preferences(plugins=sorted(set(installed) | {name}))
    gr.Info(
        i18n(
            "{} plugin installed in {}! Restarting applio to apply the changes."
        ).format(name, plugins_path)
    )
    restart_applio()


def check_new_folders():
    existing = read_preferences().get("plugins", [])
    installed = []
    for name in current_folders:
        if name not in existing:
            try:
                install_requirements(plugins_path / name)
            except (OSError, RuntimeError, subprocess.CalledProcessError) as error:
                print(f"Skipping plugin {name}: {error}")
                continue
        installed.append(name)
    current_folders[:] = installed
    if installed != existing:
        save_preferences(plugins=installed)

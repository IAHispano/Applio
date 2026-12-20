"""Gradio choices and custom embedder uploads shared by the voice tabs."""

from collections import Counter
import os
from pathlib import Path
import re
import shutil

from frontend.applio_engine import get_speakers_id, query, speaker_ids, system_info

CUSTOM = Path(system_info()["models"]) / "embedders" / "embedders_custom"


def get_files(type="model"):
    return query("catalog")[type]


def voice_choices(model=None):
    files = query("catalog", pthPath=model, includeSpeakers=bool(model))
    if "speakers_id" in files:
        return files, speaker_ids(files)
    return files, get_speakers_id(model)


def match_index(model_file_value):
    if model_file_value:
        return query("catalog", pthPath=model_file_value)["matched"] or ""
    return ""


def extract_model_and_epoch(path):
    match = re.match(r"(.+?)_(\d+)e_", Path(path).name)
    return (match[1], int(match[2])) if match else ("", 0)


def path_choices(paths):
    """Show the parent folder only when a label would be ambiguous."""
    labels = [Path(p).stem for p in paths]
    counts = Counter(labels)
    return [
        (f"{label} ({Path(p).parent.name})" if counts[label] > 1 else label, p)
        for label, p in zip(labels, paths)
    ]


def create_folder_and_move_files(folder_name, bin_file, config_file):
    if (
        not folder_name
        or folder_name in {".", ".."}
        or Path(folder_name).name != folder_name
    ):
        return "Invalid embedder folder name."
    folder = CUSTOM / folder_name
    if folder.is_symlink() or folder.resolve().parent != CUSTOM.resolve():
        return "Invalid embedder folder."
    folder.mkdir(parents=True, exist_ok=True)
    for source in (bin_file, config_file):
        if source:
            dest = folder / Path(source).name
            if dest.is_symlink():
                return "Invalid embedder file."
            shutil.copyfile(source, dest)
    return f"Files copied to folder {folder}"


def refresh_embedders_folders():
    CUSTOM.mkdir(parents=True, exist_ok=True)
    return sorted(os.path.relpath(p) for p in CUSTOM.rglob("*") if p.is_dir())

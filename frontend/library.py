"""Gradio choices and custom embedder uploads shared by the voice tabs."""

from collections import Counter
from pathlib import Path
import shutil
import tempfile

from frontend.applio_engine import get_speakers_id, query, speaker_ids, system_info

_MODELS = Path(system_info()["models"])
AUDIO_EXTENSIONS = tuple("." + ext for ext in system_info()["audio_extensions"])
CUSTOM = _MODELS / "embedders" / "embedders_custom"
CUSTOM_PRETRAINEDS = _MODELS / "pretraineds" / "custom"


def import_file(source, destination):
    """Replace a successful upload only after its complete copy is on disk."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as stage:
        pending = Path(stage) / "upload"
        shutil.copyfile(source, pending)
        pending.replace(destination)


def get_files(type="model"):
    return query("catalog")[type]


def voice_choices(model=None):
    files = query("catalog", pthPath=model, includeSpeakers=bool(model))
    if "speakers_id" in files:
        return files, speaker_ids(files)
    return files, get_speakers_id(model)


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
            import_file(source, dest)
    return f"Files copied to folder {folder}"


def refresh_embedders_folders():
    return query("custom_models")["embedders"]

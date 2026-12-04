"""Resolve native text-to-speech checkpoints and import the preview bundle."""

import hashlib
import shutil
import tempfile
from pathlib import Path, PurePosixPath
from zipfile import BadZipFile, ZipFile

PREVIEW_FILENAME = "hstts-v3-en-es-preview1.pth"
PREVIEW_SIZE = 122636363
PREVIEW_SHA256 = "0368381db41e626d6cf0633ba42612f8aaa7ad6da449306002fa2d9ca98f1429"


def resolve_hstts_model(path=None):
    if not path:
        from hsvc.hub import download_tts_base

        return download_tts_base()

    source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"HSTTS checkpoint or preview bundle not found: {source}")
    if source.suffix.lower() == ".pth":
        return source
    if source.suffix.lower() != ".zip":
        raise ValueError("Select an HSTTS .pth checkpoint or the official preview ZIP.")

    from hsvc.hub import get_cache_dir

    checkpoint = get_cache_dir() / "tts" / PREVIEW_FILENAME
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    try:
        with ZipFile(source) as bundle:
            members = [
                entry for entry in bundle.infolist()
                if not entry.is_dir() and PurePosixPath(entry.filename).name == PREVIEW_FILENAME
            ]
            if len(members) != 1 or members[0].file_size != PREVIEW_SIZE:
                raise ValueError("The ZIP does not contain the official HSTTS v3 preview checkpoint.")
            with tempfile.TemporaryDirectory(dir=checkpoint.parent) as temp_dir:
                staged = Path(temp_dir) / PREVIEW_FILENAME
                with bundle.open(members[0]) as src, staged.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
                with staged.open("rb") as stream:
                    digest = hashlib.file_digest(stream, "sha256").hexdigest()
                if digest != PREVIEW_SHA256:
                    raise ValueError("HSTTS preview checksum failed. Download the bundle again.")
                staged.replace(checkpoint)
    except BadZipFile as error:
        raise ValueError("The HSTTS preview ZIP is invalid.") from error
    return checkpoint


def native_tts_options(path=None, decoder=None):
    """Read the selected model's languages and voices for the TTS controls."""
    from hsvc.tts import get_tts_options

    checkpoint = resolve_hstts_model(path) if path else None
    return get_tts_options(checkpoint, hsvc_checkpoint=decoder)

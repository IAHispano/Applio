#!/usr/bin/env python3
"""Sync Applio to the official Hugging Face Space (IAHispano/Applio).

Builds a clean Space deployment bundle directly from the repository checkout,
automatically deriving Linux/Python-3.12 Space dependencies and Gradio SDK
version from ``requirements-engine.txt`` and ``requirements.txt`` so future
releases never drift.

Usage:
    HF_TOKEN=... python assets/scripts/sync_hf_space.py
    python assets/scripts/sync_hf_space.py --dry-run --keep-staging /tmp/space_check
    HF_TOKEN=... python assets/scripts/sync_hf_space.py --tag 3.7.0 --spaces IAHispano/Applio
"""

from __future__ import annotations

import argparse
import json
import os
import py_compile
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

DEFAULT_SPACES = ("IAHispano/Applio",)
PYTHON_VERSION = "3.12"

# Packages unnecessary or incompatible on headless Linux HF Spaces
SPACE_EXCLUDE_PREFIXES = (
    "pypresence",
    "sounddevice",
    "webrtcvad",
    "tensorboard",
    "uvicorn",
    "fastapi",
    "websockets",
    "onnxruntime-gpu",
    "nvidia-",
)

EXCLUDED_PATHS = (
    ".github",
    "docker",
    "tests",
    "assets/zluda",
    "assets/scripts",
    "run-applio.bat",
    "run-applio.sh",
    "run-updater.bat",
    "requirements-engine.txt",
)

SPACE_APP_PY = '''"""Hugging Face Space entry point for Applio (RVC + HSVC V5 + HSTTS V5)."""

import logging
import os
import shutil
import sys
import types

now_dir = os.getcwd()
if now_dir not in sys.path:
    sys.path.insert(0, now_dir)

CONFIG_PATH = os.path.join(now_dir, "assets", "config.json")
os.environ.setdefault("APPLIO_CONFIG_FILE", CONFIG_PATH)
CONFIG_TEMPLATE_PATH = os.path.join(now_dir, "assets", "config_template.json")
if not os.path.exists(CONFIG_PATH) and os.path.exists(CONFIG_TEMPLATE_PATH):
    shutil.copy(CONFIG_TEMPLATE_PATH, CONFIG_PATH)

from backend.lib.platform import platform_config

platform_config()

import gradio as gr

logging.getLogger("uvicorn").setLevel(logging.WARNING)
logging.getLogger("httpx").setLevel(logging.WARNING)

# Guard Gradio Number preprocessing against out-of-range/None payloads
gr.Number.preprocess = types.MethodType(
    lambda self, payload: (
        None
        if payload is None
        or (self.minimum is not None and payload < self.minimum)
        or (self.maximum is not None and payload > self.maximum)
        else self.round_to_precision(payload, self.precision)
    ),
    gr.Number,
)

GRADIO_6 = int(gr.__version__.split(".")[0]) >= 6

import backend.lib.zluda  # noqa: F401
from clean import start_infinite_loop
from core import run_prerequisites_script
from frontend.i18n.i18n import I18nAuto
from frontend.tabs.download.download import download_tab
from frontend.tabs.extra.extra import extra_tab
from frontend.tabs.inference.inference import inference_tab
from frontend.tabs.tts.tts import tts_tab
from frontend.tabs.voice_blender.voice_blender import voice_blender_tab
from frontend.ui.app_shell import build_workspace, create_theme, stylesheet

# Periodic temp cleanup + fast inference-only prerequisites (skips training pretraineds & Windows exes)
start_infinite_loop()
run_prerequisites_script(
    pretraineds_hifigan=False,
    models=True,
    exe=False,
)

i18n = I18nAuto()
my_applio = create_theme()
app_css = stylesheet()

with gr.Blocks(
    title="Applio",
    **({"theme": my_applio, "css": app_css} if not GRADIO_6 else {}),
) as Applio:
    build_workspace(
        {
            "inference": inference_tab,
            "tts": tts_tab,
            "models": download_tab,
            "blender": voice_blender_tab,
            "audio": extra_tab,
        },
        i18n,
    )


if __name__ == "__main__":
    server_name = os.environ.get("GRADIO_SERVER_NAME", "0.0.0.0")
    server_port = int(os.environ.get("GRADIO_SERVER_PORT", "7860"))
    Applio.launch(
        favicon_path="assets/ICON.ico",
        server_name=server_name,
        server_port=server_port,
        allowed_paths=["logs", "assets/audios"],
        **({"theme": my_applio, "css": app_css} if GRADIO_6 else {}),
    )
'''

SPACE_CLEAN_PY = '''"""Periodic temporary file cleanup daemon for the Applio Hugging Face Space."""

import logging
import os
import shutil
import threading
import time

logging.basicConfig(level=logging.INFO)


def clear_folders() -> None:
    """Clear temporary user-generated files while preserving .gitkeep placeholders."""
    folders_to_clear = [
        os.path.join(os.getcwd(), "logs"),
        os.path.join(os.getcwd(), "assets", "audios", "audio-others"),
    ]
    for folder_path in folders_to_clear:
        if not os.path.isdir(folder_path):
            continue
        try:
            for item in os.listdir(folder_path):
                if item == ".gitkeep":
                    continue
                item_path = os.path.join(folder_path, item)
                if os.path.isdir(item_path):
                    shutil.rmtree(item_path, ignore_errors=True)
                elif os.path.isfile(item_path):
                    os.remove(item_path)
        except OSError as exc:
            logging.warning("Error clearing %s: %s", folder_path, exc)


def _cleanup_loop() -> None:
    while True:
        time.sleep(24 * 60 * 60)
        clear_folders()


def start_infinite_loop() -> None:
    thread = threading.Thread(target=_cleanup_loop, daemon=True)
    thread.start()
'''

SPACE_PACKAGES_TXT = "ffmpeg\nespeak-ng\n"

SPACE_GITIGNORE = """*.exe
*.pt
*.onnx
*.pyc
*.pth
*.index
*.mp3
*.flac
*.ogg
*.m4a
*.bin
*.wav
*.txt
!requirements.txt
!packages.txt
*.zip
*.png
*.safetensors

assets/datasets
assets/config.json
env*/
.env*/
venv*/
.venv*/
"""


def _read_repo_version(repo_root: Path) -> str:
    cfg = repo_root / "assets" / "config_template.json"
    if cfg.is_file():
        return str(
            json.loads(cfg.read_text(encoding="utf-8")).get("version", "unknown")
        )
    return "unknown"


def _build_space_requirements(repo_root: Path) -> tuple[str, str]:
    """Derive Linux Python 3.12 Space requirements.txt and Gradio SDK version."""
    lines: list[str] = []
    gradio_version = "6.20.0"

    for req_file in ("requirements-engine.txt", "requirements.txt"):
        path = repo_root / req_file
        if not path.is_file():
            continue
        for raw in path.read_text(encoding="utf-8").splitlines():
            s = raw.strip()
            if not s or s.startswith("#") or s.startswith("-r "):
                continue
            low = s.lower()
            if 'sys_platform == "win32"' in low or "sys_platform == 'win32'" in low:
                continue
            if 'python_version < "3.12"' in low or "python_version < '3.12'" in low:
                continue
            # Strip Linux/3.12 markers that are unconditionally true in the Space container
            spec = s.split(";", 1)[0].strip()
            pkg_name = re.split(r"[\[<>=!~ ]", spec, maxsplit=1)[0].strip().lower()
            if any(pkg_name.startswith(pref) for pref in SPACE_EXCLUDE_PREFIXES):
                continue
            # Trim training extra on the inference-only public Space
            if pkg_name == "hsvc":
                spec = re.sub(
                    r"\[([^\]]*)\]",
                    lambda m: "["
                    + ",".join(
                        x.strip() for x in m.group(1).split(",") if x.strip() != "train"
                    )
                    + "]",
                    spec,
                )
            if pkg_name == "gradio":
                m = re.search(r"==\s*([0-9][0-9A-Za-z._-]*)", spec)
                if m:
                    gradio_version = m.group(1)
            if spec not in lines:
                lines.append(spec)

    if not any(l.lower().startswith("httpx") for l in lines):
        lines.append("httpx")
    return "\n".join(lines) + "\n", gradio_version


def _build_space_readme(gradio_version: str, app_version: str) -> str:
    return f"""---
license: mit
title: Applio
sdk: gradio
sdk_version: {gradio_version}
python_version: "{PYTHON_VERSION}"
app_file: app.py
colorFrom: green
colorTo: green
pinned: true
header: mini
emoji: 🍏
startup_duration_timeout: 1h
short_description: RVC & HSVC voice conversion and 48 kHz multilingual TTS
thumbnail: >-
  https://cdn-uploads.huggingface.co/production/uploads/6455176c6f4ae99656273c84/ZwBmXmdQgiV6JH7JD6HNx.png
---

<h1 align="center">
  <a href="https://applio.org" target="_blank"><img src="https://github.com/IAHispano/Applio/assets/133521603/78e975d8-b07f-47ba-ab23-5a31592f322a" alt="Applio"></a>
</h1>

<p align="center">
    <img alt="Contributors" src="https://img.shields.io/github/contributors/iahispano/applio?style=for-the-badge&color=FFFFFF" />
    <img alt="Release" src="https://img.shields.io/github/release/iahispano/applio?style=for-the-badge&color=FFFFFF" />
    <img alt="Stars" src="https://img.shields.io/github/stars/iahispano/applio?style=for-the-badge&color=FFFFFF" />
    <img alt="Fork" src="https://img.shields.io/github/forks/iahispano/applio?style=for-the-badge&color=FFFFFF" />
    <img alt="Issues" src="https://img.shields.io/github/issues/iahispano/applio?style=for-the-badge&color=FFFFFF" />
</p>

<p align="center">A simple, high-quality voice conversion and multilingual TTS tool (<strong>Applio v{app_version}</strong>) supporting both <strong>RVC</strong> (default) and <strong>HSVC V5</strong> (native embedded index, One-Shot VC &amp; 9-language HSTTS).</p>

<p align="center">
  <a href="https://applio.org" target="_blank">🌐 Website</a>
  •
  <a href="https://docs.applio.org" target="_blank">📚 Documentation</a>
  •
  <a href="https://discord.gg/wY7gmqTyEV" target="_blank">☎️ Discord</a>
  •
  <a href="https://github.com/IAHispano/Applio" target="_blank">💻 GitHub</a>
</p>

<p align="center">
  <a href="https://github.com/IAHispano/HSVC" target="_blank">🎙️ HSVC V5</a>
  •
  <a href="https://github.com/IAHispano/HSVC/blob/main/paper/HSVC_Paper.pdf" target="_blank">📄 Paper</a>
  •
  <a href="https://github.com/IAHispano/vc-benchmark" target="_blank">📊 vc-benchmark</a>
  •
  <a href="https://pypi.org/project/hsvc/" target="_blank">🐍 PyPI (hsvc)</a>
</p>

## What's Included in This Space

- **Convert Audio (Inference):** Full RVC (default) and **HSVC V5** (`48 kHz` causal harmonic-spectral VC, automatic native embedded feature-index retrieval with zero `.index` file, and zero-shot One-Shot conversion from a 3–10 s reference clip).
- **Text to Speech (TTS):** Edge-TTS + RVC conversion and **Native HSTTS V5** (9-language `48 kHz` Optimal-Transport Flow-Matching TTS with built-in speakers, VC-model reuse, and One-Shot TTS).
- **Models, Voice Blender & Audio Tools:** Download/import RVC & HSVC checkpoints, blend voices, inspect embedded native indexes, and analyze audio.

## Terms of Use & Responsible AI

- Users must obtain explicit consent from any target speaker and respect copyrights, intellectual property, and privacy rights.
- Applio is intended for lawful, ethical, creative, and research purposes. See [`LICENSE`](./LICENSE) and [`TERMS_OF_USE.md`](./TERMS_OF_USE.md).
"""


def stage_space_bundle(
    repo_root: Path, stage_dir: Path, tag: str | None = None
) -> tuple[str, str]:
    """Export tracked repository files and overlay Hugging Face Space configuration."""
    stage_dir.mkdir(parents=True, exist_ok=True)
    ref = "HEAD"
    proc = subprocess.run(
        ["git", "-C", str(repo_root), "archive", "--format=tar", ref],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if proc.returncode == 0:
        subprocess.run(
            ["tar", "-x", "-C", str(stage_dir)], input=proc.stdout, check=True
        )
    else:
        shutil.copytree(
            repo_root,
            stage_dir,
            dirs_exist_ok=True,
            ignore=shutil.ignore_patterns(
                ".git", "__pycache__", "*.pyc", ".venv", "env"
            ),
        )

    for rel in EXCLUDED_PATHS:
        target = stage_dir / rel
        if target.is_dir():
            shutil.rmtree(target, ignore_errors=True)
        elif target.is_file():
            target.unlink()

    app_version = (tag or _read_repo_version(repo_root)).lstrip("v")
    req_txt, gradio_version = _build_space_requirements(repo_root)

    (stage_dir / "app.py").write_text(SPACE_APP_PY, encoding="utf-8")
    (stage_dir / "clean.py").write_text(SPACE_CLEAN_PY, encoding="utf-8")
    (stage_dir / "packages.txt").write_text(SPACE_PACKAGES_TXT, encoding="utf-8")
    (stage_dir / "requirements.txt").write_text(req_txt, encoding="utf-8")
    (stage_dir / ".gitignore").write_text(SPACE_GITIGNORE, encoding="utf-8")
    (stage_dir / "README.md").write_text(
        _build_space_readme(gradio_version, app_version), encoding="utf-8"
    )

    for placeholder in (
        "logs/.gitkeep",
        "models/.gitkeep",
        "assets/audios/audio-others/.gitkeep",
    ):
        p = stage_dir / placeholder
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"")

    for py_file in ("app.py", "clean.py", "frontend/ui/app_shell.py"):
        py_compile.compile(str(stage_dir / py_file), doraise=True)

    return app_version, gradio_version


def sync_spaces(
    stage_dir: Path,
    spaces: list[str],
    token: str,
    commit_message: str,
) -> None:
    from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download

    api = HfApi(token=token)
    req_bytes = (stage_dir / "requirements.txt").read_bytes()
    pkg_bytes = (stage_dir / "packages.txt").read_bytes()

    for space_id in spaces:
        print(
            f"[sync-hf-space] Uploading bundle -> https://huggingface.co/spaces/{space_id}",
            flush=True,
        )
        info = api.upload_folder(
            folder_path=str(stage_dir),
            repo_id=space_id,
            repo_type="space",
            commit_message=commit_message,
            delete_patterns="*",
            ignore_patterns=[".git/*", "__pycache__/*", "*.pyc"],
        )
        print(f"[sync-hf-space] Committed {space_id}: {info.commit_url}", flush=True)

        # Verify critical Space config files were not filtered out
        rem_files = set(api.list_repo_files(space_id, repo_type="space"))
        rem_req = Path(
            hf_hub_download(
                space_id,
                "requirements.txt",
                repo_type="space",
                token=token,
                force_download=True,
            )
        ).read_bytes()
        if rem_req != req_bytes or "packages.txt" not in rem_files:
            ops = [
                CommitOperationAdd("requirements.txt", req_bytes),
                CommitOperationAdd("packages.txt", pkg_bytes),
                CommitOperationAdd("logs/.gitkeep", b""),
                CommitOperationAdd("models/.gitkeep", b""),
                CommitOperationAdd("assets/audios/audio-others/.gitkeep", b""),
            ]
            info2 = api.create_commit(
                repo_id=space_id,
                repo_type="space",
                operations=ops,
                commit_message=f"{commit_message} (ensure Space configs)",
            )
            print(
                f"[sync-hf-space] Synced configs {space_id}: {info2.commit_url}",
                flush=True,
            )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Sync Applio release bundle to Hugging Face Spaces."
    )
    parser.add_argument(
        "--spaces",
        nargs="+",
        default=list(DEFAULT_SPACES),
        help="Target Hugging Face Space repo IDs (default: IAHispano/Applio)",
    )
    parser.add_argument(
        "--tag",
        default=None,
        help="Release version/tag label for commit message and README",
    )
    parser.add_argument(
        "--token",
        default=None,
        help="Hugging Face write token (defaults to HF_TOKEN env var)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Build and validate staging bundle without uploading",
    )
    parser.add_argument(
        "--keep-staging",
        default=None,
        help="Optional directory to preserve staged bundle",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    tmp_ctx = None
    if args.keep_staging:
        stage_dir = Path(args.keep_staging)
        if stage_dir.exists():
            shutil.rmtree(stage_dir)
    else:
        tmp_ctx = tempfile.TemporaryDirectory(prefix="applio_hf_space_")
        stage_dir = Path(tmp_ctx.name)

    try:
        app_version, gradio_version = stage_space_bundle(
            repo_root, stage_dir, tag=args.tag
        )
        print(
            f"[sync-hf-space] Staged Applio v{app_version} (Gradio {gradio_version}, Python {PYTHON_VERSION}) "
            f"in {stage_dir}",
            flush=True,
        )
        if args.dry_run:
            print("[sync-hf-space] Dry-run complete. Generated requirements.txt:")
            print((stage_dir / "requirements.txt").read_text(encoding="utf-8"))
            return 0

        token = (
            args.token
            or os.environ.get("HF_TOKEN")
            or os.environ.get("HUGGINGFACE_HUB_TOKEN")
        )
        if not token:
            print(
                "ERROR: HF_TOKEN environment variable (or --token) is required.",
                file=sys.stderr,
            )
            return 1

        commit_msg = f"Sync Applio v{app_version} release to Hugging Face Space"
        sync_spaces(stage_dir, args.spaces, token=token, commit_message=commit_msg)
        return 0
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())

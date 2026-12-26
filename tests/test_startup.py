"""Build the real Gradio workspace in a clean, disposable installation."""

import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
from unittest.mock import patch

import pytest


@pytest.mark.parametrize("fresh", [True, False], ids=["fresh", "existing"])
def test_workspace_startup(tmp_path, fresh):
    root = Path(__file__).resolve().parents[1]
    # Never remove directories in a developer's installation or load local plugins.
    exclude = ["__pycache__", "installed", "audios", "datasets", "config.json"]
    if fresh:
        exclude.extend(["presets", "formant_shift"])
    for folder in ("assets", "frontend", "backend"):
        shutil.copytree(
            root / folder,
            tmp_path / folder,
            ignore=shutil.ignore_patterns(*exclude),
        )
    if not fresh:
        shutil.copyfile(
            tmp_path / "assets/config_template.json", tmp_path / "assets/config.json"
        )
        (tmp_path / "logs/Voice Ω").mkdir(parents=True)
        (tmp_path / "logs/Voice Ω/weights.pth").write_bytes(b"keep")
    for name in ("app.py", "core.py"):
        shutil.copyfile(root / name, tmp_path / name)

    env = {k: v for k, v in os.environ.items() if not k.startswith("APPLIO_")}
    env.update(
        GRADIO_ANALYTICS_ENABLED="False", APPLIO_CONFIG_DIR=str(tmp_path / "config")
    )
    # Gradio, the terminal capture and the tabs retain process-wide state.
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-X",
            "utf8",
            "-c",
            "import runpy, sys; runpy.run_path(sys.argv[1])['check_workspace']()",
            str(Path(__file__).resolve()),
        ],
        cwd=tmp_path,
        env=env,
        check=True,
        timeout=120,
    )


def check_workspace():
    sys.path.insert(0, os.getcwd())
    from fastapi import FastAPI

    existing = Path("logs/Voice Ω/weights.pth").exists()
    server = FastAPI()
    with patch(
        "backend.lib.tools.prerequisites_download.prequisites_download_pipeline"
    ), patch("assets.discord_presence.RPCManager.start_presence"), patch(
        "gradio.Blocks.launch", autospec=True, return_value=(server, None, None)
    ) as launch:
        runpy.run_path("app.py", run_name="__main__")
        launch.assert_called_once()
        workspace = launch.call_args.args[0]
        assert any(route.path == "/tensorboard" for route in server.routes)
        from frontend.ui.app_shell import SECTIONS
        from frontend.tabs.inference.inference import list_json_files
        from frontend.tabs.train.train import (
            refresh_models,
            refresh_models_and_datasets,
        )

    assert Path("assets/config.json").is_file()
    pages = {block.elem_id for block in workspace.blocks.values()}
    for _, entries in SECTIONS:
        for key, _ in entries:
            assert f"applio-page-{key}" in pages, key

    logs = Path("logs")
    if existing:
        assert refresh_models()["choices"] == ["Voice Ω"]
        assert (logs / "Voice Ω/weights.pth").read_bytes() == b"keep"
        assert "Default" in list_json_files("assets/presets")
        assert "f2m" in list_json_files("assets/formant_shift")
        return
    assert refresh_models()["choices"] == []
    logs.rmdir()
    assert refresh_models_and_datasets()[0]["choices"] == []
    for name in ("mute", "reference", "zips", "Voice B", "Voice A"):
        (logs / name).mkdir()
    (logs / "other.txt").touch()
    assert refresh_models()["choices"] == ["Voice A", "Voice B"]

    for folder in (Path("assets/presets"), Path("assets/formant_shift")):
        folder.rmdir()
        assert list_json_files(folder) == []
        (folder / "example.json").write_text("{}", encoding="utf-8")
        (folder / "notes.txt").touch()
        assert list_json_files(folder) == ["example"]

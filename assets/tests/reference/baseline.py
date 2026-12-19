"""Shared environment for optional comparisons against the upstream Python engine."""

import os
import sys
from pathlib import Path

import torch

project = Path(__file__).resolve().parents[3]
source = Path(os.environ["APPLIO_PYTHON_SOURCE"]).resolve()
fixtures = Path(os.environ["APPLIO_FIXTURES"]).resolve()
if not (source / "rvc/lib/algorithm/synthesizers.py").is_file():
    raise RuntimeError("APPLIO_PYTHON_SOURCE must point to a Python Applio checkout")
fixtures.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(source))
# The reference engine resolves model resources under the working directory.
os.chdir(source)
os.environ["APPLIO_ROOT"] = str(project)
os.environ["APPLIO_CODE_ROOT"] = str(source)
os.environ["APPLIO_CONFIG_FILE"] = str(fixtures / "config.json")
os.environ["APPLIO_LOGS_DIR"] = str(fixtures / "logs")
torch.set_num_threads(3)


def normalized(state):
    return {
        k.replace(".weight_v", ".parametrizations.weight.original1").replace(
            ".weight_g", ".parametrizations.weight.original0"
        ): v
        for k, v in state.items()
    }


def portable(key):
    return key.replace(".parametrizations.weight.original1", ".weight_v").replace(
        ".parametrizations.weight.original0", ".weight_g"
    )


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)

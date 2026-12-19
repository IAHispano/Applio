"""Resume both full training checkpoints in the other implementation."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import torch

from benchmark import ROOT


def main():
    source = Path(os.environ["APPLIO_PYTHON_SOURCE"]).resolve()
    exe = Path(os.environ.get("APPLIO_BIN", ROOT / "target/release/applio")).resolve()
    dest = Path(sys.argv[1]).resolve()
    logs = dest / "logs"
    env = dict(
        os.environ,
        APPLIO_ROOT=str(ROOT),
        APPLIO_MODELS_DIR=str(ROOT / "models"),
        APPLIO_CONFIG_FILE=str(dest / "config.json"),
        APPLIO_LOGS_DIR=str(logs),
        APPLIO_OFFLINE="1",
        PYTHONPATH=str(source),
        OMP_NUM_THREADS="3",
        MKL_NUM_THREADS="3",
    )
    for start, name, cmd in [
        (
            "Rust225",
            "FromRust",
            [
                sys.executable,
                source / "rvc/train/train.py",
                "FromRust",
                "1",
                "6",
                "None",
                "None",
                "0",
                "2",
                "48000",
                "True",
                "True",
                "False",
                "False",
                "HiFi-GAN",
                "False",
            ],
        ),
        (
            "Python225",
            "FromPython",
            [
                exe,
                "train",
                "--model-name",
                "FromPython",
                "--total-epoch",
                "6",
                "--save-every-epoch",
                "1",
                "--save-only-latest",
                "--no-pretrained",
                "--batch-size",
                "2",
                "--sample-rate",
                "48000",
                "--precision",
                "bf16",
                "--gpu",
                "0",
                "--no-index",
            ],
        ),
    ]:
        target = logs / name
        target.mkdir()
        for file in (
            "filelist.txt",
            "model_info.json",
            "config.json",
            "G_2333333.pth",
            "D_2333333.pth",
        ):
            shutil.copyfile(logs / start / file, target / file)
        with (target / "train.log").open("w") as log:
            subprocess.run(
                cmd, env=env, cwd=dest, stdout=log, stderr=subprocess.STDOUT, check=True
            )
        for file in ("G_2333333.pth", "D_2333333.pth"):
            state = torch.load(target / file, weights_only=True, map_location="cpu")
            assert state["iteration"] == 6
            moments = state["optimizer"]["state"]
            steps = {int(t["step"]) for t in moments.values()}
            print(name, file, len(moments), steps, flush=True)
            assert steps == {192} and all(
                torch.isfinite(t["exp_avg"]).all()
                and torch.isfinite(t["exp_avg_sq"]).all()
                for t in moments.values()
            )
            del moments, state
        voice = target / f"{name}_6e_192s.pth"
        assert torch.load(voice, weights_only=True, map_location="cpu")["step"] == 192
        info = subprocess.check_output(
            [exe, "inspect-model", "--pth-path", voice, "--json"], env=env
        )
        assert json.loads(info)["result"]["epochs"] == "6"


if __name__ == "__main__":
    main()

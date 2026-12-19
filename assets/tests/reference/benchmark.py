"""Run a matched 48 kHz GPU benchmark against the upstream Python RVC worker.

Requires an existing 48 kHz train/hold split. Only writes to a new directory.
The cached Python control overrides cleanup in memory for that child only.
"""

import argparse
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import time

import numpy as np
import soundfile as sf
from librosa.filters import mel
from scipy.signal import stft

ROOT = Path(__file__).resolve().parents[3]
CACHED_WORKER = """
from rvc.infer.infer import VoiceConverter
from rvc.infer.worker import run_worker
VoiceConverter.cleanup_model = lambda self: None
run_worker()
"""


def prepare(split, dest):
    clips = dest / "clips"
    clips.mkdir()
    for path in sorted((split / "train").glob("*.flac")):
        if sf.info(path).duration < 2.4:
            continue
        x, sr = sf.read(path)
        assert sr == 48000 and x.ndim == 1
        center = len(x) // 2
        sf.write(
            clips / path.with_suffix(".wav").name,
            x[center - 57600 : center + 57600],
            sr,
            subtype="FLOAT",
        )
        if len(list(clips.glob("*.wav"))) == 64:
            break
    assert len(list(clips.glob("*.wav"))) == 64
    inputs = []
    for path in sorted((split / "hold").glob("*.flac"))[:5]:
        x, sr = sf.read(path)
        assert sr == 48000 and x.ndim == 1
        inputs.append(dest / path.with_suffix(".wav").name)
        sf.write(inputs[-1], x, sr, subtype="FLOAT")
    assert len(inputs) == 5
    return clips, inputs


def spectral_error(src, output):
    x, sr = sf.read(src)
    y, ysr = sf.read(output)
    assert sr == ysr == 48000 and abs(len(x) - len(y)) < 1600
    assert np.isfinite(y).all() and np.std(y) > 0.0001
    n = min(len(x), len(y))
    filters = mel(sr=48000, n_fft=2048, n_mels=100)

    def feature(wave):
        spectrum = abs(stft(wave[:n], fs=48000, nperseg=2048, noverlap=1568)[2])
        return np.log(np.maximum(1e-5, filters @ spectrum))

    return float(np.abs(feature(x) - feature(y)).mean())


def worker(cmd, env, dest, label, inputs, voice, original, index):
    start = time.perf_counter()
    with subprocess.Popen(
        cmd, cwd=dest, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
    ) as process:

        def receive(expected):
            for line in process.stdout:
                if not line.startswith("{"):
                    continue
                reply = json.loads(line)
                if reply["type"] == "error":
                    raise RuntimeError(reply)
                if reply["type"] == expected:
                    return
            raise RuntimeError(f"{label} exited unexpectedly")

        def render(model, src, tag, retrieve, pitch=0):
            out = dest / f"{tag}_{src.stem}.wav"
            msg = dict(
                command="infer",
                id=1,
                inputPath=str(src),
                outputPath=str(out),
                params=dict(
                    pthPath=str(model),
                    f0Method="rmvpe",
                    indexPath=str(index) if retrieve else "",
                    indexRate=0.3 if retrieve else 0.0,
                    protect=0.33,
                    volumeEnvelope=1.0,
                    pitch=pitch,
                    sid=0,
                    embedderModel="contentvec",
                    exportFormat="WAV",
                ),
            )
            t = time.perf_counter()
            process.stdin.write(json.dumps(msg) + "\n")
            process.stdin.flush()
            receive("done")
            elapsed = time.perf_counter() - t
            assert out.is_file() and sf.info(out).samplerate == 48000
            return elapsed, out

        receive("ready")
        render(voice, inputs[0], label, True)
        cold = time.perf_counter() - start
        # Start on a different file from the cold request. Measure reuse
        # of a single clip separately from the alternating-file workload.
        order = inputs[1:] + inputs[:1]
        times = [render(voice, src, label, True)[0] for src in order * 2]
        retune = [
            render(voice, inputs[0], f"{label}_retune", True, pitch)[0]
            for pitch in range(-5, 6)
        ]
        duration = sum(sf.info(src).duration for src in inputs) * 2
        metrics = {
            "cold": cold,
            "warm": times,
            "retune": retune,
            "retune_median": statistics.median(retune),
            "retune_seconds": sf.info(inputs[0]).duration,
            "median": statistics.median(times),
            "rtf": sum(times) / duration,
            "seconds": duration,
        }
        if label == "rust":
            for name, model in [("rust_model", voice), ("python_model", original)]:
                metrics[name] = [
                    spectral_error(src, render(model, src, name, False)[1])
                    for src in inputs
                ]
        process.stdin.close()
        process.wait(timeout=45)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "split", type=Path, help="Directory containing train/ and hold/ FLACs"
    )
    parser.add_argument("output", type=Path, help="New benchmark directory")
    args = parser.parse_args()
    source = Path(os.environ["APPLIO_PYTHON_SOURCE"]).resolve()
    exe = Path(os.environ.get("APPLIO_BIN", ROOT / "target/release/applio")).resolve()
    models = Path(os.environ.get("APPLIO_MODELS_DIR", ROOT / "models")).resolve()
    dest = args.output.resolve()
    dest.mkdir(parents=True)
    logs = dest / "logs"
    clips, inputs = prepare(args.split, dest)
    (dest / "rvc").mkdir()
    (dest / "rvc/models").symlink_to(models, target_is_directory=True)
    shutil.copytree(ROOT / "assets/fixtures/reference", logs / "reference")
    cfg = dest / "config.json"
    cfg.write_text('{"precision":"bf16","model_author":"Applio local benchmark"}')
    env = dict(
        os.environ,
        APPLIO_CONFIG_FILE=str(cfg),
        APPLIO_LOGS_DIR=str(logs),
        APPLIO_OFFLINE="1",
        APPLIO_MODELS_DIR=str(models),
        APPLIO_ROOT=str(ROOT),
        PYTHONPATH=str(source),
        OMP_NUM_THREADS="3",
        MKL_NUM_THREADS="3",
        OPENBLAS_NUM_THREADS="3",
    )
    result = {}

    def report(key, value):
        print(key, value, flush=True)
        result[key] = value
        (dest / "measurements.json").write_text(json.dumps(result, indent=2))

    def run(label, job, args):
        key = label + "_" + job
        prefix = [sys.executable] if label == "python" else [exe, "--device", "cuda"]
        with (dest / (key + ".log")).open("w") as stream:
            t = time.perf_counter()
            subprocess.run(
                [*prefix, *args],
                cwd=dest,
                env=env,
                stdout=stream,
                stderr=subprocess.STDOUT,
                check=True,
            )
            report(key, time.perf_counter() - t)

    legacy = source / "rvc/train"
    exp = logs / "Python225"
    native = logs / "Rust225"
    common = ["--model-name", "Rust225", "--sample-rate", "48000"]
    run(
        "rust",
        "prepare",
        [
            "preprocess",
            *common,
            "--dataset-path",
            clips,
            "--cpu-cores",
            "3",
            "--cut-preprocess",
            "Skip",
            "--normalization-mode",
            "none",
        ],
    )
    run(
        "python",
        "prepare",
        [
            legacy / "preprocess/preprocess.py",
            exp,
            clips,
            "48000",
            "3",
            "Skip",
            "False",
            "3",
            "0.3",
            "none",
        ],
    )
    run(
        "rust",
        "extract",
        ["extract", *common, "--cpu-cores", "3", "--gpu", "0", "--include-mutes", "0"],
    )
    run(
        "python",
        "extract",
        [
            legacy / "extract/extract.py",
            exp,
            "rmvpe",
            "3",
            "0",
            "48000",
            "contentvec",
            "",
            "0",
        ],
    )
    for directory in [exp, native]:
        assert len((directory / "filelist.txt").read_text().splitlines()) == 64
    run("rust", "index", ["index", "--model-name", "Rust225"])
    run("python", "index", [legacy / "process/extract_index.py", exp, "Auto"])
    # Both trainers now read identical features, F0 tracks and waveform slices.
    shutil.copyfile(exp / "filelist.txt", dest / "original-python-filelist.txt")
    shutil.copyfile(native / "filelist.txt", exp / "filelist.txt")
    run(
        "rust",
        "train",
        [
            "train",
            *common,
            "--gpu",
            "0",
            "--save-every-epoch",
            "5",
            "--total-epoch",
            "5",
            "--save-only-latest",
            "--precision",
            "bf16",
            "--batch-size",
            "2",
            "--no-index",
        ],
    )
    pre = models / "pretraineds/hifi-gan"
    run(
        "python",
        "train",
        [
            legacy / "train.py",
            "Python225",
            "5",
            "5",
            pre / "f0G48k.pth",
            pre / "f0D48k.pth",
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
    )
    voice = native / "Rust225_5e_160s.pth"
    original = exp / "Python225_5e_160s.pth"
    assert voice.is_file() and original.is_file()
    for label, cmd in [
        ("rust", [exe, "worker", "--device", "cuda"]),
        ("python", [sys.executable, source / "rvc/infer/worker.py"]),
        ("cached", [sys.executable, "-c", CACHED_WORKER]),
    ]:
        report(
            label,
            worker(
                cmd, env, dest, label, inputs, voice, original, native / "Rust225.index"
            ),
        )


if __name__ == "__main__":
    main()

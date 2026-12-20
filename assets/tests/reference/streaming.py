"""Compare identical audio blocks without devices. --gradio tests automatic sizing."""

import argparse
import base64
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import soundfile as sf

from benchmark import ROOT, spectral_error

RATE = 48000


def blocks(dest, size):
    files = sorted(
        p
        for p in dest.glob("*.wav")
        if not p.stem.startswith(("rust_", "python_", "cached_", "stream_"))
    )
    assert len(files) == 5, files
    audio = np.concatenate([sf.read(f, dtype="float32")[0] for f in files])
    return audio[: len(audio) // size * size].reshape(-1, size)


def run(dest, mode, index):
    source = Path(os.environ["APPLIO_PYTHON_SOURCE"]).resolve()
    sys.path[:0] = [str(ROOT), str(source)]
    os.environ.update(
        APPLIO_ROOT=str(ROOT),
        APPLIO_CONFIG_FILE=str(dest / "config.json"),
        APPLIO_LOGS_DIR=str(dest / "logs"),
        APPLIO_OFFLINE="1",
    )
    auto = mode.endswith("_auto")
    graphs = "graphs" in mode.split("_")
    if mode != "rust_auto":
        os.environ["APPLIO_ENABLE_CUDA_GRAPHS"] = str(int(graphs))
    model = dest / "logs/Rust225"
    settings = dict(
        block_frame=0 if auto else RATE // 10,
        cross_fade_overlap_size=0.05 if auto else 0.1,
        extra_convert_size=2.5 if auto else 0.5,
        silent_threshold=-90,
        model_path=str(model / "Rust225_5e_160s.pth"),
        f0_method="rmvpe",
        embedder_model="contentvec",
        index_path=str(model / "Rust225.index") if index else "",
    )
    params = dict(protect=0.33, index_rate=0.3 if index else 0.0)
    timings = []
    output = []
    if mode.startswith("python"):
        os.chdir(source)
        from rvc.realtime.core import VoiceChanger
        import torch

        if auto:
            # Always compare the same block size, including on slower GPUs.
            stats = json.loads((dest / f"stream_rust_auto_{index}.json").read_text())
            settings["block_frame"] = stats["block_frame"]
        chunks = blocks(dest, settings["block_frame"])
        vc = VoiceChanger(**settings, device="cuda:0")
        vc.warmup(**params)
        assert bool(vc.vc_model.pipeline._graph_cache) == graphs
        torch.manual_seed(230)
        for block in chunks:
            start = time.perf_counter()
            y, _ = vc.process_audio(block, **params)
            timings.append((time.perf_counter() - start) * 1000)
            output.append(y.copy())
    else:
        os.environ.setdefault("APPLIO_BIN", str(ROOT / "target/release/applio"))
        from frontend.applio_engine import call, Worker

        if graphs:
            assert call("system-info")["result"]["cuda_graphs"], (
                "Build with CUDA headers first"
            )
        with Worker("realtime-worker", "--device", "cuda", "--seed", "230") as worker:
            ready = worker.request("open", params={**settings, **params})
            chunks = blocks(dest, ready["block_frame"])
            worker.request("reset", seed=230)
            for block in chunks:
                response = worker.request(
                    "block",
                    audio=base64.b64encode(block.astype("<f4").tobytes()).decode(),
                )
                timings.append(response["latency_ms"])
                output.append(
                    np.frombuffer(base64.b64decode(response["audio"]), dtype="<f4")
                )
    data = np.stack(output)
    assert data.shape == chunks.shape and np.isfinite(data).all() and data.std() > 1e-4
    path = dest / f"stream_{mode}_{index}"
    sf.write(path.with_suffix(".wav"), data.flatten(), 48000, subtype="FLOAT")
    stats = dict(
        block_frame=chunks.shape[1],
        blocks=len(chunks),
        mean_ms=float(np.mean(timings)),
        p50_ms=float(np.median(timings)),
        p95_ms=float(np.percentile(timings, 95)),
        over_budget=int(np.sum(np.array(timings) > 1000 * chunks.shape[1] / RATE)),
        rms=float(np.mean(data**2) ** 0.5),
    )
    path.with_suffix(".json").write_text(json.dumps(stats))
    print(mode, index, stats, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", type=Path)
    parser.add_argument("--mode")
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--graphs", action="store_true")
    parser.add_argument(
        "--gradio",
        action="store_true",
        help="Use Gradio context, crossfade and automatic chunk size",
    )
    args = parser.parse_args()
    dest = args.benchmark.resolve()
    if args.mode:
        run(dest, args.mode, args.index)
    else:
        modes = ["rust_auto", "python_auto"] if args.gradio else ["python", "rust"]
        if args.graphs:
            modes += (
                ["python_graphs_auto"]
                if args.gradio
                else ["python_graphs", "rust_graphs"]
            )
        for index in (0, 1):
            for mode in modes:
                subprocess.run(
                    [
                        sys.executable,
                        __file__,
                        str(dest),
                        "--mode",
                        mode,
                        "--index",
                        str(index),
                    ],
                    check=True,
                )
            reference_mode = "python"
            if args.gradio:
                reference_mode = "python_graphs_auto" if args.graphs else "python_auto"
            reference = dest / f"stream_{reference_mode}_{index}.wav"
            for mode in modes:
                if mode == reference_mode:
                    continue
                path = dest / f"stream_{mode}_{index}.wav"
                error = spectral_error(reference, path)
                print("log-mel MAE vs", reference_mode, index, mode, error, flush=True)
                assert error < 0.02

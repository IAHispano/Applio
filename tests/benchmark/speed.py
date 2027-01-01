"""Standardized Speed, Streaming Latency & VRAM Benchmark (modeled after lars76/pitch-benchmark/speed.py).

Measures for each model over N warmup + R timed rounds (default 5 rounds):
  - Offline E2E speed: audio_duration / median_time (× realtime, median ± MAD)
  - Live 80 ms streaming chunk latency (p50 / p95 / max ms per 80 ms audio chunk)
  - Peak GPU VRAM allocated (MB)
  - Parameter count (M) & FP16 size (MB)
  - Optional pinned single-core CPU mode (`--device cpu --threads 1`)

Usage:
  python -m tests.benchmark.speed --config tests/benchmark/configs/hsvc_v2_showdown.json
  python -m tests.benchmark.speed --synthetic --device cpu --threads 1
"""

import argparse
import json
import os
import sys
import time
from typing import Dict, List

import numpy as np
import torch

sys.path.insert(0, os.getcwd())
from tests.benchmark.corpora import BENCH_SR, make_log_sweep_stress
from tests.benchmark.runners import build_runner


def benchmark_speed(
    models_cfg: List[dict],
    results_dir: str,
    device: str = "cuda",
    rounds: int = 5,
    duration_sec: float = 10.0,
    chunk_ms: int = 80,
    threads: int = 0,
):
    if threads > 0:
        torch.set_num_threads(threads)
        os.environ["OMP_NUM_THREADS"] = str(threads)
        os.environ["MKL_NUM_THREADS"] = str(threads)

    os.makedirs(results_dir, exist_ok=True)
    probe_wav = make_log_sweep_stress(duration_sec, 90.0, 4000.0, BENCH_SR)
    ref_wav = make_log_sweep_stress(4.0, 140.0, 300.0, BENCH_SR)

    all_speed: Dict[str, dict] = {}
    out_p = os.path.join(results_dir, "speed.json")
    if os.path.exists(out_p):
        try:
            all_speed = json.load(open(out_p, encoding="utf-8"))
        except Exception:
            all_speed = {}

    for mcfg in models_cfg:
        mname = mcfg["name"]
        print(
            f"\n=== [Speed] Model={mname} | device={device} | rounds={rounds} | probe={duration_sec:.0f}s ===",
            flush=True,
        )
        runner = build_runner(mcfg, device=device)
        runner.setup()
        meta = runner.metadata()
        t0_spk = (mcfg.get("targets") or [mcfg.get("speaker_id", 0)])[0]

        if device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        # Warmup round
        _ = runner.convert(
            probe_wav, BENCH_SR, target_speaker=t0_spk, target_ref_wav=ref_wav
        )
        if device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.synchronize()

        times = []
        for _ in range(rounds):
            if device.startswith("cuda") and torch.cuda.is_available():
                torch.cuda.synchronize()
            ts = time.perf_counter()
            _ = runner.convert(
                probe_wav, BENCH_SR, target_speaker=t0_spk, target_ref_wav=ref_wav
            )
            if device.startswith("cuda") and torch.cuda.is_available():
                torch.cuda.synchronize()
            times.append(time.perf_counter() - ts)

        rt_vals = [duration_sec / max(t, 1e-6) for t in times]
        rt_med = float(np.median(rt_vals))
        rt_mad = float(np.median(np.abs(np.array(rt_vals) - rt_med)))

        # Optional 80 ms streaming latency benchmark
        st_p50 = st_p95 = st_max = None
        st_res = runner.convert_streaming(
            probe_wav[: BENCH_SR * 4],
            BENCH_SR,
            target_speaker=t0_spk,
            target_ref_wav=ref_wav,
            chunk_ms=chunk_ms,
        )
        if st_res and st_res.get("chunk_ms_list"):
            arr = np.asarray(
                st_res["chunk_ms_list"][1:] or st_res["chunk_ms_list"], dtype=np.float64
            )
            st_p50 = round(float(np.percentile(arr, 50)), 2)
            st_p95 = round(float(np.percentile(arr, 95)), 2)
            st_max = round(float(np.max(arr)), 2)

        peak_vram_mb = (
            round(torch.cuda.max_memory_allocated() / (1024**2), 1)
            if device.startswith("cuda") and torch.cuda.is_available()
            else 0.0
        )

        row = {
            "model": mname,
            "device": device,
            "threads": threads,
            "params_m": None if np.isnan(meta["params_m"]) else meta["params_m"],
            "fp16_mb": None if np.isnan(meta["fp16_mb"]) else meta["fp16_mb"],
            "offline_x_rt_median": round(rt_med, 2),
            "offline_x_rt_mad": round(rt_mad, 2),
            "stream_chunk_ms": chunk_ms,
            "stream_p50_ms": st_p50,
            "stream_p95_ms": st_p95,
            "stream_max_ms": st_max,
            "peak_vram_mb": peak_vram_mb,
        }
        all_speed[mname] = row
        print(
            f"  [Speed] {mname}: {rt_med:.1f} ± {rt_mad:.1f}x RT | "
            f"stream({chunk_ms}ms) p50={st_p50}ms p95={st_p95}ms | "
            f"VRAM={peak_vram_mb:.0f}MB | params={row['params_m']}M",
            flush=True,
        )
        runner.teardown()

    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(all_speed, f, indent=2)
    print(f"\n[Speed] Saved -> {out_p}", flush=True)


def main():
    parser = argparse.ArgumentParser(
        description="Speed & Realtime Latency Benchmark for Applio VC models"
    )
    parser.add_argument("--config", type=str, default="")
    parser.add_argument("--results-dir", type=str, default="tests/benchmark/results")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--duration", type=float, default=10.0)
    parser.add_argument("--chunk-ms", type=int, default=80)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--synthetic", action="store_true")
    args = parser.parse_args()

    if args.synthetic:
        models_cfg = [
            {"name": "Passthrough (Ref)", "kind": "passthru"},
            {
                "name": "MildNoise-Baseline",
                "kind": "degraded_baseline",
                "noise_level": 0.015,
            },
            {
                "name": "HeavyNoise-Baseline",
                "kind": "degraded_baseline",
                "noise_level": 0.08,
            },
        ]
    else:
        with open(args.config, encoding="utf-8") as f:
            models_cfg = json.load(f)["models"]

    benchmark_speed(
        models_cfg=models_cfg,
        results_dir=args.results_dir,
        device=args.device,
        rounds=args.rounds,
        duration_sec=args.duration,
        chunk_ms=args.chunk_ms,
        threads=args.threads,
    )


if __name__ == "__main__":
    main()

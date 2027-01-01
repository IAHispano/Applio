"""Main Voice Conversion Benchmark Runner (modeled after lars76/pitch-benchmark/run.py).

Features:
  - Evaluates any list of models defined in a JSON config across standardized unseen corpora
    and clean + degraded acoustic conditions
  - Also executes acoustic stress tests (pure digital silence floor + 20Hz-20kHz log sweep)
  - 100% resumable: saves per-clip metrics incrementally to `results/<model_name>.jsonl`
    and skips already-evaluated (clip_id, condition, target) entries on restart

Usage:
  python -m tests.benchmark.run --config tests/benchmark/configs/hsvc_v2_showdown.json
  python -m tests.benchmark.run --synthetic --device cpu   # Fast CPU self-test
"""

import argparse
import json
import os
import sys
import time
from typing import Dict, List, Optional

import numpy as np
import soundfile as sf

sys.path.insert(0, os.getcwd())
from tests.benchmark.corpora import (
    ALL_CONDITIONS,
    BENCH_SR,
    BenchmarkClip,
    apply_condition,
    load_audio_48k,
    load_unseen_corpora_from_manifest,
    make_log_sweep_stress,
    make_silence_stress,
    make_synthetic_benchmark_suite,
)
from tests.benchmark.metrics import (
    MetricEvaluator,
    comb_200hz_prominence_db,
    hf_bandwidth_ratio_db,
    silence_floor_dbfs,
)
from tests.benchmark.runners import build_runner


def load_done_keys(jsonl_path: str) -> set:
    done = set()
    if not os.path.exists(jsonl_path):
        return done
    with open(jsonl_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
                done.add((r["clip_id"], r["condition"], r.get("target_speaker", "")))
            except Exception:
                pass
    return done


def run_benchmark(
    models_cfg: List[dict],
    clips: List[BenchmarkClip],
    conditions: List[str],
    results_dir: str,
    device: str = "cuda",
    target_refs: Optional[Dict[str, str]] = None,
    enable_contentvec: bool = True,
    enable_rmvpe: bool = True,
    enable_wavlm_sv: bool = True,
    save_audio_dir: Optional[str] = None,
):
    os.makedirs(results_dir, exist_ok=True)
    target_refs = target_refs or {}
    loaded_refs: Dict[str, np.ndarray] = {
        k: load_audio_48k(p, BENCH_SR)
        for k, p in target_refs.items()
        if os.path.exists(p)
    }

    evaluator = MetricEvaluator(
        device=device,
        enable_contentvec=enable_contentvec,
        enable_rmvpe=enable_rmvpe,
        enable_wavlm_sv=enable_wavlm_sv,
    )

    # Pre-cache clean source audio in memory (small benchmark set: ~50-100 clips)
    clean_cache: Dict[str, np.ndarray] = {}
    for c in clips:
        clean_cache[c.clip_id] = load_audio_48k(c.path, BENCH_SR)

    sil_wav = make_silence_stress(2.0, BENCH_SR)
    sweep_wav = make_log_sweep_stress(3.0, 80.0, 16000.0, BENCH_SR)

    for mcfg in models_cfg:
        mname = mcfg["name"]
        safe_name = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in mname)
        jsonl_p = os.path.join(results_dir, f"{safe_name}.jsonl")
        stress_p = os.path.join(results_dir, f"{safe_name}.stress.json")
        done_keys = load_done_keys(jsonl_p)

        targets = mcfg.get("targets") or [mcfg.get("speaker_id", "default")]
        pitch_shift = float(mcfg.get("pitch_shift", 0.0))

        total_jobs = len(clips) * len(conditions) * len(targets)
        pending = [
            (c, cond, tgt)
            for c in clips
            for cond in conditions
            for tgt in targets
            if (c.clip_id, cond, str(tgt)) not in done_keys
        ]
        print(
            f"\n=== [Benchmark] Model={mname} | pending={len(pending)}/{total_jobs} | device={device} ===",
            flush=True,
        )

        runner = build_runner(mcfg, device=device)
        runner.setup()
        meta = runner.metadata()

        # 1. Acoustic stress tests (silence floor + 200 Hz comb sweep)
        if not os.path.exists(stress_p):
            t0 = targets[0]
            ref_w0 = loaded_refs.get(str(t0))
            sil_out = runner.convert(
                sil_wav,
                BENCH_SR,
                target_speaker=t0,
                target_ref_wav=ref_w0,
                pitch_shift=0.0,
            )
            sweep_out = runner.convert(
                sweep_wav,
                BENCH_SR,
                target_speaker=t0,
                target_ref_wav=ref_w0,
                pitch_shift=0.0,
            )
            stress_res = {
                "model": mname,
                "metadata": meta,
                "silence_floor_dbfs": round(silence_floor_dbfs(sil_out), 2),
                "sweep_comb_200hz_db": round(
                    comb_200hz_prominence_db(sweep_out, BENCH_SR), 3
                ),
                "sweep_hf_ratio_db": round(
                    hf_bandwidth_ratio_db(sweep_out, BENCH_SR), 2
                ),
            }
            with open(stress_p, "w", encoding="utf-8") as f:
                json.dump(stress_res, f, indent=2)
            print(
                f"  [Stress] silence={stress_res['silence_floor_dbfs']:.1f} dBFS | "
                f"comb_200Hz={stress_res['sweep_comb_200hz_db']:.2f} dB | "
                f"hf_ratio={stress_res['sweep_hf_ratio_db']:.1f} dB",
                flush=True,
            )

        # 2. Main corpus × condition × target matrix
        t_start = time.time()
        with open(jsonl_p, "a", encoding="utf-8") as f_out:
            for idx, (clip, cond, tgt) in enumerate(pending, 1):
                clean_src = clean_cache[clip.clip_id]
                deg_src = apply_condition(
                    clean_src, cond, clip_id=clip.clip_id, sr=BENCH_SR
                )
                ref_w = loaded_refs.get(str(tgt))

                t_c0 = time.perf_counter()
                out_wav = runner.convert(
                    deg_src,
                    sr=BENCH_SR,
                    target_speaker=tgt,
                    target_ref_wav=ref_w,
                    pitch_shift=pitch_shift,
                )
                elapsed_s = time.perf_counter() - t_c0

                if save_audio_dir and cond == "clean":
                    adir = os.path.join(save_audio_dir, safe_name, clip.corpus)
                    os.makedirs(adir, exist_ok=True)
                    sf.write(
                        os.path.join(adir, f"{clip.clip_id}_{tgt}.flac"),
                        out_wav,
                        BENCH_SR,
                        format="FLAC",
                        subtype="PCM_16",
                    )

                scores = evaluator.evaluate_pair(
                    clean_src_wav=clean_src,
                    out_wav=out_wav,
                    target_ref_wav=ref_w,
                    target_cache_key=str(tgt) if ref_w is not None else None,
                    pitch_shift_semitones=pitch_shift,
                    sr=BENCH_SR,
                )
                rec = {
                    "model": mname,
                    "clip_id": clip.clip_id,
                    "corpus": clip.corpus,
                    "source_speaker": clip.speaker,
                    "target_speaker": str(tgt),
                    "condition": cond,
                    "duration_s": round(len(clean_src) / float(BENCH_SR), 3),
                    "infer_s": round(elapsed_s, 4),
                    "rtf": round(
                        elapsed_s / max(len(clean_src) / float(BENCH_SR), 1e-3), 5
                    ),
                    **{
                        k: (
                            None
                            if isinstance(v, float) and np.isnan(v)
                            else round(float(v), 5)
                        )
                        for k, v in scores.items()
                    },
                }
                f_out.write(json.dumps(rec) + "\n")
                f_out.flush()

                if idx % 20 == 0 or idx == len(pending):
                    el = time.time() - t_start
                    print(
                        f"  [{mname}] {idx}/{len(pending)} done ({el:.1f}s) | "
                        f"last={clip.corpus}/{cond} vc_score={rec.get('vc_score')} cv={rec.get('contentvec_sim')} f1={rec.get('pitch_f1_50c')}",
                        flush=True,
                    )

        runner.teardown()


def main():
    parser = argparse.ArgumentParser(
        description="Run the Applio / HSVC Voice Conversion Benchmark Suite"
    )
    parser.add_argument(
        "--config", type=str, default="", help="Path to benchmark JSON config"
    )
    parser.add_argument("--results-dir", type=str, default="tests/benchmark/results")
    parser.add_argument(
        "--manifest", type=str, default="logs/pretrain_v2/manifest.json"
    )
    parser.add_argument("--clips-per-corpus", type=int, default=6)
    parser.add_argument(
        "--conditions",
        type=str,
        default="clean,noisy_snr15,reverb_room,mic_bandlimit,quiet_m12db",
    )
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--save-audio-dir", type=str, default="")
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Run fast self-contained CPU synthetic smoke benchmark",
    )
    parser.add_argument("--no-contentvec", action="store_true")
    parser.add_argument("--no-rmvpe", action="store_true")
    parser.add_argument("--no-wavlm-sv", action="store_true")
    args = parser.parse_args()

    conditions = [c.strip() for c in args.conditions.split(",") if c.strip()]
    for c in conditions:
        if c not in ALL_CONDITIONS:
            raise ValueError(f"Unknown condition '{c}'. Valid: {ALL_CONDITIONS}")

    if args.synthetic:
        synth_dir = os.path.join(args.results_dir, "_synth_audio")
        clips, target_refs = make_synthetic_benchmark_suite(
            synth_dir, clips_per_corpus=3
        )
        models_cfg = [
            {
                "name": "Passthrough (Ref)",
                "kind": "passthru",
                "targets": ["synth_tgt_0"],
            },
            {
                "name": "MildNoise-Baseline",
                "kind": "degraded_baseline",
                "noise_level": 0.015,
                "targets": ["synth_tgt_0"],
            },
            {
                "name": "HeavyNoise-Baseline",
                "kind": "degraded_baseline",
                "noise_level": 0.08,
                "targets": ["synth_tgt_0"],
            },
        ]
        run_benchmark(
            models_cfg=models_cfg,
            clips=clips,
            conditions=conditions,
            results_dir=args.results_dir,
            device=args.device,
            target_refs=target_refs,
            enable_contentvec=not args.no_contentvec,
            enable_rmvpe=not args.no_rmvpe,
            enable_wavlm_sv=not args.no_wavlm_sv,
        )
        return

    if not args.config or not os.path.exists(args.config):
        raise FileNotFoundError(
            f"Provide --config <path.json> or --synthetic (missing: {args.config})"
        )

    with open(args.config, encoding="utf-8") as f:
        cfg = json.load(f)

    manifest_path = cfg.get("manifest", args.manifest)
    clips_per_corpus = int(cfg.get("clips_per_corpus", args.clips_per_corpus))
    corpora = cfg.get("corpora")
    conditions = cfg.get("conditions", conditions)
    target_refs = cfg.get("target_refs", {})
    models_cfg = cfg["models"]

    clips = load_unseen_corpora_from_manifest(
        manifest_path=manifest_path,
        clips_per_corpus=clips_per_corpus,
        corpora=corpora,
    )
    print(
        f"[Benchmark] Loaded {len(clips)} unseen benchmark clips across {len({c.corpus for c in clips})} corpora.",
        flush=True,
    )

    run_benchmark(
        models_cfg=models_cfg,
        clips=clips,
        conditions=conditions,
        results_dir=args.results_dir,
        device=args.device,
        target_refs=target_refs,
        enable_contentvec=not args.no_contentvec,
        enable_rmvpe=not args.no_rmvpe,
        enable_wavlm_sv=not args.no_wavlm_sv,
        save_audio_dir=args.save_audio_dir or None,
    )


if __name__ == "__main__":
    main()

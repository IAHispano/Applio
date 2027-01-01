"""CPU-only end-to-end unit & smoke tests for tests/benchmark/ (zero GPU required)."""

import os
import sys
import tempfile

sys.path.insert(0, os.getcwd())
import numpy as np

from tests.benchmark.corpora import (
    ALL_CONDITIONS,
    BENCH_SR,
    apply_condition,
    make_log_sweep_stress,
    make_silence_stress,
    make_synthetic_benchmark_suite,
)
from tests.benchmark.metrics import (
    comb_200hz_prominence_db,
    composite_vc_score,
    pitch_f1_and_cents,
    rms_dynamics_corr,
    silence_floor_dbfs,
)
from tests.benchmark.report import generate_report
from tests.benchmark.run import run_benchmark
from tests.benchmark.speed import benchmark_speed
from tests.benchmark.stats import bootstrap_ci, pairwise_significance


def test_degradations_and_stress_signals():
    sweep = make_log_sweep_stress(2.0, 100.0, 12000.0, BENCH_SR)
    assert len(sweep) == 2 * BENCH_SR
    for cond in ALL_CONDITIONS:
        out = apply_condition(sweep, cond, clip_id="test_clip_01", sr=BENCH_SR)
        assert out.shape == sweep.shape
        assert np.isfinite(out).all()
    # Deterministic check
    a = apply_condition(sweep, "noisy_snr15", clip_id="same_id", sr=BENCH_SR)
    b = apply_condition(sweep, "noisy_snr15", clip_id="same_id", sr=BENCH_SR)
    assert np.allclose(a, b, atol=1e-7)

    sil = make_silence_stress(1.0, BENCH_SR)
    assert silence_floor_dbfs(sil) < -200.0
    assert comb_200hz_prominence_db(sweep, BENCH_SR) < 3.0


def test_metrics_and_stats():
    f0_ref = np.array([0.0, 0.0, 200.0, 220.0, 240.0, 260.0, 0.0], dtype=np.float32)
    f0_ok = np.array([0.0, 0.0, 201.0, 221.0, 239.0, 261.0, 0.0], dtype=np.float32)
    res = pitch_f1_and_cents(f0_ref, f0_ok, pitch_shift_semitones=0.0)
    assert res["pitch_f1_50c"] == 1.0
    assert res["f0_cents_med"] < 15.0

    # Octave shift check (+12 semitones)
    res_oct = pitch_f1_and_cents(f0_ref, f0_ref * 2.0, pitch_shift_semitones=12.0)
    assert res_oct["pitch_f1_50c"] == 1.0

    mean, lo, hi = bootstrap_ci(
        [80.0, 82.0, 84.0, 86.0, 88.0], n_resamples=300, seed=42
    )
    assert lo <= mean <= hi

    # Pairwise significance with clear winner vs loser
    scores = {
        "Winner": {f"k{i}": 90.0 + (i % 3) for i in range(20)},
        "Loser": {f"k{i}": 70.0 + (i % 3) for i in range(20)},
    }
    sig = pairwise_significance(scores, alpha=0.05)
    assert sig["Winner"]["beats"] == 1 and sig["Winner"]["loses"] == 0
    assert sig["Loser"]["loses"] == 1 and sig["Loser"]["beats"] == 0

    sc = composite_vc_score(
        {
            "contentvec_sim": 0.95,
            "pitch_f1_50c": 0.96,
            "rms_corr": 0.98,
            "sv_target": 0.85,
        }
    )
    assert 80.0 < sc < 95.0


def test_full_end_to_end_synthetic_cpu():
    with tempfile.TemporaryDirectory() as td:
        clips, target_refs = make_synthetic_benchmark_suite(
            os.path.join(td, "audio"), clips_per_corpus=4
        )
        res_dir = os.path.join(td, "results")
        models_cfg = [
            {
                "name": "Passthrough (Ref)",
                "kind": "passthru",
                "targets": ["synth_tgt_0"],
            },
            {
                "name": "MildNoise",
                "kind": "degraded_baseline",
                "noise_level": 0.015,
                "targets": ["synth_tgt_0"],
            },
            {
                "name": "HeavyNoise",
                "kind": "degraded_baseline",
                "noise_level": 0.12,
                "targets": ["synth_tgt_0"],
            },
        ]
        run_benchmark(
            models_cfg=models_cfg,
            clips=clips,
            conditions=["clean", "noisy_snr15", "quiet_m12db"],
            results_dir=res_dir,
            device="cpu",
            target_refs=target_refs,
            enable_contentvec=False,
            enable_rmvpe=False,
            enable_wavlm_sv=False,
        )
        benchmark_speed(
            models_cfg=models_cfg,
            results_dir=res_dir,
            device="cpu",
            rounds=2,
            duration_sec=2.0,
            threads=1,
        )
        md_path = os.path.join(td, "BENCHMARK.md")
        md = generate_report(res_dir, md_path)
        assert os.path.exists(md_path)
        assert "Main Leaderboard" in md
        assert "Passthrough (Ref)" in md
        assert "HeavyNoise" in md
        assert "Silence Floor (dBFS)" in md
        # Passthrough must rank above HeavyNoise
        assert md.index("| **1** | **Passthrough (Ref)**") < md.index("**HeavyNoise**")
        print("ALL BENCHMARK SUITE CPU TESTS PASSED!")


if __name__ == "__main__":
    test_degradations_and_stress_signals()
    test_metrics_and_stats()
    test_full_end_to_end_synthetic_cpu()

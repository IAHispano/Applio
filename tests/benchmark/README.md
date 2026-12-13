# Applio / HSVC Voice-to-Voice Conversion Benchmark Suite

Reproducible, statistically rigorous benchmark framework for evaluating Voice Conversion (VC) and Singing Voice Conversion (SVC) models — modeled after [`lars76/pitch-benchmark`](https://github.com/lars76/pitch-benchmark).

## What It Benchmarks

### 1. Multi-Corpus Unseen Evaluation (9 Disjoint Corpora + Acoustic Stress)
All test clips come from **strictly disjoint unseen holdout speakers** (zero training overlap):
- `unseen_vctk`: English multi-accent studio speech
- `unseen_ears_speech`: Anechoic expressive & neutral speech
- `unseen_ears_whisper`: Pure whispering (tests aperiodic / breath synthesis)
- `unseen_ears_shout`: Yelling / shouting (tests high-energy dynamics & clipping resilience)
- `unseen_spanish`: Latin American Spanish speech
- `unseen_uk`: UK & Ireland regional dialects
- `unseen_gtsinger`: Multilingual singing (`EN`, `ES`, `JA`)
- `unseen_m4singer`: Mandarin lyrical singing
- `unseen_vocalset`: Singing vocal techniques (vibrato, falsetto, belt, trill, breathy)
- **Acoustic Stress Probes**: Pure digital silence (`2.0s` → `Silence Floor dBFS`) and `80 Hz – 16 kHz` logarithmic sweep (`200 Hz STFT Comb Prominence dB` + `8–20 kHz HF Bandwidth Retention`).

### 2. Clean + Degraded Recording Conditions
Every clip is evaluated deterministically across **5 acoustic conditions**:
- `clean`: Original 48 kHz studio audio
- `noisy_snr15`: Additive 1/f pink noise at `+15 dB` SNR
- `reverb_room`: Synthetic room impulse response (`RT60 ≈ 0.35s`)
- `mic_bandlimit`: Consumer headset/microphone bandpass (`250 Hz – 7.5 kHz`)
- `quiet_m12db`: `-12 dB` input attenuation (tests whisper & silence-gate stability)

### 3. Objective Metrics & Statistical Rigor
- **Phonetic Preservation (`CV Phonetic ↑`)**: Active-frame masked ContentVec cosine similarity against the clean source.
- **Pitch Accuracy (`Pitch F1@50c ↑`, `F0 Cents ↓`)**: Exact `lars76/pitch-benchmark` F1 score within a 50-cent threshold + median absolute cents error on mutually voiced 10 ms frames.
- **Dynamics Preservation (`RMS Corr ↑`)**: 10 ms Log-RMS Pearson correlation.
- **Speaker Conversion (`SV Target ↑`, `SV Shift ↑`)**: Independent pretrained 7,000-speaker `microsoft/wavlm-base-plus-sv` cosine similarity to real target speaker reference audio vs source audio (`SV Shift = SV_target − SV_source`).
- **Composite VC Score (`0–100 ↑`)**: Weighted summary (`35%` Phonetics, `25%` Pitch F1@50c, `15%` Dynamics, `25%` Speaker Conversion).
- **Confidence Intervals & Significance**: Seeded non-parametric **bootstrap 95% CIs** (`1,000` resamples) and pairwise two-sided **Wilcoxon signed-rank tests with Holm-Bonferroni correction** (`α = 0.05`) reporting `Beats ↑ / Loses ↓ / Undet.`.
- **Speed & Realtime Latency (`speed.py`)**: Median ± MAD offline `×RT` across 5 timed rounds, live `80 ms` streaming chunk latency (`p50 / p95 / max ms`), peak GPU VRAM, and parameter / FP16 size.

---

## Quick Start

### 1. Fast CPU Self-Test (No GPU or Checkpoints Needed)
```bash
python -m tests.benchmark.run --synthetic --device cpu --no-contentvec --no-rmvpe --no-wavlm-sv --results-dir /tmp/hsvc_bench_smoke
python -m tests.benchmark.speed --synthetic --device cpu --threads 1 --results-dir /tmp/hsvc_bench_smoke
python -m tests.benchmark.report --results-dir /tmp/hsvc_bench_smoke --output /tmp/hsvc_bench_smoke/BENCHMARK.md
```

### 2. Full GPU Showdown (`HSVC-Base-48k v3` vs `v2` vs `v1`)
```bash
python -m tests.benchmark.run --config tests/benchmark/configs/hsvc_v3_1_showdown.json --results-dir tests/benchmark/results/hsvc_v3_1_showdown
python -m tests.benchmark.speed --config tests/benchmark/configs/hsvc_v3_1_showdown.json --results-dir tests/benchmark/results/hsvc_v3_1_showdown
python -m tests.benchmark.report --results-dir tests/benchmark/results/hsvc_v3_1_showdown --output tests/benchmark/BENCHMARK_V3_1.md
```

### 3. Adding Any New Voice Conversion Model
Register an entry in a JSON config (`kind`: `"hsvc"`, `"rvc"`, `"passthru"`, or add a 15-line `VCModelRunner` subclass in `tests/benchmark/runners.py`), then re-run `run.py`, `speed.py`, and `report.py`. Previous models' `.jsonl` results are cached automatically and skipped on re-runs.

## Checking voicing gaps

Render the same source twice in Applio with pitch shift, autotune and automatic pitch adjustment off. Keep the checkpoint, index, speaker and other settings fixed. The standalone HSVC runner uses a separate inference path.

- To isolate pitch extraction, use `--no-hsvc-auto-gain --no-hsvc-clarity` for both renders. Select `rmvpe` for one run and `auto` for the other.
- To isolate articulation, use the same pitch extractor and `--no-hsvc-auto-gain` for both renders. Compare `--hsvc-clarity` with `--no-hsvc-clarity`. Include short consonant releases, sustained notes, breaths and pauses.

Install the optional Praat binding in the benchmark environment and compare the aligned files.

```bash
python -m pip install praat-parselmouth
python -m tests.benchmark.continuity source.flac rmvpe.wav auto.wav
```

Praat estimates pitch independently from the audio at 10 ms intervals, using a 70–950 Hz range. The script trims the files to the same whole-frame duration before analysis. It rejects duration differences over 20 ms. Align the starts yourself if a converter added latency.

An interior frame has voiced source frames for 30 ms on either side. The JSON reports how many such frames lose voicing, the longest gap, and each gap's start and exclusive end in milliseconds. Review extra voiced frames and large pitch errors alongside the missing frames. A pitch tracker can confuse harmonics or overlapping voices. Listen to flagged regions at matched loudness and repeat the comparison across noise seeds.

The `onsets` section checks entries after at least 30 ms without detected pitch, followed by at least 60 ms of continuous source voicing. Both lists give **source timestamps** in milliseconds.

- `late_or_missing_ms` flags entries where the render lacks two consecutive voiced frames starting within the first 30 ms.
- `voiced_through_gap_ms` flags entries where the render stays voiced from 30 ms before the source onset through its first frame.

Use the timestamps to find moments for listening. A brief resonance can register as pitch, and a timely vowel can still have a weak consonant.

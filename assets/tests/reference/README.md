# Performance and model compatibility

The table combines local measurements on Linux with an RTX 3060 Ti, PyTorch 2.11.0+cu130 and the Rust release build. Both trainers used the same 64 clips of 2.4 seconds each from speaker p225, the same extracted features, and a pretrained 48 kHz HiFi-GAN. Each ran five BF16 epochs with batch size two (160 steps). Timings for the first four stages include process startup. Downloads were disabled.

| Task | Rust | Python at `f6d1a02` |
| --- | ---: | ---: |
| Preprocessing | 0.28 s | 1.03 s |
| Pitch and feature extraction | 2.11 s | 10.30 s |
| Index generation | 0.63 s | 0.96 s |
| Training and checkpoint save | 28.11 s | 43.82 s |
| First conversion including worker startup | 0.932 s | 5.112 s |
| Median subsequent conversion, alternating clips | 120 ms | 944 ms |
| Median pitch edit, same 2.05 s clip | 45 ms | 825 ms |
| Realtime without CUDA graphs, median / p95 per 100 ms block | 19.1 / 20.5 ms | 32.1 / 34.7 ms |
| Realtime with CUDA graphs, median / p95 per 100 ms block | 14.6 / 14.9 ms | 17.4 / 17.6 ms |
| Gradio settings with CUDA graphs, median / p95 per 50 ms block | 18.0 / 18.4 ms | 20.6 / 20.8 ms |

**Training.** Rust at `6ea5235` took 38.43 s on this workload. The trainer batches real and generated audio in each discriminator pass and uses LibTorch’s fused AdamW kernel on NVIDIA GPUs. Set `APPLIO_DISABLE_FUSED_ADAMW=1` to use the portable optimizer for comparison.

**File conversion.** The Rust worker processed 29.7× real time. Python reached 3.9× with its usual cleanup and 21.1× with models kept in memory. All three converted the same five held-out clips twice after warmup (37.42 seconds of input) using the Rust voice, RMVPE, ContentVec and 0.3 retrieval. Consecutive requests used different clips.

**Preprocessing short clips.** Sharing the resampling table across four workers reduced median time from 615 ms at `df50cce` to 469 ms (24% less). All 256 output WAV files were byte-identical. This separate test repeated the first second of five p225 recordings to make 256 mono 44.1 kHz PCM16 files. Each release build ran `preprocess --sample-rate 40000 --cpu-cores 4 --cut-preprocess skip` once to warm up, then five times including process startup. A dataset already at the target rate skips this resampling step.

**Pitch edits.** A separate test changed the same clip from −5 to +5 semitones in 11 requests. Median latency was 45 ms for Rust and 115 ms for Python with cached models. The Rust worker keeps the last unsplit clip’s untuned pitch and features for up to 30 seconds of audio. It compares processed samples, clears the cache on model changes and skips reuse for CREPE and hybrids containing CREPE. Retrieval and synthesis run on every edit.

**Synthesis optimization.** In a separate comparison against `6ea5235`, both executables used the same voice, index and seed. Across three worker launches per build, median latency fell from 126.5 to 102.0 ms over 30 alternating-file requests and from 90.6 to 44.8 ms over 33 pitch edits. File throughput rose from 27.9× to 33.4× real time. HiFi-GAN and MRF now skip synthesis near the outer edges of discarded padding while retaining the context required for audible samples. Noise and pitch phase still use the full input.

**Realtime.** Timings cover processing after warmup with retrieval enabled. They exclude transport and audio devices. The 100 ms tests used 187 blocks, 100 ms crossfade and 500 ms history. Median time fell by 30% from 20.74 ms with the previous Rust defaults (`83ec46c`) to 14.56 ms with the new defaults. With graphs enabled on both Rust builds, the reduction was 8% from 15.89 ms. No block exceeded 100 ms across the eight runs with retrieval and graphs switched on and off.

**Gradio settings.** With 2.5 seconds of history and a 50 ms crossfade, automatic sizing chose 50 ms. Python used the same block size. Rust met all 748 processing deadlines across the runs with and without retrieval. These are worker measurements with voice activity detection off. A separate replay with detection enabled and retrieval off met all 748 deadlines across the 10 ms and 30 ms detector settings.

**Realtime pitch.** The original Python worker applies limits in Hz to values in mel. Rust now converts the limits to mel as training and file conversion do. With Gradio settings, mean absolute log-mel error against the original graph-enabled Python worker was 0.0285–0.0287. The test reports this difference separately and checks the 0.02 limit twice. It compares default Rust with Python adjusted only at the two pitch limits, then compares Rust using `APPLIO_LEGACY_PITCH_BINS=1` with unmodified Python. Both comparisons stayed below 0.008 with and without retrieval.

With autotune at full strength, a two-second 219 Hz harmonic signal produced median pitches of 109.9, 219.9 and 439.6 Hz at −12, 0 and +12 semitones. We measured the converted audio with Praat after discarding the first 600 ms. The previous worker ignored manual shifts while autotune was active. The legacy setting restores only the pitch bins.

**Compatibility.** Both engines loaded each other's exported voices. Each trainer resumed the other's generator and discriminator from step 160 and reached step 192 with finite AdamW moments. On these clips, all 15,424 pitch labels and 7,616 ContentVec vectors matched. Continuous pitch differed by at most 0.0011 Hz. Across 12 seeded same-checkpoint comparisons, the waveform RMS difference stayed below 0.000082 on a ±1 scale. This is a short compatibility test. Independently trained weights differ, and a listening test after a full training run is still needed. The Linux ROCm 7.2 build loaded successfully and matched the CPU build byte for byte on a seeded CPU fallback conversion. AMD GPU execution still needs hardware testing.

## Gradio response times

Gradio keeps a separate Rust worker for model and device queries so a batch conversion can continue while you browse voices. It checks file size and modification time before reusing display metadata for up to 16 voices. Browser audio travels between Python and Rust as float32 samples. Older workers automatically use the existing Base64 protocol.

| Warm operation | Rust at `9e1e6b2` median / p95 | Rust at `df50cce` median / p95 |
| --- | ---: | ---: |
| Switch between two voices in Gradio | 237.141 / 239.171 ms | 1.677 / 1.922 ms |
| Read the same model's information | 234.355 / 236.641 ms | 0.032 / 0.040 ms |
| Local WebSocket round trip, 50 ms audio | 0.434 / 0.527 ms | 0.391 / 0.467 ms |
| Local WebSocket round trip, 250 ms audio | 0.836 / 0.976 ms | 0.437 / 0.484 ms |

This local test measured 20 calls per metadata operation and 500 blocks per audio size after warmup. Voice switching runs the Gradio selection callback, including speaker and index updates. Model information measures the Python callback directly. The WebSocket test uses FastAPI's test client in pass-through mode and checks every returned byte. These timings exclude network, browser rendering, audio hardware and neural voice conversion.

## Reproduce the comparison

Run the [source installer](../../../README.md#install-from-source) and execute these commands from the repository root. Then use a separate Python environment with the [original Applio dependencies](https://github.com/IAHispano/Applio/tree/f6d1a022940899db60174b05acac7970300cfdee). Set `APPLIO_PYTHON_SOURCE` to that checkout and make its `rvc/models` point to the same populated model directory as this checkout. The tests use CUDA device 0, ContentVec, RMVPE, FCPE, SWIFT and the 48 kHz HiFi-GAN pretrained pair. Supply at least 64 mono 48 kHz FLACs of 2.4 seconds or longer in `train/` and five held-out FLACs in `hold/` and use a new output directory for each run. Allow space for both sets of checkpoints and the two resumed runs.

```sh
export APPLIO_PYTHON_SOURCE=/path/to/python-applio
python assets/tests/reference/benchmark.py /path/to/p225 .work/trial
python assets/tests/reference/quality.py .work/trial
python assets/tests/reference/streaming.py .work/trial --graphs
python assets/tests/reference/streaming.py .work/trial --gradio --graphs
python assets/tests/reference/bridge.py .work/trial
python assets/tests/reference/resume.py .work/trial
```

Omit `--graphs` if `cli system-info` reports `cuda_graphs: false`. The Gradio comparison uses the Rust defaults and passes the selected chunk size to Python.

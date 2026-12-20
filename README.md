<h1 align="center">
  <a href="https://applio.org" target="_blank"><img src="https://github.com/IAHispano/Applio/assets/133521603/78e975d8-b07f-47ba-ab23-5a31592f322a" alt="Applio"></a>
</h1>

<p align="center">
    <img alt="Contributors" src="https://img.shields.io/github/contributors/iahispano/applio?style=for-the-badge&color=FFFFFF" />
    <img alt="Release" src="https://img.shields.io/github/release/iahispano/applio?style=for-the-badge&color=FFFFFF" />
    <img alt="Stars" src="https://img.shields.io/github/stars/iahispano/applio?style=for-the-badge&color=FFFFFF" />
    <img alt="Fork" src="https://img.shields.io/github/forks/iahispano/applio?style=for-the-badge&color=FFFFFF" />
    <img alt="Issues" src="https://img.shields.io/github/issues/iahispano/applio?style=for-the-badge&color=FFFFFF" />
</p>

<p align="center">A simple, high-quality voice conversion tool, focused on ease of use and performance.</p>

<p align="center">
  <a href="https://applio.org" target="_blank">🌐 Website</a>
  •
  <a href="https://docs.applio.org" target="_blank">📚 Documentation</a>
  •
  <a href="https://discord.gg/wY7gmqTyEV" target="_blank">☎️ Discord</a>
</p>

<p align="center">
  <a href="https://github.com/IAHispano/Applio-Plugins" target="_blank">🛒 Plugins</a>
  •
  <a href="https://huggingface.co/IAHispano/Applio/tree/main/Compiled" target="_blank">📦 Stable releases</a>
  •
  <a href="https://applio.org/playground" target="_blank">🎮 Playground</a>
  •
  <a href="https://colab.research.google.com/github/iahispano/applio/blob/exp/rust/assets/Applio.ipynb" target="_blank">🔎 Google Colab (UI)</a>
  •
  <a href="https://colab.research.google.com/github/iahispano/applio/blob/exp/rust/assets/Applio_NoUI.ipynb" target="_blank">🔎 Google Colab (No UI)</a>
</p>

## Rust preview

This branch runs voice conversion, training and realtime audio in Rust. Gradio talks to the same executable as the CLI. The engine links to LibTorch from the PyTorch wheel and uses ONNX Runtime for ONNX models and SWIFT. Models download on first use.

### Install from source

Use Rust 1.92 or newer, a C++ toolchain, FFmpeg and [uv](https://docs.astral.sh/uv/). Linux builds need pkg-config and Fontconfig headers, plus ALSA headers for local audio devices. For Debian or Ubuntu, install them with `sudo apt install build-essential pkg-config libfontconfig1-dev libasound2-dev ffmpeg`. On Windows use the MSVC Rust toolchain and Visual Studio C++ Build Tools. The Windows installer manages Miniconda and uv.

| Task | Linux or macOS | Windows |
| --- | --- | --- |
| Install Gradio and the engine | `./run-applio.sh install` | `run-applio.bat install` |
| Install just the engine and CLI | `./run-applio.sh install --cli` | `run-applio.bat install --cli` |
| Open Gradio | `./run-applio.sh run` | `run-applio.bat run` |
| Check detected devices | `./run-applio.sh cli system-info` | `run-applio.bat cli system-info` |
| Show CLI options | `./run-applio.sh cli --help` | `run-applio.bat cli --help` |
| Open TensorBoard after a full install | `./run-applio.sh tensorboard` | `run-applio.bat tensorboard` |

For a CPU-only machine without local audio devices, run `UV_TORCH_BACKEND=cpu APPLIO_HEADLESS=1 ./run-applio.sh install --cli`. This still supports file conversion, training and streaming audio over pipes. A fresh Linux CPU environment installed 15 Python packages for the CLI and 68 with Gradio. The PyTorch runtime accounts for much of the installation size. Run the full installer later to add the UI.

**AMD GPUs on Linux.** For [PyTorch 2.11 with ROCm 7.2](https://pytorch.org/get-started/previous-versions/#v2110), run `UV_TORCH_BACKEND=rocm7.2 ./run-applio.sh install`. Add `--cli` to skip Gradio. The Linux installer and notebooks select this wheel automatically when `/dev/kfd` is readable and writable and `nvidia-smi -L` fails. Set the backend explicitly on mixed systems.

Check `./run-applio.sh cli system-info`. A ROCm runtime reports `"rocm": true`. Check that `gpus` also lists your device. An empty list means no GPU is visible. Use `--device rocm:0` for inference or `--gpu 0` for training. Existing `cuda:0` options still work because [PyTorch shares its device API with HIP](https://docs.pytorch.org/docs/stable/notes/hip.html). Native models run through LibTorch. ROCm uses the portable AdamW implementation and skips NVIDIA graph capture and cuDNN packing. ONNX models and SWIFT use the CPU provider on this setup.

Keep existing voices and indexes together under `logs/<voice>/`. The engine stores shared predictors, embedders and pretrained weights in `models/`. Set `APPLIO_OFFLINE=1` to require local assets. Terminal progress updates in place, while `--json` keeps stdout machine-readable. Set `APPLIO_PROGRESS=never` for plain summaries or `always` for bars in a captured terminal.

Gradio and the engine use the same settings file. Set `APPLIO_CONFIG_FILE` to choose a file or `APPLIO_CONFIG_DIR` to choose a directory. The default for Gradio is `assets/config.json`. Rebuild the engine when updating the UI so the CLI includes `download-pretrained`. The command accepts `--generator URL` and `--discriminator URL` and checks that every requested checkpoint loads before replacing existing files in `models/pretraineds/custom/`.

Batch conversion keeps the usual `voice_output.wav` name for unique inputs. If a folder contains both `voice.wav` and `voice.flac`, the WAV outputs are `voice.wav_output.wav` and `voice.flac_output.wav`. When input and output share a folder, reruns skip matching outputs.

### Realtime latency

In Gradio, open **Advanced Settings → Buffer & Latency** and set **Chunk Size (ms)** to **0** for automatic sizing. New configurations use this by default. Existing configurations keep their saved setting. The CLI accepts `--automatic-block-size`.

At startup the engine measures warmed conversions and selects a fixed chunk between 50 and 1000 ms, allowing for crossfade and processing headroom. The status shows the selected size. If audio breaks up, try a larger manual chunk. Device buffers and network delay add to processing time.

Supported Linux NVIDIA source builds enable CUDA graph replay and overlap RMVPE with ContentVec. If graph capture fails, the affected stage falls back to regular inference. Set `APPLIO_DISABLE_CUDA_GRAPHS=1` or `APPLIO_DISABLE_CUDA_STREAMS=1` to disable each optimization independently. CPU, MPS and ROCm skip both.

### Python client and notebooks

To build the headless platform wheel locally, activate the installed environment, then run the following commands. Install the wheel in a compatible environment with the same PyTorch version and backend.

```sh
uv pip install 'setuptools>=77.0.3' wheel
uv build --wheel --no-build-isolation
uv pip install --no-deps dist/applio_engine-*.whl
applio system-info
```

```python
from applio_engine import call

print(call("system-info")["result"])
```

The [Gradio notebook](assets/Applio.ipynb) and [CLI notebook](assets/Applio_NoUI.ipynb) accept an engine wheel or build one from this branch. Their installer has been tested locally. Hosted Colab validation is pending.

## Performance and compatibility

The table reports one local run on Linux with an RTX 3060 Ti, PyTorch 2.11.0+cu130 and the Rust release build. Both trainers used the same 64 clips of 2.4 seconds each from speaker p225, the same extracted features, and a pretrained 48 kHz HiFi-GAN. Each ran five BF16 epochs with batch size two (160 steps). Timings for the first four stages include process startup. Downloads were disabled.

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

**Training.** The previous Rust build (`6ea5235`) took 38.43 s on this workload. The new trainer batches real and generated audio in each discriminator pass and uses LibTorch’s fused AdamW kernel on NVIDIA GPUs. Set `APPLIO_DISABLE_FUSED_ADAMW=1` to use the portable optimizer for comparison.

**File conversion.** The Rust worker processed 29.7× real time. Python reached 3.9× with its usual cleanup and 21.1× with models kept in memory. All three converted the same five held-out clips twice after warmup (37.42 seconds of input) using the Rust voice, RMVPE, ContentVec and 0.3 retrieval. Consecutive requests used different clips.

**Preprocessing short clips.** Sharing the resampling table across four workers reduced median time from 615 ms at `df50cce` to 469 ms (24% less). All 256 output WAV files were byte-identical. This separate test repeated the first second of five p225 recordings to make 256 mono 44.1 kHz PCM16 files. Each release build ran `preprocess --sample-rate 40000 --cpu-cores 4 --cut-preprocess skip` once to warm up, then five times including process startup. A dataset already at the target rate skips this resampling step.

**Pitch edits.** A separate test changed the same clip from −5 to +5 semitones in 11 requests. Median latency was 45 ms for Rust and 115 ms for Python with cached models. The Rust worker keeps the last unsplit clip’s untuned pitch and features for up to 30 seconds of audio. It compares processed samples, clears the cache on model changes and skips reuse for CREPE and hybrids containing CREPE. Retrieval and synthesis run on every edit.

**Compared with the previous Rust build.** In a separate comparison against `6ea5235`, both executables used the same voice, index and seed. Across three worker launches per build, median latency fell from 126.5 to 102.0 ms over 30 alternating-file requests and from 90.6 to 44.8 ms over 33 pitch edits. File throughput rose from 27.9× to 33.4× real time. HiFi-GAN and MRF now skip synthesis near the outer edges of discarded padding while retaining the context required for audible samples. Noise and pitch phase still use the full input.

**Realtime.** Timings cover processing after warmup with retrieval enabled. They exclude transport and audio devices. The 100 ms tests used 187 blocks, 100 ms crossfade and 500 ms history. Median time fell by 30% from 20.74 ms with the previous Rust defaults (`83ec46c`) to 14.56 ms with the new defaults. With graphs enabled on both Rust builds, the reduction was 8% from 15.89 ms. No block exceeded 100 ms across the eight runs with retrieval and graphs switched on and off.

**Gradio settings.** With 2.5 seconds of history and a 50 ms crossfade, automatic sizing chose 50 ms. Python used the same block size. Rust met all 748 processing deadlines across the runs with and without retrieval. Mean absolute log-mel error against graph-enabled Python stayed below 0.008 in both runs. These are worker measurements with voice activity detection off.

**Compatibility.** Both engines loaded each other's exported voices. Each trainer resumed the other's generator and discriminator from step 160 and reached step 192 with finite AdamW moments. On these clips, all 15,424 pitch labels and 7,616 ContentVec vectors matched. Continuous pitch differed by at most 0.0011 Hz. Across 12 seeded same-checkpoint comparisons, the waveform RMS difference stayed below 0.000082 on a ±1 scale. This is a short compatibility test. Independently trained weights differ, and a listening test after a full training run is still needed. The Linux ROCm 7.2 build loaded successfully and matched the CPU build byte for byte on a seeded CPU fallback conversion. AMD GPU execution still needs hardware testing.

### Gradio response times

Gradio keeps a separate Rust worker for model and device queries so a batch conversion can continue while you browse voices. It checks file size and modification time before reusing display metadata for up to 16 voices. Browser audio travels between Python and Rust as float32 samples. Older workers automatically use the existing Base64 protocol.

| Warm operation | Rust at `9e1e6b2` median / p95 | Updated bridge median / p95 |
| --- | ---: | ---: |
| Switch between two voices in Gradio | 237.141 / 239.171 ms | 1.677 / 1.922 ms |
| Read the same model's information | 234.355 / 236.641 ms | 0.032 / 0.040 ms |
| Local WebSocket round trip, 50 ms audio | 0.434 / 0.527 ms | 0.391 / 0.467 ms |
| Local WebSocket round trip, 250 ms audio | 0.836 / 0.976 ms | 0.437 / 0.484 ms |

This local test measured 20 calls per metadata operation and 500 blocks per audio size after warmup. Voice switching runs the Gradio selection callback, including speaker and index updates. Model information measures the Python callback directly. The WebSocket test uses FastAPI's test client in pass-through mode and checks every returned byte. These timings exclude network, browser rendering, audio hardware and neural voice conversion.

### Reproduce the comparison

Build the release executable first. Then use a separate Python environment with the [original Applio dependencies](https://github.com/IAHispano/Applio/tree/f6d1a022940899db60174b05acac7970300cfdee). Set `APPLIO_PYTHON_SOURCE` to that checkout and make its `rvc/models` point to the same populated model directory as this checkout. The tests use CUDA device 0, ContentVec, RMVPE, FCPE, SWIFT and the 48 kHz HiFi-GAN pretrained pair. Supply at least 64 mono 48 kHz FLACs of 2.4 seconds or longer in `train/` and five held-out FLACs in `hold/` and use a new output directory for each run. Allow space for both sets of checkpoints and the two resumed runs.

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

## Terms of Use and Commercial Usage

Using Applio responsibly is essential.

- Users must respect copyrights, intellectual property, and privacy rights.
- Applio is intended for lawful and ethical purposes, including personal, academic, and investigative projects.
- Commercial usage is permitted, provided users adhere to legal and ethical guidelines, secure appropriate rights and permissions, and comply with the [MIT license](./LICENSE).

The source code and model weights in this repository are licensed under the permissive [MIT license](./LICENSE), allowing modification, redistribution, and commercial use.

However, if you choose to use this official version of Applio (as provided in this repository, without significant modification), you must also comply with our [Terms of Use](./TERMS_OF_USE.md). These terms apply to our integrations, configurations, and default project behavior, and are intended to ensure responsible and ethical use without limiting their use in any way.

For commercial use, we recommend contacting us at [support@applio.org](mailto:support@applio.org) to ensure your usage aligns with ethical standards. All audio generated with Applio must comply with applicable copyright laws. If you find Applio helpful, consider supporting its development [through a donation](https://ko-fi.com/iahispano) or [on Patreon](https://www.patreon.com/iahispano).

By using the official version of Applio, you accept full responsibility for complying with both the MIT license and our Terms of Use. Applio and its contributors are not liable for misuse. For full legal details, see the [Terms of Use](./TERMS_OF_USE.md).

## References

Applio is made possible thanks to these projects and their references:

- [gradio-screen-recorder](https://huggingface.co/spaces/gstaff/gradio-screen-recorder) by gstaff
- [rvc-cli](https://github.com/blaisewf/rvc-cli) by blaisewf

### Contributors

<a href="https://github.com/IAHispano/Applio/graphs/contributors" target="_blank">
  <img src="https://contrib.rocks/image?repo=IAHispano/Applio" />
</a>

<h1 align="center">
  <a href="https://applio.org"><img src="https://github.com/IAHispano/Applio/assets/133521603/78e975d8-b07f-47ba-ab23-5a31592f322a" alt="Applio"></a>
</h1>

<p align="center">
  Convert recordings, change your voice in real time, and train your own voice models.
</p>

<p align="center">
  <a href="https://applio.org">Website</a> ·
  <a href="https://docs.applio.org">Documentation</a> ·
  <a href="https://applio.org/playground">Playground</a> ·
  <a href="https://github.com/IAHispano/Applio-Plugins">Plugins</a> ·
  <a href="https://discord.gg/wY7gmqTyEV">Discord</a>
</p>

## Get started

Applio uses the same Rust engine for the Gradio interface, command line, and Python client. You can use existing RVC voices or train a model from your own recordings.

| How you want to work | Where to start |
| --- | --- |
| Run a packaged desktop build | [Download Applio](https://huggingface.co/IAHispano/Applio/tree/main/Compiled) |
| Use Google Colab | [Open Gradio](https://colab.research.google.com/github/IAHispano/Applio/blob/main/assets/Applio.ipynb) · [Run without the UI](https://colab.research.google.com/github/IAHispano/Applio/blob/main/assets/Applio_NoUI.ipynb) |
| Use Kaggle | [Open the notebook](assets/Applio_Kaggle.ipynb) |
| Run locally or integrate Applio into a project | [Install from source](#install-from-source) · [CLI and Python](#cli-and-python) |

### Convert your first recording

1. Open **Models** to download a voice, or put a `.pth` file and its optional `.index` together in `logs/<voice>/`.
2. Open **Convert Audio**, select the voice, and upload a recording.
3. Select **Convert** and listen to the result. Applio downloads any missing pitch and feature models on first use.

For live audio, open **Realtime** and choose your microphone and output device. Under **Buffer & Latency**, leave **Chunk Size (ms)** at `0` to let Applio measure your hardware and choose a size. If you hear dropouts, try a larger value.

To train a voice, open **Training**, name the model, and select your recordings. Run **Preprocess Dataset**, **Extract Features**, and **Start Training** in order. Select **Generate Index** to create a retrieval index. Applio saves checkpoints and exported voices under `logs/<voice>/`.

**Stop and resume training.** Select **Stop Training** or press **Ctrl+C** in the CLI. Wait for the save confirmation before closing Applio. After the current batch finishes, Applio saves both training checkpoints and optimizer state, even between scheduled saves. Stopping before the first update leaves existing checkpoints unchanged.

To resume at the next batch, use the same model, dataset, batch size, device count and seed. Leave **Fresh Training** off and select **Start Training** again. In the CLI, repeat the training command without `--cleanup`. Older Python versions can load the weights but restart the interrupted epoch.

## Install from source

Clone the repository and run the commands below from the `Applio` directory.

```sh
git clone https://github.com/IAHispano/Applio.git
cd Applio
```

Install [Rust](https://rustup.rs/) 1.92 or newer, a C++ toolchain, and FFmpeg. On **Windows**, use the MSVC Rust toolchain and Visual Studio C++ Build Tools. The Windows installer sets up Miniconda and uv. On **Linux and macOS**, install [uv](https://docs.astral.sh/uv/) first.

On Debian or Ubuntu, install the compiler and system libraries with `sudo apt install build-essential pkg-config libfontconfig1-dev libasound2-dev ffmpeg`.

| Task | Linux and macOS | Windows (Command Prompt) |
| --- | --- | --- |
| Install or update | `./run-applio.sh install` | `run-applio.bat install` |
| Start Gradio | `./run-applio.sh run` | `run-applio.bat run` |
| Install only the CLI and engine | `./run-applio.sh install --cli` | `run-applio.bat install --cli` |
| Check detected devices | `./run-applio.sh cli system-info` | `run-applio.bat cli system-info` |
| Start TensorBoard after a full install | `./run-applio.sh tensorboard` | `run-applio.bat tensorboard` |

After pulling updates, rerun the installer to keep Gradio and the engine in sync.

For a **compiled Windows installation**, close Applio and run `run-updater.bat`. If your installation predates the native updater, extract `ApplioUpdater.zip` from the [latest release](https://github.com/IAHispano/Applio/releases/latest) into the Applio folder first. Use `run-updater.bat --check` to check availability or `run-updater.bat --rollback` to restore the previous code and settings. Rollback leaves Python packages at their installed versions.

### Hardware and storage

- **NVIDIA** — The installer selects a PyTorch runtime automatically. Use `cli system-info` to check the selected device and CUDA graph support.
- **AMD on Linux** — Use `UV_TORCH_BACKEND=rocm7.2 ./run-applio.sh install` to select ROCm explicitly. Check that `system-info` reports `"rocm": true` and lists your GPU under `gpus`. Select it with `--device rocm:0` for inference or `--gpu 0` for training. ONNX models and SWIFT use the CPU on this setup.
- **CPU-only Linux server** — Run `UV_TORCH_BACKEND=cpu APPLIO_HEADLESS=1 ./run-applio.sh install --cli` to omit local audio devices and the ALSA build dependency. File conversion, training, and streaming over pipes remain available.

| Environment variable | Purpose |
| --- | --- |
| `APPLIO_LOGS_DIR` | Store voices, indexes, and training runs outside `logs/`. |
| `APPLIO_MODELS_DIR` | Store shared models and pretrained weights outside `models/`. |
| `APPLIO_CONFIG_FILE` | Choose a settings file for both Gradio and the CLI. Gradio defaults to `assets/config.json`. |
| `APPLIO_OFFLINE=1` | Require local model files. Download the models you need before going offline. |
| `APPLIO_LEGACY_PITCH_BINS=1` | Restore the original Python realtime pitch mapping. By default, realtime uses the same pitch bins as training and file conversion. |
| `APPLIO_PROGRESS=never` | Replace terminal progress bars with plain summaries. Use `always` to show bars in captured output. |

## CLI and Python

Replace the example paths with your own files. On Windows, use `run-applio.bat cli` in place of `./run-applio.sh cli`.

```sh
./run-applio.sh cli infer --pth-path logs/voice/voice.pth --input-path input.wav --output-path output.wav
./run-applio.sh cli batch-infer --pth-path logs/voice/voice.pth --input-folder recordings --output-folder converted
./run-applio.sh cli --help
```

Use `--index-path logs/voice/voice.index` to enable retrieval. Batch conversion skips existing outputs. Add `--json` for machine-readable results on stdout and progress on stderr.

<details>
<summary>Package a standalone Linux CPU CLI</summary>

On the build machine, activate a separate environment with the CPU-only versions of the packages in `requirements-engine.txt`. Run `bash assets/scripts/package-cli.sh` from the repository root. The archive in `dist/` includes the headless engine, validation fixtures, LibTorch and ONNX Runtime.

Extract the archive on a compatible Linux system with Bash, Fontconfig and FFmpeg. Run `./applio-cli/applio system-info`. No Python interpreter, virtual environment or Gradio installation is needed on that machine. Use the regular installation for GPU acceleration, local audio devices and TensorBoard.

</details>

<details>
<summary>Build and install the Python client</summary>

Activate the environment created by the installer. The wheel includes the headless CLI and links against the PyTorch runtime used to build it. Install it in an environment with the same PyTorch version and backend.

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

The notebooks accept a matching Linux wheel or build one from source.

</details>

## Performance and compatibility

These measurements used an RTX 3060 Ti on Linux with PyTorch 2.11.0 and CUDA 13.0. Training used the same 64 clips for five epochs. Realtime timings measure processing after warmup and exclude audio device and network latency.

| Workload | Rust engine | Python engine |
| --- | ---: | ---: |
| Pitch and feature extraction | 2.11 s | 10.30 s |
| Training and checkpoint save | 28.11 s | 43.82 s |
| First file conversion, including startup | 0.93 s | 5.11 s |
| Subsequent conversions, median | 120 ms | 944 ms |
| Realtime processing per 50 ms block with CUDA graphs, median | 18.0 ms | 20.6 ms |

Both engines loaded each other’s exported voices and resumed each other’s training checkpoints in the comparison. See the [benchmark results, quality checks, and reproduction steps](assets/tests/reference/README.md) for the full setup, including Python runs with models kept in memory.

## Responsible use and license

Use recordings and voices you own or have permission to use. Respect privacy, copyright, and applicable laws. Commercial use requires the appropriate rights and permissions. Review the [MIT license](LICENSE) and [Terms of Use](TERMS_OF_USE.md) for the official distribution. For commercial inquiries, contact [support@applio.org](mailto:support@applio.org).

## Community

Thanks to the [Applio contributors](https://github.com/IAHispano/Applio/graphs/contributors), [gradio-screen-recorder](https://huggingface.co/spaces/gstaff/gradio-screen-recorder) by gstaff, and [rvc-cli](https://github.com/blaisewf/rvc-cli) by blaisewf. You can support development on [Ko-fi](https://ko-fi.com/iahispano) or [Patreon](https://www.patreon.com/iahispano).

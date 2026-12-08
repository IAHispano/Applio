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
  <a href="https://huggingface.co/IAHispano/Applio/tree/main/Compiled" target="_blank">📦 Compiled</a>
  •
  <a href="https://applio.org/playground" target="_blank">🎮 Playground</a>
  •
  <a href="https://colab.research.google.com/github/iahispano/applio/blob/main/assets/Applio.ipynb" target="_blank">🔎 Google Colab (UI)</a>
  •
  <a href="https://colab.research.google.com/github/iahispano/applio/blob/main/assets/Applio_NoUI.ipynb" target="_blank">🔎 Google Colab (No UI)</a>
</p>

> [!NOTE]  
> Applio will no longer receive frequent updates. Going forward, development will focus mainly on security patches, dependency updates, and occasional feature improvements. This is because the project is already stable and mature with limited room for further improvements.

## Introduction

Applio is a powerful voice conversion tool focused on simplicity, quality, and performance. Whether you're an artist, developer, or researcher, Applio offers a straightforward platform for high-quality voice transformations. Its flexible design allows for customization through plugins and configurations, catering to a wide range of projects.

## Terms of Use and Commercial Usage

Using Applio responsibly is essential.

- Users must respect copyrights, intellectual property, and privacy rights.
- Applio is intended for lawful and ethical purposes, including personal, academic, and investigative projects.
- Commercial usage is permitted, provided users adhere to legal and ethical guidelines, secure appropriate rights and permissions, and comply with the [MIT license](./LICENSE).

The source code and model weights in this repository are licensed under the permissive [MIT license](./LICENSE), allowing modification, redistribution, and commercial use.

However, if you choose to use this official version of Applio (as provided in this repository, without significant modification), you must also comply with our [Terms of Use](./TERMS_OF_USE.md). These terms apply to our integrations, configurations, and default project behavior, and are intended to ensure responsible and ethical use without limiting their use in any way.

For commercial use, we recommend contacting us at [support@applio.org](mailto:support@applio.org) to ensure your usage aligns with ethical standards. All audio generated with Applio must comply with applicable copyright laws. If you find Applio helpful, consider supporting its development [through a donation](https://ko-fi.com/iahispano) or [on Patreon](https://www.patreon.com/iahispano).

By using the official version of Applio, you accept full responsibility for complying with both the MIT license and our Terms of Use. Applio and its contributors are not liable for misuse. For full legal details, see the [Terms of Use](./TERMS_OF_USE.md).

## Getting Started

### 1. Installation

Run the installation script based on your operating system:

- **Windows:** Double-click `run-applio.bat` and choose **Install**.
- **Linux/macOS:** Run `./run-applio.sh install`.

### 2. Running Applio

Start Applio using:

- **Windows:** Double-click `run-applio.bat` and press Enter.
- **Linux/macOS:** Run `./run-applio.sh` (or `./run-applio.sh run`).

The same launcher also offers **Tensorboard** (and **Update** on Windows).
Docker and Make files live in `docker/` (`docker compose -f docker/docker-compose.yaml up`).

This launches the Gradio interface in your default browser.

For compiled Windows releases, close Applio and run `run-updater.bat` to install
the latest release while preserving models, logs, audio, presets and settings.
Older builds can add the updater once by extracting `ApplioUpdater.zip` from
the GitHub release assets into their existing folder.

### 3. Optional: TensorBoard Monitoring

To monitor training or visualize data:

- **Windows:** Run `run-applio.bat` and choose **Tensorboard**.
- **Linux/macOS:** Run `./run-applio.sh tensorboard`.

For more detailed instructions, visit the [documentation](https://docs.applio.org).

## Text-to-Speech

On the **TTS** tab, choose a speech engine.

| Speech engine | Input model | Output |
| --- | --- | --- |
| **Native HSVC** | HSTTS base or compatible HSTTS checkpoint | Local 48 kHz WAV rendered by HSVC |
| **Edge TTS + HSVC** | Edge voice and an HSVC voice checkpoint | Edge speech converted with HSVC |
| **Edge TTS + RVC** | Edge voice and an RVC voice checkpoint | Edge speech converted with RVC |

In **Native HSVC**, choose **Default Voices**, then choose the language and a
built-in speaker. To use your own voice, choose **Custom Model** and select
your V3 fine-tuned `.pth` under **Voice Model**. Choose a speaker if the
checkpoint has several. The index is used by the conversion routes.

Leave **HSTTS Checkpoint** empty to use the official nine-language
[HSTTS V3 Base](https://huggingface.co/IAHispano/HSTTS-Base-48k_v3_31M).
Applio downloads and verifies it on first generation and caches it under
`~/.cache/hsvc/tts/` (or `$HSVC_CACHE_DIR/tts/`). The first use of a built-in
voice also fetches the paired HSVC checkpoint. Native synthesis runs offline
once the checkpoints are cached. To use a different HSTTS checkpoint, select
a local HSTTS `.pth` or the official English/Spanish preview ZIP.

Language coverage depends on the selected HSTTS checkpoint. The Edge routes
use the selected Edge voice and require an internet connection.

```bash
python core.py tts --tts-mode hsvc-native \
  --hstts-language es --tts-text "Hola. ¿Escuchaste ese ruido?" --output-tts-path saludo.wav
```

To synthesize with a fine-tune from the CLI, also pass `--hstts-decoder path/to/voice.pth`.

For an Edge route, pass `--tts-mode edge-hsvc` or `--tts-mode edge-rvc`,
`--tts-voice`, `--pth-path`, and `--output-rvc-path` along with the text and
`--output-tts-path`. The latter stores the Edge source audio.

## References

Applio is made possible thanks to these projects and their references:

- [gradio-screen-recorder](https://huggingface.co/spaces/gstaff/gradio-screen-recorder) by gstaff
- [rvc-cli](https://github.com/blaisewf/rvc-cli) by blaisewf

### Contributors

<a href="https://github.com/IAHispano/Applio/graphs/contributors" target="_blank">
  <img src="https://contrib.rocks/image?repo=IAHispano/Applio" />
</a>

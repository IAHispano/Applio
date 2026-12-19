#!/usr/bin/env bash
# Build the native CLI in the same environment that provides LibTorch.
set -euo pipefail
cd "$(dirname "$0")/../.."

require_tool() {
    if ! command -v "$1" >/dev/null 2>&1; then
        printf 'Missing %s. %s\n' "$1" "$2" >&2
        exit 1
    fi
}

requirements=requirements.txt
case "${1:-}" in
    --cli) requirements=requirements-engine.txt ;;
    "") ;;
    *) echo "Usage: ./run-applio.sh install [--cli]" >&2; exit 2 ;;
esac
require_tool cargo "Install stable Rust 1.92 or newer from https://rustup.rs/"
require_tool c++ "Install your system's C++ compiler and standard library headers."
require_tool ffmpeg "Install FFmpeg using your system package manager."
require_tool uv "Install uv from https://docs.astral.sh/uv/"
build_flags=()
if [[ "${APPLIO_HEADLESS:-0}" == 1 ]]; then
    build_flags+=(--no-default-features)
fi
if [[ "$(uname -s)" == Linux ]]; then
    require_tool pkg-config "Install pkg-config and development headers for Fontconfig."
    pkg-config --exists fontconfig || {
        echo 'Install the Fontconfig development package (libfontconfig1-dev on Debian).' >&2
        exit 1
    }
    if [[ "${APPLIO_HEADLESS:-0}" != 1 ]] && ! pkg-config --exists alsa; then
        echo 'Install ALSA headers (libasound2-dev on Debian) or set APPLIO_HEADLESS=1.' >&2
        exit 1
    fi
fi

if [[ ! -x .venv/bin/python ]]; then
    uv venv --python 3.12 .venv
fi
source .venv/bin/activate
export UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-300}"
source assets/scripts/torch.sh
torch_version() {
    python -c 'from importlib.metadata import version; print(version("torch"))' 2>/dev/null || true
}
previous=$(torch_version)
applio_install_runtime "$requirements" auto
if [[ -n "$previous" && "$previous" != "$(torch_version)" ]]; then
    # torch-sys records the accelerator libraries during its build.
    cargo clean --release -p torch-sys
fi
cargo build --release --locked "${build_flags[@]}"
"${CARGO_TARGET_DIR:-target}/release/applio" --version
if [[ "$requirements" == requirements.txt ]]; then
    echo 'Start Gradio with ./run-applio.sh run'
fi
echo 'Run ./run-applio.sh cli --help for the CLI.'

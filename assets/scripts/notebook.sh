#!/usr/bin/env bash
# Install an engine wheel and an optional Gradio frontend in an isolated runtime.
set -euo pipefail
cd "$(dirname "$0")/../.."
frontend="${1:-gradio}"
wheel="${2:-}"
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
if ! command -v uv >/dev/null; then python -m pip install -q uv; fi
if [[ ! -x .venv/bin/python ]]; then uv venv --python 3.12 --seed .venv; fi
source .venv/bin/activate
if [[ -z "${UV_TORCH_BACKEND:-}" ]]; then
    export UV_TORCH_BACKEND=cpu
    if nvidia-smi -L >/dev/null 2>&1; then export UV_TORCH_BACKEND=cu128; fi
fi
export UV_HTTP_TIMEOUT=600
uv pip install --python .venv/bin/python -r requirements-engine.txt
if [[ -z "$wheel" ]]; then
    if ! command -v cargo >/dev/null; then
        curl --proto '=https' --tlsv1.2 -fsSL https://sh.rustup.rs | sh -s -- -y --profile minimal
    fi
    uv pip install --python .venv/bin/python 'setuptools>=77.0.3' wheel
    export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-2}"
    export APPLIO_HEADLESS=1
    uv build --wheel --no-build-isolation
    wheel=$(ls -t dist/applio_engine-*.whl | head -1)
fi
uv pip install --python .venv/bin/python --no-deps --reinstall "$wheel"
if [[ "$frontend" == gradio ]]; then
    uv pip install --python .venv/bin/python -r requirements.txt
else
    uv pip install --python .venv/bin/python tensorboard
fi
.venv/bin/applio system-info

# Shared by the source and notebook installers. Honor an explicit backend
# on mixed GPU systems. PyTorch 2.11 publishes Linux ROCm wheels for 7.2.
applio_install_runtime() {
    local backend="${UV_TORCH_BACKEND:-$2}"
    local -a flags=()
    if [[ -z "${UV_TORCH_BACKEND:-}" && -r /dev/kfd && -w /dev/kfd ]] && ! nvidia-smi -L >/dev/null 2>&1; then
        backend=rocm7.2
    fi
    if [[ "$(uname -s)" != Darwin ]]; then
        flags+=(--torch-backend "$backend")
    fi
    # uv accepts an already installed CPU or CUDA wheel for torch==X.Y.Z.
    # Require the local version too when selecting ROCm or returning to CPU.
    if [[ "$backend" == rocm* || ( "$backend" == cpu && "$(uname -s)" == Linux ) ]]; then
        flags+=("$(grep '^torch==' requirements-engine.txt)+$backend")
    fi
    uv pip install --python .venv/bin/python -r "$1" "${flags[@]}"
}

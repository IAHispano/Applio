#!/usr/bin/env bash
# Usage: ./run-applio.sh [run|install|tensorboard|cli] [arguments]
set -euo pipefail
cd "$(dirname "$0")"
export PYTORCH_ENABLE_MPS_FALLBACK=1
choice=run
if [[ $# -gt 0 && $1 != -* ]]; then
    choice=$1
    shift
elif [[ $# -eq 0 && -t 0 && -x .venv/bin/python ]]; then
    printf 'Applio\n  1) Run Gradio\n  2) Install or update dependencies\n  3) TensorBoard\n'
    read -r -p 'Select an option [1]: ' choice
fi
case "$choice" in
    2|install|reinstall) exec bash assets/scripts/install.sh "$@" ;;
    ""|1|run|3|tensorboard|cli) ;;
    *) echo "Usage: $0 [run|install|tensorboard|cli] [arguments]" >&2; exit 2 ;;
esac
if [[ ! -x .venv/bin/python ]]; then
    if [[ "$choice" == cli ]]; then
        bash assets/scripts/install.sh --cli
    else
        bash assets/scripts/install.sh
    fi
fi
source .venv/bin/activate
case "$choice" in
    3|tensorboard) exec python core.py tensorboard "$@" ;;
    cli) exec python core.py "$@" ;;
    *)
        if ! python -c "import importlib.util,sys; sys.exit(importlib.util.find_spec('gradio') is None)"; then
            bash assets/scripts/install.sh
        fi
        exec python app.py --open "$@" ;;
esac

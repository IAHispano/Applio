#!/bin/sh
# Usage: ./run-applio.sh [run|install|tensorboard] [extra args]
#        ./run-applio.sh --share ...   (flags go straight to app.py)
cd "$(dirname "$0")" || exit 1
printf "\033]0;Applio\007"

export PYTORCH_ENABLE_MPS_FALLBACK=1
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0

case "$1" in
    "") choice="" ;;
    -*) choice=run ;;
    *) choice="$1"; shift ;;
esac

# First launch: no environment yet, so install and then start Applio.
if [ -z "$choice" ] && [ ! -f .venv/bin/activate ]; then
    echo "No installation detected. Installing Applio..."
    bash assets/scripts/install.sh || exit 1
    choice=run
fi

if [ -z "$choice" ]; then
    echo "Applio"
    echo
    echo "  1) Run Applio (default)"
    echo "  2) Reinstall"
    echo "  3) Tensorboard"
    echo
    printf "Select an option [1]: "
    read -r choice
    choice="${choice:-1}"
fi

require_env() {
    if [ ! -f .venv/bin/activate ]; then
        echo "The environment is not installed. Run: ./run-applio.sh install"
        exit 1
    fi
    . .venv/bin/activate
}

case "$choice" in
    1|run)
        require_env
        clear
        echo "Applio is starting, please wait..."
        exec python app.py --open "$@"
        ;;
    2|install|reinstall)
        exec bash assets/scripts/install.sh "$@"
        ;;
    3|tensorboard)
        require_env
        clear
        exec python core.py tensorboard "$@"
        ;;
    *)
        echo "Unknown option: $choice"
        exit 1
        ;;
esac

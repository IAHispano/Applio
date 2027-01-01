import json
import logging
import os
import threading
import urllib.parse
from tensorboard import program

from backend.lib.user_config import get_logs_dir

log_path = get_logs_dir()
_tb_url = None
_tb_thread = None
_tb_ready = threading.Event()


def _build_pinned_query(logs_root: str) -> str:
    """Return pinnedCards query matching the most recently modified run (HSVC or RVC)."""
    hsvc_cards = [
        {"plugin": "scalars", "tag": "01_Overview/mel_loss"},
        {"plugin": "scalars", "tag": "01_Overview/stft_mag_loss"},
        {"plugin": "scalars", "tag": "01_Overview/recon_loss"},
        {"plugin": "scalars", "tag": "01_Overview/rms_dynamics_corr"},
        {"plugin": "scalars", "tag": "01_Overview/silence_floor_dbfs"},
        {"plugin": "scalars", "tag": "01_Overview/generator_total"},
        {"plugin": "scalars", "tag": "01_Overview/discriminator_loss"},
    ]
    rvc_cards = [
        {"plugin": "scalars", "tag": "loss/g/total"},
        {"plugin": "scalars", "tag": "loss/d/total"},
        {"plugin": "scalars", "tag": "loss/g/kl"},
        {"plugin": "scalars", "tag": "loss/g/mel"},
    ]
    latest_is_hsvc = False
    latest_mtime = -1.0
    try:
        for root, _, files in os.walk(logs_root):
            for fn in files:
                if fn.startswith("events.out.tfevents."):
                    fp = os.path.join(root, fn)
                    mt = os.path.getmtime(fp)
                    if mt > latest_mtime:
                        latest_mtime = mt
                        is_hsvc = any(
                            f.startswith("hsvc_")
                            or f.endswith("_hsvc.pth")
                            or f == "hsvc_resume.pt"
                            for f in files
                        )
                        if not is_hsvc:
                            try:
                                with open(fp, "rb") as ef:
                                    head = ef.read(131072)
                                if b"01_Overview/" in head or b"Run_Summary" in head:
                                    is_hsvc = True
                            except Exception:
                                pass
                        if not is_hsvc:
                            candidate_dirs = [root]
                            if os.path.basename(root) == "eval":
                                candidate_dirs.append(os.path.dirname(root))
                            for cdir in candidate_dirs:
                                mi_path = os.path.join(cdir, "model_info.json")
                                if os.path.isfile(mi_path):
                                    try:
                                        with open(mi_path, encoding="utf-8") as mf:
                                            if (
                                                str(
                                                    json.load(mf).get(
                                                        "architecture", ""
                                                    )
                                                ).lower()
                                                == "hsvc"
                                            ):
                                                is_hsvc = True
                                                break
                                    except Exception:
                                        pass
                        latest_is_hsvc = is_hsvc
    except Exception:
        pass
    cards = hsvc_cards if latest_is_hsvc else rvc_cards
    return "?pinnedCards=" + urllib.parse.quote(
        json.dumps(cards, separators=(",", ":"))
    )


def get_tb_url():
    return _tb_url


def launch_tensorboard_pipeline():
    logging.getLogger("root").setLevel(logging.WARNING)
    logging.getLogger("tensorboard").setLevel(logging.WARNING)

    tb = program.TensorBoard()
    tb.configure(
        argv=[
            None,
            "--logdir",
            log_path,
            "--path_prefix",
            "/tensorboard",
            "--samples_per_plugin",
            "images=50,audio=50",
        ]
    )
    url = tb.launch()
    pinned = _build_pinned_query(log_path)
    print(f"TensorBoard running at: {url}{pinned}")

    while True:
        import time

        time.sleep(600)


def launch_tensorboard():
    global _tb_url, _tb_thread, _tb_ready
    if _tb_thread is not None and _tb_thread.is_alive():
        _tb_ready.wait(timeout=10)
        return _tb_url
    _tb_ready.clear()
    _tb_thread = threading.Thread(target=_start_tb, daemon=True)
    _tb_thread.start()
    _tb_ready.wait(timeout=15)
    return _tb_url


def _start_tb():
    global _tb_url, _tb_ready
    logging.getLogger("root").setLevel(logging.WARNING)
    logging.getLogger("tensorboard").setLevel(logging.WARNING)
    tb = program.TensorBoard()
    tb.configure(
        argv=[
            None,
            "--logdir",
            log_path,
            "--path_prefix",
            "/tensorboard",
            "--samples_per_plugin",
            "images=50,audio=50",
        ]
    )
    try:
        _tb_url = tb.launch()
    except Exception as e:
        _tb_url = f"Error: {e}"
    finally:
        _tb_ready.set()
    if not _tb_url or _tb_url.startswith("Error"):
        return
    pinned = _build_pinned_query(log_path)
    print(f"TensorBoard running at: {_tb_url}{pinned}")
    while True:
        import time

        time.sleep(600)

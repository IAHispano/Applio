"""Measure Gradio callbacks and the local WebSocket round trip with a benchmark voice."""

import argparse
import asyncio
from contextlib import closing
import os
from pathlib import Path
import statistics
import sys
import time
from unittest.mock import patch

from fastapi.testclient import TestClient

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("benchmark", type=Path)
args = parser.parse_args()
root = Path.cwd()
dest = args.benchmark.resolve()
os.environ.update(
    APPLIO_ROOT=str(root),
    APPLIO_CONFIG_FILE=str(dest / "config.json"),
    APPLIO_LOGS_DIR=str(dest / "logs"),
    APPLIO_OFFLINE="1",
    GRADIO_ANALYTICS_ENABLED="False",
)
sys.path.append(str(root))
import gradio as gr
from gradio.state_holder import SessionState
from frontend import realtime

with patch("frontend.i18n.i18n.I18nAuto", return_value=lambda text: text):
    from frontend.tabs.realtime.realtime import realtime_tab
from frontend.callbacks import run_model_information_script

voices = [dest / f"logs/{name}/{name}_5e_160s.pth" for name in ("Rust225", "Python225")]
assert all(path.is_file() for path in voices)
voice = str(voices[0])


def report(name, run, count):
    for _ in range(3):
        run()
    values = []
    for _ in range(count):
        start = time.perf_counter_ns()
        run()
        values.append((time.perf_counter_ns() - start) / 1e6)
    p95 = statistics.quantiles(values, n=100, method="inclusive")[94]
    print(
        f"{name} ({count}) median {statistics.median(values):.3f} ms, p95 {p95:.3f} ms",
        flush=True,
    )


# Use one Gradio session, alternating two voices to exercise metadata and
# index matching. No browser, HTTP server or physical device is required.
with (
    patch("frontend.tabs.realtime.realtime.list_audio_device", return_value=([], [])),
    gr.Blocks() as ui,
):
    realtime_tab()
event = next(i for i, fn in ui.fns.items() if fn.name == "update_on_model_change")
state = SessionState(ui)


async def select():
    path = voices[0]
    voices.reverse()
    response = await ui.process_api(event, [str(path)], state=state)
    index, speaker = response["data"]
    assert Path(index["value"]).stem == path.parent.name
    assert speaker["value"] == 0


def info():
    assert "Model Name" in run_model_information_script(voice)


with closing(asyncio.new_event_loop()) as loop:
    report("Gradio voice switch", lambda: loop.run_until_complete(select()), 20)
report("Model information", info, 20)
with TestClient(realtime.app) as client, client.websocket_connect("/ws-audio") as ws:
    ws.send_json(dict(block_frame=2400, pass_through=True, model_path=voice))
    assert ws.receive_json()["type"] == "ready"
    for ms in (50, 250):
        ws.send_json(dict(changes=dict(block_frame=ms * 48)))
        assert ws.receive_json()["type"] == "config_applied"
        audio = b"\x0a\x0d\x80\x3e" * (ms * 48)

        def send_audio():
            ws.send_bytes(audio)
            assert ws.receive_json()["type"] == "latency"
            assert ws.receive_bytes() == audio

        report(f"WebSocket pass-through {ms} ms", send_audio, 500)

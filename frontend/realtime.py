"""Gradio audio device selectors and browser transport for the Rust stream."""

import asyncio
import base64
from contextlib import suppress
import json
import math
from pathlib import Path
from types import SimpleNamespace

from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect

from frontend.applio_engine import ROOT, EngineError, Worker, call, system_info

AUDIO_SAMPLE_RATE = 48000


def list_audio_device():
    if not system_info()["audio_device"]:
        return [], []
    devices = call("devices")["result"]
    return tuple(
        [SimpleNamespace(**entry) for entry in devices[direction]]
        for direction in ("inputs", "outputs")
    )


def resolve_sample_rate(input_id, asio, requested):
    if asio:
        return int(requested)
    inputs, _ = list_audio_device()
    return next(
        (device.default_samplerate for device in inputs if device.index == input_id),
        int(requested),
    )


def _settings(data):
    params = dict(data)
    if "input_audio_gain" in params:
        params["input_audio_gain"] = float(params["input_audio_gain"]) / 100
    # The browser applies playback gains locally. Recording is a separate
    # request, so incoming settings must never open a file by themselves.
    for field in (
        "output_audio_gain",
        "monitor_audio_gain",
        "record_audio",
        "record_audio_path",
        "recordAudio",
        "recordAudioPath",
    ):
        params.pop(field, None)
    if "sid" in params:
        params["sid"] = int(params["sid"] or 0)
    return params


app = FastAPI()
_active = None
_connecting = False


async def _configure(ws, message):
    request_id = None
    try:
        update = json.loads(message)
        request_id = update.get("id")
        if _active is None:
            raise ValueError("Realtime pipeline not found")
        changes = dict(update.get("changes", {}))
        if "key" in update and not update.get("if_kwargs"):
            changes[update["key"]] = update.get("value")
        result = await asyncio.to_thread(
            _active.request, "configure", changes=_settings(changes)
        )
        await ws.send_json(dict(result, id=request_id))
    except (ValueError, TypeError, AttributeError, EngineError) as error:
        await ws.send_json(
            {"type": "config_error", "id": request_id, "message": str(error)}
        )


@app.websocket("/change-config")
async def change_config(ws: WebSocket):
    await ws.accept()
    with suppress(WebSocketDisconnect):
        while True:
            await _configure(ws, await ws.receive_text())


@app.post("/record")
async def record(request: Request):
    data = await request.json()
    try:
        if _active is None:
            raise EngineError("Realtime pipeline not found")
        if data.get("record_button") == "Start":
            root = (ROOT / "assets/audios").resolve()
            target = Path(
                data.get("record_audio_path") or root / "record_audio.wav"
            ).resolve()
            if not target.is_relative_to(root):
                raise ValueError(
                    "Browser recordings must be saved inside assets/audios"
                )
            await asyncio.to_thread(
                _active.request,
                "record_start",
                record_audio_path=str(target),
                export_format=data.get("export_format", "WAV"),
            )
            return dict(
                type="info", value="Recording started", button="Stop", path=None
            )
        result = await asyncio.to_thread(_active.request, "record_stop")
        return dict(
            type="info", value="Recording stopped", button="Start", path=result["path"]
        )
    except (ValueError, EngineError) as error:
        return dict(type="warnings", value=str(error), button="Start", path=None)


@app.websocket("/ws-audio")
async def websocket_audio(ws: WebSocket):
    global _active, _connecting
    await ws.accept()
    if _active or _connecting:
        await ws.send_json(
            {"type": "error", "message": "A realtime stream is already active."}
        )
        await ws.close(code=1013)
        return
    _connecting = True
    worker = None
    try:
        params = _settings(await asyncio.wait_for(ws.receive_json(), timeout=20))
        worker = await asyncio.to_thread(Worker, "realtime-worker")
        result = await asyncio.to_thread(worker.request, "open", params=params)
        _active = worker
        await ws.send_json({"type": "ready", "block_frame": result["block_frame"]})
        while True:
            message = await ws.receive()
            if message["type"] == "websocket.disconnect":
                break
            if (update := message.get("text")) is not None:
                await _configure(ws, update)
            elif (audio := message.get("bytes")) is not None:
                if len(audio) > 4 * 192000 or len(audio) % 4:
                    raise ValueError(
                        "Expected at most one second of mono float32 audio"
                    )
                block = await asyncio.to_thread(
                    worker.request,
                    "block",
                    audio=base64.b64encode(audio).decode("ascii"),
                    pad_block=True,
                )
                await ws.send_json(
                    {
                        "type": "latency",
                        "value": block["latency_ms"],
                        "volume": 20 * math.log10(max(1e-6, block["volume"])),
                    }
                )
                await ws.send_bytes(base64.b64decode(block["audio"]))
    except WebSocketDisconnect:
        pass
    except (EngineError, OSError, TypeError, ValueError, TimeoutError) as error:
        with suppress(WebSocketDisconnect, RuntimeError):
            await ws.send_json({"type": "error", "message": str(error)})
            await ws.close(code=1011)
    finally:
        _active = None
        try:
            if worker:
                await asyncio.to_thread(worker.close)
        finally:
            _connecting = False

"""Python client for Applio’s Rust CLI and persistent workers."""

import atexit
import base64
import codecs
from collections import deque
from functools import lru_cache
from importlib.metadata import PackageNotFoundError, distribution
import itertools
import json
import os
from pathlib import Path
import queue
import re
import unicodedata
import shutil
import subprocess
import sys
import sysconfig
import threading

_PACKAGE = Path(__file__).resolve().parent
_SOURCE = (
    _PACKAGE.parent.parent if _PACKAGE.parent.name == "frontend" else _PACKAGE.parent
)
ROOT = _SOURCE if (_SOURCE / "assets/config_template.json").is_file() else Path.cwd()
EXE = "applio.exe" if os.name == "nt" else "applio"


def binary():
    if override := os.environ.get("APPLIO_BIN"):
        return override
    if (_PACKAGE / EXE).is_file():
        return str(_PACKAGE / EXE)
    target = Path(os.environ.get("CARGO_TARGET_DIR", _SOURCE / "target"))
    # Running cargo test also builds a debug executable. Keep the optimized
    # engine selected unless a developer explicitly sets APPLIO_BIN.
    for profile in ("release", "debug"):
        candidate = target / profile / EXE
        if candidate.is_file():
            return str(candidate.resolve())
    bundled = ROOT / "bin" / EXE
    if bundled.is_file():
        return str(bundled)
    # The source tree can shadow an installed package in Colab.
    installed = Path(sysconfig.get_path("purelib")) / "applio_engine" / EXE
    if installed.is_file():
        return str(installed)
    try:
        native = Path(distribution("applio-engine").locate_file("applio_engine")) / EXE
    except PackageNotFoundError:
        if installed := shutil.which(EXE):
            return installed
    else:
        if native.is_file():
            return str(native)
    raise FileNotFoundError(
        "Applio's Rust engine is missing. Build it with 'cargo build --release --locked' "
        "in the active virtual environment, or set APPLIO_BIN."
    )


def environment():
    env = os.environ.copy()
    env.setdefault("APPLIO_ROOT", str(ROOT))
    packages = env.setdefault("APPLIO_PYTHON_PACKAGES", sysconfig.get_path("purelib"))
    paths = [str(Path(sys.executable).parent), sysconfig.get_path("scripts")]
    data = Path(binary()).parent / "data"
    if (data / "assets/fixtures").is_dir():
        env.setdefault("APPLIO_CODE_ROOT", str(data))
        if sys.platform != "win32":
            key = "DYLD_LIBRARY_PATH" if sys.platform == "darwin" else "LD_LIBRARY_PATH"
            libraries = [
                Path(packages) / "torch/lib",
                *Path(packages).glob("nvidia/*/lib"),
            ]
            if env.get(key):
                libraries.append(env[key])
            env[key] = os.pathsep.join(map(str, libraries))
    if sys.platform == "win32":
        paths.extend([str(Path(packages) / "torch" / "lib"), str(ROOT)])
        env.setdefault("MIOPEN_FIND_MODE", "2")
        env.setdefault("MIOPEN_DEBUG_DISABLE_FIND_DB", "1")
        env.setdefault("DISABLE_ADDMM_CUDA_LT", "1")
    if sys.platform == "darwin":
        env.setdefault("OMP_NUM_THREADS", "1")
        env.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    env["PATH"] = os.pathsep.join([*paths, env.get("PATH", "")])
    return env


def launch_cli(*args):
    """Replace the legacy command with the actual CLI, preserving exit status."""
    cmd = [binary(), *args]
    if os.name == "nt":
        raise SystemExit(subprocess.call(cmd, env=environment()))
    os.execvpe(cmd[0], cmd, environment())


def _spawn(*args):
    env = environment()
    if sys.stderr.isatty():
        env.setdefault("APPLIO_PROGRESS", "always")
    return subprocess.Popen(
        [binary(), *args],
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )


def _stderr(process):
    """Show engine progress in the terminal while retaining an error summary."""
    tail = deque(maxlen=6)

    def forward():
        # TextIOWrapper translates each carriage return to a newline. Forward
        # chunks immediately so both the console and Gradio see in-place bars.
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        pending = ""
        with process.stderr:
            while True:
                chunk = process.stderr.buffer.read1(8192)
                text = decoder.decode(chunk, final=not chunk)
                if text:
                    sys.stderr.write(text)
                    sys.stderr.flush()
                    lines = (pending + text).split("\n")
                    pending = lines.pop().split("\r")[-1]
                    for line in lines:
                        tail.append(line.rstrip("\r").split("\r")[-1] + "\n")
                if not chunk:
                    if pending:
                        tail.append(pending)
                    break

    thread = threading.Thread(target=forward, daemon=True)
    thread.start()
    return tail, thread


class EngineError(RuntimeError):
    pass


def _failed(process, tail):
    return EngineError(
        "".join(tail).strip() or f"Engine exited with status {process.poll()}"
    )


_jobs = {}
_jobs_lock = threading.Lock()
# The remaining flags are off by default, so false values can be omitted.
_DEFAULT_ON = {
    "save_every_weights",
    "pretrained",
    "pretraineds_hifigan",
    "models",
    "exe",
}


class TrainingControl:
    """One stop request per run, including during Gradio startup."""

    def __init__(self):
        self.stopped = False
        self.stdin = None

    def stop(self):
        with _jobs_lock:
            self.stopped = True
            if self.stdin is not None:
                self.stdin.close()


def call(command, *, _training=None, **params):
    """Run one CLI job. No shell is involved, including for user-supplied paths."""
    args = [command, "--json"]
    for key, value in params.items():
        name = key.replace("_", "-")
        if isinstance(value, bool):
            if value:
                args.append(f"--{name}")
            elif key in _DEFAULT_ON:
                args.append(f"--no-{name}")
        elif value is not None and value != "":
            if isinstance(value, float) and value.is_integer():
                value = int(value)
            args.append(f"--{name}={value}")
    job = params.get("model_name")
    training = command == "train"
    if training:
        control = _training or TrainingControl()
        with _jobs_lock:
            if job in _jobs:
                raise EngineError("A training job is already active for this model")
            if control.stopped:
                return {
                    "message": "Training stopped before launch.",
                    "result": {"stopped": True},
                }
            process = _spawn(*args, "--stop-on-stdin")
            control.stdin = process.stdin
            _jobs[job] = control
    else:
        process = _spawn(*args)
    try:
        tail, forwarder = _stderr(process)
        # Stop may already have closed the pipe before the reader starts.
        with process.stdout:
            if not training:
                process.stdin.close()
            result = process.stdout.read()
        process.wait()
        forwarder.join()
        if process.returncode:
            raise _failed(process, tail)
        response = json.loads(result)
        if training and response["result"].get("stopped"):
            control.stopped = True
        return response
    finally:
        if process.poll() is None:
            if training:
                control.stop()
            else:
                process.kill()
            process.wait()
        if training:
            with _jobs_lock:
                process.stdin.close()
                control.stdin = None
                del _jobs[job]


def stop_train(model_name):
    # Only signal this client's own training run, never a PID from disk.
    with _jobs_lock:
        control = _jobs.get(model_name)
    if control:
        control.stop()


class Worker:
    """Serialize requests, dispatch unsolicited device events, and reap children."""

    def __init__(self, *args):
        self._lock = threading.Lock()
        self._close_lock = threading.Lock()
        self._closed = False
        self._sequence = itertools.count()
        self._responses = queue.Queue()
        self.latency = 0.0
        self.volume = -120.0
        self.process = _spawn(*args)
        self._tail, self._forwarder = _stderr(self.process)
        self._reader = threading.Thread(target=self._read, daemon=True)
        self._reader.start()
        try:
            self.ready = self._receive(timeout=120)
            if self.ready.get("type") != "ready":
                raise EngineError("Unexpected response from Applio worker")
        except BaseException:
            self.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def _read(self):
        try:
            with self.process.stdout:
                # Headers and binary payloads share one buffered reader. Text
                # decoding/newline translation would corrupt float32 samples.
                stream = self.process.stdout.buffer
                for line in stream:
                    message = json.loads(line)
                    if message["type"] == "audio" and "pcm_bytes" in message:
                        size = message.pop("pcm_bytes")
                        if (
                            not isinstance(size, int)
                            or not 0 < size <= 192000 * 4
                            or size % 4
                        ):
                            raise ValueError("invalid PCM length")
                        audio = stream.read(size)
                        if len(audio) != size:
                            raise ValueError("incomplete PCM block")
                        message["audio"] = audio
                    if message["type"] == "latency":
                        self.latency = message["latency_ms"]
                        self.volume = message["volume"]
                    else:
                        self._responses.put(message)
        except (ValueError, KeyError, TypeError, OSError) as exc:
            self._responses.put(EngineError(f"Invalid Applio worker response: {exc}"))
            self.terminate()
        finally:
            self._responses.put(None)

    def _receive(self, timeout=None):
        try:
            response = self._responses.get(timeout=timeout)
        except queue.Empty as exc:
            self.terminate()
            raise EngineError("Timed out waiting for the Applio worker") from exc
        if isinstance(response, EngineError):
            raise response
        if response is None:
            self._forwarder.join(timeout=1)
            raise _failed(self.process, self._tail)
        return response

    def request(self, command, *, timeout=None, **data):
        if command == "block_pcm":
            raise ValueError("Use audio_block() to send raw samples")
        with self._lock:
            if self._closed:
                raise EngineError("The Applio worker has been stopped")
            return self._request(command, timeout, data)

    def audio_block(self, audio, *, pad_block=False):
        if not isinstance(audio, bytes):
            audio = memoryview(audio).tobytes()
        if len(audio) > 192000 * 4 or len(audio) % 4:
            raise ValueError("Expected at most one second of mono float32 audio")
        if not self.ready.get("pcm_f32le"):
            result = self.request(
                "block",
                audio=base64.b64encode(audio).decode("ascii"),
                pad_block=pad_block,
            )
            result["audio"] = base64.b64decode(result["audio"])
            return result
        with self._lock:
            if self._closed:
                raise EngineError("The Applio worker has been stopped")
            return self._request(
                "block_pcm",
                None,
                {"pcm_bytes": len(audio), "pad_block": pad_block},
                audio,
            )

    def _request(self, command, timeout, data, payload=None):
        if (
            self.process.poll() is not None
            or self.process.stdin.closed
            or not self._reader.is_alive()
        ):
            raise _failed(self.process, self._tail)
        ident = next(self._sequence)
        line = json.dumps(dict(data, command=command, id=ident), allow_nan=False)
        try:
            stream = self.process.stdin.buffer
            stream.write((line + "\n").encode())
            if payload is not None:
                stream.write(payload)
            stream.flush()
        except (BrokenPipeError, OSError) as exc:
            raise _failed(self.process, self._tail) from exc
        response = self._receive(timeout)
        if response.get("id") != ident:
            self.terminate()
            raise EngineError("Applio worker response ID mismatch")
        if response["type"] == "error":
            raise EngineError(response["error"])
        return response

    def terminate(self):
        if self.process.poll() is None:
            self.process.terminate()

    def close(self):
        with self._close_lock:
            if self._closed:
                return
            self._closed = True
            if self.process.poll() is None:
                if self._lock.acquire(blocking=False):
                    try:
                        self._request("stop", 10, {})
                    except (EngineError, OSError, ValueError):
                        self.terminate()
                    finally:
                        self._lock.release()
                else:
                    # An explicit cancellation interrupts the current request.
                    self.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
            try:
                self.process.stdin.close()
            except OSError:
                # The child may have exited with buffered input still pending.
                pass
            self._reader.join(timeout=1)
            self._forwarder.join(timeout=1)


_offline = None
_offline_lock = threading.Lock()
_offline_users = 0


def offline(command, **params):
    global _offline, _offline_users
    with _offline_lock:
        if _offline is None or _offline.process.poll() is not None:
            if _offline:
                _offline.close()
            _offline = Worker("worker")
        worker = _offline
        _offline_users += 1
    try:
        return worker.request(command, **params)
    finally:
        with _offline_lock:
            _offline_users -= 1


def release_idle():
    """Free GPU memory before training without cancelling active conversions."""
    global _offline
    with _offline_lock:
        if _offline is not None and _offline_users == 0:
            _offline.close()
            _offline = None


@atexit.register
def stop_infer():
    global _offline
    with _offline_lock:
        if _offline:
            _offline.close()
            _offline = None


_control = None
_control_lock = threading.Lock()


@atexit.register
def close_control():
    global _control
    with _control_lock:
        if _control:
            _control.close()
            _control = None


def query(command, **params):
    """Keep UI requests independent of batches and inference cancellation."""
    global _control
    if command not in (
        "catalog",
        "system_info",
        "model_information",
        "devices",
        "preferences",
        "custom_models",
        "training_files",
        "audio_files",
        "preset",
        "pretrained_catalog",
    ):
        raise ValueError(f"Unknown UI query: {command}")
    with _control_lock:
        if _control is None or _control.process.poll() is not None:
            if _control:
                _control.close()
            _control = Worker("worker")
        worker = _control
    if worker.ready.get("ui_queries") or command == "catalog":
        return worker.request(command, **params)
    # Older installed wheels only provide these queries through the CLI.
    if command == "model_information":
        info = call("model-information", pth_path=params["pthPath"])
        return dict(info["result"], message=info["message"])
    return call(command.replace("_", "-"))["result"]


@lru_cache(maxsize=1)
def system_info():
    return query("system_info")


def get_gpu_info():
    lines = []
    for gpu in system_info()["gpus"]:
        size = gpu["vram_mib"]
        memory = f" ({round(size / 1024)} GB)" if size else ""
        lines.append(f"{gpu['index']}: {gpu['name']}{memory}")
    return "\n".join(lines) or "No compatible GPU available. Training will use the CPU."


def get_number_of_gpus():
    return "-".join(str(g["index"]) for g in system_info()["gpus"]) or "-"


def max_vram_gpu(index):
    gpus = system_info()["gpus"]
    return round((gpus[index]["vram_mib"] or 8192) / 1024) if index < len(gpus) else 8


def speaker_ids(data):
    try:
        speakers = int(data.get("speakers_id") or 1)
        return list(range(max(1, min(65536, speakers))))
    except (ValueError, TypeError, OverflowError):
        return [0]


def get_speakers_id(model):
    if model:
        try:
            return speaker_ids(query("model_information", pthPath=os.fspath(model)))
        except (EngineError, ValueError, TypeError):
            pass
    return [0]


def get_logs_dir():
    return system_info()["logs"]


def format_title(title):
    formatted_title = unicodedata.normalize("NFC", title)
    formatted_title = re.sub(r"[\u2500-\u257F]+", "", formatted_title)
    formatted_title = re.sub(r"[^\w\s.-]", "", formatted_title, flags=re.UNICODE)
    formatted_title = re.sub(r"\s+", "_", formatted_title)
    return formatted_title

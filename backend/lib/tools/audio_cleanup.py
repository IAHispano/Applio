"""Optional file denoising shared by Gradio, the worker and standalone CLI.

DeepFilterNet runs as a pinned native CPU executable, keeping its NumPy <2
Python dependency out of the engine environment. Assets are cached on first
use; no speech is uploaded.
"""

from contextlib import contextmanager
import hashlib
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile
import time

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from backend.lib.tools.http_download import download_http
from backend.lib.user_config import config_path

VERSION = "0.5.6"
MODEL_REVISION = "d375b2d8309e0935d165700c91da9de862a99c31"
MODEL_HASH = "c94d91f70911001c946e0fabb4aa9adc37045f45a03b56008cb0c8244cb63616"
RUNTIMES = {
    ("Windows", "x86_64"): (
        "deep-filter-0.5.6-x86_64-pc-windows-msvc.exe",
        "75e11fa16445f560cb6b021521ddb89e89270d13b83089705d98776f58fd7915",
    ),
    ("Darwin", "aarch64"): (
        "deep-filter-0.5.6-aarch64-apple-darwin",
        "4601e7f4e4c03e59a4c5b5000216ef3add3e808799cfccd95e14e83ea4611081",
    ),
    ("Darwin", "x86_64"): (
        "deep-filter-0.5.6-x86_64-apple-darwin",
        "d3be84003acb7c23e738ad7f70a158ec779a8d233a82e7fa3e717d112eb5b50f",
    ),
    ("Linux", "x86_64"): (
        "deep-filter-0.5.6-x86_64-unknown-linux-musl",
        "70775e251eee44c0f2451a1e833326cf8bcbbe304d3e7cd12851e6fce72ef7da",
    ),
    ("Linux", "aarch64"): (
        "deep-filter-0.5.6-aarch64-unknown-linux-gnu",
        "14e02a1c0028f3ca0bdf83b62b3336e56ba0556894ef295a95e8573f06557166",
    ),
    ("Linux", "armv7l"): (
        "deep-filter-0.5.6-armv7-unknown-linux-gnueabihf",
        "29feffdfacbaa30ff7811bd275f252d405d43ad6e5523ffcedeaf3ff5bb8335b",
    ),
}


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@contextmanager
def _asset_lock(root):
    # OS-owned locks release even if a cancelled job kills the downloader.
    # Keep the lock file in place: unlinking it can let new callers lock a
    # different inode while another process is still using the original one.
    with (root / "download.lock").open("a+b") as stream:
        if stream.tell() == 0:
            stream.write(b"0")
            stream.flush()
        deadline = time.monotonic() + 300
        while True:
            stream.seek(0)
            try:
                if os.name == "nt":
                    import msvcrt

                    msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError:
                if time.monotonic() > deadline:
                    raise RuntimeError(
                        "Audio cleanup assets are downloading. Please retry."
                    )
                time.sleep(0.1)
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == "nt":
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def _runtime_assets():
    machine = platform.machine().lower()
    arch = "aarch64" if machine in ("arm64", "aarch64") else machine
    arch = "x86_64" if arch in ("amd64", "x64") else arch
    key = (platform.system(), arch)
    if key not in RUNTIMES:
        raise RuntimeError(
            f"Speech cleanup is unavailable for {key[0]} {key[1]}. Use Light cleanup."
        )
    filename, checksum = RUNTIMES[key]
    root = (
        Path(
            os.environ.get("APPLIO_CLEANUP_CACHE")
            or config_path().parent / "audio-cleanup"
        )
        / VERSION
    )
    root.mkdir(parents=True, exist_ok=True)
    executable, model = root / filename, root / "DeepFilterNet3_onnx.tar.gz"
    with _asset_lock(root):
        for path, url, digest in (
            (
                executable,
                f"https://github.com/Rikorose/DeepFilterNet/releases/download/v{VERSION}/{filename}",
                checksum,
            ),
            (
                model,
                f"https://raw.githubusercontent.com/Rikorose/DeepFilterNet/{MODEL_REVISION}/models/DeepFilterNet3_onnx.tar.gz",
                MODEL_HASH,
            ),
        ):
            if not path.is_file() or _digest(path) != digest:
                print(f"Downloading audio cleanup asset: {path.name}", flush=True)
                download_http(url, path, sha256=digest)
        if os.name != "nt":
            executable.chmod(executable.stat().st_mode | 0o100)
    return executable, model


def find_ffmpeg(error="Light cleanup requires FFmpeg. Install it or select Off."):
    name = "ffmpeg.exe" if os.name == "nt" else "ffmpeg"
    for root in (
        os.environ.get("APPLIO_ROOT"),
        os.environ.get("APPLIO_CODE_ROOT"),
        str(Path(__file__).resolve().parents[3]),
    ):
        if root and (Path(root) / name).is_file():
            return str(Path(root) / name)
    found = shutil.which(name)
    if not found:
        raise RuntimeError(error)
    return found


def _run(arguments, duration):
    result = subprocess.run(
        [str(value) for value in arguments],
        capture_output=True,
        text=True,
        timeout=max(120, duration * 2 + 60),
        creationflags=(
            getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
        ),
    )
    if result.returncode:
        raise RuntimeError(
            f"Audio cleanup failed: {(result.stderr or result.stdout)[-2000:]}"
        )


def cleanup_audio(audio, sample_rate, mode="off", strength=12):
    """Return normalized float audio with the original rate, channels and length.

    Off is an exact bypass. Light uses FFmpeg spectral reduction; Speech uses
    DeepFilterNet3 with a user-selected attenuation limit, not the aggressive
    unlimited setting. Speech models can remove music and sustained vocals.
    """
    if mode not in ("off", "light", "speech"):
        raise ValueError("Unknown audio cleanup mode")
    if mode == "off":
        return audio
    strength = float(strength)
    if not math.isfinite(strength) or not 1 <= strength <= 30:
        raise ValueError("Cleanup strength must be between 1 and 30 dB")
    if not isinstance(sample_rate, (int, np.integer)) or sample_rate <= 0:
        raise ValueError("Invalid cleanup sample rate")
    original = np.asarray(audio)
    if original.ndim not in (1, 2) or (original.ndim == 2 and original.shape[1] < 1):
        raise ValueError("Cleanup requires mono or multichannel audio")
    data = original.astype(np.float32)
    if np.issubdtype(original.dtype, np.signedinteger):
        data /= float(-np.iinfo(original.dtype).min)
    if not np.isfinite(data).all():
        raise ValueError("Cleanup input contains non-finite samples")
    if not data.size or not data.any():
        return data
    print(f"Audio cleanup: {mode}, reduction limit {strength:g} dB", flush=True)
    rate = 48000
    common = math.gcd(int(sample_rate), rate)
    work = (
        resample_poly(data, rate // common, int(sample_rate) // common, axis=0)
        if sample_rate != rate
        else data
    )
    length = len(work)
    with tempfile.TemporaryDirectory(prefix="applio-cleanup-") as directory:
        folder = Path(directory)
        source, target = folder / "input.wav", folder / "output.wav"
        if mode == "light":
            sf.write(source, work, rate, subtype="FLOAT")
            filters = f"apad=pad_dur=0.05,afftdn=nr={strength:g}:nf=-65:tn=1:gs=8,atrim=start_sample=1200:end_sample={length + 1200},asetpts=PTS-STARTPTS"
            _run(
                [
                    find_ffmpeg(),
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-y",
                    "-i",
                    source,
                    "-af",
                    filters,
                    "-c:a",
                    "pcm_f32le",
                    target,
                ],
                length / rate,
            )
        else:
            executable, model = _runtime_assets()
            padding = ((0, 4800),) + ((0, 0),) * (work.ndim - 1)
            # Float input avoids the native CLI's 24-bit integer WAV panic.
            sf.write(source, np.pad(work, padding), rate, subtype="FLOAT")
            output = folder / "enhanced"
            output.mkdir()
            _run(
                [
                    executable,
                    "-m",
                    model,
                    "-D",
                    "-a",
                    "100",
                    "-o",
                    output,
                    source,
                ],
                length / rate,
            )
            target = output / source.name
        cleaned, output_rate = sf.read(
            target, dtype="float32", always_2d=work.ndim == 2
        )
        if (
            output_rate != rate
            or cleaned.shape[1:] != work.shape[1:]
            or len(cleaned) < length
        ):
            raise RuntimeError("Audio cleanup returned incompatible or truncated audio")
        cleaned = cleaned[:length]
        if mode == "speech":
            # Keep the reduction limit outside the model's speech gate, which
            # can zero non-speech frames even with its native limit enabled.
            original_mix = 10 ** (-strength / 20)
            cleaned = work * original_mix + cleaned * (1 - original_mix)
    if sample_rate != rate:
        cleaned = resample_poly(
            cleaned, int(sample_rate) // common, rate // common, axis=0
        )
    cleaned = cleaned[: len(data)]
    if cleaned.shape != data.shape or not np.isfinite(cleaned).all():
        raise RuntimeError(
            "Audio cleanup changed the audio shape or produced invalid samples"
        )
    return cleaned


def apply_soft_noise_gate(
    audio,
    sample_rate,
    threshold_db=-100.0,
    knee_db=6.0,
    max_attenuation_db=45.0,
    attack_ms=15.0,
    release_ms=120.0,
    hold_ms=40.0,
):
    """Smooth soft-knee background noise gate (safe for both speech and singing).

    Attenuates quiet background room noise / hum below ``threshold_db`` before
    feature extraction so it does not turn into metallic buzz during conversion.
    Returns ``audio`` unchanged when ``threshold_db <= -95.0``.
    """
    threshold_db = float(threshold_db)
    if not math.isfinite(threshold_db) or threshold_db <= -95.0:
        return audio
    original = np.asarray(audio)
    if original.size == 0:
        return audio
    data = original.astype(np.float32, copy=False)
    mono = data.mean(axis=1) if data.ndim == 2 else data

    hop = max(1, int(sample_rate) // 100)  # 10 ms frames
    win = hop * 2
    n_samples = len(mono)
    n_frames = max(1, (n_samples + hop - 1) // hop)
    pad = hop // 2
    needed = (n_frames - 1) * hop + win
    padded = np.pad(mono, (pad, max(0, needed - n_samples - pad)), mode="constant")
    frames = np.lib.stride_tricks.sliding_window_view(padded, win)[::hop][:n_frames]
    frame_rms = np.sqrt(np.mean(frames * frames, axis=1, dtype=np.float64) + 1e-18)
    frame_db = (20.0 * np.log10(np.maximum(frame_rms, 1e-9))).astype(np.float32)

    # 1-frame lookahead + short hold prevents clipping consonant attacks or word tails
    lookahead = np.concatenate([frame_db[1:], frame_db[-1:]])
    peak_db = np.maximum(frame_db, lookahead)
    hold_frames = max(1, int(round(hold_ms / 10.0)))
    if hold_frames > 1 and n_frames > hold_frames:
        # Causal trailing max over hold window
        held = peak_db.copy()
        for k in range(1, hold_frames):
            held[k:] = np.maximum(held[k:], peak_db[:-k])
        peak_db = held

    alpha_atk = 1.0 - math.exp(-10.0 / max(1.0, float(attack_ms)))
    alpha_rel = 1.0 - math.exp(-10.0 / max(1.0, float(release_ms)))
    env_db = np.empty_like(peak_db)
    cur = float(peak_db[0])
    for i in range(n_frames):
        val = float(peak_db[i])
        a = alpha_atk if val > cur else alpha_rel
        cur = cur + a * (val - cur)
        env_db[i] = cur

    # Smooth soft-knee downward expander: gentle knee around threshold, 4:1 expansion below
    knee = max(2.0, float(knee_db))
    below = (threshold_db + 0.25 * knee) - env_db  # > 0 as signal enters knee near threshold
    att_db = np.zeros_like(env_db)
    in_knee = (below > 0.0) & (below < knee)
    att_db[in_knee] = (below[in_knee] ** 2) / (2.0 * knee) * 4.0
    deep = below >= knee
    att_db[deep] = (knee / 2.0) * 4.0 + (below[deep] - knee) * 4.0
    att_db = np.clip(att_db, 0.0, float(max_attenuation_db))

    gain_frames = (10.0 ** (-att_db / 20.0)).astype(np.float32)
    frame_centers = (np.arange(n_frames, dtype=np.float32) + 0.5) * hop
    sample_idx = np.arange(n_samples, dtype=np.float32)
    gain_samples = np.interp(sample_idx, frame_centers, gain_frames).astype(np.float32)

    if data.ndim == 2:
        return (data * gain_samples[:, None]).astype(data.dtype, copy=False)
    return (data * gain_samples).astype(data.dtype, copy=False)


def cleanup_file(path, mode="off", strength=12):
    """Clean a synthesized WAV atomically when no voice model is selected."""
    if mode == "off":
        return
    audio, rate = sf.read(path, dtype="float32")
    cleaned = cleanup_audio(audio, rate, mode, strength)
    descriptor, temporary = tempfile.mkstemp(
        suffix=".wav", dir=Path(path).resolve().parent
    )
    os.close(descriptor)
    try:
        sf.write(temporary, cleaned, rate, format="WAV", subtype="PCM_16")
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)

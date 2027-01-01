import os
import numpy as np
import onnxruntime
import torch

SAMPLE_RATE = 16000
HOP = 160
FRAME_PERIOD = HOP / SAMPLE_RATE
FMIN = 32.70319566257483
FMAX = 2134.0
OFFLINE_LEFT_FRAMES = OFFLINE_RIGHT_FRAMES = 60
OFFLINE_WINDOW_FRAMES = 250
FAST_WINDOW_FRAMES = 200
BOUNDED_WINDOW_FRAMES = 3000
LOCAL_OFFLINE_PAD_FRAMES = 400
WINDOW_FADE_FRAMES = 25
FAST_LEFT_FRAMES = 112
FAST_RIGHT_FRAMES = 4
SILENCE_PEAK = 1e-5

_WEIGHTS = {
    "hspe_offline_v2.1.0.onnx": (
        "hspe_offline.onnx",
        "73831bdde2f94ab31297d86fa36d8a76e4b8deb08d14509f46900338cf7695fd",
    ),
    "hspe_fast_v2.1.0.onnx": (
        "hspe_fast.onnx",
        "fcb28b09dc165072ca3610918f9cdc93bca7c72a6460aec3a5b652acd21fec35",
    ),
}

_VARIANT_FILES = {
    "offline": "hspe_offline_v2.1.0.onnx",
    "hspe": "hspe_offline_v2.1.0.onnx",
    "fast": "hspe_fast_v2.1.0.onnx",
    "hspe-fast": "hspe_fast_v2.1.0.onnx",
    "hspe_fast": "hspe_fast_v2.1.0.onnx",
}


def _to_mono(audio) -> np.ndarray:
    """Convert to mono float32 audio without unnecessary copies."""
    if torch.is_tensor(audio):
        audio = audio.detach().cpu().numpy()
    array = np.asarray(audio)
    dtype = array.dtype
    if not (np.issubdtype(dtype, np.integer) or np.issubdtype(dtype, np.floating)):
        raise TypeError(f"audio must be a real integer or float array, got {dtype}")
    if array.ndim == 2:
        if array.shape[1] == 0:
            raise ValueError("audio has no channels")
        channels = array.shape[1]
        array = (
            array[:, 0]
            if channels == 1
            else sum(array[:, c] for c in range(channels)) / channels
        )
    elif array.ndim > 2:
        array = array.squeeze()
        if array.ndim > 1:
            array = array.mean(axis=-1)
    if np.issubdtype(dtype, np.integer):
        full_scale = 2.0 ** (np.iinfo(dtype).bits - 1)
        offset = 0.0 if np.issubdtype(dtype, np.signedinteger) else full_scale
        array = (array - offset) / full_scale
    return np.ascontiguousarray(array, dtype=np.float32)


class HSPEPredictor:
    """
    HSPE / HSPE-Fast native 100 Hz ONNX pitch and calibrated confidence predictor.
    Supports offline (`hspe_offline_v2.1.0.onnx`, 6.58 MB) and causal low-latency
    (`hspe_fast_v2.1.0.onnx`, 0.96 MB, 40 ms lookahead) variants.
    """

    def __init__(
        self,
        model_path: str = None,
        variant: str = "offline",
        device: str = "cpu",
        threads: int = None,
        spin: bool = False,
    ):
        filename = _VARIANT_FILES.get(
            str(variant or "offline").strip().lower(), "hspe_offline_v2.1.0.onnx"
        )
        if model_path is None or not os.path.exists(model_path):
            candidates = [
                os.path.join("models", "predictors", filename),
                os.path.join(os.path.dirname(__file__), filename),
            ]
            for c in candidates:
                if os.path.exists(c):
                    model_path = c
                    break

        if model_path is None or not os.path.exists(model_path):
            target_path = os.path.join("models", "predictors", filename)
            os.makedirs(os.path.dirname(target_path), exist_ok=True)
            remote_name, digest = _WEIGHTS[filename]
            url = f"https://huggingface.co/IAHispano/HSPE/resolve/main/v2.1.0/{remote_name}"
            try:
                from backend.lib.tools.http_download import download_http

                print(f"Downloading HSPE ONNX model from {url}...")
                download_http(url, target_path, sha256=digest)
                model_path = target_path
            except Exception as e:
                raise FileNotFoundError(
                    f"HSPE ONNX model not found at '{target_path}' and download failed: {e}"
                )

        self.model_path = model_path
        self.device = str(device).lower()

        options = onnxruntime.SessionOptions()
        if threads is not None and threads > 0:
            options.intra_op_num_threads = int(threads)
        if not spin:
            options.add_session_config_entry("session.intra_op.allow_spinning", "0")

        providers = ["CPUExecutionProvider"]
        if (
            "cuda" in self.device
            and "CUDAExecutionProvider" in onnxruntime.get_available_providers()
        ):
            providers.insert(0, "CUDAExecutionProvider")

        self.session = onnxruntime.InferenceSession(
            self.model_path,
            options,
            providers=providers,
        )
        meta = self.session.get_modelmeta().custom_metadata_map or {}
        self._windowed_offline = meta.get("windowed_offline", "").lower() == "true"
        self.causal = meta.get("causal", "").strip().lower() in ("1", "true")
        self._fast_left_frames = int(meta.get("stream_left_frames", FAST_LEFT_FRAMES))

        has_state_io = self.causal and any(
            x.name == "history" for x in self.session.get_overridable_initializers()
        )
        self._bounded = meta.get("bounded_horizon", "").lower() == "true"
        self._local_rms = meta.get("local_offline_rms", "").lower() == "true"
        self._stateful = has_state_io and self._bounded

    def _run(self, audio, fmin, fmax, history, save_state):
        frames = max(1, len(audio) // HOP)
        if len(audio) < 2 * HOP:
            audio = np.pad(audio, (0, 2 * HOP - len(audio)))
        inputs = {
            "audio": audio[None, :].astype(np.float32, copy=False),
            "fmin": np.asarray(fmin, dtype=np.float32),
            "fmax": np.asarray(fmax, dtype=np.float32),
        }
        if history is not None:
            inputs["history"] = history
        names = ["pitch", "confidence"]
        if self._stateful and save_state:
            names.append("states")
        pitch, confidence, *states = self.session.run(names, inputs)
        pitch = np.asarray(pitch[0, :frames], dtype=np.float64)
        confidence = np.asarray(confidence[0, :frames], dtype=np.float64)
        n = len(confidence)
        if n > 0:
            if len(audio) >= n * HOP:
                hops = audio[: n * HOP].reshape(n, HOP)
                peaks = np.abs(hops).max(axis=1)
            else:
                peaks = np.full(
                    n,
                    float(np.abs(audio).max()) if len(audio) else 0.0,
                    dtype=np.float64,
                )
            confidence[peaks < SILENCE_PEAK] = 0.0
        return pitch, confidence, states[0] if states else None

    def detect(
        self,
        audio,
        sample_rate: int = SAMPLE_RATE,
        fmin: float = FMIN,
        fmax: float = FMAX,
    ):
        signal = _to_mono(audio)
        if signal.size == 0:
            return (
                np.zeros(0, dtype=np.float64),
                np.zeros(0, dtype=np.float64),
                np.zeros(0, dtype=np.float64),
            )

        if sample_rate != SAMPLE_RATE:
            try:
                import soxr

                signal = soxr.resample(signal, sample_rate, SAMPLE_RATE)
            except ImportError:
                import librosa

                signal = librosa.resample(
                    signal, orig_sr=sample_rate, target_sr=SAMPLE_RATE
                )
            signal = np.ascontiguousarray(signal, dtype=np.float32)
            if signal.size == 0:
                return (
                    np.zeros(0, dtype=np.float64),
                    np.zeros(0, dtype=np.float64),
                    np.zeros(0, dtype=np.float64),
                )

        fmin = max(FMIN, float(fmin))
        fmax = min(FMAX, float(fmax))
        if fmax <= fmin:
            fmin, fmax = FMIN, FMAX

        n = max(1, len(signal) // HOP)
        win_frames = FAST_WINDOW_FRAMES if self.causal else OFFLINE_WINDOW_FRAMES
        if self._bounded:
            win_frames = BOUNDED_WINDOW_FRAMES
        if self._windowed_offline or n <= win_frames:
            pitch, confidence, _ = self._run(signal, fmin, fmax, None, False)
        elif self._stateful:
            pitch = np.empty(n, dtype=np.float64)
            confidence = np.empty(n, dtype=np.float64)
            history = None
            for start in range(0, n, win_frames):
                end = min(start + win_frames, n)
                left = max(0, start - self._fast_left_frames)
                right = (end + FAST_RIGHT_FRAMES) * HOP if end < n else len(signal)
                pw, cw, states = self._run(
                    signal[left * HOP : right], fmin, fmax, history, end < n
                )
                pitch[start:end] = pw[start - left : end - left]
                confidence[start:end] = cw[start - left : end - left]
                if states is not None:
                    # Do not commit the four lookahead frames.
                    keep = max(0, end - self._fast_left_frames)
                    history = states[:, keep - left : end - left].copy()
        else:
            if self.causal:
                left_pad, right_pad = self._fast_left_frames, FAST_RIGHT_FRAMES
            elif self._local_rms:
                left_pad = right_pad = LOCAL_OFFLINE_PAD_FRAMES
            else:
                left_pad, right_pad = OFFLINE_LEFT_FRAMES, OFFLINE_RIGHT_FRAMES
            fade = min(WINDOW_FADE_FRAMES, win_frames // 2)
            step = win_frames - fade
            pitch = np.zeros(n, dtype=np.float64)
            confidence = np.zeros(n, dtype=np.float64)
            w_acc = np.zeros(n, dtype=np.float64)
            pos = 0
            while pos < n:
                end = min(pos + win_frames, n)
                left = max(0, pos - left_pad)
                right = (
                    min(len(signal), (end + right_pad) * HOP)
                    if end < n
                    else len(signal)
                )
                pw, cw, _ = self._run(
                    signal[left * HOP : right], fmin, fmax, None, False
                )
                ps = pw[pos - left : end - left]
                cs = cw[pos - left : end - left]
                m = len(ps)
                if m > 0:
                    w = np.ones(m, dtype=np.float64)
                    if pos > 0 and fade > 0:
                        k = min(fade, m)
                        w[:k] = np.linspace(0.5 / k, 1.0 - 0.5 / k, k)
                    if end < n and fade > 0:
                        k = min(fade, m)
                        w[m - k :] = np.minimum(
                            w[m - k :], np.linspace(1.0 - 0.5 / k, 0.5 / k, k)
                        )
                    sl = slice(pos, pos + m)
                    prev_w = w_acc[sl]
                    has_prev = prev_w > 0
                    tot_w = prev_w + w
                    agree = has_prev & (
                        np.abs(np.log(np.maximum(ps, 1.0) / np.maximum(pitch[sl], 1.0)))
                        < 0.12
                    )
                    p_dom = np.where(~has_prev | (w >= prev_w), ps, pitch[sl])
                    p_blend = np.exp(
                        (
                            prev_w * np.log(np.maximum(pitch[sl], 1.0))
                            + w * np.log(np.maximum(ps, 1.0))
                        )
                        / np.maximum(tot_w, 1e-12)
                    )
                    pitch[sl] = np.where(agree, p_blend, p_dom)
                    confidence[sl] = (prev_w * confidence[sl] + w * cs) / np.maximum(
                        tot_w, 1e-12
                    )
                    w_acc[sl] = tot_w
                if end == n:
                    break
                pos += step

        confidence = np.clip(confidence, 0.0, 1.0)
        timestamps = np.arange(len(pitch), dtype=np.float64) * FRAME_PERIOD
        return timestamps, pitch, confidence

    def infer_from_audio_with_vuv(
        self,
        audio,
        sample_rate: int = SAMPLE_RATE,
        p_len: int = None,
        hop_size: int = HOP,
        f0_min: float = 50.0,
        f0_max: float = 1100.0,
        thred: float = 0.5,
    ):
        """Return ``(f0, vuv_conf)`` aligned to the target timeline (native 100 Hz when hop_size=160)."""
        signal = _to_mono(audio)
        if p_len is None:
            p_len = len(signal) // hop_size

        if p_len <= 0:
            z = np.zeros(0, dtype=np.float64)
            return z, z.astype(np.float32)

        if signal.size == 0:
            return np.zeros(p_len, dtype=np.float64), np.zeros(p_len, dtype=np.float32)

        timestamps, pitch, confidence = self.detect(
            signal,
            sample_rate=sample_rate,
            fmin=f0_min,
            fmax=f0_max,
        )
        if len(timestamps) == 0:
            return np.zeros(p_len, dtype=np.float64), np.zeros(p_len, dtype=np.float32)

        threshold = float(thred) if thred is not None else 0.5
        if sample_rate == SAMPLE_RATE and hop_size == HOP:
            if len(pitch) >= p_len:
                p_out = pitch[:p_len]
                c_out = confidence[:p_len]
            else:
                pad = p_len - len(pitch)
                p_out = np.pad(pitch, (0, pad), mode="edge")
                c_out = np.pad(confidence, (0, pad), mode="edge")
            f0 = np.where(
                (c_out >= threshold) & np.isfinite(p_out) & (p_out > 0), p_out, 0.0
            ).astype(np.float64)
            return f0, c_out.astype(np.float32)

        target_timestamps = np.arange(p_len, dtype=np.float64) * (
            hop_size / sample_rate
        )
        conf_interp = np.interp(
            target_timestamps, timestamps, confidence, left=0.0, right=0.0
        )
        voiced = (confidence >= threshold) & np.isfinite(pitch) & (pitch > 0)
        if np.any(voiced):
            f0 = np.exp2(
                np.interp(target_timestamps, timestamps[voiced], np.log2(pitch[voiced]))
            )
            f0[conf_interp < threshold] = 0.0
        else:
            f0 = np.zeros(p_len, dtype=np.float64)
        return f0, conf_interp.astype(np.float32)

    def infer_from_audio(
        self,
        audio,
        sample_rate: int = SAMPLE_RATE,
        p_len: int = None,
        hop_size: int = HOP,
        f0_min: float = 50.0,
        f0_max: float = 1100.0,
        thred: float = 0.5,
    ) -> np.ndarray:
        f0, _ = self.infer_from_audio_with_vuv(
            audio,
            sample_rate=sample_rate,
            p_len=p_len,
            hop_size=hop_size,
            f0_min=f0_min,
            f0_max=f0_max,
            thred=thred,
        )
        return f0

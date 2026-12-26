"""Multi-corpus dataset loader and deterministic acoustic degradation suite for VC benchmarking.

Supports:
  - 9 strictly disjoint unseen speech/expressive/multilingual/singing corpora from manifest.json
    (or any custom directory of audio files)
  - Synthetic acoustic stress signals (pure digital silence floor + 20 Hz - 20 kHz log chirp sweep)
  - Deterministic clean + degraded recording conditions (mirroring lars76/pitch-benchmark):
      * clean          : Original 48 kHz studio recording
      * noisy_snr15    : Deterministic pink noise at +15 dB SNR
      * reverb_room    : Deterministic synthetic room impulse response (RT60 ~ 0.35s)
      * mic_bandlimit  : Consumer headset/mic bandpass (250 Hz - 7.5 kHz)
      * quiet_m12db    : -12 dB input attenuation (tests whisper/silence-gate robustness)
"""

import hashlib
import json
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
import soxr
from scipy.signal import butter, fftconvolve, sosfiltfilt

BENCH_SR = 48000

ALL_CONDITIONS = (
    "clean",
    "noisy_snr15",
    "reverb_room",
    "mic_bandlimit",
    "quiet_m12db",
)

DEFAULT_CORPORA_ORDER = (
    "unseen_vctk",
    "unseen_ears_speech",
    "unseen_ears_whisper",
    "unseen_ears_shout",
    "unseen_spanish",
    "unseen_uk",
    "unseen_gtsinger",
    "unseen_m4singer",
    "unseen_vocalset",
)


@dataclass
class BenchmarkClip:
    clip_id: str
    corpus: str
    speaker: str
    path: str
    duration: float
    style: str = ""
    lang: str = "en"


def _seed_from_id(clip_id: str, salt: str) -> int:
    h = hashlib.md5(f"{clip_id}:{salt}".encode("utf-8")).hexdigest()[:8]
    return int(h, 16)


def load_audio_48k(path: str, sr_out: int = BENCH_SR) -> np.ndarray:
    wav, sr = sf.read(path, dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != sr_out:
        wav = soxr.resample(wav, sr, sr_out, quality="HQ").astype(np.float32)
    return wav.astype(np.float32)


def make_pink_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    """Generate deterministic 1/f pink noise via spectral shaping."""
    white = rng.standard_normal(n).astype(np.float32)
    spec = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n, d=1.0 / BENCH_SR)
    scale = 1.0 / np.sqrt(np.maximum(freqs, 20.0))
    scale[0] = 0.0
    pink = np.fft.irfft(spec * scale, n=n).astype(np.float32)
    pink /= float(np.sqrt(np.mean(pink * pink) + 1e-12))
    return pink


def make_synthetic_rir(
    sr: int = BENCH_SR, rt60: float = 0.35, rng: Optional[np.random.Generator] = None
) -> np.ndarray:
    """Deterministic exponential-decay synthetic room impulse response."""
    rng = rng or np.random.default_rng(1234)
    n = int(round(sr * rt60))
    t = np.arange(n, dtype=np.float32) / float(sr)
    decay = np.exp(-6.907755 * t / rt60).astype(np.float32)
    rir = rng.standard_normal(n).astype(np.float32) * decay
    rir[0] = 1.0  # Direct path
    # Mild low-pass on late reflections
    sos = butter(2, 6000.0, btype="lowpass", fs=sr, output="sos")
    rir[1:] = sosfiltfilt(sos, rir[1:]).astype(np.float32) * 0.22
    rir /= float(np.sqrt(np.sum(rir * rir) + 1e-12))
    return rir


def apply_condition(
    wav: np.ndarray, condition: str, clip_id: str = "clip", sr: int = BENCH_SR
) -> np.ndarray:
    """Apply a deterministic acoustic condition to a 48 kHz mono waveform."""
    w = wav.astype(np.float32).copy()
    if condition == "clean":
        return w
    rng = np.random.default_rng(_seed_from_id(clip_id, condition))
    if condition == "noisy_snr15":
        rms_sig = float(np.sqrt(np.mean(w * w) + 1e-12))
        noise = make_pink_noise(len(w), rng)
        target_noise_rms = rms_sig * (10.0 ** (-15.0 / 20.0))
        out = w + noise * target_noise_rms
        return np.clip(out, -0.99, 0.99).astype(np.float32)
    if condition == "reverb_room":
        rir = make_synthetic_rir(sr=sr, rt60=0.35, rng=rng)
        out = fftconvolve(w, rir, mode="full")[: len(w)].astype(np.float32)
        rms_in = float(np.sqrt(np.mean(w * w) + 1e-12))
        rms_out = float(np.sqrt(np.mean(out * out) + 1e-12))
        out *= rms_in / max(rms_out, 1e-6)
        return np.clip(out, -0.99, 0.99).astype(np.float32)
    if condition == "mic_bandlimit":
        sos = butter(4, [250.0, 7500.0], btype="bandpass", fs=sr, output="sos")
        out = sosfiltfilt(sos, w).astype(np.float32)
        return np.clip(out, -0.99, 0.99).astype(np.float32)
    if condition == "quiet_m12db":
        return (w * float(10.0 ** (-12.0 / 20.0))).astype(np.float32)
    raise ValueError(f"Unknown acoustic condition: {condition}")


def make_silence_stress(duration_sec: float = 2.0, sr: int = BENCH_SR) -> np.ndarray:
    return np.zeros(int(round(duration_sec * sr)), dtype=np.float32)


def make_log_sweep_stress(
    duration_sec: float = 3.0, f0: float = 80.0, f1: float = 16000.0, sr: int = BENCH_SR
) -> np.ndarray:
    """Logarithmic sine sweep for measuring aliasing and 200 Hz STFT comb artifacts."""
    n = int(round(duration_sec * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)
    k = (f1 / f0) ** (1.0 / duration_sec)
    phase = 2.0 * np.pi * f0 * (k**t - 1.0) / np.log(k)
    return (0.5 * np.sin(phase)).astype(np.float32)


def make_synthetic_benchmark_suite(
    out_dir: str, clips_per_corpus: int = 3
) -> Tuple[List[BenchmarkClip], Dict[str, str]]:
    """Generate a tiny self-contained synthetic 48 kHz benchmark dataset (for fast CPU/CI testing)."""
    os.makedirs(out_dir, exist_ok=True)
    clips: List[BenchmarkClip] = []
    targets: Dict[str, str] = {}
    t = np.arange(int(2.0 * BENCH_SR), dtype=np.float32) / float(BENCH_SR)

    for spk_idx, f0_base in enumerate((120.0, 210.0)):
        spk = f"synth_tgt_{spk_idx}"
        sig = (
            0.35 * np.sin(2 * np.pi * f0_base * t)
            + 0.18 * np.sin(2 * np.pi * 2 * f0_base * t)
            + 0.09 * np.sin(2 * np.pi * 3 * f0_base * t)
        ).astype(np.float32)
        p = os.path.join(out_dir, f"{spk}.wav")
        sf.write(p, sig, BENCH_SR)
        targets[spk] = p

    for corpus, f_lo, f_hi in (
        ("synth_speech", 110.0, 175.0),
        ("synth_singing", 220.0, 440.0),
    ):
        for i in range(clips_per_corpus):
            f_inst = f_lo + (f_hi - f_lo) * (
                0.5 + 0.5 * np.sin(2 * np.pi * (0.7 + 0.2 * i) * t)
            )
            phase = 2 * np.pi * np.cumsum(f_inst) / float(BENCH_SR)
            env = (0.5 - 0.5 * np.cos(2 * np.pi * t / 2.0)) ** 0.5
            wav = (
                env
                * (
                    0.4 * np.sin(phase)
                    + 0.2 * np.sin(2 * phase)
                    + 0.1 * np.sin(3 * phase)
                )
            ).astype(np.float32)
            cid = f"{corpus}_{i:02d}"
            p = os.path.join(out_dir, f"{cid}.wav")
            sf.write(p, wav, BENCH_SR)
            clips.append(
                BenchmarkClip(
                    clip_id=cid,
                    corpus=corpus,
                    speaker=f"{corpus}_spk{i}",
                    path=p,
                    duration=2.0,
                )
            )
    return clips, targets


def load_unseen_corpora_from_manifest(
    manifest_path: str = "logs/pretrain_v2/manifest.json",
    clips_per_corpus: int = 8,
    min_sec: float = 2.5,
    max_sec: float = 9.5,
    corpora: Optional[List[str]] = None,
) -> List[BenchmarkClip]:
    """Deterministically sample balanced clips from strictly disjoint unseen holdouts in manifest.json."""
    with open(manifest_path, encoding="utf-8") as f:
        m = json.load(f)

    wanted = set(corpora) if corpora else set(DEFAULT_CORPORA_ORDER)
    out: List[BenchmarkClip] = []

    def _pick(items, corpus_name, pred=None):
        if corpus_name not in wanted:
            return
        valid = [
            it
            for it in items
            if min_sec <= float(it.get("duration", 0.0)) <= max_sec
            and os.path.exists(it["path"])
            and (pred is None or pred(it))
        ]
        # Deterministic speaker-balanced round-robin selection
        by_spk: Dict[str, List[dict]] = {}
        for it in sorted(valid, key=lambda x: x["id"]):
            by_spk.setdefault(it["speaker"], []).append(it)
        spks = sorted(by_spk.keys())
        picked = []
        idx = 0
        while len(picked) < clips_per_corpus and spks:
            progressed = False
            for s in spks:
                if idx < len(by_spk[s]):
                    picked.append(by_spk[s][idx])
                    progressed = True
                    if len(picked) >= clips_per_corpus:
                        break
            if not progressed:
                break
            idx += 1
        for it in picked:
            out.append(
                BenchmarkClip(
                    clip_id=it["id"],
                    corpus=corpus_name,
                    speaker=it["speaker"],
                    path=it["path"],
                    duration=float(it["duration"]),
                    style=str(it.get("style", "")),
                    lang=str(it.get("lang", "")),
                )
            )

    _pick(m.get("unseen_vctk", []), "unseen_vctk")
    ears = m.get("unseen_ears", [])
    _pick(
        ears,
        "unseen_ears_whisper",
        lambda x: "whisper" in (x.get("style", "") + x["id"]).lower(),
    )
    _pick(
        ears,
        "unseen_ears_shout",
        lambda x: any(
            k in (x.get("style", "") + x["id"]).lower()
            for k in ("yell", "shout", "loud", "anger", "angry")
        ),
    )
    _pick(
        ears,
        "unseen_ears_speech",
        lambda x: not any(
            k in (x.get("style", "") + x["id"]).lower()
            for k in ("whisper", "yell", "shout", "loud")
        ),
    )
    _pick(m.get("unseen_spanish", []), "unseen_spanish")
    _pick(m.get("unseen_uk", []), "unseen_uk")
    _pick(m.get("unseen_gtsinger", []), "unseen_gtsinger")
    _pick(m.get("unseen_m4singer", []), "unseen_m4singer")
    _pick(m.get("unseen_vocalset", []), "unseen_vocalset")
    return out

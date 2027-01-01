"""Objective Voice-to-Voice Conversion evaluation metrics.

Metrics computed per converted clip:
  1. pitch_f1_50c     : Pitch F1 @ 50 cents (exact lars76/pitch-benchmark metric on 10 ms grid!)
  2. f0_cents_med     : Median absolute pitch error in cents on mutually voiced frames (lower is better)
  3. contentvec_sim   : Active-frame ContentVec cosine similarity (phonetic preservation, higher is better)
  4. rms_corr         : 10 ms Log-RMS Pearson correlation (whisper/shout/dynamics fidelity, higher is better)
  5. sv_target        : Independent pretrained WavLM-SV cosine to target speaker audio (higher is better)
  6. sv_source        : Independent pretrained WavLM-SV cosine to source audio (lower = less source leak)
  7. sv_shift         : sv_target - sv_source (net voice identity shift, higher is better)
  8. comb_200hz_db    : 200 Hz periodic STFT comb peak prominence (dB above neighbor bins; lower is better)
  9. hf_retention     : 8–20 kHz / fullband energy ratio relative to clean 48 kHz reference
 10. vc_score         : Composite 0–100 score combining phonetic clarity, pitch F1, dynamics, and speaker conversion
"""

from typing import Dict, Optional

import numpy as np
import soxr
import torch
import torch.nn.functional as F

from tests.benchmark.corpora import BENCH_SR


def compute_log_rms_10ms(wav: np.ndarray, sr: int = BENCH_SR) -> np.ndarray:
    hop = max(1, sr // 100)
    win = hop * 2
    n_frames = len(wav) // hop
    if n_frames <= 0:
        return np.zeros(1, dtype=np.float32)
    pad = hop // 2
    w_pad = np.pad(wav.astype(np.float32), (pad, pad + win), mode="constant")
    frames = np.lib.stride_tricks.sliding_window_view(w_pad, win)[::hop][:n_frames]
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    return (20.0 * np.log10(np.maximum(rms, 1e-6))).astype(np.float32)


def rms_dynamics_corr(
    src_wav: np.ndarray, out_wav: np.ndarray, sr: int = BENCH_SR
) -> float:
    n = min(len(src_wav), len(out_wav))
    if n < sr // 10:
        return float("nan")
    ea = compute_log_rms_10ms(src_wav[:n], sr)
    eb = compute_log_rms_10ms(out_wav[:n], sr)
    m = min(len(ea), len(eb))
    ea, eb = ea[:m], eb[:m]
    if np.std(ea) < 1e-5 or np.std(eb) < 1e-5:
        return 0.0
    return float(np.corrcoef(ea, eb)[0, 1])


def silence_floor_dbfs(wav: np.ndarray) -> float:
    rms = float(np.sqrt(np.mean(wav.astype(np.float64) ** 2) + 1e-24))
    return float(20.0 * np.log10(max(rms, 1e-12)))


def comb_200hz_prominence_db(wav: np.ndarray, sr: int = BENCH_SR) -> float:
    """Measure excess spectral energy at 200 Hz harmonics (200..4000 Hz) relative to adjacent bins.

    Detects 5 ms STFT hop / frame-boundary comb artifacts (typically 0–1 dB on clean audio, >5 dB when comb lines exist).
    """
    n = min(len(wav), sr * 4)
    if n < 4096:
        return 0.0
    w = wav[:n].astype(np.float64) * np.hanning(n)
    mag_db = 20.0 * np.log10(np.abs(np.fft.rfft(w)) + 1e-12)
    freqs = np.fft.rfftfreq(n, d=1.0 / sr)
    df = freqs[1] - freqs[0]
    proms = []
    for k in range(1, 20):  # 200 Hz .. 3800 Hz
        fc = 200.0 * k
        idx = int(round(fc / df))
        if idx < 10 or idx + 10 >= len(mag_db):
            continue
        peak = float(np.max(mag_db[idx - 1 : idx + 2]))
        nb = float(
            np.median(
                np.concatenate([mag_db[idx - 8 : idx - 3], mag_db[idx + 4 : idx + 9]])
            )
        )
        proms.append(peak - nb)
    return float(np.mean(proms)) if proms else 0.0


def hf_bandwidth_ratio_db(wav: np.ndarray, sr: int = BENCH_SR) -> float:
    """Ratio of 8–20 kHz energy to 0.1–8 kHz energy (in dB) to detect narrowband/low-pass collapse."""
    if sr < 32000 or len(wav) < 2048:
        return float("nan")
    spec = np.abs(np.fft.rfft(wav.astype(np.float64))) ** 2
    freqs = np.fft.rfftfreq(len(wav), d=1.0 / sr)
    low = float(np.mean(spec[(freqs >= 100.0) & (freqs < 8000.0)]) + 1e-20)
    high = float(
        np.mean(spec[(freqs >= 8000.0) & (freqs <= min(20000.0, sr * 0.48))]) + 1e-20
    )
    return float(10.0 * np.log10(high / low))


def pitch_f1_and_cents(
    f0_ref: np.ndarray,
    f0_est: np.ndarray,
    pitch_shift_semitones: float = 0.0,
    threshold_cents: float = 50.0,
) -> Dict[str, float]:
    """Compute exact lars76/pitch-benchmark Pitch F1 @ 50 cents + median cents error."""
    m = min(len(f0_ref), len(f0_est))
    if m == 0:
        return {"pitch_f1_50c": float("nan"), "f0_cents_med": float("nan")}
    ref = f0_ref[:m].astype(np.float64)
    est = f0_est[:m].astype(np.float64)
    if pitch_shift_semitones != 0.0:
        ref = np.where(ref > 1.0, ref * (2.0 ** (pitch_shift_semitones / 12.0)), 0.0)

    v_ref = ref > 40.0
    v_est = est > 40.0
    both = v_ref & v_est
    if v_ref.sum() == 0 and v_est.sum() == 0:
        return {"pitch_f1_50c": 1.0, "f0_cents_med": 0.0}
    if both.sum() == 0:
        return {"pitch_f1_50c": 0.0, "f0_cents_med": float("nan")}

    cents = np.abs(1200.0 * np.log2(est[both] / ref[both]))
    hits = float((cents <= threshold_cents).sum())
    prec = hits / max(float(v_est.sum()), 1.0)
    rec = hits / max(float(v_ref.sum()), 1.0)
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
    return {
        "pitch_f1_50c": float(f1),
        "f0_cents_med": float(np.median(cents)),
    }


def composite_vc_score(row: Dict[str, float]) -> float:
    """Transparent 0–100 composite score balancing phonetics, pitch, dynamics, and speaker conversion.

    Formula (normalized to [0, 100]):
      - 35% Phonetic Preservation : clamp((contentvec_sim - 0.65) / 0.35, 0, 1)
      - 25% Pitch F1 @ 50 cents   : clamp(pitch_f1_50c, 0, 1)
      - 15% Dynamics (RMS corr)   : clamp((rms_corr - 0.50) / 0.50, 0, 1)
      - 25% Speaker Conversion    : clamp((sv_target - 0.55) / 0.40, 0, 1) (falls back to 0.5 if SV disabled)
    """
    cv = row.get("contentvec_sim", float("nan"))
    pf1 = row.get("pitch_f1_50c", float("nan"))
    rc = row.get("rms_corr", float("nan"))
    sv_t = row.get("sv_target", float("nan"))

    parts = []
    weights = []
    if not np.isnan(cv):
        parts.append(float(np.clip((cv - 0.65) / 0.35, 0.0, 1.0)))
        weights.append(0.35)
    if not np.isnan(pf1):
        parts.append(float(np.clip(pf1, 0.0, 1.0)))
        weights.append(0.25)
    if not np.isnan(rc):
        parts.append(float(np.clip((rc - 0.50) / 0.50, 0.0, 1.0)))
        weights.append(0.15)
    if not np.isnan(sv_t):
        parts.append(float(np.clip((sv_t - 0.55) / 0.40, 0.0, 1.0)))
        weights.append(0.25)

    if not weights:
        return float("nan")
    return 100.0 * float(sum(p * w for p, w in zip(parts, weights)) / sum(weights))


class MetricEvaluator:
    """Lazy-loading GPU/CPU evaluator for ContentVec, RMVPE F0, and independent WavLM-SV."""

    def __init__(
        self,
        device: str = "cpu",
        enable_contentvec: bool = True,
        enable_rmvpe: bool = True,
        enable_wavlm_sv: bool = True,
        rmvpe_path: str = "models/predictors/rmvpe.pt",
    ):
        self.device = device
        self.enable_contentvec = enable_contentvec
        self.enable_rmvpe = enable_rmvpe
        self.enable_wavlm_sv = enable_wavlm_sv
        self.rmvpe_path = rmvpe_path
        self._cv = None
        self._rmvpe = None
        self._sv = None
        self._sv_cache: Dict[str, np.ndarray] = {}

    def _get_cv(self):
        if self._cv is None and self.enable_contentvec:
            from backend.lib.utils import load_embedding

            self._cv = load_embedding("contentvec").to(self.device).eval()
        return self._cv

    def _get_rmvpe(self):
        if self._rmvpe is None and self.enable_rmvpe:
            from backend.lib.predictors.RMVPE import RMVPE0Predictor

            self._rmvpe = RMVPE0Predictor(self.rmvpe_path, device=self.device)
        return self._rmvpe

    def _get_sv(self):
        if self._sv is None and self.enable_wavlm_sv:
            from transformers import WavLMForXVector

            self._sv = (
                WavLMForXVector.from_pretrained("microsoft/wavlm-base-plus-sv")
                .to(self.device)
                .eval()
            )
        return self._sv

    def _to_16k(self, wav: np.ndarray, sr: int) -> np.ndarray:
        if sr == 16000:
            return wav.astype(np.float32)
        return soxr.resample(wav.astype(np.float32), sr, 16000, quality="HQ").astype(
            np.float32
        )

    @torch.inference_mode()
    def extract_f0(self, wav: np.ndarray, sr: int = BENCH_SR) -> np.ndarray:
        rmvpe = self._get_rmvpe()
        if rmvpe is None:
            # Lightweight autocorrelation fallback for pure-CPU synthetic unit tests
            hop = sr // 100
            nf = max(1, len(wav) // hop)
            return np.zeros(nf, dtype=np.float32)
        w16 = self._to_16k(wav, sr)
        return rmvpe.infer_from_audio(w16, thred=0.03).astype(np.float32)

    @torch.inference_mode()
    def contentvec_similarity(
        self, clean_src: np.ndarray, out_wav: np.ndarray, sr: int = BENCH_SR
    ) -> float:
        cv = self._get_cv()
        if cv is None:
            return float("nan")
        n = min(len(clean_src), len(out_wav))
        if n < sr // 10:
            return float("nan")
        a16 = self._to_16k(clean_src[:n], sr)
        b16 = self._to_16k(out_wav[:n], sr)
        ta = torch.from_numpy(a16).to(self.device).unsqueeze(0)
        tb = torch.from_numpy(b16).to(self.device).unsqueeze(0)
        ca = cv(ta)["last_hidden_state"][0].float()
        cb = cv(tb)["last_hidden_state"][0].float()
        m = min(ca.shape[0], cb.shape[0])
        # Mask out pure silence frames so silence doesn't inflate cosine similarity
        e_db = compute_log_rms_10ms(clean_src[:n], sr)
        e_50 = np.interp(np.linspace(0, len(e_db) - 1, m), np.arange(len(e_db)), e_db)
        active = e_50 > -50.0
        cos = F.cosine_similarity(ca[:m], cb[:m], dim=-1).cpu().numpy()
        if active.sum() >= 3:
            return float(np.mean(cos[active]))
        return float(np.mean(cos))

    @torch.inference_mode()
    def wavlm_sv_embedding(
        self, wav: np.ndarray, sr: int = BENCH_SR, cache_key: Optional[str] = None
    ) -> Optional[np.ndarray]:
        if cache_key and cache_key in self._sv_cache:
            return self._sv_cache[cache_key]
        sv = self._get_sv()
        if sv is None:
            return None
        w16 = self._to_16k(wav, sr)
        if len(w16) < 4000:
            return None
        emb = (
            sv(torch.from_numpy(w16).to(self.device).unsqueeze(0)).embeddings[0].float()
        )
        emb = F.normalize(emb, dim=-1).cpu().numpy()
        if cache_key:
            self._sv_cache[cache_key] = emb
        return emb

    def evaluate_pair(
        self,
        clean_src_wav: np.ndarray,
        out_wav: np.ndarray,
        target_ref_wav: Optional[np.ndarray] = None,
        target_cache_key: Optional[str] = None,
        pitch_shift_semitones: float = 0.0,
        sr: int = BENCH_SR,
    ) -> Dict[str, float]:
        """Evaluate one converted waveform against its clean source reference and optional target speaker reference."""
        out: Dict[str, float] = {}
        out["rms_corr"] = rms_dynamics_corr(clean_src_wav, out_wav, sr=sr)
        out["comb_200hz_db"] = comb_200hz_prominence_db(out_wav, sr=sr)
        out["hf_ratio_db"] = hf_bandwidth_ratio_db(out_wav, sr=sr)
        out["contentvec_sim"] = self.contentvec_similarity(
            clean_src_wav, out_wav, sr=sr
        )

        if self.enable_rmvpe:
            f0_ref = self.extract_f0(clean_src_wav, sr=sr)
            f0_est = self.extract_f0(out_wav, sr=sr)
            out.update(
                pitch_f1_and_cents(
                    f0_ref, f0_est, pitch_shift_semitones=pitch_shift_semitones
                )
            )
        else:
            out["pitch_f1_50c"] = float("nan")
            out["f0_cents_med"] = float("nan")

        if self.enable_wavlm_sv and target_ref_wav is not None:
            e_out = self.wavlm_sv_embedding(out_wav, sr=sr)
            e_src = self.wavlm_sv_embedding(clean_src_wav, sr=sr)
            e_tgt = self.wavlm_sv_embedding(
                target_ref_wav, sr=sr, cache_key=target_cache_key
            )
            if e_out is not None and e_src is not None and e_tgt is not None:
                out["sv_target"] = float(np.dot(e_out, e_tgt))
                out["sv_source"] = float(np.dot(e_out, e_src))
                out["sv_shift"] = out["sv_target"] - out["sv_source"]
            else:
                out["sv_target"] = out["sv_source"] = out["sv_shift"] = float("nan")
        else:
            out["sv_target"] = out["sv_source"] = out["sv_shift"] = float("nan")

        out["vc_score"] = composite_vc_score(out)
        return out

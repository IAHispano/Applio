"""Curated TensorBoard telemetry, audio previews, and spectrogram diagnostics for HSVC training.

Shared by both:
  - `backend/architectures/hsvc/train.py` (Applio Gradio/CLI fine-tuning & scratch pretraining)
  - `backend/architectures/hsvc/pretrain.py` (Large-scale multi-corpus base pretraining)

Organizes TensorBoard into clean, intuitive sections:
  - `01_Overview/`                  : Headline perceptual & stability curves (Mel, STFT, GAN, RMS corr, Silence dBFS)
  - `02_Spectral_And_GAN/`          : Full loss decomposition (SC, Delta, RMS, Silence, Adv, FM, HF/Sub balance error)
  - `03_Disentanglement_And_Swap/`  : Multi-speaker swap accuracy, Critic acc, GRL, ContentVec hinge, HF/Sub band gaps
  - `04_Optimization_And_System/`   : Learning rates, gradient norms, step ms, xRT throughput, GPU VRAM
  - `Custom Scalars` tab            : Pre-built multi-line comparison charts (Spectral, GAN balance, Swap, Grads)
  - `audio/`                        : Ground truth (pinned once), EMA reconstruction, and cross-speaker swap previews
  - `spectrogram/`                  : 3-panel GT vs EMA Recon vs Signed dB Error + 6-band spectral balance chart
  - `Text` tab                      : `Run_Summary` card + `Metric_Guide` healthy-range cheat sheet
"""

import io
from typing import Any, Dict, Optional

import numpy as np
import torch


def _compute_log_rms_corr(ref_wav: np.ndarray, est_wav: np.ndarray, sr: int) -> float:
    hop = max(1, sr // 100)
    win = hop * 2
    n = min(len(ref_wav), len(est_wav))
    n_frames = n // hop
    if n_frames < 5:
        return float("nan")
    pad = hop // 2
    a_pad = np.pad(ref_wav[:n].astype(np.float32), (pad, pad + win), mode="constant")
    b_pad = np.pad(est_wav[:n].astype(np.float32), (pad, pad + win), mode="constant")
    fa = np.lib.stride_tricks.sliding_window_view(a_pad, win)[::hop][:n_frames]
    fb = np.lib.stride_tricks.sliding_window_view(b_pad, win)[::hop][:n_frames]
    ea = 20.0 * np.log10(np.sqrt(np.mean(fa * fa, axis=1) + 1e-12) + 1e-6)
    eb = 20.0 * np.log10(np.sqrt(np.mean(fb * fb, axis=1) + 1e-12) + 1e-6)
    if np.std(ea) < 1e-5 or np.std(eb) < 1e-5:
        return 0.0
    return float(np.corrcoef(ea, eb)[0, 1])


def _compute_silence_dbfs(wav: np.ndarray, energy_db: np.ndarray, hop_in: int) -> float:
    sil_frames = np.where(energy_db < -62.0)[0]
    if len(sil_frames) == 0:
        return float("nan")
    chunks = []
    for idx in sil_frames:
        s0 = idx * hop_in
        s1 = min(len(wav), s0 + hop_in)
        if s1 > s0:
            chunks.append(wav[s0:s1])
    if not chunks:
        return float("nan")
    cat = np.concatenate(chunks).astype(np.float64)
    rms = float(np.sqrt(np.mean(cat * cat) + 1e-24))
    return float(20.0 * np.log10(max(rms, 1e-12)))


def _compute_active_band_errors(
    ref_wav: np.ndarray,
    est_wav: np.ndarray,
    sr: int,
    energy_db: Optional[np.ndarray] = None,
    hop_in: int = 480,
) -> Dict[str, float]:
    """Signed dB error (est - ref) in Sub (60-150 Hz) and HF Air (8-20 kHz) on active speech frames."""
    n = min(len(ref_wav), len(est_wav))
    if n < 1024:
        return {}
    ref_s = ref_wav[:n].astype(np.float64)
    est_s = est_wav[:n].astype(np.float64)
    if energy_db is not None and len(energy_db) > 0:
        act_frames = np.where(energy_db > -55.0)[0]
        if len(act_frames) >= 4:
            ref_parts = []
            est_parts = []
            for idx in act_frames:
                s0 = idx * hop_in
                s1 = min(n, s0 + hop_in)
                if s1 > s0:
                    ref_parts.append(ref_s[s0:s1])
                    est_parts.append(est_s[s0:s1])
            if ref_parts:
                ref_s = np.concatenate(ref_parts)
                est_s = np.concatenate(est_parts)
    if len(ref_s) < 512:
        return {}
    S_ref = np.abs(np.fft.rfft(ref_s)) ** 2
    S_est = np.abs(np.fft.rfft(est_s)) ** 2
    freqs = np.fft.rfftfreq(len(ref_s), d=1.0 / sr)
    nyq = sr * 0.49
    out: Dict[str, float] = {}
    m_sub = (freqs >= 60.0) & (freqs <= 150.0)
    if m_sub.any():
        e_r = 10.0 * np.log10(float(np.mean(S_ref[m_sub])) + 1e-20)
        e_e = 10.0 * np.log10(float(np.mean(S_est[m_sub])) + 1e-20)
        out["sub_balance_err_db"] = float(e_e - e_r)
    if nyq > 8500.0:
        m_hf = (freqs >= 8000.0) & (freqs <= min(20000.0, nyq))
        if m_hf.any():
            e_r = 10.0 * np.log10(float(np.mean(S_ref[m_hf])) + 1e-20)
            e_e = 10.0 * np.log10(float(np.mean(S_est[m_hf])) + 1e-20)
            out["hf_balance_err_db"] = float(e_e - e_r)
    return out


def _stft_db(wav: np.ndarray, n_fft: int = 1024, hop: int = 240) -> np.ndarray:
    w = wav.astype(np.float32)
    if len(w) < n_fft:
        w = np.pad(w, (0, n_fft - len(w)))
    win = np.hanning(n_fft).astype(np.float32)
    n_frames = 1 + (len(w) - n_fft) // hop
    frames = np.lib.stride_tricks.sliding_window_view(w, n_fft)[::hop][:n_frames] * win[None, :]
    mag = np.abs(np.fft.rfft(frames, axis=1)).T  # [F, T]
    return (20.0 * np.log10(mag + 1e-5)).astype(np.float32)


def _band_profile_db(wav: np.ndarray, sr: int) -> Dict[str, float]:
    w = wav.astype(np.float64)
    if len(w) < 512:
        return {}
    S = np.abs(np.fft.rfft(w)) ** 2
    freqs = np.fft.rfftfreq(len(w), d=1.0 / sr)
    nyq = sr * 0.49
    bands = [
        ("60-150Hz", 60.0, 150.0),
        ("150-320Hz", 150.0, 320.0),
        ("320-1kHz", 320.0, 1000.0),
        ("1-4kHz", 1000.0, 4000.0),
        ("4-8kHz", 4000.0, min(8000.0, nyq)),
        ("8-20kHz", 8000.0, min(20000.0, nyq)),
    ]
    out = {}
    for label, lo, hi in bands:
        if lo >= nyq:
            continue
        mask = (freqs >= lo) & (freqs <= hi)
        if mask.any():
            out[label] = float(10.0 * np.log10(float(np.mean(S[mask])) + 1e-20))
    return out


def _render_spec_comparison_figure(
    gt_wav: np.ndarray,
    est_wav: np.ndarray,
    sr: int,
    title_est: str = "EMA Reconstruction",
    step: int = 0,
) -> Optional[np.ndarray]:
    """Render a 3-panel spectrogram (GT, Est, Signed Error dB) to an RGB uint8 HWC array."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.image as mpimg
        import matplotlib.pyplot as plt
    except Exception:
        return None

    n = min(len(gt_wav), len(est_wav))
    s_gt = _stft_db(gt_wav[:n], n_fft=1024, hop=max(1, sr // 200))
    s_est = _stft_db(est_wav[:n], n_fft=1024, hop=max(1, sr // 200))
    m = min(s_gt.shape[1], s_est.shape[1])
    s_gt, s_est = s_gt[:, :m], s_est[:, :m]
    diff = s_est - s_gt

    rms_c = _compute_log_rms_corr(gt_wav[:n], est_wav[:n], sr)
    spec_mae = float(np.mean(np.abs(diff)))
    stats_str = f"RMS Corr {rms_c:.3f} · Spec MAE {spec_mae:.1f} dB" if np.isfinite(rms_c) else f"Spec MAE {spec_mae:.1f} dB"

    vmax = float(np.percentile(s_gt, 99.5))
    vmin = vmax - 75.0
    dur = n / float(sr)
    nyq_khz = (sr / 2.0) / 1000.0

    fig, axes = plt.subplots(3, 1, figsize=(9.5, 7.2), dpi=110, sharex=True)
    extent = [0.0, dur, 0.0, nyq_khz]

    im0 = axes[0].imshow(s_gt, origin="lower", aspect="auto", cmap="magma", vmin=vmin, vmax=vmax, extent=extent)
    axes[0].set_title(f"Ground Truth ({sr / 1000.0:.1f} kHz) — Step {step:,}", fontsize=10)
    axes[0].set_ylabel("kHz")
    fig.colorbar(im0, ax=axes[0], pad=0.01, format="%+.0f dB")

    im1 = axes[1].imshow(s_est, origin="lower", aspect="auto", cmap="magma", vmin=vmin, vmax=vmax, extent=extent)
    axes[1].set_title(f"{title_est} ({stats_str})", fontsize=10)
    axes[1].set_ylabel("kHz")
    fig.colorbar(im1, ax=axes[1], pad=0.01, format="%+.0f dB")

    im2 = axes[2].imshow(diff, origin="lower", aspect="auto", cmap="coolwarm", vmin=-12.0, vmax=12.0, extent=extent)
    axes[2].set_title(f"Spectral Difference ({title_est} − GT, ±12 dB)", fontsize=10)
    axes[2].set_ylabel("kHz")
    axes[2].set_xlabel("Time (s)")
    fig.colorbar(im2, ax=axes[2], pad=0.01, format="%+.0f dB")

    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    buf.seek(0)

    img = mpimg.imread(buf)
    if img.shape[-1] == 4:
        img = img[..., :3]
    return np.clip(img * 255.0, 0, 255).astype(np.uint8)


def _render_band_profile_figure(
    gt_wav: np.ndarray,
    recon_wav: np.ndarray,
    sr: int,
    swap_wav: Optional[np.ndarray] = None,
    step: int = 0,
) -> Optional[np.ndarray]:
    """Render a 6-band frequency balance bar chart with signed dB delta labels."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.image as mpimg
        import matplotlib.pyplot as plt
    except Exception:
        return None

    b_gt = _band_profile_db(gt_wav, sr)
    b_rec = _band_profile_db(recon_wav, sr)
    b_sw = _band_profile_db(swap_wav, sr) if swap_wav is not None else None
    labels = list(b_gt.keys())
    if not labels:
        return None

    gt_vals = [b_gt[k] for k in labels]
    rec_vals = [b_rec[k] for k in labels]
    sw_vals = [b_sw[k] for k in labels] if b_sw is not None else None

    x = np.arange(len(labels))
    w = 0.26 if sw_vals is not None else 0.34
    fig, ax = plt.subplots(figsize=(8.6, 3.9), dpi=110)

    if sw_vals is not None:
        bars_gt = ax.bar(x - w, gt_vals, width=w, label="Ground Truth", color="#4C78A8")
        bars_rec = ax.bar(x, rec_vals, width=w, label="EMA Recon (Δ vs GT)", color="#54A24B")
        bars_sw = ax.bar(x + w, sw_vals, width=w, label="EMA Swap (Δ vs GT)", color="#E45756")
        for b_g, b_r, b_s in zip(bars_gt, bars_rec, bars_sw):
            dr = b_r.get_height() - b_g.get_height()
            ds = b_s.get_height() - b_g.get_height()
            ax.text(
                b_r.get_x() + b_r.get_width() / 2.0,
                b_r.get_height() + 0.6,
                f"{dr:+.1f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
                color="#2E6B27",
                fontweight="bold",
            )
            ax.text(
                b_s.get_x() + b_s.get_width() / 2.0,
                b_s.get_height() + 0.6,
                f"{ds:+.1f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
                color="#A62A29",
                fontweight="bold",
            )
    else:
        bars_gt = ax.bar(x - w / 2, gt_vals, width=w, label="Ground Truth", color="#4C78A8")
        bars_rec = ax.bar(x + w / 2, rec_vals, width=w, label="EMA Recon (Δ vs GT)", color="#54A24B")
        for b_g, b_r in zip(bars_gt, bars_rec):
            dr = b_r.get_height() - b_g.get_height()
            ax.text(
                b_r.get_x() + b_r.get_width() / 2.0,
                b_r.get_height() + 0.6,
                f"{dr:+.1f} dB",
                ha="center",
                va="bottom",
                fontsize=8,
                color="#2E6B27",
                fontweight="bold",
            )

    all_v = gt_vals + rec_vals + (sw_vals or [])
    ax.set_ylim(min(all_v) - 4.0, max(all_v) + 5.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Mean Power (dB)")
    ax.set_title(f"Full-Band Spectral Energy Profile (numbers = Δ dB vs GT) — Step {step:,}", fontsize=10)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    buf.seek(0)
    img = mpimg.imread(buf)
    if img.shape[-1] == 4:
        img = img[..., :3]
    return np.clip(img * 255.0, 0, 255).astype(np.uint8)


_METRIC_GUIDE_MD = """| Section / Metric | Direction | Healthy Target | What It Catches |
|---|---|---|---|
| `01_Overview/mel_loss` | Lower | `0.35–0.55` | Overall timbre & harmonic accuracy |
| `01_Overview/stft_mag_loss` | Lower | `0.55–0.78` | Multi-resolution crispness & transients |
| `01_Overview/discriminator_loss` | Balanced | `0.8–2.2` | `<0.1` D overpowering G · `>3.5` D collapse |
| `01_Overview/rms_dynamics_corr` | Higher | `> 0.92` | Loudness contour & breathing expression |
| `01_Overview/silence_floor_dbfs` | Lower | `< -85 dBFS` | Background hiss / hum during pauses |
| `02_Spectral_And_GAN/hf_balance_err_db` | Near `0` | `-2 to +2 dB` | `8–20 kHz` air/sibilance boost or dullness |
| `02_Spectral_And_GAN/sub_balance_err_db` | Near `0` | `-2 to +2 dB` | `60–150 Hz` fundamental warmth or bass loss |
| `03_Disentanglement_And_Swap/speaker_critic_acc` | Higher | `> 0.85` | Multi-speaker classifier health |
| `03_Disentanglement_And_Swap/swap_target_acc` | Higher | `> 0.75` | Zero-shot cross-speaker timbre conversion |
| `03_Disentanglement_And_Swap/swap_phonetic_cos` | Higher | `>= 0.84` | Phoneme clarity during voice swaps |
| `03_Disentanglement_And_Swap/swap_hf_gap_db` | Near `0` | `-2 to +3 dB` | High-frequency hiss loophole in swaps |
| `03_Disentanglement_And_Swap/swap_sub_gap_db` | Near `0` | `-4 to +2 dB` | Octave doubling / low-F0 fundamental wipeout |
| `04_Optimization_And_System/grad_norm_*` | Stable | `< 10` | Gradient spikes before instability / NaN |
"""


class HSVCTensorBoardLogger:
    """Clean, high-signal TensorBoard logger for HSVC fine-tuning and multi-speaker pretraining."""

    def __init__(self, log_dir: str, sample_rate: int = 48000, hop_in: int = 480):
        self.log_dir = log_dir
        self.sr = int(sample_rate)
        self.hop_in = int(hop_in)
        self._gt_audio_logged = False
        self.writer = None
        try:
            from torch.utils.tensorboard import SummaryWriter

            self.writer = SummaryWriter(log_dir=log_dir)
        except Exception:
            self.writer = None

    @property
    def enabled(self) -> bool:
        return self.writer is not None

    def register_custom_scalars(self, use_swap: bool = False) -> None:
        """Create curated multi-line comparison charts in TensorBoard's Custom Scalars tab."""
        if self.writer is None:
            return
        layout: Dict[str, Dict[str, Any]] = {
            "1_Overview": {
                "Spectral Convergence": [
                    "Multiline",
                    [
                        "01_Overview/mel_loss",
                        "01_Overview/stft_mag_loss",
                        "02_Spectral_And_GAN/stft_sc",
                    ],
                ],
                "GAN Balance (G Adv vs D Loss)": [
                    "Multiline",
                    [
                        "02_Spectral_And_GAN/adv_gen",
                        "01_Overview/discriminator_loss",
                    ],
                ],
                "Full-Band Balance Error (dB vs GT)": [
                    "Multiline",
                    [
                        "02_Spectral_And_GAN/hf_balance_err_db",
                        "02_Spectral_And_GAN/sub_balance_err_db",
                    ],
                ],
            },
            "3_Optimization": {
                "Gradient Norms (G vs D)": [
                    "Multiline",
                    [
                        "04_Optimization_And_System/grad_norm_generator",
                        "04_Optimization_And_System/grad_norm_discriminator",
                    ],
                ],
                "Learning Rates": [
                    "Multiline",
                    [
                        "04_Optimization_And_System/lr_generator",
                        "04_Optimization_And_System/lr_generator_backbone",
                        "04_Optimization_And_System/lr_discriminator",
                    ],
                ],
            },
        }
        if use_swap:
            layout["2_Disentanglement_And_Swap"] = {
                "Conversion & Phonetics (Critic / Swap / ContentVec)": [
                    "Multiline",
                    [
                        "03_Disentanglement_And_Swap/speaker_critic_acc",
                        "03_Disentanglement_And_Swap/swap_target_acc",
                        "03_Disentanglement_And_Swap/swap_phonetic_cos",
                    ],
                ],
                "Swap Band Gaps (dB vs GT)": [
                    "Multiline",
                    [
                        "03_Disentanglement_And_Swap/swap_hf_gap_db",
                        "03_Disentanglement_And_Swap/swap_sub_gap_db",
                    ],
                ],
            }
        try:
            self.writer.add_custom_scalars(layout)
        except Exception:
            pass

    def log_run_summary(self, info: Dict[str, Any], use_swap: Optional[bool] = None) -> None:
        if self.writer is None:
            return
        lines = ["| Property | Value |", "|---|---|"]
        for k, v in info.items():
            lines.append(f"| **{k}** | `{v}` |")
        try:
            self.writer.add_text("Run_Summary", "\n".join(lines), global_step=0)
            self.writer.add_text("Metric_Guide", _METRIC_GUIDE_MD, global_step=0)
            if use_swap is None:
                training_desc = str(info.get("Training", "")).lower()
                use_swap = "swap=on" in training_desc
            self.register_custom_scalars(use_swap=bool(use_swap))
            self.writer.flush()
        except Exception:
            pass

    def log_step_scalars(
        self,
        step: int,
        losses: Dict[str, torch.Tensor],
        loss_g_total: float,
        loss_d: float,
        adv_gen: float = 0.0,
        feat_match: float = 0.0,
        adv_weight: float = 0.0,
        optim_g: Optional[torch.optim.Optimizer] = None,
        optim_d: Optional[torch.optim.Optimizer] = None,
        grad_norm_g: Optional[float] = None,
        grad_norm_d: Optional[float] = None,
        step_ms: Optional[float] = None,
        batch_audio_sec: Optional[float] = None,
        epoch: Optional[int] = None,
        wave_sample: Optional[torch.Tensor] = None,
        yhat_sample: Optional[torch.Tensor] = None,
        energy_sample: Optional[torch.Tensor] = None,
        swap_metrics: Optional[Dict[str, float]] = None,
    ) -> None:
        if self.writer is None:
            return
        w = self.writer

        mel_v = float(losses["mel"].item())
        stft_mag_v = float(losses["stft_mag"].item())
        stft_sc_v = float(losses["stft_sc"].item())
        delta_v = float(losses["delta"].item())
        rms_v = float(losses["rms"].item())
        sil_v = float(losses["silence"].item())

        # 01_Overview — headline curves
        w.add_scalar("01_Overview/mel_loss", mel_v, step)
        w.add_scalar("01_Overview/stft_mag_loss", stft_mag_v, step)
        w.add_scalar("01_Overview/generator_total", float(loss_g_total), step)
        w.add_scalar("01_Overview/discriminator_loss", float(loss_d), step)

        band_errs: Dict[str, float] = {}
        if wave_sample is not None and yhat_sample is not None:
            gt_np = wave_sample.detach().float().cpu().numpy().reshape(-1)
            est_np = yhat_sample.detach().float().cpu().numpy().reshape(-1)
            rc = _compute_log_rms_corr(gt_np, est_np, self.sr)
            if np.isfinite(rc):
                w.add_scalar("01_Overview/rms_dynamics_corr", rc, step)
            ed_np = energy_sample.detach().float().cpu().numpy().reshape(-1) if energy_sample is not None else None
            if ed_np is not None:
                sil_db = _compute_silence_dbfs(est_np, ed_np, self.hop_in)
                if np.isfinite(sil_db):
                    w.add_scalar("01_Overview/silence_floor_dbfs", sil_db, step)
            band_errs = _compute_active_band_errors(gt_np, est_np, self.sr, energy_db=ed_np, hop_in=self.hop_in)

        # 02_Spectral_And_GAN — full loss decomposition + band balance
        w.add_scalar("02_Spectral_And_GAN/stft_sc", stft_sc_v, step)
        w.add_scalar("02_Spectral_And_GAN/mel_delta", delta_v, step)
        w.add_scalar("02_Spectral_And_GAN/rms_l1", rms_v, step)
        w.add_scalar("02_Spectral_And_GAN/silence_l1", sil_v, step)
        w.add_scalar("02_Spectral_And_GAN/adv_gen", float(adv_gen), step)
        w.add_scalar("02_Spectral_And_GAN/feature_matching", float(feat_match), step)
        w.add_scalar("02_Spectral_And_GAN/adv_weight", float(adv_weight), step)
        for bk, bv in band_errs.items():
            if np.isfinite(bv):
                w.add_scalar(f"02_Spectral_And_GAN/{bk}", bv, step)

        # 03_Disentanglement_And_Swap — multi-speaker pretraining health
        if swap_metrics:
            for k, val in swap_metrics.items():
                if val is not None and np.isfinite(val):
                    w.add_scalar(f"03_Disentanglement_And_Swap/{k}", float(val), step)

        # 04_Optimization_And_System — LRs, grad norms, throughput, VRAM
        if optim_g is not None and optim_g.param_groups:
            w.add_scalar("04_Optimization_And_System/lr_generator", float(optim_g.param_groups[0]["lr"]), step)
            if len(optim_g.param_groups) > 1:
                w.add_scalar("04_Optimization_And_System/lr_generator_backbone", float(optim_g.param_groups[1]["lr"]), step)
        if optim_d is not None and optim_d.param_groups:
            w.add_scalar("04_Optimization_And_System/lr_discriminator", float(optim_d.param_groups[0]["lr"]), step)
        if grad_norm_g is not None and np.isfinite(grad_norm_g):
            w.add_scalar("04_Optimization_And_System/grad_norm_generator", float(grad_norm_g), step)
        if grad_norm_d is not None and np.isfinite(grad_norm_d):
            w.add_scalar("04_Optimization_And_System/grad_norm_discriminator", float(grad_norm_d), step)
        if step_ms is not None and step_ms > 0:
            w.add_scalar("04_Optimization_And_System/step_time_ms", float(step_ms), step)
            if batch_audio_sec is not None and batch_audio_sec > 0:
                w.add_scalar("04_Optimization_And_System/throughput_audio_xrt", float(batch_audio_sec / (step_ms / 1000.0)), step)
        if epoch is not None:
            w.add_scalar("04_Optimization_And_System/epoch", float(epoch), step)
        if torch.cuda.is_available():
            w.add_scalar("04_Optimization_And_System/vram_allocated_mb", torch.cuda.memory_allocated() / (1024.0 * 1024.0), step)
            w.add_scalar("04_Optimization_And_System/vram_peak_mb", torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), step)

    @torch.inference_mode()
    def log_media_preview(
        self,
        step: int,
        ema_g: torch.nn.Module,
        content_1t: torch.Tensor,
        f0_1t: torch.Tensor,
        vuv_1t: torch.Tensor,
        energy_1t: torch.Tensor,
        hf_1t: torch.Tensor,
        wave_11t: torch.Tensor,
        sid_1: torch.Tensor,
        swap_sid_1: Optional[torch.Tensor] = None,
        swap_f0_ratio: float = 1.0,
    ) -> None:
        """Run EMA generator on a fixed clip and log Audio + Spectrograms + Band Balance."""
        if self.writer is None:
            return
        w = self.writer
        device = next(ema_g.parameters()).device
        was_training = ema_g.training
        ema_g.eval()
        try:
            c = content_1t.to(device)
            f0 = f0_1t.to(device)
            vuv = vuv_1t.to(device)
            edb = energy_1t.to(device)
            hf = hf_1t.to(device)
            sid = sid_1.to(device)

            gt_np = np.clip(wave_11t.detach().float().cpu().numpy().reshape(-1), -1.0, 1.0)
            y_rec = ema_g(c, f0, vuv, edb, hf, sid)[0, 0].detach().float().cpu().numpy()
            rec_np = np.clip(y_rec, -1.0, 1.0)

            if not self._gt_audio_logged:
                w.add_audio("audio/01_ground_truth", gt_np[None, :], 0, sample_rate=self.sr)
                self._gt_audio_logged = True
            w.add_audio("audio/02_reconstructed_ema", rec_np[None, :], step, sample_rate=self.sr)

            spec_rec = _render_spec_comparison_figure(gt_np, rec_np, self.sr, title_est="EMA Reconstruction", step=step)
            if spec_rec is not None:
                w.add_image("spectrogram/01_gt_vs_ema_recon", spec_rec, step, dataformats="HWC")

            swap_np = None
            if swap_sid_1 is not None:
                y_sw = ema_g(c, f0 * float(swap_f0_ratio), vuv, edb, hf, swap_sid_1.to(device))[0, 0].detach().float().cpu().numpy()
                swap_np = np.clip(y_sw, -1.0, 1.0)
                w.add_audio("audio/03_cross_speaker_swap_ema", swap_np[None, :], step, sample_rate=self.sr)
                spec_sw = _render_spec_comparison_figure(gt_np, swap_np, self.sr, title_est="EMA Cross-Speaker Swap", step=step)
                if spec_sw is not None:
                    w.add_image("spectrogram/03_gt_vs_ema_swap", spec_sw, step, dataformats="HWC")

            band_fig = _render_band_profile_figure(gt_np, rec_np, self.sr, swap_wav=swap_np, step=step)
            if band_fig is not None:
                w.add_image("spectrogram/02_band_energy_profile", band_fig, step, dataformats="HWC")
            w.flush()
        finally:
            if was_training:
                ema_g.train()

    def close(self) -> None:
        if self.writer is not None:
            try:
                self.writer.flush()
                self.writer.close()
            except Exception:
                pass

"""Real-time low-latency phase-continuous streaming engine for HSVC."""

from typing import Optional, Tuple

import numpy as np
import torch

from backend.architectures.hsvc.model import HSVCGenerator
from backend.architectures.hsvc.source import clean_source_f0, upsample_source_f0


class HSVCStreamer:
    """
    Bounded-context, phase-continuous overlap-add streaming wrapper for HSVCGenerator.

    Keeps harmonic phase and white-noise excitation aligned in overlapping windows.
    Applies a short raised-cosine crossfade to blend the remaining differences from
    bounded context.

    Args:
        model (HSVCGenerator): Loaded HSVC generator in eval mode.
        context_frames (int): Past context window in 10 ms frames (default: 60 = 600 ms).
        lookahead_frames (int): Future lookahead in 10 ms frames (default: 2 = 20 ms).
        crossfade_samples (int): Raised-cosine boundary crossfade length in samples (default: 240 = 5 ms).
        device (Optional[str]): Compute device (defaults to the model's current device).
    """

    def __init__(
        self,
        model: HSVCGenerator,
        context_frames: int = 60,
        lookahead_frames: int = 2,
        crossfade_samples: int = 240,
        device: Optional[str] = None,
    ):
        self.model = model.eval()
        self.device = device or str(next(model.parameters()).device)
        self.hop_in = model.config.hop_in
        self.sample_rate = model.config.sample_rate
        self.context_frames = context_frames
        self.lookahead_frames = lookahead_frames
        self.crossfade_samples = crossfade_samples

        fade = np.linspace(0.0, 1.0, crossfade_samples, dtype=np.float32)
        self.fade_in = 0.5 * (1.0 - np.cos(np.pi * fade))
        self.fade_out = 1.0 - self.fade_in

        self.reset()

    def reset(self):
        """Reset streaming phase and overlap-add tail buffers."""
        self._running_turns = 0.0
        self._prev_tail = None

    @torch.inference_mode()
    def stream_full_features(
        self,
        content_100hz: np.ndarray,
        f0_100hz: np.ndarray,
        vuv_conf: np.ndarray,
        energy_db: np.ndarray,
        hf_energy_db: np.ndarray,
        sid: int,
        chunk_frames: int = 8,
        noise_scale: float = 1.0,
        ref_timbre: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> np.ndarray:
        """
        Process a full 100 Hz feature sequence chunk-by-chunk with phase-continuous OLA.

        Args:
            content_100hz (np.ndarray): ContentVec sequence, shape [T, 768].
            f0_100hz (np.ndarray): Pitch contour in Hz, shape [T].
            vuv_conf (np.ndarray): Voiced/unvoiced confidence, shape [T].
            energy_db (np.ndarray): 10 ms RMS loudness in dBFS, shape [T].
            hf_energy_db (np.ndarray): 10 ms >3 kHz loudness in dBFS, shape [T].
            sid (int): Target speaker ID.
            chunk_frames (int): Output chunk size in 10 ms frames (e.g., 8 = 80 ms).
            noise_scale (float): Aperiodic noise scaling factor (default: 1.0).

        Returns:
            np.ndarray: Clipped 48 kHz mono waveform, shape [T * hop_in].
        """
        T = len(f0_100hz)
        sid_t = torch.tensor([sid], dtype=torch.long, device=self.device)

        c_all = torch.from_numpy(content_100hz.astype(np.float32)).unsqueeze(0).to(self.device)
        f0_all = torch.from_numpy(f0_100hz.astype(np.float32)).unsqueeze(0).to(self.device)
        vc_all = torch.from_numpy(vuv_conf.astype(np.float32)).unsqueeze(0).to(self.device)
        e_all = torch.from_numpy(energy_db.astype(np.float32)).unsqueeze(0).to(self.device)
        hf_all = torch.from_numpy(hf_energy_db.astype(np.float32)).unsqueeze(0).to(self.device)

        clean_f0 = clean_source_f0(f0_all)
        init_turns = f0_all.new_zeros((1, 1), dtype=torch.float64)
        source_noise = f0_all.new_empty((1, 0))
        noise_start = 0

        out_chunks = []
        prev_tail = None
        extra_tail_frames = 1

        for pos in range(0, T, chunk_frames):
            chunk_end = min(T, pos + chunk_frames)
            win_start = max(0, pos - self.context_frames)
            win_end = min(T, chunk_end + self.lookahead_frames + extra_tail_frames)

            # Include adjacent frame centers so interpolation agrees in overlapping windows.
            halo_start = max(0, win_start - 1)
            halo_end = min(T, win_end + 1)
            pitch = upsample_source_f0(clean_f0[:, halo_start:halo_end], self.hop_in)
            offset = (win_start - halo_start) * self.hop_in
            window_samples = (win_end - win_start) * self.hop_in
            source_f0_sr = pitch[:, offset : offset + window_samples]

            # Keep one noise timeline for overlapping windows. Draw only the
            # samples that enter the window, including its future context.
            source_noise = source_noise[:, (win_start - noise_start) * self.hop_in :]
            new_samples = window_samples - source_noise.shape[-1]
            if new_samples:
                new_noise = torch.randn(1, new_samples, dtype=torch.float32, device=self.device)
                source_noise = torch.cat((source_noise, new_noise), dim=-1)
            noise_start = win_start

            wav_win = self.model(
                c_all[:, win_start:win_end],
                f0_all[:, win_start:win_end],
                vc_all[:, win_start:win_end],
                e_all[:, win_start:win_end],
                hf_all[:, win_start:win_end],
                sid_t,
                init_turns=init_turns,
                source_f0_sr=source_f0_sr,
                source_noise=source_noise,
                noise_scale=noise_scale,
                ref_timbre=ref_timbre,
            )[0, 0].cpu().float().numpy()

            next_start = max(0, chunk_end - self.context_frames)
            advance = (next_start - win_start) * self.hop_in
            if advance:
                cycles = source_f0_sr[:, :advance].sum(dim=1, keepdim=True, dtype=torch.float64)
                init_turns = (init_turns + cycles / self.sample_rate).remainder(1.0)

            local_start = (pos - win_start) * self.hop_in
            local_end = (chunk_end - win_start) * self.hop_in
            seg = wav_win[local_start:local_end].copy()
            next_tail = wav_win[local_end : local_end + self.crossfade_samples].copy()

            if prev_tail is not None and len(prev_tail) == self.crossfade_samples and len(seg) >= self.crossfade_samples:
                seg[: self.crossfade_samples] = (
                    prev_tail * self.fade_out + seg[: self.crossfade_samples] * self.fade_in
                )
            out_chunks.append(seg)
            prev_tail = next_tail if len(next_tail) == self.crossfade_samples else None

        return np.clip(np.concatenate(out_chunks), -1.0, 1.0)

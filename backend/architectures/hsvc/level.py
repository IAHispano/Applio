"""Headroom-aware playback gain for complete, mono HSVC renders."""

import numpy as np
import soxr


def raise_quiet_output(
    audio: np.ndarray, sample_rate: int, voicing: np.ndarray | None = None
) -> np.ndarray:
    """Raise a quiet file toward -16 LUFS with one constant gain of at most 6 dB."""
    # Short sounds have no complete 400 ms loudness block. Preserve silence,
    # the noise floor, and files that already use their peak headroom.
    if len(audio) < round(0.4 * sample_rate):
        return audio
    # When a predictor supplies voicing confidence, require at least 100 ms
    # of voice before lifting the track. Noise alone can pass a loudness gate.
    if voicing is not None and np.count_nonzero(voicing >= 0.2) < 10:
        return audio
    ceiling = 10 ** (-1 / 20)
    peak = float(np.max(np.abs(audio)))
    if not 0 < peak < ceiling:
        return audio

    import torch
    from torchaudio.functional import loudness

    mono = np.ascontiguousarray(audio, dtype=np.float32)
    level = loudness(torch.from_numpy(mono)[None, :], sample_rate).item()
    if not -40 < level < -16:
        return audio

    # Estimate intersample peaks at 4x, keeping the resampler state across
    # blocks. A single loud transient constrains the gain of the whole file.
    meter = soxr.ResampleStream(sample_rate, sample_rate * 4, 1, quality="HQ")
    for start in range(0, len(mono), sample_rate):
        end = start + sample_rate
        upsampled = meter.resample_chunk(mono[start:end], last=end >= len(mono))
        peak = max(peak, float(np.max(np.abs(upsampled), initial=0)))
        if peak >= ceiling:
            return audio
    gain = min(10 ** (min(6, -16 - level) / 20), ceiling / peak)
    return audio * gain

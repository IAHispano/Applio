"""Verify a second pitch estimate against the 16 kHz waveform before HSVC synthesis."""

import logging
from pathlib import Path

import numpy as np
from scipy.ndimage import minimum_filter1d

SAMPLE_RATE = 16000
HOP = 160
WINDOW = 480  # 30 ms


def pitch_guide(models, audio, n_frames):
    """Run the same 100 Hz SwiftF0 frontend as HSVC training, using local weights only."""
    key = "hsvc_swift"
    try:
        if key not in models:
            from hsvc.hub import get_cache_dir
            from hsvc.vc.predictors.swiftf0 import SwiftF0Predictor

            path = Path("models/predictors/swift.onnx")
            if not path.is_file():
                path = get_cache_dir() / "predictors" / "swift.onnx"
            models[key] = SwiftF0Predictor(str(path), device="cpu")
        if models[key] is not None:
            # Keep low-confidence neighbors for log-frequency interpolation.
            return models[key].infer_100hz(audio, n_frames, threshold=0.05)
    except Exception as error:  # noqa: BLE001 - ONNX Runtime errors have no shared base
        # Older installations may lack Swift weights or a working ONNX runtime.
        models[key] = None
        logging.getLogger(__name__).warning("Using RMVPE alone for HSVC: %s", error)
    return None


def _periodicity(windows, frames, hz, power_floor):
    """Correlation of two windows centered one candidate period apart."""
    period = SAMPLE_RATE / np.maximum(hz, 50)
    lag = period.astype(np.intp)
    left = frames * HOP - windows.shape[1] // 2 - lag // 2
    right = left + lag
    scores = np.zeros(len(frames), dtype=np.float32)
    valid = np.flatnonzero((left >= 0) & (right + 1 < len(windows)))
    floor = windows.shape[1] * power_floor[frames]
    # Advanced indexing copies the windows. Bound those copies for long tracks.
    for start in range(0, len(valid), 512):
        i = valid[start : start + 512]
        a = windows[left[i]]
        b = windows[right[i]]
        # Rounding an 8–16 sample period biases the comparison against high notes.
        b += (windows[right[i] + 1] - b) * (period[i] - lag[i])[:, None]
        a -= a.mean(axis=1, keepdims=True)
        b -= b.mean(axis=1, keepdims=True)
        norm = np.sqrt((a * a).sum(axis=1) * (b * b).sum(axis=1))
        scores[i] = (a * b).sum(axis=1) / np.maximum(norm, floor[i])
    return scores


def _check_runs(audio, f0, confidence, guide, support, adjacent, replace):
    """Keep or reject entire pitch runs so the checks cannot fragment a note."""
    frames = np.flatnonzero(replace)
    if not frames.size:
        return
    split = (np.diff(frames) != 1) | ~adjacent[frames[:-1]]
    starts = np.r_[0, np.flatnonzero(split) + 1]
    lengths = np.diff(np.r_[starts, frames.size])

    # A short resonance can resemble a note. Require ten consistent cycles
    # or a nearly perfect waveform match.
    cycles = np.add.reduceat(guide[frames], starts) * (HOP / SAMPLE_RATE)
    peak = np.maximum.reduceat(support[frames], starts)
    keep = (cycles >= 10) | (peak >= 0.95)

    # Reflections of a sustained vowel can also be strongly periodic. Avoid
    # extending an established note into its decay. A different pitch or a
    # steady level can still indicate a real dropout.
    first = frames[starts]
    history = first[:, None] + np.arange(-10, 0)  # preceding 100 ms
    prev = history.clip(min=0)
    distance = np.abs(np.log2(np.maximum(f0[prev], 1) / guide[first, None]))
    same = (history >= 0) & (confidence[prev] >= 0.2) & (distance <= 2 / 12)
    established = same.sum(axis=1) > 5
    if established.any():
        blocks = audio[: len(audio) // HOP * HOP].reshape(-1, HOP)
        power = np.einsum("ij,ij->i", blocks, blocks)
        energy = np.r_[0, np.cumsum(power, dtype=np.float64)]
        before = (energy[first] - energy[(first - 10).clip(min=0)]) / 10
        during = (energy[first + lengths] - energy[first]) / lengths
        keep &= ~(established & (during < 0.8 * before))
    replace[frames] = np.repeat(keep, lengths)


def refine_pitch(audio, f0, confidence, guide, guide_confidence):
    """Recover periodic notes without extending voicing across breaths or pauses.

    Audio is peak-normalized by Pipeline.get_f0. All contours share the 10 ms
    input grid. Check periods against the waveform before transposition.
    """
    pitch = f0.copy()
    voicing = confidence.copy()
    if len(audio) < WINDOW or len(f0) < 2:
        return pitch, voicing

    # Keep existing pitches and voicing strengths. Near the upper limit of
    # RMVPE, make an exception for a possible subharmonic of a very high note.
    valid = (guide >= 50) & (guide <= 2000) & (guide_confidence >= 0.5)
    high = (guide >= 950) & (guide_confidence >= 0.6) & (guide > 1.5 * f0)
    replace = valid & (((f0 <= 0) & (guide < 950)) | high)
    if not replace.any():
        return pitch, voicing

    # Taper support below -25 dB relative to get_f0's 99.9th percentile peak
    # to reject faint echoes. Allow quieter notes when the guide has stayed
    # confident for at least 50 ms on both sides.
    sustained = minimum_filter1d(guide_confidence, 11, mode="constant") >= 0.65
    power_floor = np.where(sustained, 10 ** (-32 / 10), 10 ** (-25 / 10))

    # Check only proposed changes and the neighbors that could corroborate them.
    nearby = replace.copy()
    nearby[:-1] |= replace[1:]
    nearby[1:] |= replace[:-1]
    frames = np.flatnonzero(nearby & valid)
    windows = np.lib.stride_tricks.sliding_window_view(audio, WINDOW)
    support = np.zeros_like(guide, dtype=np.float32)
    support[frames] = _periodicity(windows, frames, guide[frames], power_floor)
    # Check at least three cycles even on bass notes. Short transients can
    # otherwise look like a periodic 50–100 Hz signal in a 30 ms window.
    bass = frames[guide[frames] < 100]
    if len(bass):
        support[bass] = 0
        if len(audio) >= 2 * WINDOW:
            longer = np.lib.stride_tricks.sliding_window_view(audio, 2 * WINDOW)
            support[bass] = _periodicity(longer, bass, guide[bass], power_floor)

    # A weaker note edge needs a strongly periodic neighbor within 1.5 semitones.
    anchor = support >= 0.8
    adjacent = np.abs(np.diff(np.log2(np.maximum(guide, 1)))) <= 1.5 / 12
    backed = np.zeros_like(anchor)
    backed[:-1] = adjacent & anchor[1:]
    backed[1:] |= adjacent & anchor[:-1]
    replace &= backed & (support >= np.where(high, 0.8, 0.5))

    # Reject an overtone when two periods fit better, or a subharmonic when
    # half a period already explains the waveform equally well.
    check = np.flatnonzero(replace & (guide >= 100))
    twice = _periodicity(windows, check, guide[check] / 2, power_floor)
    replace[check] &= twice - support[check] <= 0.1
    check = np.flatnonzero(replace)
    half = _periodicity(windows, check, guide[check] * 2, power_floor)
    replace[check] &= (half < 0.9) | (support[check] - half > 0.01)

    # On a high note, both the true period and its multiples may correlate
    # almost perfectly. Never displace a better-supported lower fundamental.
    conflict = np.flatnonzero(replace & (f0 > 0))
    current = _periodicity(windows, conflict, f0[conflict], power_floor)
    replace[conflict] &= current - support[conflict] <= 0.05

    _check_runs(audio, f0, confidence, guide, support, adjacent, replace)
    pitch[replace] = guide[replace]
    voicing[replace] = guide_confidence[replace]
    return pitch, voicing

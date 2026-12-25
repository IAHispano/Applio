"""Compare aligned renders with an independent pitch tracker on a 10 ms clock."""

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr
from scipy.ndimage import binary_erosion

from tests.benchmark.metrics import pitch_f1_and_cents


def read_mono(path):
    audio, sr = sf.read(path, dtype="float32", always_2d=True)
    return soxr.resample(audio.mean(axis=1), sr, 16000, quality="HQ")


def pitch_track(audio):
    try:
        import parselmouth
    except ImportError as error:
        raise SystemExit(
            "Install praat-parselmouth to run the continuity benchmark."
        ) from error

    sound = parselmouth.Sound(audio, sampling_frequency=16000)
    pitch = sound.to_pitch_ac(time_step=0.01, pitch_floor=70, pitch_ceiling=950)
    # Praat centers its analysis grid in the recording. Keep the unanalysed
    # edges unvoiced so reported gap times stay relative to the original audio.
    track = np.zeros(len(audio) // 160)
    first = int(np.floor(pitch.x1 * 100))
    track[first : first + pitch.n_frames] = pitch.selected_array["frequency"]
    return track


def _onsets(voiced, converted):
    """Check vowel entries separately from gaps inside sustained notes."""
    starts = np.flatnonzero(~voiced[:-1] & voiced[1:]) + 1
    starts = starts[(starts >= 3) & (starts + 6 <= len(voiced))]
    # Require a 30 ms unvoiced lead-in and a stable 60 ms voiced run.
    frames = starts[:, None] + np.arange(-3, 6)
    source = voiced[frames]
    keep = ~source[:, :3].any(axis=1) & source[:, 3:].all(axis=1)
    output = converted[frames[keep]]
    times = starts[keep] * 10
    # One isolated pitch detection can be noise. Require two consecutive
    # voiced frames beginning in the first 30 ms of the reference note.
    timely = (output[:, 3:6] & output[:, 4:7]).any(axis=1)
    through = output[:, :4].all(axis=1)
    return {
        "count": len(times),
        "late_or_missing_ms": times[~timely].tolist(),
        "voiced_through_gap_ms": times[through].tolist(),
    }


def continuity(reference, render):
    """Measure voiced entries and gaps inside sustained notes."""
    if reference.shape != render.shape:
        raise ValueError("Pitch tracks must share a frame grid")
    voiced = reference > 0
    interior = binary_erosion(voiced, structure=np.ones(7, dtype=bool))
    missing = interior & (render == 0)
    edges = np.flatnonzero(np.diff(np.r_[False, missing, False])).reshape(-1, 2)
    both = voiced & (render > 0)
    cents = np.abs(1200 * np.log2(render[both] / reference[both]))
    scores = pitch_f1_and_cents(reference, render)
    return {
        **{k: v if np.isfinite(v) else None for k, v in scores.items()},
        "onsets": _onsets(voiced, render > 0),
        "interior_frames": int(interior.sum()),
        "missing_interior_frames": int(missing.sum()),
        "longest_gap_ms": max(
            (int(end - start) * 10 for start, end in edges), default=0
        ),
        "extra_voiced_frames": int((~voiced & (render > 0)).sum()),
        "pitch_errors_over_800c": int((cents > 800).sum()),
        "gaps_ms": [[int(start) * 10, int(end) * 10] for start, end in edges],
    }


def compare(source, renders):
    signals = [read_mono(path) for path in [source, *renders]]
    lengths = [len(wav) for wav in signals]
    if max(lengths) - min(lengths) > 320:
        raise ValueError(
            "Align the source and renders first (durations differ by over 20 ms)"
        )
    # Use one common duration to avoid sub-frame offsets from tail rounding.
    samples = min(lengths) // 160 * 160
    if samples < 1600:
        raise ValueError("Use recordings of at least 100 ms")
    reference = pitch_track(signals[0][:samples])
    return {
        str(path): continuity(reference, pitch_track(audio[:samples]))
        for path, audio in zip(renders, signals[1:])
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("renders", type=Path, nargs="+")
    args = parser.parse_args()
    print(json.dumps(compare(args.source, args.renders), indent=2, allow_nan=False))

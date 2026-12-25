"""Resolve explicit or automatic sample rates for classic dataset preparation."""

import os
import wave

CLASSIC_SAMPLE_RATES = (24000, 32000, 40000, 44100, 48000)
DEFAULT_SAMPLE_RATE = 40000

_AUDIO_EXTENSIONS = {
    ".wav",
    ".mp3",
    ".flac",
    ".ogg",
    ".opus",
    ".m4a",
    ".mp4",
    ".aac",
    ".alac",
    ".wma",
    ".aiff",
    ".aif",
    ".webm",
    ".ac3",
}


def _file_sample_rate(path):
    try:
        import soundfile as sf

        info = sf.info(path)
        if info.samplerate and info.samplerate > 0:
            return int(info.samplerate)
    except Exception:
        pass
    try:
        with wave.open(path, "rb") as handle:
            rate = handle.getframerate()
            if rate > 0:
                return int(rate)
    except Exception:
        pass
    return None


def detect_sample_rate(
    dataset_path,
    allowed=CLASSIC_SAMPLE_RATES,
    default=DEFAULT_SAMPLE_RATE,
):
    """Pick the highest supported rate not above the dataset's source rate.

    Only audio headers are read, so this stays cheap on large datasets. If no
    source rate can be determined, keep the existing default.
    """
    if not dataset_path or not os.path.isdir(dataset_path):
        return default

    rates = []
    for root, _, filenames in os.walk(dataset_path):
        for filename in sorted(filenames):
            if os.path.splitext(filename)[1].lower() not in _AUDIO_EXTENSIONS:
                continue
            rate = _file_sample_rate(os.path.join(root, filename))
            if rate:
                rates.append(rate)

    if not rates:
        return default

    supported = sorted(int(rate) for rate in allowed)
    highest_source = max(rates)
    candidates = [rate for rate in supported if rate <= highest_source]
    return candidates[-1] if candidates else supported[0]


def resolve_sample_rate(
    value,
    dataset_path=None,
    allowed=CLASSIC_SAMPLE_RATES,
    default=DEFAULT_SAMPLE_RATE,
):
    """Return an integer sample rate, resolving the ``auto`` mode if needed."""
    if isinstance(value, bool):
        raise ValueError(f"Invalid sample rate: {value!r}")
    if isinstance(value, int):
        return value

    text = str(value).strip()
    if text.lower() == "auto":
        return detect_sample_rate(dataset_path, allowed=allowed, default=default)
    try:
        return int(text)
    except (TypeError, ValueError) as error:
        raise ValueError(f"Invalid sample rate: {value!r}") from error

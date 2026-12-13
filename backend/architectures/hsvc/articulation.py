"""Preserve fast changes in articulation in offline HSVC conversions."""

import numpy as np
import torch
import torch.nn.functional as F
from librosa.filters import mel
from scipy import fft
from scipy.ndimage import (
    gaussian_filter1d,
    grey_closing,
    maximum_filter1d,
    minimum_filter1d,
)
from scipy.signal.windows import hann
from scipy.sparse import csr_matrix

_BLOCK = 2048
_CONTEXT = 64  # Covers the combined radii of the temporal filters at 5 ms.


def support_voiced_onsets(f0, confidence, energy_db):
    """Keep the first pitch cycles of a vowel from fading into the preceding noise.

    All three tensors use the same [batch, frames] grid at 100 Hz. Never
    change pitch or extend a voiced run into a breath or a stop closure.
    """
    if f0.size(1) < 5:
        return confidence

    # Look up to 70 ms ahead. Stop accepting evidence at the first gap
    # or pitch excursion, even if another strong note follows immediately.
    voiced = f0 > 1
    start = voiced & ~F.pad(voiced[:, :-1], (1, 0), value=True)
    window = F.pad(f0, (0, 6)).unfold(1, 7, 1)
    low = window.cummin(-1).values
    high = window.cummax(-1).values
    stable = high <= low * 2 ** (3 / 12)
    pairs = torch.minimum(confidence[:, :-1], confidence[:, 1:])
    pairs = F.pad(pairs, (0, 6)).unfold(1, 6, 1)
    reliable = (pairs * stable[..., 1:]).amax(-1)
    strength = (start & stable[..., 4]) * ((reliable - 0.3) / 0.45).clamp(0, 1)
    # A quiet lead-in can be an intentional soft attack. Only support the
    # transition in proportion to audible unvoiced sound in the prior 30 ms.
    audible = (~voiced) * ((energy_db + 37) / 10).clamp(0, 1)
    strength *= F.pad(audible[:, :-1], (3, 0)).unfold(1, 3, 1).mean(-1)

    # Require 50 ms of stable pitch and taper the correction over 40 ms.
    # Two accepted starts cannot overlap, so each frame has one anchor.
    fade = torch.linspace(0.25, 1, 4, device=f0.device, dtype=f0.dtype) ** 0.6

    def spread(values):
        return (F.pad(values, (3, 0)).unfold(1, 4, 1) * fade).amax(-1)

    lift = (spread(strength * reliable) - spread(strength) * confidence).clamp_min(0)
    return confidence + lift * ((energy_db + 35) / 10).clamp(0, 1)


def _frames(audio, size, hop):
    # Include windows centered just outside the file. The squared Hann windows
    # then sum to the same constant at the ends as they do in the interior.
    padded = np.pad(audio, size - hop)
    return np.lib.stride_tricks.sliding_window_view(padded, size)[::hop]


def _overlap_add(output, frames, start, hop):
    for offset in range(0, frames.shape[1], hop):
        begin = start * hop + offset
        output[begin : begin + len(frames) * hop] += frames[
            :, offset : offset + hop
        ].ravel()


def _active_power(audio, size):
    frames = audio[: len(audio) // size * size].reshape(-1, size)
    return np.percentile(np.einsum("ij,ij->i", frames, frames) / size, 98)


def _band_envelope(spectrum, bands, power):
    # Normalize each signal independently so changing recording level does
    # not change the correction. Ignore fluctuations at the noise floor.
    energy = (bands @ (np.abs(spectrum) ** 2).T).T / power
    energy = gaussian_filter1d(energy, 0.9, axis=0)
    level = 10 * np.log10(energy.sum(axis=1) + 1e-12)
    return 10 * np.log10(energy + 10 ** (-55 / 10)), level


def _voicing(times, f0, confidence):
    # Align analysis windows with the midpoints of the 100 Hz pitch frames.
    grid = np.arange(len(f0)) + 0.5
    voiced = np.interp(times, grid, f0 > 0).astype(np.float32)
    voiced = gaussian_filter1d(voiced, 1.3)
    certainty = np.interp(times, grid, confidence).astype(np.float32)
    confirmed = np.minimum(voiced, np.clip((certainty - 0.15) / 0.45, 0, 1))
    # Require 25 ms of supported voice within the next 140 ms. Only fully
    # unpitched runs may be attenuated, even if a note has low confidence.
    sustained = minimum_filter1d(confirmed, 5)
    upcoming = maximum_filter1d(sustained, 29, origin=-14)
    unvoiced = minimum_filter1d(1 - voiced, 3)
    return voiced, gaussian_filter1d(upcoming, 2), gaussian_filter1d(unvoiced, 1.2)


def _level_weight(level, floor):
    # Leave quiet notes and room tone alone. Ease in over a 10 dB range.
    return gaussian_filter1d(np.clip((level - floor) / 10, 0, 1), 2)


def _release(ref_level, level):
    # A stop releases energy abruptly after a short closure. Require the
    # rise to have happened in both signals before protecting that burst.
    def rise(x):
        return x - minimum_filter1d(x, 11, origin=5)  # preceding 50 ms

    shared = np.minimum(rise(ref_level), rise(level))
    return gaussian_filter1d(np.clip((shared - 10) / 20, 0, 1), 1)


def _vowel_entry(ref_level, level, voiced, unvoiced):
    """Recover a slow vowel entrance without shifting the pitch boundary."""
    # Only the first 40 ms after an unpitched sound are eligible. Compare
    # the remaining rise to the next 50 ms peak in each signal separately.
    recent = maximum_filter1d(unvoiced, 9, origin=4)
    entry = gaussian_filter1d(recent * voiced, 1.15)

    def remaining_rise(x):
        return maximum_filter1d(x, 11, origin=-5) - x

    # Preserve most of the original attack slope and ignore small differences.
    lag = remaining_rise(level) - 0.65 * remaining_rise(ref_level)
    return entry * gaussian_filter1d(np.clip(lag - 0.75, 0, 3), 0.75)


def _gains(source, target, controls, bands, low, center):
    a, ref_level = source
    b, level = target
    voiced, upcoming, unvoiced = controls

    # Remove slow changes in speaker and microphone response. Follow only
    # short variations in the relative energy of each broad frequency band.
    contrast = a - b
    contrast -= gaussian_filter1d(contrast, 10, axis=0)
    active = np.clip((ref_level + 47) / 14, 0, 1) * np.clip((level + 47) / 14, 0, 1)
    # Retain the converted vowel's timbre. Limit its correction to 20%
    # of the unvoiced adjustment, even on a strong note.
    mix = active * upcoming * (1 - 0.8 * voiced) * _level_weight(level, -24)
    detail = np.clip(0.95 * contrast, -10, 5) * mix[:, None]
    detail = gaussian_filter1d(detail, 0.85, axis=0)[center]
    gain_db = (bands.T @ detail.T).T

    # Keep short closures that occur in both signals. Do not invent a
    # closure if one of the signals contains a continuous vowel.
    dip = np.minimum(
        grey_closing(ref_level, size=16) - ref_level,
        grey_closing(level, size=16) - level,
    )
    dip = gaussian_filter1d(np.clip((dip - 0.75) * 0.55, 0, 3), 0.95)
    body = _level_weight(level, -21)
    onset = upcoming * body * _level_weight(ref_level, -26)
    gain_db -= (dip * active * onset)[center, None]
    # Subdue sustained noise leading into a vowel, keeping the initial
    # consonant distinct from the air that follows it.
    burst = _release(ref_level, level) * unvoiced * upcoming * active
    gain_db -= (unvoiced * onset)[center, None] * (2.5 + 6.5 * low)
    gain_db += burst[center, None] * 6 * low
    entry = _vowel_entry(ref_level, level, voiced, unvoiced)
    gain_db += (entry * active * onset)[center, None] * (1 + 0.25 * (1 - low))
    return 10 ** (gain_db / 20) - 1


def restore_articulation(reference, render, sample_rate, f0, confidence):
    """Adjust short-term energy without transferring samples or spectral phase.

    The mono signals must start at the same sample and share a sample rate.
    Only the synthesized spectrum is used for reconstruction.
    """
    hop = round(sample_rate / 200)
    size = 4 * hop
    if (
        min(len(reference), len(render)) < size
        or abs(len(render) - len(reference)) > size
        or not np.any(f0 > 0)
    ):
        return render

    # 20 ms Hann windows with 75% overlap.
    window = hann(size, sym=False).astype(np.float32)
    scale = size * np.dot(window, window) / 2
    ref_power = np.float32(_active_power(reference, size) * scale)
    out_power = np.float32(_active_power(render, size) * scale)
    if min(ref_power, out_power) <= 1e-10:
        return render

    weights = mel(sr=sample_rate, n_fft=size, n_mels=16, norm=None)
    weights[0, 0] = weights[-1, -1] = 1
    bands = csr_matrix(weights / weights.sum(axis=0, keepdims=True))
    freq = fft.rfftfreq(size, 1 / sample_rate).astype(np.float32)
    low = np.clip((4100 - freq) / 2500, 0, 1)

    if len(reference) < len(render):
        reference = np.pad(reference, (0, len(render) - len(reference)))
    source = _frames(np.asarray(reference[: len(render)], dtype=np.float32), size, hop)
    target = _frames(render, size, hop)
    # Use sample positions to avoid accumulating timing error at 44.1 kHz.
    times = (np.arange(len(target)) - 1) * (hop * 100 / sample_rate)
    controls = _voicing(times, f0, confidence)
    delta = np.zeros(len(render) + 6 * hop, dtype=np.float32)
    for start in range(0, len(target), _BLOCK):
        end = min(start + _BLOCK, len(target))
        left = max(0, start - _CONTEXT)
        region = slice(left, end + _CONTEXT)
        center = slice(start - left, end - left)
        src = fft.rfft(source[region] * window, axis=1)
        dst = fft.rfft(target[region] * window, axis=1)
        gain = _gains(
            _band_envelope(src, bands, ref_power),
            _band_envelope(dst, bands, out_power),
            (x[region] for x in controls),
            bands,
            low,
            center,
        )
        change = fft.irfft(dst[center] * gain, axis=1) * window
        _overlap_add(delta, change, start, hop)

    # Four shifted squared Hann windows sum to 3/2.
    return render + delta[3 * hop : 3 * hop + len(render)] / 1.5

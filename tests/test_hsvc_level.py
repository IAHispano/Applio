"""Regression checks for the optional, file-wide HSVC playback gain."""

import numpy as np
import pytest
import soxr
import torch
from torchaudio.functional import loudness

from backend.architectures.hsvc.level import raise_quiet_output


def tone(sr):
    return np.sin(2 * np.pi * 440 * np.arange(2 * sr) / sr).astype(np.float32)


@pytest.mark.parametrize("sr", [16000, 32000, 40000, 44100, 48000])
def test_gain_uses_one_scale_for_the_whole_file(sr):
    audio = 0.18 * tone(sr)
    audio[: sr // 2] *= 0.5
    audio[sr : sr + sr // 4] = 0
    original = audio.copy()
    result = raise_quiet_output(audio, sr)
    gain = result.max() / audio.max()
    assert 1 < gain < 2
    np.testing.assert_array_equal(original, audio)
    np.testing.assert_allclose(result, audio * gain, atol=1e-7)
    assert result.dtype == audio.dtype
    assert loudness(torch.from_numpy(result)[None, :], sr).item() == pytest.approx(
        -16, abs=0.01
    )


def test_gain_is_bounded_and_respects_intersample_peaks_across_blocks():
    sr = 32000
    audio = 0.05 * tone(sr)
    result = raise_quiet_output(audio, sr)
    np.testing.assert_allclose(result, audio * 10 ** (6 / 20), atol=1e-7)
    # This two-sample transient has a higher reconstructed peak between samples.
    audio[sr - 1 : sr + 1] = 0.6
    result = raise_quiet_output(audio, sr)
    assert result.max() > audio.max()
    peak = np.max(np.abs(soxr.resample(result, sr, 4 * sr, quality="HQ")))
    assert 20 * np.log10(peak) == pytest.approx(-1, abs=0.01)


def test_gain_skips_short_quiet_and_already_loud_audio():
    sr = 32000
    for audio in (
        np.zeros(sr, dtype=np.float32),
        0.1 * tone(sr)[: sr // 3],
        0.001 * tone(sr),
        0.4 * tone(sr),
    ):
        np.testing.assert_array_equal(raise_quiet_output(audio, sr), audio)


def test_gain_does_not_raise_background_noise_when_the_guide_is_unvoiced():
    noise = np.random.default_rng(42).normal(0, 0.04, 32000).astype(np.float32)
    confidence = np.zeros(100, dtype=np.float32)
    confidence[45:47] = 0.9
    np.testing.assert_array_equal(raise_quiet_output(noise, 32000, confidence), noise)


def test_worker_preserves_explicit_choices():
    from backend.infer.worker import map_params

    defaults = map_params({}, "in.wav", "out.wav")
    assert defaults["hsvc_auto_gain"] is True
    assert defaults["hsvc_clarity"] is True
    assert defaults["f0_method"] == "auto"
    manual = map_params(
        {"f0Method": "rmvpe", "hsvcAutoGain": "false", "hsvcClarity": "false"},
        "in.wav",
        "out.wav",
    )
    assert manual["hsvc_auto_gain"] is False
    assert manual["hsvc_clarity"] is False
    assert manual["f0_method"] == "rmvpe"

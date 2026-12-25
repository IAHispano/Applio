"""Signal-level checks for the optional offline HSVC articulation path."""

import numpy as np
import pytest
import torch
from scipy import signal

from backend.architectures.hsvc import articulation
from backend.architectures.hsvc.articulation import (
    restore_articulation,
    support_voiced_onsets,
)

RATES = (16000, 24000, 32000, 40000, 44100, 48000)


def _noise(sr, seed):
    return np.random.default_rng(seed).standard_normal(sr, dtype=np.float32)


def _rms(x):
    return np.sqrt(np.mean(x**2))


def _band(x, sr, low, high):
    sos = signal.butter(4, [low, high], btype="bandpass", fs=sr, output="sos")
    return signal.sosfiltfilt(sos, x).astype(np.float32)


def test_stable_voiced_onset_uses_only_the_following_note():
    f0 = torch.tensor([[0, 0, 0, 242, 240, 239, 239, 238, 241, 238, 238, 238.0]])
    confidence = torch.tensor([[0, 0, 0, 0.1, 0.1, 0.1, 0.1, 0.9, 0.8, 0.7, 0.2, 0.8]])
    original = confidence.clone()
    result = support_voiced_onsets(f0, confidence, torch.full_like(f0, -20))
    torch.testing.assert_close(original, confidence)
    torch.testing.assert_close(result[:, :3], original[:, :3])
    assert 0.79 < result[0, 3] <= 0.8
    assert (torch.diff(result[0, 3:7]) < 0).all()
    torch.testing.assert_close(result[:, 7:], original[:, 7:])


def test_note_after_silence_keeps_its_natural_attack():
    f0 = torch.full((3, 14), 210.0)
    f0[:, :4] = 0
    confidence = torch.full_like(f0, 0.9)
    confidence[:, :4] = 0
    confidence[:, 4:7] = 0.1
    energy = torch.full_like(f0, -20)
    energy[0, :4] = -60
    energy[1, :3] = -60

    result = support_voiced_onsets(f0, confidence, energy)
    torch.testing.assert_close(result[0], confidence[0])
    # One frame of preceding sound provides less support than a full 30 ms.
    assert 0.1 < result[1, 4] < result[2, 4]
    torch.testing.assert_close(result[:, 7:], confidence[:, 7:])


def test_unsupported_onsets_are_unchanged():
    f0 = torch.zeros((6, 12))
    f0[:, 2:] = 220
    # Short run, pitch jump, following note across a gap, isolated confidence
    # spike, low energy and a note already in progress at the file boundary.
    f0[0, 5:] = 0
    f0[1, 5:] = 440
    f0[2, 7] = 0
    f0[5, :] = 220
    confidence = torch.full_like(f0, 0.1)
    confidence[:, 6:] = 0.9
    confidence[3, 7:] = 0.1
    confidence[f0 == 0] = 0
    energy = torch.full_like(f0, -20)
    energy[4, :] = -38
    for stop in (1, 4, 5, 7, 12):
        pitch, conf, level = (x[:, :stop] for x in (f0, confidence, energy))
        torch.testing.assert_close(support_voiced_onsets(pitch, conf, level), conf)


def test_onset_support_does_not_spread_to_other_frames_or_batch_items():
    rng = torch.Generator().manual_seed(7)
    f0 = torch.randint(0, 2, (12, 1000), generator=rng).float() * 200
    confidence = torch.rand(f0.shape, generator=rng) * (f0 > 0)
    energy = torch.full_like(f0, -20)
    result = support_voiced_onsets(f0, confidence, energy)
    assert torch.all((result >= confidence) & (result <= 1))
    torch.testing.assert_close(result[f0 == 0], confidence[f0 == 0])
    separate = torch.cat(
        [
            support_voiced_onsets(f[None], c[None], e[None])
            for f, c, e in zip(f0, confidence, energy)
        ]
    )
    torch.testing.assert_close(result, separate)


@pytest.mark.parametrize("sr", RATES)
def test_brief_burst_regains_contrast_without_copying_the_source_pitch(sr):
    t = np.arange(sr) / sr
    f0 = np.full(100, 220, dtype=np.float32)
    f0[40:60] = 0
    noise = _band(_noise(sr, 10), sr, 3200, 5500)
    pulse = np.abs(t - 0.5) < 0.02
    reference = (
        0.1 * np.sin(2 * np.pi * 480 * t) + noise * (0.03 + 0.3 * pulse)
    ).astype(np.float32)
    render = (0.1 * np.sin(2 * np.pi * 220 * t) + noise * (0.03 + 0.04 * pulse)).astype(
        np.float32
    )
    result = restore_articulation(reference, render, sr, f0, f0 > 0)
    assert result.dtype == render.dtype
    assert result.shape == render.shape
    assert np.isfinite(result).all()
    before = _rms(_band(render, sr, 3200, 5500)[pulse])
    after = _rms(_band(result, sr, 3200, 5500)[pulse])
    assert 1.15 * before < after < 2 * before
    assert _rms(_band(result, sr, 440, 520)[pulse]) < 0.002
    rescaled = restore_articulation(reference * 0.25, render, sr, f0, f0 > 0)
    np.testing.assert_allclose(rescaled, result, atol=1e-6)


def test_guards_for_silence_unvoiced_or_unaligned_input():
    sr = 32000
    x, y = _noise(sr, 6), _noise(sr, 7)
    f0 = np.zeros(100, dtype=np.float32)
    assert restore_articulation(x, y, sr, f0, f0 > 0) is y
    f0[:] = 220
    zero = np.zeros_like(y)
    assert restore_articulation(x, zero, sr, f0, f0 > 0) is zero
    assert restore_articulation(zero, y, sr, f0, f0 > 0) is y
    assert restore_articulation(x[:100], y, sr, f0, f0 > 0) is y
    assert restore_articulation(x[: -sr // 10], y, sr, f0, f0 > 0) is y


def test_processing_blocks_do_not_change_the_result(monkeypatch):
    sr = 44100
    x = _noise(sr, 12)
    y = _noise(sr, 13)
    f0 = np.tile([0, 0, 0, 330, 330], 20).astype(np.float32)
    detail = restore_articulation(x[:-53], y, sr, f0, f0 > 0)
    monkeypatch.setattr(articulation, "_BLOCK", 19)
    np.testing.assert_allclose(
        restore_articulation(x[:-53], y, sr, f0, f0 > 0), detail, atol=2e-6
    )


def test_unvoiced_pause_keeps_synthetic_noise_and_rejects_background_tones():
    sr = 32000
    t = np.arange(sr) / sr
    f0 = np.full(100, 215.0, dtype=np.float32)
    f0[15:80] = 0
    reference = np.sin(2 * np.pi * 1175 * t).astype(np.float32)
    render = _noise(sr, 18) * 0.05
    result = restore_articulation(reference, render, sr, f0, f0 > 0)

    # Inverting every source sample leaves the render unchanged. There can
    # be no waveform or phase feed-through, even at an unvoiced onset.
    np.testing.assert_array_equal(
        result, restore_articulation(-reference, render, sr, f0, f0 > 0)
    )
    pause = (t > 0.23) & (t < 0.58)
    np.testing.assert_array_equal(result[pause], render[pause])
    assert not np.array_equal(result, render)


def test_quiet_held_note_survives_low_confidence_and_louder_surroundings():
    sr = 32000
    t = np.arange(sr) / sr
    f0 = np.full(100, 300.0, dtype=np.float32)
    conf = np.ones_like(f0)
    conf[30:57] = 0.08
    render = (np.sin(2 * np.pi * 300 * t) * 0.3).astype(np.float32)
    render[(t > 0.3) & (t < 0.57)] *= 0.025
    result = restore_articulation(render, render, sr, f0, conf)
    quiet = (t > 0.38) & (t < 0.50)
    np.testing.assert_array_equal(result[quiet], render[quiet])


@pytest.mark.parametrize("sr", RATES)
def test_sustained_vowel_keeps_its_own_spectral_balance(sr):
    t = np.arange(sr) / sr
    f0 = np.full(100, 200, dtype=np.float32)
    reference = (0.25 * np.sin(2 * np.pi * 450 * t)).astype(np.float32)
    render = (
        0.18 * np.sin(2 * np.pi * 200 * t) + 0.08 * np.sin(2 * np.pi * 2800 * t)
    ).astype(np.float32)
    result = restore_articulation(reference, render, sr, f0, f0 > 0)
    center = (t > 0.35) & (t < 0.65)
    np.testing.assert_allclose(result[center], render[center], atol=1e-5)


def test_shared_release_stands_out_from_sustained_unvoiced_noise():
    sr = 32000
    t = np.arange(sr) / sr
    f0 = np.zeros(100, dtype=np.float32)
    f0[52:] = 220
    # A level step followed by 120 ms of constant low-band energy, then
    # a vowel. The burst and the following air have the same input level.
    unvoiced = 0.15 * np.sin(2 * np.pi * 800 * t) * (t >= 0.40)
    audio = np.where(t < 0.52, unvoiced, 0.18 * np.sin(2 * np.pi * 220 * t))
    audio = audio.astype(np.float32)
    result = restore_articulation(audio, audio, sr, f0, f0 > 0)
    burst = (t > 0.41) & (t < 0.43)
    air = (t > 0.47) & (t < 0.49)
    assert 1.5 * _rms(result[air]) < _rms(result[burst]) < _rms(audio[burst])
    assert np.count_nonzero(result[t < 0.38]) == 0


def test_release_requires_a_recent_rise_in_both_signals():
    steady = np.zeros(80, dtype=np.float32)
    step = steady.copy()
    step[:30] = -36
    for a, b in ((step, steady), (steady, step), (step, step / 4)):
        np.testing.assert_array_equal(articulation._release(a, b), 0)
    release = articulation._release(step, step)
    assert release[34] > 0.99
    assert np.all(release[:25] == 0)
    assert np.all(release[45:] == 0)


def test_vowel_entry_support_is_bounded_and_preserves_a_soft_reference():
    voiced = np.zeros(80, dtype=np.float32)
    voiced[20:] = 1
    unvoiced = 1 - voiced
    steady = np.zeros_like(voiced)
    delayed = steady.copy()
    delayed[:26] = -6
    # A second rise, well inside the sustained vowel, is ineligible.
    delayed[45:52] = -6
    entry = articulation._vowel_entry(steady, delayed, voiced, unvoiced)
    assert 2.5 < entry[23] <= 3
    assert np.all(entry[:15] == 0)
    assert np.all(entry[35:] == 0)
    assert np.all((entry >= 0) & (entry <= 3))
    for ref, out in ((delayed * 2, delayed), (delayed, steady), (steady, steady)):
        np.testing.assert_array_equal(
            articulation._vowel_entry(ref, out, voiced, unvoiced), 0
        )


def test_reduces_loud_low_frequency_noise_only_before_supported_voicing():
    sr = 32000
    t = np.arange(sr) / sr
    unvoiced = _band(_noise(sr, 20), sr, 320, 1300)
    f0 = np.zeros(100, dtype=np.float32)
    f0[55:] = 220
    audio = np.where(t < 0.55, unvoiced, 0.3 * np.sin(2 * np.pi * 220 * t))
    audio = audio.astype(np.float32)
    result = restore_articulation(audio, audio, sr, f0, f0 > 0)
    onset = (t > 0.43) & (t < 0.5)
    assert 0.3 < _rms(result[onset]) / _rms(audio[onset]) < 0.65
    rejected = restore_articulation(audio, audio, sr, f0, np.zeros_like(f0))
    np.testing.assert_array_equal(rejected[onset], audio[onset])


@pytest.mark.parametrize(
    "is_hsvc,enabled,fullband,cells,probes,expected",
    [
        (False, True, True, 16, 1, 1),
        (True, False, True, 16, 1, 1),
        (True, True, False, 16, 1, 1),
        (True, True, True, 16, 1, 8),
        (True, True, True, 3, 1, 3),
        (True, True, True, 16, 12, 12),
        (True, True, True, 16, 4, 4),
        (True, True, True, None, None, None),
    ],
)
def test_only_fullband_hsvc_uses_the_joined_render(
    monkeypatch, tmp_path, is_hsvc, enabled, fullband, cells, probes, expected
):
    from types import SimpleNamespace

    import faiss

    from backend.infer.pipeline import Pipeline

    cfg = SimpleNamespace(device="cpu", x_pad=1, x_query=1, x_center=2, x_max=2)
    pipe = Pipeline(32000, cfg, is_hsvc=is_hsvc)
    model = SimpleNamespace(config=SimpleNamespace(sample_rate=32000, hop_in=320))
    signal_in = 0.1 * np.sin(2 * np.pi * 230 * np.arange(48000) / 16000)
    source = np.repeat(signal_in, 2).astype(np.float32)
    calls = []
    path = tmp_path / "voice.index"
    if cells is None:
        index = faiss.IndexFlatL2(2)
    else:
        centers = faiss.IndexFlatL2(2)
        centers.add(np.arange(2 * cells, dtype=np.float32).reshape(cells, 2))
        index = faiss.IndexIVFFlat(centers, 2, cells)
        index.nprobe = probes
    index.add(np.zeros((1, 2), dtype=np.float32))
    faiss.write_index(index, str(path))

    def contours(audio_pad, length, *args):
        pipe._last_vuv_conf = np.full(length, 0.9, dtype=np.float32)
        return np.ones(length, dtype=np.int64), np.full(length, 230.0, dtype=np.float32)

    def convert(model, net_g, sid, audio, pitch, pitchf, index, *args, **kwargs):
        assert index is not None
        assert getattr(index, "nprobe", None) == expected
        # The encoder gets one extra context frame at a split. The vocoder
        # outputs exactly the duration of the corresponding pitch controls.
        return np.zeros(pitch.shape[1] * 320, dtype=np.float32)

    def capture(reference, render, sr, f0, confidence):
        calls.append(len(render))
        assert sr == 32000
        assert len(reference) == len(render) == len(source)
        assert f0.shape == confidence.shape == (300,)
        np.testing.assert_allclose(f0, 230, rtol=1e-4)
        return render + 0.25

    monkeypatch.setattr(pipe, "get_f0", contours)
    monkeypatch.setattr(pipe, "voice_conversion", convert)
    monkeypatch.setattr(articulation, "restore_articulation", capture)
    output = pipe.pipeline(
        model=None,
        net_g=model,
        sid=0,
        audio=signal_in,
        pitch=0,
        f0_method="auto",
        file_index=str(path),
        index_rate=0.75,
        pitch_guidance=True,
        volume_envelope=1,
        version="v2",
        protect=0.5,
        f0_autotune=False,
        f0_autotune_strength=1,
        proposed_pitch=False,
        proposed_pitch_threshold=155,
        audio_fullband=source if fullband else None,
        hsvc_clarity=enabled,
    )
    assert getattr(faiss.read_index(str(path)), "nprobe", None) == probes
    if is_hsvc and enabled and fullband:
        assert calls == [len(source)]
        np.testing.assert_array_equal(output, 0.25)
    else:
        assert not calls
        np.testing.assert_array_equal(output, 0.0)

"""Offline pitch control regressions. No checkpoints or network access required."""

from types import SimpleNamespace

import numpy as np
import pytest

from backend.architectures.hsvc import pitch
from backend.infer.pipeline import Pipeline


def tone(hz, frames=60):
    return np.sin(2 * np.pi * hz * np.arange(frames * 160) / 16000).astype(np.float32)


def track(value, frames=60):
    return np.full(frames, value, dtype=np.float32)


def test_recovers_sustained_note_but_preserves_original_pitch_and_confidence():
    f0, vuv = track(331), track(0.9)
    f0[15:37] = 0
    vuv[15:37] = 0
    vuv[40:45] = 0.45
    guide, strength = track(330), track(0.96)
    audio = tone(330)
    repaired, confidence = pitch.refine_pitch(audio, f0, vuv, guide, strength)

    np.testing.assert_array_equal(repaired[15:37], 330)
    np.testing.assert_array_equal(confidence[15:37], strength[15:37])
    np.testing.assert_array_equal(repaired[f0 > 0], 331)
    np.testing.assert_array_equal(confidence[f0 > 0], vuv[f0 > 0])
    np.testing.assert_array_equal(f0[15:37], 0)
    np.testing.assert_array_equal(vuv[15:37], 0)
    np.testing.assert_array_equal(audio, tone(330))


@pytest.mark.parametrize(
    "audio", [track(0, 9600), np.random.default_rng(42).normal(size=9600)]
)
def test_rejects_high_confidence_guide_on_silence_and_noise(audio):
    f0, vuv = pitch.refine_pitch(audio, track(0), track(0), track(250), track(0.99))
    assert not f0.any()
    assert not vuv.any()


def test_faint_periodic_tail_does_not_revoice_a_pause():
    audio = tone(300)
    audio[30 * 160 :] *= 0.02
    f0, vuv = pitch.refine_pitch(audio, track(0), track(0), track(300), track(0.9))
    assert f0[15] == 300
    assert not f0[33:].any()
    assert not vuv[33:].any()


def test_does_not_extend_a_sustained_vowel_into_its_echo():
    f0, vuv = track(360), track(0.9)
    f0[30:] = vuv[30:] = 0
    audio = tone(360)
    audio[30 * 160 :] *= np.exp(-np.arange(30 * 160) / 800)
    recovered, _ = pitch.refine_pitch(audio, f0, vuv, track(360), track(0.95))
    np.testing.assert_array_equal(recovered, f0)

    # A different, quieter note at the transition should be retained.
    audio[30 * 160 :] = 0.2 * tone(480, 30)
    guide = track(360)
    guide[30:] = 480
    recovered, _ = pitch.refine_pitch(audio, f0, vuv, guide, track(0.95))
    np.testing.assert_array_equal(recovered[33:56], 480)


def test_quiet_note_needs_sustained_confidence_on_both_sides():
    audio = 0.05 * tone(300)
    strength = track(0.6)
    strength[10:17] = 0.95
    strength[30:50] = 0.95
    f0, vuv = pitch.refine_pitch(audio, track(0), track(0), track(300), strength)
    np.testing.assert_array_equal(np.flatnonzero(f0), np.arange(35, 45))
    np.testing.assert_array_equal(vuv[35:45], strength[35:45])


def test_short_resonance_needs_stronger_support_than_a_sustained_note():
    f0 = track(200)
    f0[10:13] = f0[25:36] = 0
    vuv = (f0 > 0).astype(np.float32)
    audio = tone(200)
    noisy = audio + np.random.default_rng(42).normal(0, 0.25, len(audio))
    repaired, _ = pitch.refine_pitch(noisy, f0, vuv, track(200), track(0.9))
    np.testing.assert_array_equal(repaired[10:13], 0)
    np.testing.assert_array_equal(repaired[25:36], 200)

    # A clearly periodic waveform can still recover the brief gap.
    repaired, _ = pitch.refine_pitch(audio, f0, vuv, track(200), track(0.9))
    np.testing.assert_array_equal(repaired[10:13], 200)


def test_bass_requires_more_than_a_short_resonance():
    audio = tone(64)
    f0, _ = pitch.refine_pitch(audio, track(0), track(0), track(64), track(0.9))
    assert f0[30] == 64
    audio[: 29 * 160] = audio[32 * 160 :] = 0
    f0, _ = pitch.refine_pitch(audio, track(0), track(0), track(64), track(0.9))
    assert not f0.any()


def test_does_not_interpolate_across_a_pause_or_follow_an_isolated_estimate():
    audio = tone(250)
    audio[20 * 160 : 40 * 160] = 0
    guide = track(250)
    guide[2:15] = 0
    guide[8] = 250
    f0, _ = pitch.refine_pitch(audio, track(0), track(0), guide, track(0.95))
    assert f0[8] == 0
    assert f0[17] == f0[43] == 250
    assert not f0[22:39].any()


def test_does_not_replace_existing_ordinary_notes_even_at_low_confidence():
    vuv = track(0.05)
    vuv[30:] = 0.92
    f0, confidence = pitch.refine_pitch(
        tone(240), track(170), vuv, track(240), track(0.96)
    )
    np.testing.assert_array_equal(f0, 170)
    np.testing.assert_array_equal(confidence, vuv)


def test_does_not_fill_a_gap_with_a_subharmonic_or_uncertain_note():
    for guide, strength in ((330, 0.95), (660, 0.3)):
        f0, _ = pitch.refine_pitch(
            tone(660), track(0), track(0), track(guide), track(strength)
        )
        assert not f0.any()


def test_high_note_can_unfold_but_an_overtone_cannot_replace_the_fundamental():
    for hz in (1200, 1880):
        f0, _ = pitch.refine_pitch(
            tone(hz), track(hz / 2), track(0.6), track(hz), track(0.8)
        )
        assert f0[30] == hz
    audio = tone(1200) + 0.3 * tone(600)
    f0, _ = pitch.refine_pitch(audio, track(600), track(0.6), track(1200), track(0.8))
    assert f0[30] == 600
    f0, _ = pitch.refine_pitch(audio, track(0), track(0), track(1200), track(0.8))
    assert f0[30] == 0


def test_long_and_short_inputs_keep_the_100hz_grid():
    for size in (0, 1, 1500):
        f0, vuv = pitch.refine_pitch(
            tone(200, size),
            track(0, size),
            track(0, size),
            track(200, size),
            track(0.9, size),
        )
        assert f0.shape == vuv.shape == (size,)
        np.testing.assert_array_equal(f0[3:-3], 200)


def pipeline(is_hsvc=True, high_register=False):
    config = SimpleNamespace(device="cpu", x_pad=1, x_query=1, x_center=2, x_max=2)
    pipe = Pipeline(32000, config, is_hsvc=is_hsvc)
    pipe.f0_models["rmvpe"] = SimpleNamespace(
        get_f0=lambda x, filter_radius: track(0),
        last_vuv_conf=track(0),
        high_register={"enabled": high_register},
    )
    return pipe


def test_auto_checks_the_unshifted_audio_and_keeps_the_guide_cached(
    tmp_path, monkeypatch
):
    from hsvc.vc.predictors import swiftf0

    calls = []

    class Guide:
        def __init__(self, path, device):
            calls.append(path)

        def infer_100hz(self, audio, n_frames, threshold):
            return track(250, n_frames), track(0.9, n_frames)

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HSVC_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(swiftf0, "SwiftF0Predictor", Guide)
    pipe = pipeline()
    for shift, expected in ((12, 500), (-12, 125)):
        _, f0 = pipe.get_f0(tone(250), 60, f0_method="auto", pitch=shift)
        assert f0[30] == expected
        assert pipe._last_vuv_conf[30] == pytest.approx(0.9)
    assert len(calls) == 1
    assert not pipe.f0_models["rmvpe"].last_vuv_conf.any()


@pytest.mark.parametrize(
    "hsvc,method,manual",
    [(False, "auto", False), (True, "rmvpe", False), (True, "auto", True)],
)
def test_manual_and_rvc_paths_do_not_run_the_guide(monkeypatch, hsvc, method, manual):
    monkeypatch.setattr(
        pitch, "pitch_guide", lambda *_: pytest.fail("unexpected second pass")
    )
    pipe = pipeline(hsvc, manual)
    _, f0 = pipe.get_f0(tone(250), 60, f0_method=method)
    assert not f0.any()
    assert not pipe._last_vuv_conf.any()


def test_missing_local_guide_falls_back_to_rmvpe_once(tmp_path, monkeypatch, caplog):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HSVC_CACHE_DIR", str(tmp_path))
    pipe = pipeline()
    for _ in range(2):
        _, f0 = pipe.get_f0(tone(250), 60, f0_method="auto")
        assert not f0.any()
    assert caplog.text.count("Using RMVPE alone") == 1


def test_guide_runtime_failure_preserves_rmvpe():
    class BrokenGuide:
        def infer_100hz(self, *args, **kwargs):
            raise RuntimeError("Unavailable ONNX provider")

    pipe = pipeline()
    pipe.f0_models["hsvc_swift"] = BrokenGuide()
    pipe.f0_models["rmvpe"].get_f0 = lambda *_args, **_kwargs: track(220)
    pipe.f0_models["rmvpe"].last_vuv_conf = track(0.73)
    _, f0 = pipe.get_f0(tone(220), 60, f0_method="auto")
    np.testing.assert_array_equal(f0, 220)
    np.testing.assert_allclose(pipe._last_vuv_conf, 0.73)


@pytest.mark.parametrize("command", ["infer", "batch-infer"])
@pytest.mark.parametrize("method", [None, "auto"])
def test_offline_cli_respects_explicit_pitch_selection(monkeypatch, command, method):
    from click.testing import CliRunner

    import core

    seen = {}
    converter = SimpleNamespace(
        convert_audio=seen.update, convert_audio_batch=seen.update
    )
    monkeypatch.setattr(core, "import_voice_converter", lambda: converter)
    suffix = "path" if command == "infer" else "folder"
    args = [
        command,
        f"--input-{suffix}",
        "source",
        f"--output-{suffix}",
        "render",
        "--pth-path",
        "model.pth",
        "--index-path",
        "",
    ]
    if method:
        args += ["--f0-method", method, "--no-hsvc-auto-gain", "--no-hsvc-clarity"]
    result = CliRunner().invoke(core.cli, args)
    assert result.exit_code == 0, result.output
    assert seen["f0_method"] == (method or "rmvpe")
    assert seen["hsvc_auto_gain"] is (method is None)
    assert seen["hsvc_clarity"] is (method is None)


def test_hspe_predictor_v201_crossfaded_rolling_windows():
    from backend.lib.predictors.HSPE import HSPEPredictor

    pred = HSPEPredictor.__new__(HSPEPredictor)
    pred.causal = False
    pred._fast_left_frames = 151
    pred._stateful = False
    calls = []

    def fake_run(audio, fmin, fmax, history, save_state):
        assert history is None
        assert save_state is False
        m = max(1, len(audio) // 160)
        calls.append(m)
        return np.full(m, 330.0, dtype=np.float64), np.full(m, 0.92, dtype=np.float64), None

    pred._run = fake_run
    wav = np.full(16000 * 6, 0.1, dtype=np.float32)  # 600 frames (> 250)
    f0, vuv = pred.infer_from_audio_with_vuv(wav, sample_rate=16000, p_len=600)
    assert len(calls) >= 3
    assert f0.shape == (600,)
    assert vuv.shape == (600,)
    np.testing.assert_allclose(f0, 330.0, atol=1e-3)
    np.testing.assert_allclose(vuv, 0.92, atol=1e-4)

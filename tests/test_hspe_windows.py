"""Verify the ONNX metadata selects the appropriate long-audio policy."""

from types import SimpleNamespace

import numpy as np
import pytest

from backend.lib.predictors.HSPE import HSPEPredictor


def predictor(tmp_path, monkeypatch, **metadata):
    path = tmp_path / "detector.onnx"
    path.touch()
    session = SimpleNamespace(
        get_modelmeta=lambda: SimpleNamespace(custom_metadata_map=metadata),
        get_overridable_initializers=lambda: [SimpleNamespace(name="history")],
    )
    monkeypatch.setattr("onnxruntime.InferenceSession", lambda *a, **kw: session)
    return HSPEPredictor(str(path))


@pytest.mark.parametrize("windowed", [False, True])
def test_offline_crossfade_runs_once(tmp_path, monkeypatch, windowed):
    # v2.0.1 rolls in Python. v2.1 embeds its own loop in the graph.
    metadata = {"windowed_offline": "True"} if windowed else {}
    pred = predictor(tmp_path, monkeypatch, **metadata)
    calls = []

    def fake_run(audio, fmin, fmax, history, save_state):
        assert history is None
        assert save_state is False
        m = max(1, len(audio) // 160)
        calls.append(m)
        return (
            np.full(m, 330.0, dtype=np.float64),
            np.full(m, 0.92, dtype=np.float64),
            None,
        )

    pred._run = fake_run
    wav = np.full(16000 * 6, 0.1, dtype=np.float32)  # 600 frames (> 250)
    f0, vuv = pred.infer_from_audio_with_vuv(wav, sample_rate=16000, p_len=600)
    if windowed:
        assert calls == [600]
    else:
        assert len(calls) >= 3
    assert f0.shape == (600,)
    assert vuv.shape == (600,)
    np.testing.assert_allclose(f0, 330.0, atol=1e-3)
    np.testing.assert_allclose(vuv, 0.92, atol=1e-4)


def test_fast_carries_committed_history_without_lookahead(tmp_path, monkeypatch):
    pred = predictor(
        tmp_path,
        monkeypatch,
        causal="True",
        bounded_horizon="True",
        stream_left_frames="151",
    )
    calls = []

    def fake_run(audio, fmin, fmax, history, save_state):
        n = len(audio) // 160
        if not calls:
            assert history is None and save_state
        else:
            assert not save_state
            np.testing.assert_array_equal(history[0, :, 0], np.arange(2849, 3000))
        calls.append(n)
        states = np.arange(n)[None, :, None] if save_state else None
        return np.full(n, 330.0), np.full(n, 0.92), states

    pred._run = fake_run
    wav = np.full(3100 * 160 + 71, 0.1, dtype=np.float32)
    f0, vuv = pred.infer_from_audio_with_vuv(wav)
    assert calls == [3004, 251]
    assert f0.shape == vuv.shape == (3100,)
    np.testing.assert_allclose(f0, 330.0)
    np.testing.assert_allclose(vuv, 0.92)

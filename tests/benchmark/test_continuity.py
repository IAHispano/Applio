import json

import numpy as np
import pytest
import soundfile as sf

from tests.benchmark.continuity import compare, continuity


def test_missing_frames_exclude_onsets_and_count_separate_gaps():
    reference = np.zeros(40)
    reference[5:35] = 220
    render = reference.copy()
    render[4] = 220
    render[5:8] = 0
    render[11:16] = 0
    render[19] = 0
    render[21:23] = 440
    render[32:35] = 0
    result = continuity(reference, render)
    assert result["interior_frames"] == 24
    assert result["missing_interior_frames"] == 6
    assert result["longest_gap_ms"] == 50
    assert result["gaps_ms"] == [[110, 160], [190, 200]]
    assert result["extra_voiced_frames"] == 1
    assert result["pitch_errors_over_800c"] == 2


def test_unvoiced_render_produces_valid_json():
    result = continuity(np.full(20, 150), np.zeros(20))
    assert result["f0_cents_med"] is None
    assert result["pitch_f1_50c"] == 0
    assert result["missing_interior_frames"] == 14
    json.dumps(result, allow_nan=False)


def test_refuses_unaligned_recordings(tmp_path):
    a, b = tmp_path / "source.wav", tmp_path / "short.wav"
    sf.write(a, np.zeros(16000), 16000)
    sf.write(b, np.zeros(12000), 16000)
    with pytest.raises(ValueError, match="Align"):
        compare(a, [b])


def test_track_analyzes_matching_durations_across_sample_rates(tmp_path):
    pytest.importorskip("parselmouth")
    a, b = tmp_path / "source.wav", tmp_path / "render.wav"
    tone = np.sin(2 * np.pi * 250 * np.arange(32000) / 32000)
    sf.write(a, np.stack([tone, tone], axis=1), 32000)
    sf.write(b, tone[::2][:-75], 16000)
    result = compare(a, [b])[str(b)]
    assert result["interior_frames"] > 80
    assert result["gaps_ms"] == []
    assert result["pitch_f1_50c"] == 1

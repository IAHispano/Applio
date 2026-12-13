import json

import numpy as np
import pytest
import soundfile as sf

from tests.benchmark.continuity import compare, continuity


def test_onsets_separate_late_entries_from_continuous_voicing():
    reference = np.zeros(80)
    for start in (5, 20, 35, 50, 65):
        reference[start : start + 8] = 220
    render = reference.copy()
    render[5:7] = 0  # 20 ms late, still within tolerance
    render[20:23] = 0  # 30 ms late
    render[35:43] = 0
    render[36] = 220  # a single detection does not count
    render[47:50] = 220  # continuous voice across the leading gap
    assert continuity(reference, render)["onsets"] == {
        "count": 5,
        "late_or_missing_ms": [200, 350],
        "voiced_through_gap_ms": [500],
    }


def test_onsets_need_context_and_a_sustained_source_note():
    reference = np.zeros(37)
    reference[:8] = 180
    reference[10:16] = 180  # only 20 ms of preceding silence
    reference[19:24] = 180  # too short
    reference[27:33] = 180  # exactly 30 ms of silence and 60 ms of voice
    reference[36:] = 180
    result = continuity(reference, np.zeros_like(reference))
    assert result["onsets"] == {
        "count": 1,
        "late_or_missing_ms": [270],
        "voiced_through_gap_ms": [],
    }
    assert continuity(np.zeros(25), np.zeros(25))["onsets"]["count"] == 0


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

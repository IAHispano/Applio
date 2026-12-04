import hashlib
from pathlib import Path
from unittest.mock import Mock
from zipfile import ZipFile

import pytest

import core
from backend.architectures.hsvc import tts as hstts


def test_preview_import_verifies_checkpoint_and_preserves_cached_model(tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    content = b"preview checkpoint"
    monkeypatch.setattr("hsvc.hub.get_cache_dir", lambda: cache)
    monkeypatch.setattr(hstts, "PREVIEW_SIZE", len(content))
    monkeypatch.setattr(hstts, "PREVIEW_SHA256", hashlib.sha256(content).hexdigest())
    bundle = tmp_path / "preview.zip"
    member = f"preview/{hstts.PREVIEW_FILENAME}"
    with ZipFile(bundle, "w") as archive:
        archive.writestr(member, content)
        archive.writestr("../unrelated.pth", b"unrelated")

    checkpoint = hstts.resolve_hstts_model(bundle)
    assert checkpoint.read_bytes() == content
    assert hstts.resolve_hstts_model() == checkpoint
    assert not (tmp_path / "unrelated.pth").exists()

    with ZipFile(bundle, "w") as archive:
        archive.writestr(member, b"x" * len(content))
    with pytest.raises(ValueError, match="checksum"):
        hstts.resolve_hstts_model(bundle)
    assert checkpoint.read_bytes() == content


@pytest.mark.parametrize(
    ("route", "architecture"),
    [("edge-hsvc", "HSVC"), ("edge-rvc", "RVC")],
)
def test_edge_tts_routes_pass_the_expected_architecture(tmp_path, monkeypatch, route, architecture):
    voice = tmp_path / "voice.pth"
    voice.touch()
    output = tmp_path / "converted.wav"
    output.touch()
    run = Mock(return_value=Mock(returncode=0))
    convert = Mock(return_value=str(output))
    monkeypatch.setattr(core, "run_quiet", run)
    monkeypatch.setattr(core, "import_voice_converter", lambda: Mock(convert_audio=convert))
    monkeypatch.setattr(core.click, "echo", Mock())

    core.tts.callback(
        tts_mode=route, tts_file="", tts_text="Hello", tts_voice="en-US-AnaNeural",
        tts_rate=0, output_tts_path=str(tmp_path / "edge.wav"),
        output_rvc_path=str(output), pth_path=str(voice), index_path="",
        pitch=0, index_rate=0.75, volume_envelope=1, protect=0.5,
        f0_method="rmvpe", f0_autotune=False, f0_autotune_strength=1,
        proposed_pitch=False, proposed_pitch_threshold=155, export_format="WAV",
        embedder_model="contentvec",
    )
    assert "tts.py" in run.call_args.args[0][1]
    assert convert.call_args.kwargs["expected_architecture"] == architecture
    assert Path(convert.call_args.kwargs["audio_output_path"]) == output

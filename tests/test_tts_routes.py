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
    assert not (tmp_path / "unrelated.pth").exists()

    with ZipFile(bundle, "w") as archive:
        archive.writestr(member, b"x" * len(content))
    with pytest.raises(ValueError, match="checksum"):
        hstts.resolve_hstts_model(bundle)
    assert checkpoint.read_bytes() == content


def test_native_tts_discovers_official_voices_before_downloading_base(tmp_path, monkeypatch):
    from hsvc.hub import default_tts_model_path

    monkeypatch.setenv("HSVC_CACHE_DIR", str(tmp_path))
    path = default_tts_model_path()
    path.parent.mkdir()
    path.with_name(hstts.PREVIEW_FILENAME).touch()
    download = Mock(return_value=path)
    monkeypatch.setattr("hsvc.hub.download_tts_base", download)

    options = hstts.native_tts_options()
    assert len(options["languages"]) == 9
    assert options["tts_model"] is None
    download.assert_not_called()
    assert hstts.resolve_hstts_model() == path
    download.assert_called_once_with()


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


def test_native_tts_custom_voice_uses_shared_voice_model(tmp_path, monkeypatch):
    base = tmp_path / "base.pth"
    voice = tmp_path / "voice.pth"
    output = tmp_path / "speech.wav"
    index = tmp_path / "voice.index"
    for path in (base, voice, index):
        path.touch()

    def render(args, **_kwargs):
        Path(args[args.index("--output") + 1]).write_bytes(b"speech")
        return Mock(returncode=0)

    run = Mock(side_effect=render)
    monkeypatch.setattr(core, "run_quiet", run)
    core.run_tts_script(
        tts_file="", tts_text="Hello", tts_voice="", tts_rate=0, pitch=0,
        index_rate=0.75, volume_envelope=1, protect=0.5, f0_method="rmvpe",
        output_tts_path=str(output), output_rvc_path="", pth_path=str(voice),
        index_path=str(index), f0_autotune=False, f0_autotune_strength=1,
        proposed_pitch=False, proposed_pitch_threshold=155, export_format="WAV",
        embedder_model="contentvec", tts_mode="hsvc-native", hstts_model=str(base),
        hstts_language="en", hstts_speaker="0", hstts_voice_source="custom",
    )
    args = run.call_args.args[0]
    assert args[args.index("--hsvc-model") + 1] == str(voice)
    assert str(index) not in args
    assert output.read_bytes() == b"speech"

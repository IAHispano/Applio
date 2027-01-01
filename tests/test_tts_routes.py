from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
import soundfile as sf
import torch

import core
from backend.architectures.hsvc import tts as hstts


def test_resolve_hstts_model_accepts_pth_and_rejects_non_pth(tmp_path, monkeypatch):
    ckpt = tmp_path / "HSTTS-Base-48k_v5_31M.pth"
    ckpt.write_bytes(b"v5 tts weights")
    assert hstts.resolve_hstts_model(ckpt) == ckpt.resolve()

    bad = tmp_path / "legacy_preview.zip"
    bad.write_bytes(b"zip")
    with pytest.raises(ValueError, match="\\.pth"):
        hstts.resolve_hstts_model(bad)

    missing = tmp_path / "missing.pth"
    with pytest.raises(FileNotFoundError):
        hstts.resolve_hstts_model(missing)


def test_native_tts_discovers_official_voices_before_downloading_base(
    tmp_path, monkeypatch
):
    from hsvc.hub import default_tts_model_path

    monkeypatch.setenv("HSVC_CACHE_DIR", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    path = default_tts_model_path()
    path.parent.mkdir(parents=True, exist_ok=True)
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
def test_edge_tts_routes_pass_the_expected_architecture(
    tmp_path, monkeypatch, route, architecture
):
    voice = tmp_path / "voice.pth"
    voice.touch()
    output = tmp_path / "converted.wav"
    output.touch()
    run = Mock(return_value=Mock(returncode=0))
    convert = Mock(return_value=str(output))
    monkeypatch.setattr(core, "run_quiet", run)
    monkeypatch.setattr(
        core, "import_voice_converter", lambda: Mock(convert_audio=convert)
    )
    monkeypatch.setattr(core.click, "echo", Mock())

    core.tts.callback(
        tts_mode=route,
        tts_file="",
        tts_text="Hello",
        tts_voice="en-US-AnaNeural",
        tts_rate=0,
        output_tts_path=str(tmp_path / "edge.wav"),
        output_rvc_path=str(output),
        pth_path=str(voice),
        index_path="",
        pitch=0,
        index_rate=0.75,
        volume_envelope=1,
        protect=0.5,
        f0_method="rmvpe",
        f0_autotune=False,
        f0_autotune_strength=1,
        proposed_pitch=False,
        proposed_pitch_threshold=155,
        export_format="WAV",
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
        tts_file="",
        tts_text="Hello",
        tts_voice="",
        tts_rate=0,
        pitch=0,
        index_rate=0.75,
        volume_envelope=1,
        protect=0.5,
        f0_method="rmvpe",
        output_tts_path=str(output),
        output_rvc_path="",
        pth_path=str(voice),
        index_path=str(index),
        f0_autotune=False,
        f0_autotune_strength=1,
        proposed_pitch=False,
        proposed_pitch_threshold=155,
        export_format="WAV",
        embedder_model="contentvec",
        tts_mode="hsvc-native",
        hstts_model=str(base),
        hstts_language="en",
        hstts_speaker="0",
        hstts_voice_source="custom",
        hstts_steps=16,
    )
    args = run.call_args.args[0]
    assert args[args.index("--hsvc-model") + 1] == str(voice)
    assert args[args.index("--steps") + 1] == "16"
    assert str(index) not in args
    assert output.read_bytes() == b"speech"


def test_native_tts_oneshot_passes_ref_audio_and_encoder(tmp_path, monkeypatch):
    base_tts = tmp_path / "HSTTS-Base-48k_v5_31M.pth"
    base_vc = tmp_path / "HSVC-Base-48k_v5_21M.pth"
    ref_enc = tmp_path / "HSVC-Base-48k_v5_21M_ref_encoder.pth"
    ref_wav = tmp_path / "ref.wav"
    output = tmp_path / "oneshot_tts.wav"
    for path in (base_tts, base_vc, ref_enc):
        path.touch()
    sf.write(ref_wav, np.zeros(16000, dtype=np.float32), 16000)

    def render(args, **_kwargs):
        Path(args[args.index("--output") + 1]).write_bytes(b"oneshot-speech")
        return Mock(returncode=0)

    monkeypatch.setattr(core, "run_quiet", Mock(side_effect=render))
    monkeypatch.setattr(hstts, "resolve_hsvc_v5_base", lambda path=None: base_vc)
    monkeypatch.setattr(hstts, "resolve_hsvc_ref_encoder", lambda path=None: ref_enc)

    msg, out = core.run_tts_script(
        tts_file="",
        tts_text="Hola mundo",
        tts_voice="",
        tts_rate=0,
        pitch=0,
        index_rate=0.0,
        volume_envelope=1,
        protect=0.5,
        f0_method="auto",
        output_tts_path=str(output),
        output_rvc_path="",
        pth_path="",
        index_path="",
        f0_autotune=False,
        f0_autotune_strength=1,
        proposed_pitch=False,
        proposed_pitch_threshold=155,
        export_format="WAV",
        embedder_model="spin-v2",
        tts_mode="hsvc-native",
        hstts_model=str(base_tts),
        hstts_language="es",
        hstts_voice_source="oneshot",
        hstts_ref_audio=str(ref_wav),
        hstts_steps=12,
    )
    args = core.run_quiet.call_args.args[0]
    assert args[args.index("--ref-audio") + 1] == str(ref_wav.resolve())
    assert args[args.index("--ref-encoder") + 1] == str(ref_enc)
    assert args[args.index("--hsvc-model") + 1] == str(base_vc)
    assert "--speaker" not in args
    assert out == str(output)
    assert output.read_bytes() == b"oneshot-speech"

    with pytest.raises(ValueError, match="reference audio"):
        core.run_tts_script(
            tts_file="",
            tts_text="Hola",
            tts_voice="",
            tts_rate=0,
            pitch=0,
            index_rate=0.0,
            volume_envelope=1,
            protect=0.5,
            f0_method="auto",
            output_tts_path=str(output),
            output_rvc_path="",
            pth_path="",
            index_path="",
            f0_autotune=False,
            f0_autotune_strength=1,
            proposed_pitch=False,
            proposed_pitch_threshold=155,
            export_format="WAV",
            embedder_model="spin-v2",
            tts_mode="hsvc-native",
            hstts_model=str(base_tts),
            hstts_language="es",
            hstts_voice_source="oneshot",
            hstts_ref_audio="",
        )


def test_vc_oneshot_forwards_ref_audio_through_core_and_infer(tmp_path, monkeypatch):
    ref_wav = tmp_path / "ref.wav"
    sf.write(ref_wav, np.zeros(16000, dtype=np.float32), 16000)
    convert = Mock(return_value=str(tmp_path / "out.wav"))
    monkeypatch.setattr(
        core, "import_voice_converter", lambda: Mock(convert_audio=convert)
    )

    core.run_infer_script(
        pitch=0,
        index_rate=0.0,
        volume_envelope=1.0,
        protect=0.33,
        f0_method="auto",
        input_path=str(tmp_path / "in.wav"),
        output_path=str(tmp_path / "out.wav"),
        pth_path="",
        index_path="",
        f0_autotune=False,
        f0_autotune_strength=1.0,
        proposed_pitch=False,
        proposed_pitch_threshold=155.0,
        export_format="WAV",
        embedder_model="spin-v2",
        hsvc_ref_audio=str(ref_wav),
    )
    assert convert.call_args.kwargs["hsvc_ref_audio"] == str(ref_wav)
    assert convert.call_args.kwargs["model_path"] == ""


def test_realtime_hsvc_v5_preserves_spin_v2_embedder(tmp_path, monkeypatch):
    from backend.realtime import pipeline as rt_pipe

    fake_net = Mock()
    fake_net.config.sample_rate = 48000
    fake_net.to.return_value = fake_net
    fake_net.eval.return_value = fake_net

    fake_engine = Mock()
    fake_engine.HSVCGenerator.from_checkpoint_dict.return_value = (
        fake_net,
        {"spk0": 0},
    )

    monkeypatch.setattr(
        "backend.architectures.hsvc.is_hsvc_checkpoint", lambda cpt: True
    )
    monkeypatch.setattr("backend.architectures.hsvc.require_hsvc", lambda: fake_engine)

    vc = rt_pipe.RealtimeVoiceConverter.__new__(rt_pipe.RealtimeVoiceConverter)
    vc.config = Mock(device="cpu")
    vc.dtype = torch.float32
    vc.cpt = {"architecture": "hsvc", "embedder_model": "spin-v2"}
    vc.setup_network()

    assert vc.architecture == "hsvc"
    assert vc.cpt is None
    assert vc.checkpoint_embedder == "spin-v2"


def test_worker_map_params_forwards_hsvc_oneshot_and_architecture():
    from backend.infer.worker import map_params

    mapped = map_params(
        {
            "pthPath": "",
            "hsvcRefAudio": "/tmp/ref.wav",
            "hsvcRefEncoder": "/tmp/enc.pth",
            "expectedArchitecture": "HSVC",
            "hsvcAutoGain": False,
            "hsvcClarity": True,
        },
        "/tmp/in.wav",
        "/tmp/out.wav",
    )
    assert mapped["hsvc_ref_audio"] == "/tmp/ref.wav"
    assert mapped["hsvc_ref_encoder"] == "/tmp/enc.pth"
    assert mapped["expected_architecture"] == "HSVC"
    assert mapped["hsvc_auto_gain"] is False
    assert mapped["hsvc_clarity"] is True

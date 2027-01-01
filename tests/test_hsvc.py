"""Comprehensive Verification & Spectral Artifact Forensic Unit Tests for HSVC."""

import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import librosa
import numpy as np
import torch
from scipy.ndimage import uniform_filter1d

from hsvc import (
    HardenedSpectralSpeakerCritic,
    HSVCConfig,
    HSVCGenerator,
    HSVCLoss,
    HSVCReferenceEncoder,
    HSVCReferenceEncoderConfig,
    HSVCStreamer,
    MultiDomainSANDiscriminator,
    UtteranceSpeakerAdversary,
    is_hsvc_checkpoint,
    compute_energy_100hz_torch,
    get_config_path,
)


def measure_stationary_comb_db(
    wav: np.ndarray, sr: int = 48000, comb_hz: float = 200.0
) -> float:
    """Forensic detector for stationary STFT frame-rate / ConvTranspose horizontal comb lines."""
    S = np.abs(librosa.stft(wav.astype(np.float32), n_fft=8192, hop_length=480))
    S_db = 20.0 * np.log10(np.maximum(S, 1e-7))
    mean_spec = S_db.mean(axis=1)
    hp = mean_spec - uniform_filter1d(mean_spec, size=15)
    freqs = librosa.fft_frequencies(sr=sr, n_fft=8192)
    peaks = []
    for k in range(1, 11):
        f_t = k * comb_hz
        idx = int(np.argmin(np.abs(freqs - f_t)))
        peaks.append(float(hp[idx]))
    return float(np.mean(peaks))


def test_shapes_and_configs():
    for config in ("48000_v5",):
        cfg_path = get_config_path(config)
        with open(cfg_path) as f:
            cfg = HSVCConfig.from_dict(json.load(f)["model"])
        assert (
            cfg.use_spec_res is False
        ), f"{cfg_path} must disable unmodulated spec_res!"
        G = HSVCGenerator(cfg).eval()
        B, T = 2, 40
        c = torch.randn(B, T, 768)
        f0 = torch.full((B, T), 260.0)
        vc = torch.ones(B, T)
        e = torch.full((B, T), -20.0)
        hf = torch.full((B, T), -30.0)
        sid = torch.tensor([0, 1])
        with torch.no_grad():
            y, z, turns = G(c, f0, vc, e, hf, sid, return_bottleneck=True)
        assert y.shape == (B, 1, T * 480)
        assert z.shape == (B, T, cfg.bottleneck_dim)
        assert torch.isfinite(y).all()
        print(
            f"  [OK] {cfg_path}: G={sum(p.numel() for p in G.parameters())/1e6:.2f}M, out={tuple(y.shape)}"
        )


def test_silence_gate_and_zero_200hz_comb():
    torch.manual_seed(42)
    with open(get_config_path()) as f:
        cfg = HSVCConfig.from_dict(json.load(f)["model"])
    G = HSVCGenerator(cfg).eval()
    T = 300
    c = torch.randn(1, T, 768)
    # Continuous logarithmic chirp 140->440 Hz so no real vocal harmonic sits on a fixed 200Hz line
    f0 = torch.from_numpy(np.geomspace(140.0, 440.0, T).astype(np.float32)).unsqueeze(0)
    vc = torch.ones(1, T)
    e = torch.full((1, T), -20.0)
    hf = torch.full((1, T), -30.0)
    sid = torch.tensor([0])
    with torch.no_grad():
        y_sing = G(c, f0, vc, e, hf, sid)[0, 0].numpy()
    comb_200 = measure_stationary_comb_db(y_sing, 48000, 200.0)
    assert (
        comb_200 < 1.5
    ), f"200 Hz stationary STFT comb artifact detected: {comb_200:+.2f} dB!"

    # Pure silence check
    f0_s = torch.zeros(1, 50)
    vc_s = torch.zeros(1, 50)
    e_s = torch.full((1, 50), -95.0)
    hf_s = torch.full((1, 50), -95.0)
    with torch.no_grad():
        y_sil = G(c[:, :50], f0_s, vc_s, e_s, hf_s, sid)[0, 0].numpy()
    sil_db = 20.0 * np.log10(np.sqrt(np.mean(y_sil**2)) + 1e-12)
    assert sil_db < -80.0, f"Silence leak too high: {sil_db:.1f} dBFS"
    print(
        f"  [OK] Silence floor={sil_db:.1f} dBFS | 200 Hz comb={comb_200:+.2f} dB (clean!)"
    )


def test_harmonic_source_gain_is_continuous_at_cutoff():
    from hsvc.source import bandlimited_pulse

    top_hz = 23760.0
    cutoff_pitches = top_hz / torch.tensor([16, 32, 48, 96, 192], dtype=torch.float64)
    f0 = cutoff_pitches[:, None] + torch.tensor([-0.002, 0.002], dtype=torch.float64)
    # Freeze phase to isolate the gain change as a harmonic leaves the tapered band.
    turns = torch.full_like(f0, 0.001)
    waveform = bandlimited_pulse(turns, f0, torch.zeros(1), top_hz)
    torch.testing.assert_close(waveform[:, 0], waveform[:, 1], atol=1e-4, rtol=0)


def test_offline_hsvc_splits_in_a_quiet_region_and_aligns_fullband(monkeypatch):
    from types import SimpleNamespace

    from backend.infer.pipeline import Pipeline

    sr = 16000
    narrowband = np.sin(2 * np.pi * 400 * np.arange(3 * sr) / sr)
    narrowband[int(2.4 * sr) : int(2.6 * sr)] = 0
    fullband = np.repeat(narrowband, 3)
    config = SimpleNamespace(device="cpu", x_pad=1, x_query=1, x_center=2, x_max=2)
    pipeline = Pipeline(48000, config, is_hsvc=True)
    generator = HSVCGenerator(HSVCConfig())
    chunks = []

    def capture(model, net_g, sid, audio0, *args, audio_fullband, **kwargs):
        chunks.append(audio0)
        assert len(audio_fullband) == 3 * len(audio0)
        narrow_quiet = abs(audio0.reshape(-1, 160)).max(axis=1) < 0.02
        full_quiet = abs(audio_fullband.reshape(-1, 480)).max(axis=1) < 0.02
        np.testing.assert_array_equal(narrow_quiet, full_quiet)
        return np.zeros(3 * len(audio0), dtype=np.float32)

    monkeypatch.setattr(pipeline, "voice_conversion", capture)
    pipeline.pipeline(
        model=None,
        net_g=generator,
        sid=0,
        audio=narrowband,
        pitch=0,
        f0_method="rmvpe",
        file_index="",
        index_rate=0,
        pitch_guidance=False,
        volume_envelope=1,
        version="v2",
        protect=0.5,
        f0_autotune=False,
        f0_autotune_strength=1,
        proposed_pitch=False,
        proposed_pitch_threshold=155,
        audio_fullband=fullband,
    )
    assert len(chunks) == 2
    split = (len(chunks[0]) - pipeline.t_pad2 - pipeline.window) / sr
    assert 2.4 <= split <= 2.6


def test_streaming_and_fp16_package_autodetect():
    with open(get_config_path()) as f:
        cfg = HSVCConfig.from_dict(json.load(f)["model"])
    G = HSVCGenerator(cfg).eval()
    T = 80
    c = np.random.randn(T, 768).astype(np.float32)
    t_sec = np.arange(T) * 0.01
    f0 = (260.0 + 25.0 * np.sin(2.0 * np.pi * 5.0 * t_sec)).astype(np.float32)
    vc = np.ones(T, dtype=np.float32)
    e = np.full(T, -20.0, dtype=np.float32)
    hf = np.full(T, -30.0, dtype=np.float32)
    st = HSVCStreamer(
        G, context_frames=40, lookahead_frames=2, crossfade_samples=240, device="cpu"
    )
    wav_s = st.stream_full_features(c, f0, vc, e, hf, sid=0, chunk_frames=8)
    assert wav_s.shape == (T * 480,) and np.isfinite(wav_s).all()

    with tempfile.TemporaryDirectory() as td:
        p32 = os.path.join(td, "hsvc_fp32.pth")
        p16 = os.path.join(td, "hsvc_fp16.pth")
        G.export_package(p32, speaker_map={"demo": 0}, fp16=False)
        G.export_package(p16, speaker_map={"demo": 0}, fp16=True)
        ck16 = torch.load(p16, map_location="cpu", weights_only=True)
        assert is_hsvc_checkpoint(ck16)
        assert not is_hsvc_checkpoint({"config": [1025, 32], "weight": {}})
        G16, smap = HSVCGenerator.from_package(p16, device="cpu")
        assert smap == {"demo": 0}
        with torch.no_grad():
            torch.manual_seed(0)
            y32 = G(
                torch.from_numpy(c[:20]).unsqueeze(0),
                torch.from_numpy(f0[:20]).unsqueeze(0),
                torch.from_numpy(vc[:20]).unsqueeze(0),
                torch.from_numpy(e[:20]).unsqueeze(0),
                torch.from_numpy(hf[:20]).unsqueeze(0),
                torch.tensor([0]),
            )
            torch.manual_seed(0)
            y16 = G16(
                torch.from_numpy(c[:20]).unsqueeze(0),
                torch.from_numpy(f0[:20]).unsqueeze(0),
                torch.from_numpy(vc[:20]).unsqueeze(0),
                torch.from_numpy(e[:20]).unsqueeze(0),
                torch.from_numpy(hf[:20]).unsqueeze(0),
                torch.tensor([0]),
            )
        err = float((y32 - y16).abs().max())
        assert err < 1e-2, f"FP16 drift too large: {err}"
        print(
            f"  [OK] Streaming + FP16 package ({os.path.getsize(p16)/1e6:.1f} MB vs {os.path.getsize(p32)/1e6:.1f} MB FP32, max_err={err:.5f})"
        )


def test_training_modules_and_torch_energy():
    e16, hf16 = compute_energy_100hz_torch(torch.randn(1, 16000) * 0.1, 16000, 100)
    e48, hf48 = compute_energy_100hz_torch(torch.randn(1, 48000) * 0.1, 48000, 100)
    assert (
        e16.shape == (1, 100)
        and e48.shape == (1, 100)
        and hf16.shape == (1, 100)
        and hf48.shape == (1, 100)
    )
    D = MultiDomainSANDiscriminator(sample_rate=48000)
    L = HSVCLoss()
    A = UtteranceSpeakerAdversary(256, 16)
    C = HardenedSpectralSpeakerCritic(16)
    y = torch.randn(2, 1, 480 * 40) * 0.1
    yh = torch.randn(2, 1, 480 * 40) * 0.1
    assert len(D(y, yh)[0]) == 12
    ls = L(y, yh, torch.full((2, 40), -20.0))
    assert all(torch.isfinite(v) for v in ls.values())
    assert A(torch.randn(2, 40, 256), torch.ones(2, 40)).shape == (2, 16)
    assert C(y, torch.ones(2, 40), apply_specaug=True)[0].shape == (2, 16)
    print(
        "  [OK] MultiDomainSANDiscriminator, HSVCLoss, Adversary, Critic & torch energy extractor"
    )


def test_multi_sample_rate_adaptation():
    with open(get_config_path()) as f:
        cfg = HSVCConfig.from_dict(json.load(f)["model"])
    G = HSVCGenerator(cfg).eval()
    B, T = 1, 40
    c = torch.randn(B, T, 768)
    f0 = torch.full((B, T), 260.0)
    vc = torch.ones(B, T)
    e = torch.full((B, T), -20.0)
    hf = torch.full((B, T), -30.0)
    sid = torch.tensor([0])
    with tempfile.TemporaryDirectory() as td:
        for sr in (44100, 40000, 32000, 24000, 48000):
            G.adapt_sample_rate(sr)
            with torch.no_grad():
                y = G(c, f0, vc, e, hf, sid)
            expected_len = T * G.config.hop_in
            assert y.shape == (B, 1, expected_len) and torch.isfinite(y).all()
            loss_fn = HSVCLoss(sr=sr, hop_in=G.config.hop_in)
            ls = loss_fn(y, y, e)
            assert all(torch.isfinite(v) for v in ls.values())
            p = os.path.join(td, f"hsvc_{sr}.pth")
            G.export_package(p, speaker_map={"demo": 0})
            G_re, _ = HSVCGenerator.from_package(p, device="cpu")
            assert (
                G_re.config.sample_rate == sr and G_re.config.hop_in == G.config.hop_in
            )
    print("  [OK] Universal 48k -> 44.1k / 40k / 32k / 24k adaptation + export/reload")


def test_oneshot_reference_encoder():
    with open(get_config_path()) as f:
        cfg = HSVCConfig.from_dict(json.load(f)["model"])
    G = HSVCGenerator(cfg).eval()
    enc = HSVCReferenceEncoder(
        HSVCReferenceEncoderConfig(spk_dim=cfg.spk_dim, num_protos=cfg.num_protos)
    ).eval()
    params_m = sum(p.numel() for p in enc.parameters()) / 1e6

    # 1. Exact zero-diff parity when passing NeuralTimbreBank's own (global_emb, proto_values)
    B, T = 1, 32
    c = torch.randn(B, T, 768)
    f0 = torch.full((B, T), 220.0)
    vc = torch.ones(B, T)
    e = torch.full((B, T), -20.0)
    hf = torch.full((B, T), -30.0)
    sid = torch.tensor([3])
    with torch.no_grad():
        y_sid = G(c, f0, vc, e, hf, sid, noise_scale=0.0)
        g_true = G.timbre_bank.global_emb(sid)
        p_true = G.timbre_bank.proto_values(sid).view(B, cfg.num_protos, cfg.spk_dim)
        y_ref_exact = G(
            c,
            f0,
            vc,
            e,
            hf,
            torch.tensor([0]),
            noise_scale=0.0,
            ref_timbre=(g_true, p_true),
        )
        assert torch.max(torch.abs(y_sid - y_ref_exact)).item() < 1e-6

    # 2. End-to-end encode_audio -> forward + streaming + inject_reference_timbre + FP16 package reload
    ref_wav = (
        0.2 * np.sin(2.0 * np.pi * 180.0 * np.arange(48000 * 2) / 48000.0)
    ).astype(np.float32)
    g_pred, p_pred = enc.encode_audio(ref_wav, 48000)
    assert g_pred.shape == (1, cfg.spk_dim) and p_pred.shape == (
        1,
        cfg.num_protos,
        cfg.spk_dim,
    )
    assert torch.isfinite(g_pred).all() and torch.isfinite(p_pred).all()
    with torch.no_grad():
        y_oneshot = G(c, f0, vc, e, hf, torch.tensor([0]), ref_timbre=(g_pred, p_pred))
        assert (
            y_oneshot.shape == (1, 1, T * cfg.hop_in)
            and torch.isfinite(y_oneshot).all()
        )
    streamer = HSVCStreamer(G, device="cpu")
    y_st = streamer.stream_full_features(
        c[0].numpy(),
        f0[0].numpy(),
        vc[0].numpy(),
        e[0].numpy(),
        hf[0].numpy(),
        sid=0,
        chunk_frames=8,
        ref_timbre=(g_pred, p_pred),
    )
    assert y_st.shape == (T * cfg.hop_in,) and np.isfinite(y_st).all()

    G.inject_reference_timbre(g_pred, p_pred, sid=0)
    with torch.no_grad():
        y_inj = G(c, f0, vc, e, hf, torch.tensor([0]), noise_scale=0.0)
        y_direct = G(
            c,
            f0,
            vc,
            e,
            hf,
            torch.tensor([1]),
            noise_scale=0.0,
            ref_timbre=(g_pred, p_pred),
        )
        assert torch.max(torch.abs(y_inj - y_direct)).item() < 1e-6

    with tempfile.TemporaryDirectory() as td:
        p16 = os.path.join(td, "ref_enc_fp16.pth")
        enc.export_package(p16, fp16=True)
        enc_re = HSVCReferenceEncoder.from_package(p16, device="cpu")
        g2, p2 = enc_re.encode_audio(ref_wav, 48000)
        assert torch.max(torch.abs(g_pred - g2)).item() < 2e-3
        sz_mb = os.path.getsize(p16) / (1024 * 1024)
    print(
        f"  [OK] One-shot HSVCReferenceEncoder ({params_m:.2f}M, {sz_mb:.1f} MB FP16) + parity + streaming + inject"
    )


if __name__ == "__main__":
    test_shapes_and_configs()
    test_silence_gate_and_zero_200hz_comb()
    test_streaming_and_fp16_package_autodetect()
    test_training_modules_and_torch_energy()
    test_multi_sample_rate_adaptation()
    test_oneshot_reference_encoder()
    print("ALL HSVC VERIFICATION TESTS PASSED!")


def test_streamed_source_keeps_pitch_and_noise_aligned():
    """Isolate the excitation so neural context cannot mask alignment errors."""
    from types import SimpleNamespace

    from hsvc.source import BandlimitedSourceGenerator

    class HarmonicOnly(torch.nn.Module):
        def __init__(self, sr):
            super().__init__()
            self.config = SimpleNamespace(hop_in=sr // 100, sample_rate=sr)
            self.source = BandlimitedSourceGenerator(
                sample_rate=sr, hop_in=self.config.hop_in
            )
            self.noise_windows = []

        def forward(
            self,
            content,
            f0,
            vuv,
            energy,
            hf_energy,
            sid,
            init_turns=None,
            noise_scale=1.0,
            ref_timbre=None,
            source_f0_sr=None,
            source_noise=None,
        ):
            if content is not None:
                start = int(content[0, 0, 0])
                assert source_noise.shape == (1, f0.shape[1] * self.config.hop_in)
                self.noise_windows.append((start, source_noise))
            harmonic, _, _ = self.source(
                f0,
                vuv,
                torch.ones_like(vuv),
                init_turns=init_turns,
                source_f0_sr=source_f0_sr,
                source_noise=source_noise,
            )
            return harmonic[:, :1]

    frames = 51
    f0 = np.linspace(130, 410, frames, dtype=np.float32)
    f0[[7, 12, 13, 26, 40]] = 0
    vuv = (f0 > 0).astype(np.float32)
    content = np.arange(frames, dtype=np.float32)[:, None]
    for sr in (32000, 44100, 48000):
        model = HarmonicOnly(sr)
        with torch.no_grad():
            expected = (
                model(
                    None,
                    torch.from_numpy(f0)[None],
                    torch.from_numpy(vuv)[None],
                    None,
                    None,
                    None,
                )[0, 0]
                .clamp(-1, 1)
                .numpy()
            )
        streamer = HSVCStreamer(
            model, context_frames=4, lookahead_frames=2, device="cpu"
        )
        actual = streamer.stream_full_features(
            content, f0, vuv, vuv, vuv, sid=0, chunk_frames=8
        )
        rms_error = np.sqrt(np.mean((actual - expected) ** 2))
        assert rms_error < 1e-4, (sr, rms_error)
        for (prev_start, prev), (start, current) in zip(
            model.noise_windows, model.noise_windows[1:]
        ):
            overlap = prev[:, (start - prev_start) * model.config.hop_in :]
            torch.testing.assert_close(
                current[:, : overlap.shape[-1]], overlap, rtol=0, atol=0
            )
        assert model.noise_windows[0][1].std().item() > 0.9


def test_offline_hsvc_chunking_carries_global_controls_phase_and_noise(monkeypatch):
    """Multi-chunk offline HSVC must share global voice_floor_db, harmonic phase, and noise."""
    from types import SimpleNamespace

    from backend.infer.pipeline import Pipeline
    from hsvc.source import BandlimitedSourceGenerator

    sr = 16000
    t_sec = np.arange(3 * sr, dtype=np.float32) / sr
    narrowband = 0.25 * np.sin(2 * np.pi * 220.0 * t_sec)
    fullband = np.repeat(narrowband, 3)
    config = SimpleNamespace(device="cpu", x_pad=1, x_query=1, x_center=2, x_max=2)
    pipeline = Pipeline(48000, config, is_hsvc=True)
    generator = SimpleNamespace(config=HSVCConfig(sample_rate=48000))
    source_gen = BandlimitedSourceGenerator(sample_rate=48000, hop_in=480)

    def fake_get_f0(audio_pad, p_len, *args, **kwargs):
        f0 = np.linspace(180.0, 320.0, p_len, dtype=np.float32)
        pipeline._last_vuv_conf = np.full(p_len, 0.92, dtype=np.float32)
        return np.ones(p_len, dtype=np.int64), f0

    monkeypatch.setattr(pipeline, "get_f0", fake_get_f0)

    captured = []

    def capture(
        model, net_g, sid, audio0, *args, hsvc_controls=None, hsvc_state=None, **kwargs
    ):
        captured.append((len(audio0) // pipeline.window, hsvc_controls, hsvc_state))
        f0_c, vuv_c, e_c, _, _ = hsvc_controls
        p_len = f0_c.shape[1]
        g_sil = torch.ones_like(vuv_c)
        harm, _, _ = source_gen(
            f0_c,
            vuv_c,
            g_sil,
            init_turns=hsvc_state["init_turns"],
            source_f0_sr=hsvc_state["source_f0_sr"][:, : p_len * 480],
            source_noise=hsvc_state["source_noise"][:, : p_len * 480],
        )
        return harm[0, 0].numpy()

    monkeypatch.setattr(pipeline, "voice_conversion", capture)
    output = pipeline.pipeline(
        model=None,
        net_g=generator,
        sid=0,
        audio=narrowband,
        pitch=0,
        f0_method="rmvpe",
        file_index="",
        index_rate=0,
        pitch_guidance=True,
        volume_envelope=1,
        version="v2",
        protect=0.5,
        f0_autotune=False,
        f0_autotune_strength=1,
        proposed_pitch=False,
        proposed_pitch_threshold=155,
        audio_fullband=fullband,
    )

    # Constant level exposes a spurious minimum at the last frame when the
    # power window is zero padded. A full crossfade must fit before the end.
    assert len(output) == len(fullband)
    assert len(captured) == 2
    (_, ctrls0, st0), (_, ctrls1, st1) = captured
    assert ctrls0 is not None and ctrls1 is not None
    assert st0 is not None and st1 is not None
    # Global voice_floor_db must be identical across chunks (no chunk-to-chunk step).
    torch.testing.assert_close(ctrls0[4], ctrls1[4], rtol=0, atol=0)
    # Overlapping noise and harmonic excitation across the chunk boundary must match.
    hop = 480
    pad_frames = pipeline.t_pad // pipeline.window
    c0_frames = ctrls0[0].shape[1]
    split_frames = c0_frames - 2 * pad_frames
    overlap_start = split_frames * hop
    overlap_len = 2 * pad_frames * hop
    torch.testing.assert_close(
        st0["source_noise"][:, overlap_start : overlap_start + overlap_len],
        st1["source_noise"][:, :overlap_len],
        rtol=0,
        atol=0,
    )
    # Phase continuity across the overlap: turns at overlap start in chunk 0 == init_turns of chunk 1.
    turns0_at_c1 = (
        st0["init_turns"]
        + st0["source_f0_sr"][:, :overlap_start].sum(
            dim=1, keepdim=True, dtype=torch.float64
        )
        / 48000.0
    ).remainder(1.0)
    torch.testing.assert_close(turns0_at_c1, st1["init_turns"], rtol=0, atol=1e-7)


def test_realtime_hsvc_seam_anchored_phase_and_noise_continuity():
    """Realtime HSVC must anchor seam phase against past F0 revisions and avoid float32 head drift."""
    from types import SimpleNamespace

    from backend.realtime.pipeline import Realtime_Pipeline

    pipe = Realtime_Pipeline.__new__(Realtime_Pipeline)
    pipe.device = torch.device("cpu")
    pipe.dtype = torch.float32
    pipe.sample_rate = 16000
    pipe.window = 160
    pipe.tgt_sr = 48000
    pipe.use_f0 = True
    pipe.f0_method = "rmvpe"
    pipe.f0_min = 50.0
    pipe.f0_max = 1100.0
    pipe.version = "v2"
    pipe.embedder_fp16 = False
    pipe.index = None
    pipe.big_tsr = None
    pipe.torch_sid = torch.tensor([0], dtype=torch.long)
    pipe.f0_model = SimpleNamespace(last_vuv_conf=None)
    pipe.reset_hsvc_state()

    calls = []

    class DummyNetG(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = HSVCConfig(sample_rate=48000)
            self.dummy = torch.nn.Parameter(torch.zeros(1))

        def forward(
            self,
            feats,
            f0_in,
            vuv_conf,
            energy_db,
            hf_energy_db,
            sid,
            init_turns=None,
            source_f0_sr=None,
            source_noise=None,
        ):
            calls.append(
                {
                    "init_turns": init_turns.clone(),
                    "source_f0_sr": source_f0_sr.clone(),
                    "source_noise": source_noise.clone(),
                }
            )
            # Tag every 10 ms frame with its exact frame index so we verify exact hsvc_head slicing.
            T = f0_in.shape[1]
            marker = torch.arange(T, dtype=torch.float32).repeat_interleave(
                480
            ) / float(T)
            return marker.view(1, 1, -1)

    pipe.vc = SimpleNamespace(architecture="hsvc", net_g=DummyNetG())
    pipe.hubert_model = lambda x: {
        "last_hidden_state": torch.zeros((1, x.shape[1] // 320, 768))
    }

    # p_len=61, return_length=21 is the exact case where int(61*(1-float32(21/61))) == 39 != 40!
    p_len, return_length, skip_head, block_size_16k = 61, 21, 40, 16 * 160
    step_idx = [0]

    def fake_get_f0(audio_win, *args, **kwargs):
        n_f = audio_win.shape[0] // 160 + 1
        # Deliberately shift past F0 on block 1 to simulate RMVPE revising overlapping frames.
        base = 220.0 if step_idx[0] == 0 else 220.0
        f0 = torch.full((1, n_f), base, dtype=torch.float32)
        pipe.f0_model.last_vuv_conf = torch.full((n_f,), 0.9, dtype=torch.float32)
        return torch.ones((1, n_f), dtype=torch.int64), f0

    pipe.get_f0 = fake_get_f0

    audio_16k = torch.randn(p_len * 160) * 0.1
    audio_48k = torch.randn(p_len * 480) * 0.1
    pitch = torch.ones(p_len + 1, dtype=torch.int64)
    pitchf = torch.full((p_len + 1,), 220.0, dtype=torch.float32)
    vuv = torch.full((p_len + 1,), 0.9, dtype=torch.float32)

    out0 = pipe._voice_conversion(
        audio_16k,
        pitch,
        pitchf,
        0,
        0.0,
        p_len,
        0,
        skip_head,
        return_length,
        0.5,
        1.0,
        False,
        1.0,
        False,
        155.0,
        None,
        block_size_16k=block_size_16k,
        vuv_buffer=vuv,
        audio_48k=audio_48k,
    )
    # Exact hsvc_head == 40 (not 39): first output sample carries frame index 40 / 61.
    assert abs(float(out0[0]) - (40.0 / 61.0)) < 1e-5, float(out0[0])

    # Deliberately perturb earlier pitchf frames (before seam) to verify seam-anchored immunity!
    step_idx[0] = 1
    pitchf[:38] = 245.0
    pipe._voice_conversion(
        audio_16k,
        pitch,
        pitchf,
        0,
        0.0,
        p_len,
        0,
        skip_head,
        return_length,
        0.5,
        1.0,
        False,
        1.0,
        False,
        155.0,
        None,
        block_size_16k=block_size_16k,
        vuv_buffer=vuv,
        audio_48k=audio_48k,
    )

    assert len(calls) == 2
    hop = 480
    adv = 16 * hop
    start_s = 40 * hop
    # Overlapping white noise matches bit-for-bit.
    torch.testing.assert_close(
        calls[0]["source_noise"][:, adv:],
        calls[1]["source_noise"][:, :-adv],
        rtol=0,
        atol=0,
    )
    # Phase at the crossfade midpoint matches block 0's tail despite +25 Hz earlier F0 perturbation!
    overlap_avail = min(
        calls[0]["source_f0_sr"].shape[-1] - (start_s + adv),
        calls[1]["source_f0_sr"].shape[-1] - start_s,
    )
    anchor_off = overlap_avail // 2
    t0 = (
        calls[0]["init_turns"]
        + calls[0]["source_f0_sr"][:, : start_s + adv + anchor_off].sum(
            dim=1, keepdim=True, dtype=torch.float64
        )
        / 48000.0
    ).remainder(1.0)
    t1 = (
        calls[1]["init_turns"]
        + calls[1]["source_f0_sr"][:, : start_s + anchor_off].sum(
            dim=1, keepdim=True, dtype=torch.float64
        )
        / 48000.0
    ).remainder(1.0)
    diff = ((t0 - t1 + 0.5).remainder(1.0) - 0.5).abs().item()
    assert diff < 1e-6, f"Seam phase mismatch: {diff} cycles"

    pipe.reset_hsvc_state()
    assert (
        pipe._hsvc_init_turns is None
        and pipe._hsvc_source_noise is None
        and pipe._hsvc_peak_db is None
    )


def test_infer_resample_sr_and_hsvc_discriminator_guard(monkeypatch):
    """resample_sr must actually resample output audio, and HSVC discriminator files must raise a clear error."""
    from types import SimpleNamespace
    import soundfile as sf

    from backend.infer.infer import VoiceConverter

    vc = VoiceConverter(
        config=SimpleNamespace(
            device="cpu", gpu_name=None, x_pad=1, x_query=1, x_center=2, x_max=2
        )
    )
    # 1. Discriminator checkpoint guard
    vc.cpt = {"architecture": "hsvc_disc", "model": {}, "step": 100}
    try:
        vc.setup_network()
        assert (
            False
        ), "Expected ValueError when loading an HSVC discriminator checkpoint"
    except ValueError as err:
        assert "discriminator" in str(err).lower()

    # 2. resample_sr preserves physical duration (resamples 48k -> 44.1k instead of mis-tagging header)
    vc.cpt = {"architecture": "hsvc", "embedder_model": "contentvec"}
    vc.vocoder = "HSVC"
    vc.tgt_sr = 48000
    vc.use_f0 = 1
    vc.version = "v2"
    vc.speaker_map = {"spk0": 0}
    vc.net_g = SimpleNamespace(config=HSVCConfig(sample_rate=48000, num_speakers=1))
    vc.hubert_model = object()
    vc.last_embedder_model = "contentvec"

    seen_sids = []

    class FakeVC:
        def pipeline(self, **kwargs):
            seen_sids.append(kwargs["sid"])
            return np.zeros(48000 * 2, dtype=np.float32)

    vc.vc = FakeVC()
    monkeypatch.setattr(vc, "get_vc", lambda *a, **kw: None)
    monkeypatch.setattr(vc, "cleanup_model", lambda: None)

    with tempfile.TemporaryDirectory() as td:
        in_p = os.path.join(td, "in.wav")
        out_p = os.path.join(td, "out.wav")
        sf.write(in_p, np.zeros(48000 * 2, dtype=np.float32), 48000)
        vc.convert_audio(
            audio_input_path=in_p,
            audio_output_path=out_p,
            model_path="dummy.pth",
            index_path="",
            resample_sr=44100,
            sid=999,  # out-of-range sid should fall back safely to 0
        )
        y, sr = sf.read(out_p, dtype="float32")
        assert sr == 44100
        assert (
            abs(len(y) / sr - 2.0) < 0.01
        ), f"Expected 2.0s after resampling, got {len(y)/sr:.3f}s"
        assert seen_sids == [0]


def test_hsvc_pipeline_passes_broadband_noise_prob_to_generator():
    """Offline HSVC pipeline should compute and forward causal broadband_noise_prob."""
    from types import SimpleNamespace

    from backend.infer.pipeline import Pipeline

    cfg = HSVCConfig(sample_rate=48000)
    G = HSVCGenerator(cfg).eval()
    seen = []
    orig_forward = G.forward

    from functools import wraps

    @wraps(orig_forward)
    def spy_forward(*args, **kwargs):
        seen.append(kwargs.get("broadband_noise_prob"))
        return orig_forward(*args, **kwargs)

    G.forward = spy_forward
    pipe = Pipeline(
        48000,
        SimpleNamespace(device="cpu", x_pad=1, x_query=1, x_center=2, x_max=2),
        is_hsvc=True,
    )
    dummy_hubert = lambda x: {
        "last_hidden_state": torch.zeros((1, max(1, x.shape[1] // 320), 768))
    }
    audio_16k = (np.random.default_rng(0).standard_normal(16000) * 0.05).astype(
        np.float32
    )
    out = pipe.voice_conversion(
        dummy_hubert,
        G,
        torch.tensor([0]),
        audio_16k,
        torch.ones((1, 100), dtype=torch.long),
        torch.zeros((1, 100), dtype=torch.float32),
        None,
        None,
        0.0,
        "v2",
        0.5,
    )
    assert len(seen) == 1 and seen[0] is not None
    assert seen[0].shape == (1, 100)
    assert np.isfinite(out).all()


def test_realtime_hotswap_updates_hsvc_flag_and_resets_state():
    """Hot-swapping RVC <-> HSVC in realtime worker must sync _is_hsvc and reset state."""
    from types import SimpleNamespace
    from unittest.mock import Mock

    from backend.realtime.worker import _apply_config

    reset_called = []
    graph_called = []

    class FakeVC:
        architecture = "rvc"
        version = "v2"
        use_f0 = 1
        tgt_sr = 40000
        checkpoint_embedder = None

        def load_model(self, path):
            self._path = path

        def setup_network(self):
            self.architecture = "hsvc"
            self.tgt_sr = 48000
            self.checkpoint_embedder = "contentvec"

    pipeline = SimpleNamespace(
        vc=FakeVC(),
        version="v2",
        use_f0=1,
        tgt_sr=40000,
        _graph_cache="stale",
        _update_graph_support=lambda: graph_called.append(True),
        reset_hsvc_state=lambda: reset_called.append(True),
        hubert_model=Mock(),
    )
    vc_model = SimpleNamespace(
        model_path="old_rvc.pth",
        embedder_model="contentvec",
        device="cpu",
        dtype=torch.float32,
        _is_hsvc=False,
        pipeline=pipeline,
        resample_out=None,
        reduced_noise="old",
    )
    vc = SimpleNamespace(vc_model=vc_model, device="cpu")
    _apply_config(vc, {"model_path": "new_hsvc.pth"})
    assert vc_model._is_hsvc is True
    assert pipeline.tgt_sr == 48000
    assert graph_called == [True]
    assert reset_called == [True]


def test_hsvc_embedded_index_offline_realtime_and_model_info():
    """Offline Pipeline, RealtimeVoiceConverter, and model_information support native embedded indices."""
    from types import SimpleNamespace

    from backend.infer.infer import VoiceConverter
    from backend.infer.pipeline import Pipeline
    from backend.realtime.pipeline import RealtimeVoiceConverter
    from backend.train.process.model_information import model_information
    from hsvc import EmbeddedFeatureIndex

    rng = np.random.default_rng(11)
    base_dir = np.concatenate(
        [np.ones(384, dtype=np.float32), np.full(384, 3.0, dtype=np.float32)]
    )
    target_proto = (
        base_dir[None, :] + rng.standard_normal((64, 768)).astype(np.float32) * 0.05
    )
    emb_idx = EmbeddedFeatureIndex.from_features(
        target_proto, max_vectors=16, quant="int8", iters=6, device="cpu"
    )

    cfg = HSVCConfig(
        sample_rate=48000,
        content_dim=768,
        bottleneck_dim=32,
        hidden_dim=32,
        spk_dim=32,
        num_protos=4,
        n_enc_layers=1,
        n_dec_1d_layers=1,
        n_spec_2d_layers=1,
        spec_2d_channels=16,
        erb_2d_bins=16,
        n_erb_bands=16,
        num_speakers=4,
    )
    gen = HSVCGenerator(cfg).eval()

    with tempfile.TemporaryDirectory() as td:
        ckpt = os.path.join(td, "embedded_hsvc.pth")
        gen.export_package(
            ckpt,
            speaker_map={"voice": 0},
            fp16=True,
            feature_index=emb_idx.to_dict(),
        )

        # 1. model_information reports embedded index
        info_txt = model_information(ckpt)
        assert "Embedded Index: 16 INT8 centroids" in info_txt

        # 2. Offline VoiceConverter loads embedded index automatically
        vc_cfg = SimpleNamespace(
            device="cpu",
            gpu_name=None,
            is_half=False,
            x_pad=1,
            x_query=1,
            x_center=2,
            x_max=2,
        )
        vc = VoiceConverter(config=vc_cfg)
        vc.get_vc(ckpt, sid=0)
        assert vc.embedded_index is not None
        assert vc.embedded_index.ntotal == 16

        # 3. Offline Pipeline applies embedded retrieval when file_index="" and index_rate > 0
        seen_feats = []
        orig_fwd = vc.net_g.forward

        def spy_fwd(content, *args, **kwargs):
            seen_feats.append(content.detach().clone())
            return orig_fwd(content, *args, **kwargs)

        vc.net_g.forward = spy_fwd
        pipe = Pipeline(48000, vc_cfg, is_hsvc=True)
        # Use non-zero query aligned in cosine direction with target_proto (cos ~0.95 > cos_lo=0.72)
        # so cosine + norm-preserving adaptive retrieval actively shifts content toward target_proto.
        query_vec = torch.cat([torch.ones(384), torch.full((384,), 1.5)]).view(
            1, 1, 768
        )
        dummy_hubert = lambda x: {
            "last_hidden_state": query_vec.expand(
                1, max(1, x.shape[1] // 320), 768
            ).clone()
        }
        audio_16k = (np.sin(2 * np.pi * 220 * np.arange(16000) / 16000.0) * 0.2).astype(
            np.float32
        )
        pitch = torch.full((1, 100), 100, dtype=torch.long)
        pitchf = torch.full((1, 100), 220.0, dtype=torch.float32)

        pipe.voice_conversion(
            dummy_hubert,
            vc.net_g,
            torch.tensor([0]),
            audio_16k,
            pitch,
            pitchf,
            None,
            None,
            0.0,
            "v2",
            0.5,
            embedded_index=vc.embedded_index,
        )
        pipe.voice_conversion(
            dummy_hubert,
            vc.net_g,
            torch.tensor([0]),
            audio_16k,
            pitch,
            pitchf,
            None,
            None,
            0.75,
            "v2",
            0.5,
            embedded_index=vc.embedded_index,
        )
        assert len(seen_feats) == 2
        proto_dir = torch.from_numpy(base_dir).float()
        proto_dir = proto_dir / proto_dir.norm()
        cos0 = torch.nn.functional.cosine_similarity(
            seen_feats[0].mean(dim=(0, 1)), proto_dir, dim=0
        ).item()
        cos1 = torch.nn.functional.cosine_similarity(
            seen_feats[1].mean(dim=(0, 1)), proto_dir, dim=0
        ).item()
        assert (
            cos1 > cos0 + 0.02
        ), f"Expected adaptive embedded retrieval to move toward target proto ({cos0:.4f} -> {cos1:.4f})"
        assert float((seen_feats[1] - seen_feats[0]).abs().mean()) > 0.1

        # 4. RealtimeVoiceConverter extracts embedded index on load
        rt_vc = RealtimeVoiceConverter(ckpt, device="cpu")
        assert rt_vc.embedded_index is not None
        assert rt_vc.embedded_index.ntotal == 16


def test_require_hsvc_warns_on_outdated_version(monkeypatch, capsys):
    from types import SimpleNamespace
    import backend.architectures.hsvc as hsvc_boundary

    fake_mod = SimpleNamespace(__version__="5.1.0")
    monkeypatch.setattr(hsvc_boundary, "import_module", lambda name: fake_mod)
    monkeypatch.setattr(hsvc_boundary, "_warned_outdated_hsvc", False)
    assert hsvc_boundary.require_hsvc() is fake_mod
    out = capsys.readouterr().out
    assert "5.1.0" in out and "pip install -U" in out
    # Only warns once per process
    assert hsvc_boundary.require_hsvc() is fake_mod
    assert capsys.readouterr().out == ""


def test_hsvc_pipeline_handles_missing_broadband_noise_prob(monkeypatch):
    """Older hsvc (<5.2.0) without compute_broadband_noise_prob must not crash inference."""
    from types import SimpleNamespace
    import hsvc.audio as hsvc_audio
    from hsvc.vc.model import HSVCConfig, HSVCGenerator
    from backend.infer.pipeline import Pipeline

    monkeypatch.delattr(hsvc_audio, "compute_broadband_noise_prob", raising=False)
    vc_cfg = SimpleNamespace(
        device="cpu",
        is_half=False,
        x_pad=1,
        x_query=2,
        x_center=4,
        x_max=8,
    )
    net_g = HSVCGenerator(HSVCConfig(sample_rate=48000)).eval()
    pipe = Pipeline(48000, vc_cfg, is_hsvc=True)
    pipe.get_f0 = lambda x, p_len, *_a, **_kw: (
        np.ones(p_len, dtype=np.int64),
        np.full(p_len, 220.0, dtype=np.float32),
    )
    dummy_hubert = lambda x: {
        "last_hidden_state": torch.zeros((1, max(1, x.shape[1] // 320), 768))
    }
    audio_16k = (np.sin(2 * np.pi * 220 * np.arange(8000) / 16000.0) * 0.2).astype(
        np.float32
    )
    out = pipe.pipeline(
        model=dummy_hubert,
        net_g=net_g,
        sid=0,
        audio=audio_16k,
        pitch=0,
        f0_method="rmvpe",
        file_index="",
        index_rate=0.0,
        pitch_guidance=True,
        volume_envelope=1.0,
        version="v2",
        protect=0.5,
        f0_autotune=False,
        f0_autotune_strength=1.0,
        proposed_pitch=False,
        proposed_pitch_threshold=155.0,
    )
    assert out.size > 0


def test_model_blender_hsvc_without_version_key(tmp_path, monkeypatch):
    from hsvc.vc.model import HSVCConfig, HSVCGenerator
    import backend.train.process.model_blender as mb

    monkeypatch.setattr(mb, "get_logs_dir", lambda: str(tmp_path))
    cfg = HSVCConfig(sample_rate=48000)
    gen = HSVCGenerator(cfg).eval()
    ckpt = {
        "architecture": "hsvc",
        "config": cfg.to_dict(),
        "weight": gen.state_dict(),
        "speaker_map": {"0": 0},
        "embedder_model": "spin-v2",
    }
    p1 = tmp_path / "a.pth"
    p2 = tmp_path / "b.pth"
    torch.save(ckpt, p1)
    torch.save(ckpt, p2)
    msg, out = mb.model_blender("blended_hsvc", str(p1), str(p2), 0.5)
    assert out is not None and os.path.isfile(out), msg
    merged = torch.load(out, map_location="cpu", weights_only=True)
    assert merged["architecture"] == "hsvc"
    assert merged["vocoder"] == "HSVC"

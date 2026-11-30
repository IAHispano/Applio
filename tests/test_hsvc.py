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

from backend.architectures.hsvc.pipeline import compute_energy_100hz_torch
from backend.architectures.hsvc import (
    DualDomainDiscriminator,
    HardenedSpectralSpeakerCritic,
    HSVCConfig,
    HSVCGenerator,
    HSVCLoss,
    HSVCReferenceEncoder,
    HSVCReferenceEncoderConfig,
    HSVCStreamer,
    UtteranceSpeakerAdversary,
    is_hsvc_checkpoint,
)


def measure_stationary_comb_db(wav: np.ndarray, sr: int = 48000, comb_hz: float = 200.0) -> float:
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
    for cfg_path in ("backend/architectures/hsvc/configs/48000.json", "backend/architectures/hsvc/configs/48000_base.json"):
        with open(cfg_path) as f:
            cfg = HSVCConfig.from_dict(json.load(f)["model"])
        assert cfg.use_spec_res is False, f"{cfg_path} must disable unmodulated spec_res!"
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
        print(f"  [OK] {cfg_path}: G={sum(p.numel() for p in G.parameters())/1e6:.2f}M, out={tuple(y.shape)}")


def test_silence_gate_and_zero_200hz_comb():
    torch.manual_seed(42)
    with open("backend/architectures/hsvc/configs/48000_base.json") as f:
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
    assert comb_200 < 1.5, f"200 Hz stationary STFT comb artifact detected: {comb_200:+.2f} dB!"

    # Pure silence check
    f0_s = torch.zeros(1, 50)
    vc_s = torch.zeros(1, 50)
    e_s = torch.full((1, 50), -95.0)
    hf_s = torch.full((1, 50), -95.0)
    with torch.no_grad():
        y_sil = G(c[:, :50], f0_s, vc_s, e_s, hf_s, sid)[0, 0].numpy()
    sil_db = 20.0 * np.log10(np.sqrt(np.mean(y_sil**2)) + 1e-12)
    assert sil_db < -80.0, f"Silence leak too high: {sil_db:.1f} dBFS"
    print(f"  [OK] Silence floor={sil_db:.1f} dBFS | 200 Hz comb={comb_200:+.2f} dB (clean!)")


def test_harmonic_source_gain_is_continuous_at_cutoff():
    from backend.architectures.hsvc.source import bandlimited_pulse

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
    pipeline = Pipeline(48000, config)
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
    with open("backend/architectures/hsvc/configs/48000_base.json") as f:
        cfg = HSVCConfig.from_dict(json.load(f)["model"])
    G = HSVCGenerator(cfg).eval()
    T = 80
    c = np.random.randn(T, 768).astype(np.float32)
    t_sec = np.arange(T) * 0.01
    f0 = (260.0 + 25.0 * np.sin(2.0 * np.pi * 5.0 * t_sec)).astype(np.float32)
    vc = np.ones(T, dtype=np.float32)
    e = np.full(T, -20.0, dtype=np.float32)
    hf = np.full(T, -30.0, dtype=np.float32)
    st = HSVCStreamer(G, context_frames=40, lookahead_frames=2, crossfade_samples=240, device="cpu")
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
            y32 = G(torch.from_numpy(c[:20]).unsqueeze(0), torch.from_numpy(f0[:20]).unsqueeze(0), torch.from_numpy(vc[:20]).unsqueeze(0), torch.from_numpy(e[:20]).unsqueeze(0), torch.from_numpy(hf[:20]).unsqueeze(0), torch.tensor([0]))
            torch.manual_seed(0)
            y16 = G16(torch.from_numpy(c[:20]).unsqueeze(0), torch.from_numpy(f0[:20]).unsqueeze(0), torch.from_numpy(vc[:20]).unsqueeze(0), torch.from_numpy(e[:20]).unsqueeze(0), torch.from_numpy(hf[:20]).unsqueeze(0), torch.tensor([0]))
        err = float((y32 - y16).abs().max())
        assert err < 1e-2, f"FP16 drift too large: {err}"
        print(f"  [OK] Streaming + FP16 package ({os.path.getsize(p16)/1e6:.1f} MB vs {os.path.getsize(p32)/1e6:.1f} MB FP32, max_err={err:.5f})")


def test_training_modules_and_torch_energy():
    e16, hf16 = compute_energy_100hz_torch(torch.randn(1, 16000) * 0.1, 16000, 100)
    e48, hf48 = compute_energy_100hz_torch(torch.randn(1, 48000) * 0.1, 48000, 100)
    assert e16.shape == (1, 100) and e48.shape == (1, 100) and hf16.shape == (1, 100) and hf48.shape == (1, 100)
    D = DualDomainDiscriminator()
    L = HSVCLoss()
    A = UtteranceSpeakerAdversary(256, 16)
    C = HardenedSpectralSpeakerCritic(16)
    y = torch.randn(2, 1, 480 * 40) * 0.1
    yh = torch.randn(2, 1, 480 * 40) * 0.1
    assert len(D(y, yh)[0]) == 8
    ls = L(y, yh, torch.full((2, 40), -20.0))
    assert all(torch.isfinite(v) for v in ls.values())
    assert A(torch.randn(2, 40, 256), torch.ones(2, 40)).shape == (2, 16)
    assert C(y, torch.ones(2, 40), apply_specaug=True)[0].shape == (2, 16)
    print("  [OK] DualDomainDiscriminator, HSVCLoss, Adversary, Critic & torch energy extractor")


def test_multi_sample_rate_adaptation():
    with open("backend/architectures/hsvc/configs/48000_base.json") as f:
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
            assert G_re.config.sample_rate == sr and G_re.config.hop_in == G.config.hop_in
    print("  [OK] Universal 48k -> 44.1k / 40k / 32k / 24k adaptation + export/reload")


def test_oneshot_reference_encoder():
    with open("backend/architectures/hsvc/configs/48000_base.json") as f:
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
        y_ref_exact = G(c, f0, vc, e, hf, torch.tensor([0]), noise_scale=0.0, ref_timbre=(g_true, p_true))
        assert torch.max(torch.abs(y_sid - y_ref_exact)).item() < 1e-6

    # 2. End-to-end encode_audio -> forward + streaming + inject_reference_timbre + FP16 package reload
    ref_wav = (0.2 * np.sin(2.0 * np.pi * 180.0 * np.arange(48000 * 2) / 48000.0)).astype(np.float32)
    g_pred, p_pred = enc.encode_audio(ref_wav, 48000)
    assert g_pred.shape == (1, cfg.spk_dim) and p_pred.shape == (1, cfg.num_protos, cfg.spk_dim)
    assert torch.isfinite(g_pred).all() and torch.isfinite(p_pred).all()
    with torch.no_grad():
        y_oneshot = G(c, f0, vc, e, hf, torch.tensor([0]), ref_timbre=(g_pred, p_pred))
        assert y_oneshot.shape == (1, 1, T * cfg.hop_in) and torch.isfinite(y_oneshot).all()
    streamer = HSVCStreamer(G, device="cpu")
    y_st = streamer.stream_full_features(
        c[0].numpy(), f0[0].numpy(), vc[0].numpy(), e[0].numpy(), hf[0].numpy(),
        sid=0, chunk_frames=8, ref_timbre=(g_pred, p_pred),
    )
    assert y_st.shape == (T * cfg.hop_in,) and np.isfinite(y_st).all()

    G.inject_reference_timbre(g_pred, p_pred, sid=0)
    with torch.no_grad():
        y_inj = G(c, f0, vc, e, hf, torch.tensor([0]), noise_scale=0.0)
        y_direct = G(c, f0, vc, e, hf, torch.tensor([1]), noise_scale=0.0, ref_timbre=(g_pred, p_pred))
        assert torch.max(torch.abs(y_inj - y_direct)).item() < 1e-6

    with tempfile.TemporaryDirectory() as td:
        p16 = os.path.join(td, "ref_enc_fp16.pth")
        enc.export_package(p16, fp16=True)
        enc_re = HSVCReferenceEncoder.from_package(p16, device="cpu")
        g2, p2 = enc_re.encode_audio(ref_wav, 48000)
        assert torch.max(torch.abs(g_pred - g2)).item() < 2e-3
        sz_mb = os.path.getsize(p16) / (1024 * 1024)
    print(f"  [OK] One-shot HSVCReferenceEncoder ({params_m:.2f}M, {sz_mb:.1f} MB FP16) + parity + streaming + inject")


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

    from backend.architectures.hsvc.source import BandlimitedSourceGenerator

    class HarmonicOnly(torch.nn.Module):
        def __init__(self, sr):
            super().__init__()
            self.config = SimpleNamespace(hop_in=sr // 100, sample_rate=sr)
            self.source = BandlimitedSourceGenerator(sample_rate=sr, hop_in=self.config.hop_in)
            self.noise_windows = []

        def forward(
            self, content, f0, vuv, energy, hf_energy, sid,
            init_turns=None, noise_scale=1.0, ref_timbre=None, source_f0_sr=None,
            source_noise=None,
        ):
            if content is not None:
                start = int(content[0, 0, 0])
                assert source_noise.shape == (1, f0.shape[1] * self.config.hop_in)
                self.noise_windows.append((start, source_noise))
            harmonic, _, _ = self.source(
                f0, vuv, torch.ones_like(vuv), init_turns=init_turns,
                source_f0_sr=source_f0_sr, source_noise=source_noise,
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
            expected = model(None, torch.from_numpy(f0)[None], torch.from_numpy(vuv)[None],
                             None, None, None)[0, 0].clamp(-1, 1).numpy()
        streamer = HSVCStreamer(model, context_frames=4, lookahead_frames=2, device="cpu")
        actual = streamer.stream_full_features(content, f0, vuv, vuv, vuv, sid=0, chunk_frames=8)
        rms_error = np.sqrt(np.mean((actual - expected) ** 2))
        assert rms_error < 1e-4, (sr, rms_error)
        for (prev_start, prev), (start, current) in zip(model.noise_windows, model.noise_windows[1:]):
            overlap = prev[:, (start - prev_start) * model.config.hop_in :]
            torch.testing.assert_close(current[:, : overlap.shape[-1]], overlap, rtol=0, atol=0)
        assert model.noise_windows[0][1].std().item() > 0.9

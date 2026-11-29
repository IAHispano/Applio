"""Pluggable Voice Conversion model runners for standardized benchmarking.

Add any new VC system by subclassing `VCModelRunner` and registering its `kind` in `build_runner()`.
Supported kinds out of the box:
  - `hsvc`     : Applio HSVC (offline, 80 ms streaming, fine-tuned, or one-shot with `ref_encoder`)
  - `rvc`      : Applio legacy RVC v2 (HiFi-GAN / RefineGAN via VoiceConverter)
  - `passthru` : Identity passthrough baseline (diagnostic upper-bound on phonetics/pitch/dynamics)
  - `gain_deg` : Deterministic degraded baseline (used for CI/unit tests of statistical ranking)
"""

import os
import tempfile
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional

import numpy as np
import soundfile as sf
import soxr
import torch

from tests.benchmark.corpora import BENCH_SR


class VCModelRunner(ABC):
    def __init__(self, name: str, cfg: Dict[str, Any], device: str = "cuda"):
        self.name = name
        self.cfg = cfg
        self.device = device

    def setup(self) -> None:
        """Load weights once before running benchmark clips."""

    def teardown(self) -> None:
        """Release GPU memory cleanly between models."""
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    @abstractmethod
    def convert(
        self,
        wav_48k: np.ndarray,
        sr: int = BENCH_SR,
        target_speaker: Optional[str] = None,
        target_ref_wav: Optional[np.ndarray] = None,
        pitch_shift: float = 0.0,
    ) -> np.ndarray:
        """Convert mono audio array and return mono float32 audio at BENCH_SR."""

    def convert_streaming(
        self,
        wav_48k: np.ndarray,
        sr: int = BENCH_SR,
        target_speaker: Optional[str] = None,
        target_ref_wav: Optional[np.ndarray] = None,
        pitch_shift: float = 0.0,
        chunk_ms: int = 80,
    ) -> Optional[Dict[str, Any]]:
        """Optional streaming benchmark returning {'wav', 'chunk_ms_list'}."""
        return None

    def metadata(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.cfg.get("kind", "unknown"),
            "params_m": float("nan"),
            "fp16_mb": float("nan"),
        }


class PassthroughRunner(VCModelRunner):
    def convert(self, wav_48k, sr=BENCH_SR, target_speaker=None, target_ref_wav=None, pitch_shift=0.0):
        return wav_48k.astype(np.float32).copy()

    def metadata(self):
        return {"name": self.name, "kind": "passthru", "params_m": 0.0, "fp16_mb": 0.0}


class DegradedBaselineRunner(VCModelRunner):
    """Lightweight synthetic baseline (adds deterministic mild noise) for CPU/CI benchmark testing."""

    def convert(self, wav_48k, sr=BENCH_SR, target_speaker=None, target_ref_wav=None, pitch_shift=0.0):
        rng = np.random.default_rng(12345)
        noise_level = float(self.cfg.get("noise_level", 0.02))
        out = wav_48k.astype(np.float32) + noise_level * rng.standard_normal(len(wav_48k)).astype(np.float32)
        return np.clip(out, -1.0, 1.0).astype(np.float32)

    def metadata(self):
        return {"name": self.name, "kind": "degraded_baseline", "params_m": 0.0, "fp16_mb": 0.0}


class HSVCRunner(VCModelRunner):
    def __init__(self, name: str, cfg: Dict[str, Any], device: str = "cuda"):
        super().__init__(name, cfg, device)
        self.pipe = None

    def setup(self):
        from backend.architectures.hsvc.pipeline import HSVCPipeline

        self.pipe = HSVCPipeline(
            model_path=self.cfg["model_path"],
            device=self.device,
            embedder_name=self.cfg.get("embedder", "contentvec"),
            rmvpe_path=self.cfg.get("rmvpe_path", "models/predictors/rmvpe.pt"),
            index_path=self.cfg.get("index_path"),
            target_sr=self.cfg.get("target_sr"),
            ref_encoder_path=self.cfg.get("ref_encoder_path"),
        )

    def teardown(self):
        self.pipe = None
        super().teardown()

    def convert(self, wav_48k, sr=BENCH_SR, target_speaker=None, target_ref_wav=None, pitch_shift=0.0):
        spk = target_speaker if target_speaker is not None else self.cfg.get("speaker_id", 0)
        use_ref = bool(self.cfg.get("use_ref_audio", False)) and (target_ref_wav is not None)
        out = self.pipe.convert_array(
            wav_48k,
            orig_sr=sr,
            speaker_id=spk,
            pitch_shift=pitch_shift,
            index_rate=float(self.cfg.get("index_rate", 0.0)),
            noise_scale=float(self.cfg.get("noise_scale", 1.0)),
            streaming=bool(self.cfg.get("streaming", False)),
            chunk_frames=int(self.cfg.get("chunk_frames", 8)),
            ref_audio=(target_ref_wav, sr) if use_ref else None,
        )
        if self.pipe.sr != BENCH_SR:
            out = soxr.resample(out.astype(np.float32), self.pipe.sr, BENCH_SR, quality="HQ").astype(np.float32)
        return np.clip(out, -1.0, 1.0).astype(np.float32)

    def convert_streaming(self, wav_48k, sr=BENCH_SR, target_speaker=None, target_ref_wav=None, pitch_shift=0.0, chunk_ms=80):
        import time

        spk = target_speaker if target_speaker is not None else self.cfg.get("speaker_id", 0)
        use_ref = bool(self.cfg.get("use_ref_audio", False)) and (target_ref_wav is not None)
        ref_timbre = self.pipe.extract_reference_timbre((target_ref_wav, sr)) if use_ref else None
        sid = 0 if ref_timbre is not None else self.pipe.resolve_speaker(spk)
        content, f0, vuv, edb, hf = self.pipe.extract_features(wav_48k, sr)
        if pitch_shift != 0.0:
            f0 = np.where(f0 > 1.0, f0 * (2.0 ** (pitch_shift / 12.0)), 0.0)

        chunk_frames = max(1, chunk_ms // 10)
        streamer = self.pipe.streamer
        T = len(f0)
        sid_t = torch.tensor([sid], dtype=torch.long, device=self.device)
        c_all = torch.from_numpy(content.astype(np.float32)).unsqueeze(0).to(self.device)
        f0_all = torch.from_numpy(f0.astype(np.float32)).unsqueeze(0).to(self.device)
        vc_all = torch.from_numpy(vuv.astype(np.float32)).unsqueeze(0).to(self.device)
        e_all = torch.from_numpy(edb.astype(np.float32)).unsqueeze(0).to(self.device)
        hf_all = torch.from_numpy(hf.astype(np.float32)).unsqueeze(0).to(self.device)
        f0_clean = np.where(f0 > 1.0, np.clip(f0, 35.0, 2400.0), 150.0)
        f0_sr = np.interp(
            np.linspace(0, max(0, T - 1), T * streamer.hop_in, dtype=np.float64),
            np.arange(T, dtype=np.float64),
            f0_clean.astype(np.float64),
        )
        cum_turns = np.cumsum(f0_sr / float(streamer.sample_rate))

        outs = []
        chunk_times_ms = []
        with torch.inference_mode():
            for pos in range(0, T, chunk_frames):
                chunk_end = min(T, pos + chunk_frames)
                win_start = max(0, pos - streamer.context_frames)
                win_end = min(T, chunk_end + streamer.lookahead_frames + 1)
                init_t = float(cum_turns[win_start * streamer.hop_in - 1] % 1.0) if win_start > 0 else 0.0
                init_turns = torch.tensor([[init_t]], dtype=torch.float64, device=self.device)
                if self.device.startswith("cuda"):
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                wav_win = streamer.model(
                    c_all[:, win_start:win_end],
                    f0_all[:, win_start:win_end],
                    vc_all[:, win_start:win_end],
                    e_all[:, win_start:win_end],
                    hf_all[:, win_start:win_end],
                    sid_t,
                    init_turns=init_turns,
                    ref_timbre=ref_timbre,
                )[0, 0].float().cpu().numpy()
                if self.device.startswith("cuda"):
                    torch.cuda.synchronize()
                chunk_times_ms.append((time.perf_counter() - t0) * 1000.0)
                s0 = (pos - win_start) * streamer.hop_in
                s1 = (chunk_end - win_start) * streamer.hop_in
                outs.append(wav_win[s0:s1])
        wav = np.concatenate(outs, axis=0) if outs else np.zeros(0, dtype=np.float32)
        return {"wav": wav, "chunk_ms_list": chunk_times_ms}

    def metadata(self):
        params_m = float("nan")
        if self.pipe is not None:
            params_m = sum(p.numel() for p in self.pipe.model.parameters()) / 1e6
        fp16_mb = params_m * 2.0 if not np.isnan(params_m) else float("nan")
        return {
            "name": self.name,
            "kind": "hsvc_stream" if self.cfg.get("streaming") else "hsvc",
            "params_m": round(params_m, 2) if not np.isnan(params_m) else float("nan"),
            "fp16_mb": round(fp16_mb, 1) if not np.isnan(fp16_mb) else float("nan"),
        }


class RVCRunner(VCModelRunner):
    """Runner for legacy Applio RVC v2 checkpoints via backend.infer.modules.vc.modules.VC / VoiceConverter."""

    def __init__(self, name: str, cfg: Dict[str, Any], device: str = "cuda"):
        super().__init__(name, cfg, device)
        self.vc = None

    def setup(self):
        from backend.infer.infer import VoiceConverter

        self.vc = VoiceConverter()
        self.vc.get_vc(self.cfg["model_path"], sid=int(self.cfg.get("speaker_id", 0)))

    def teardown(self):
        self.vc = None
        super().teardown()

    def convert(self, wav_48k, sr=BENCH_SR, target_speaker=None, target_ref_wav=None, pitch_shift=0.0):
        with tempfile.TemporaryDirectory() as td:
            in_p = os.path.join(td, "in.wav")
            out_p = os.path.join(td, "out.wav")
            sf.write(in_p, wav_48k, sr)
            self.vc.convert_audio(
                audio_input_path=in_p,
                audio_output_path=out_p,
                model_path=self.cfg["model_path"],
                index_path=self.cfg.get("index_path", ""),
                pitch=int(round(pitch_shift)),
                f0_method=self.cfg.get("f0_method", "rmvpe"),
                index_rate=float(self.cfg.get("index_rate", 0.0)),
                volume_envelope=float(self.cfg.get("volume_envelope", 1.0)),
                protect=float(self.cfg.get("protect", 0.5)),
                split_audio=False,
                f0_autotune=False,
                clean_audio=False,
                export_format="WAV",
                embedder_model=self.cfg.get("embedder", "contentvec"),
                sid=int(self.cfg.get("speaker_id", 0)),
            )
            out, out_sr = sf.read(out_p, dtype="float32")
            if out.ndim > 1:
                out = out.mean(axis=1)
            if out_sr != BENCH_SR:
                out = soxr.resample(out, out_sr, BENCH_SR, quality="HQ").astype(np.float32)
            return np.clip(out, -1.0, 1.0).astype(np.float32)

    def metadata(self):
        mb = float("nan")
        if os.path.exists(self.cfg.get("model_path", "")):
            mb = os.path.getsize(self.cfg["model_path"]) / (1024**2)
        return {
            "name": self.name,
            "kind": "rvc",
            "params_m": float(self.cfg.get("params_m", 55.2)),
            "fp16_mb": round(mb, 1) if not np.isnan(mb) else float("nan"),
        }


def build_runner(model_cfg: Dict[str, Any], device: str = "cuda") -> VCModelRunner:
    kind = model_cfg["kind"].lower()
    name = model_cfg["name"]
    if kind == "hsvc":
        return HSVCRunner(name, model_cfg, device=device)
    if kind == "rvc":
        return RVCRunner(name, model_cfg, device=device)
    if kind == "passthru":
        return PassthroughRunner(name, model_cfg, device=device)
    if kind == "degraded_baseline":
        return DegradedBaselineRunner(name, model_cfg, device=device)
    raise ValueError(f"Unknown model runner kind: {kind}")

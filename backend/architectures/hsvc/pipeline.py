"""End-to-end audio-to-audio inference, GPU tensor feature extraction, FAISS retrieval & streaming for HSVC.

CLI example:
    python -m backend.architectures.hsvc.pipeline \
        --model logs/pretrain/hsvc_base_48k/hsvc_base_48k.pth \
        --input input.wav --output output.wav --speaker exp_ex01 --pitch 0
"""

import argparse
import os
from typing import Optional, Tuple, Union

import numpy as np
import soundfile as sf
import soxr
import torch
import torch.nn.functional as F

from backend.architectures.hsvc.model import HSVCGenerator
from backend.architectures.hsvc.speaker_encoder import HSVCReferenceEncoder
from backend.architectures.hsvc.streaming import HSVCStreamer
from backend.lib.predictors.RMVPE import RMVPE0Predictor
from backend.lib.utils import load_embedding


@torch.no_grad()
def compute_energy_100hz_torch(
    wav: torch.Tensor, sr: int, n_frames: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Ultra-fast pure-PyTorch 100 Hz RMS energy_db & >3 kHz hf_energy_db extractor (GPU or CPU).

    Works identically on 16 kHz (realtime buffer) or 48 kHz (offline) audio with <0.15 ms latency.
    Args:
        wav: [B, Samples] or [Samples] float tensor
        sr: sample rate of wav (e.g. 16000 or 48000)
        n_frames: target number of 10 ms frames
    Returns:
        (energy_db [B, n_frames], hf_energy_db [B, n_frames])
    """
    if wav.dim() == 1:
        wav = wav.unsqueeze(0)
    wav_f = wav.float()
    hop = max(1, sr // 100)
    win = hop * 2
    pad = hop // 2
    needed = (n_frames - 1) * hop + win
    w_pad = F.pad(wav_f, (pad, max(0, needed - wav_f.shape[-1] - pad + hop)))
    frames = w_pad.unfold(-1, win, hop)[:, :n_frames, :]
    rms = torch.sqrt(frames.pow(2).mean(dim=-1) + 1e-12)
    energy_db = 20.0 * torch.log10(rms.clamp_min(1e-6))

    # >3 kHz HF energy via STFT
    n_fft = 1024 if sr >= 32000 else 512
    win_stft = min(n_fft, win)
    window = torch.hann_window(win_stft, device=wav.device, dtype=torch.float32)
    spec = torch.stft(
        wav_f, n_fft=n_fft, hop_length=hop, win_length=win_stft, window=window, center=True, return_complex=True
    ).abs()
    hf_bin = int(round(3000.0 * n_fft / float(sr)))
    hf_spec = spec[:, hf_bin:, :n_frames]
    if hf_spec.shape[-1] < n_frames:
        hf_spec = F.pad(hf_spec, (0, n_frames - hf_spec.shape[-1]), mode="replicate")
    scale = float(n_fft) / 2.0
    hf_rms = torch.sqrt((hf_spec / scale).pow(2).mean(dim=1) + 1e-12)
    hf_energy_db = 20.0 * torch.log10(hf_rms.clamp_min(1e-6))
    return energy_db, hf_energy_db


@torch.no_grad()
def clean_hsvc_controls(
    f0_100hz: torch.Tensor,
    vuv_conf: torch.Tensor,
    energy_db: torch.Tensor,
    hf_energy_db: torch.Tensor,
    min_voiced_frames: int = 3,
    calibrate_quiet: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Clean 100 Hz HSVC control curves to eliminate noise-floor F0 thumps, clicks, and gate chatter.

    1. Gently lifts severely quiet recordings (p98 in [-68, -26] dBFS with >12 dB vocal dynamic range)
       so active speech/singing clears HSVC's -64 dBFS silence gate without boosting flat static noise.
    2. Suppresses spurious F0/VUV detections on background room tone, mic rumble, and faint stem bleed
       (below ``clamp(p98 - 34 dB, -58, -42)`` dBFS, or low-confidence RMVPE salience near the floor).
    3. Removes isolated 1..2 frame (<= 20 ms) voiced F0 blips that otherwise fire short glottal thumps.

    Returns:
        Tuple[f0, vuv_conf, energy_db, hf_energy_db, voice_floor_db]
    """
    f0 = f0_100hz.float().clone()
    vuv = vuv_conf.float().clamp(0.0, 1.0).clone()
    e_db = energy_db.float().clone()
    hf_db = hf_energy_db.float().clone()
    T = f0.shape[-1]

    if calibrate_quiet and T >= 16:
        p98 = torch.quantile(e_db, 0.98, dim=-1, keepdim=True)
        p10 = torch.quantile(e_db, 0.10, dim=-1, keepdim=True)
        quiet_voice = (p98 < -26.0) & (p98 > -68.0) & ((p98 - p10) > 12.0)
        gain_db = torch.where(quiet_voice, (-18.0 - p98).clamp(0.0, 42.0), torch.zeros_like(p98))
        e_db = e_db + gain_db
        hf_db = hf_db + gain_db

    if T >= 8:
        active_peak = torch.quantile(e_db, 0.98, dim=-1, keepdim=True)
    else:
        active_peak = e_db.amax(dim=-1, keepdim=True)
    voice_floor_db = (active_peak - 34.0).clamp(min=-58.0, max=-42.0)

    # Gate out spurious F0 hallucinations in background room noise / faint bleed
    low_e = e_db < voice_floor_db
    weak_near_floor = (e_db < (voice_floor_db + 8.0)) & (vuv < 0.20)
    suppress = low_e | weak_near_floor
    f0 = torch.where(suppress, torch.zeros_like(f0), f0)
    vuv = torch.where(suppress, torch.zeros_like(vuv), vuv)

    # Morphological opening: remove isolated <= (min_voiced_frames - 1) frame voiced F0 blips
    k = int(min_voiced_frames)
    if k >= 2 and T >= k:
        voiced = (f0 > 1.0).float().unsqueeze(1)
        runs = (F.avg_pool1d(voiced, kernel_size=k, stride=1) > (1.0 - 1e-4)).float()
        keep = F.max_pool1d(F.pad(runs, (k - 1, k - 1)), kernel_size=k, stride=1).squeeze(1) > 0.5
        f0 = torch.where(keep, f0, torch.zeros_like(f0))
        vuv = torch.where(keep, vuv, torch.zeros_like(vuv))

    return f0, vuv, e_db, hf_db, voice_floor_db


class HSVCPipeline:
    """Complete 48 kHz voice conversion pipeline for HSVC (Harmonic-Spectral Voice Conversion)."""

    def __init__(
        self,
        model_path: str,
        device: Optional[str] = None,
        embedder_name: str = "contentvec",
        rmvpe_path: str = "models/predictors/rmvpe.pt",
        index_path: Optional[str] = None,
        target_sr: Optional[int] = None,
        ref_encoder_path: Optional[str] = None,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model, self.speaker_map = HSVCGenerator.from_package(
            model_path, device=self.device, target_sr=target_sr
        )
        self.sr = self.model.config.sample_rate
        self.hop = self.model.config.hop_in
        self.streamer = HSVCStreamer(self.model, device=self.device)
        self.rmvpe = RMVPE0Predictor(rmvpe_path, device=self.device)
        self.contentvec = load_embedding(embedder_name).to(self.device).eval()

        self.ref_encoder: Optional[HSVCReferenceEncoder] = None
        if ref_encoder_path and os.path.isfile(ref_encoder_path):
            self.load_reference_encoder(ref_encoder_path)

        self.faiss_index = None
        self.faiss_feats = None
        if index_path and os.path.isfile(index_path):
            self.load_index(index_path)

    def load_reference_encoder(self, ref_encoder_path: str):
        """Load an optional one-shot ``HSVCReferenceEncoder`` sidecar checkpoint."""
        self.ref_encoder = HSVCReferenceEncoder.from_package(ref_encoder_path, device=self.device)

    @torch.inference_mode()
    def extract_reference_timbre(
        self, ref_audio: Union[str, Tuple[np.ndarray, int]]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Extract one-shot ``(global_emb, proto_values)`` from a reference audio file or (array, sr) tuple."""
        if self.ref_encoder is None:
            raise RuntimeError(
                "One-shot conversion requires a loaded HSVCReferenceEncoder (pass ref_encoder_path / --ref-encoder)."
            )
        if isinstance(ref_audio, str):
            wav, sr = sf.read(ref_audio, dtype="float32")
        else:
            wav, sr = ref_audio
        return self.ref_encoder.encode_audio(wav, sr)

    def load_index(self, index_path: str):
        """Load a FAISS ``.index`` file and cache its feature vectors for retrieval."""
        import faiss

        self.faiss_index = faiss.read_index(index_path)
        self.faiss_feats = self.faiss_index.reconstruct_n(0, self.faiss_index.ntotal)

    def resolve_speaker(self, speaker: Union[int, str]) -> int:
        """Resolve an integer speaker ID, numeric string, or speaker name in ``speaker_map``."""
        if isinstance(speaker, int):
            return speaker
        if speaker.isdigit():
            return int(speaker)
        if speaker in self.speaker_map:
            return int(self.speaker_map[speaker])
        raise KeyError(f"Unknown speaker '{speaker}'. Available: {list(self.speaker_map.keys())[:20]}...")

    def _apply_index_retrieval(self, c50: np.ndarray, index_rate: float, k: int = 8) -> np.ndarray:
        """Blend 50 Hz ContentVec frames with top-k inverse-distance weighted FAISS neighbors."""
        if self.faiss_index is None or self.faiss_feats is None or index_rate <= 0.0:
            return c50
        npy = np.ascontiguousarray(c50.astype(np.float32))
        score, ix = self.faiss_index.search(npy, k=min(k, self.faiss_index.ntotal))
        weight = np.square(1.0 / np.maximum(score, 1e-6))
        weight /= np.sum(weight, axis=1, keepdims=True)
        retrieved = np.sum(self.faiss_feats[ix] * np.expand_dims(weight, axis=2), axis=1)
        return (index_rate * retrieved + (1.0 - index_rate) * npy).astype(np.float32)

    @torch.inference_mode()
    def extract_features(self, audio: np.ndarray, orig_sr: int, index_rate: float = 0.0):
        """
        Extract aligned 100 Hz ContentVec, RMVPE F0/VUV confidence, and fullband/HF energy curves.

        Args:
            audio (np.ndarray): Input mono or stereo waveform.
            orig_sr (int): Sampling rate of ``audio`` in Hz.
            index_rate (float): FAISS feature retrieval blend factor in [0, 1].

        Returns:
            Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
                (content [T, 768], f0 [T], vuv_conf [T], energy_db [T], hf_energy_db [T]).
        """
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        wav_48k = (
            soxr.resample(audio.astype(np.float32), orig_sr, self.sr, quality="HQ")
            if orig_sr != self.sr
            else audio.astype(np.float32)
        )
        n_frames = len(wav_48k) // self.hop
        if n_frames == 0:
            raise ValueError("Input audio is too short (<10 ms).")
        wav_48k = wav_48k[: n_frames * self.hop]
        wav_16k = soxr.resample(wav_48k, self.sr, 16000, quality="HQ").astype(np.float32)

        audio_t = torch.from_numpy(wav_16k).to(self.device).unsqueeze(0)
        mel = self.rmvpe.mel_extractor(audio_t, center=True)
        hidden = self.rmvpe.mel2hidden(mel).squeeze(0).cpu().numpy()
        vuv_conf = np.max(hidden, axis=1).astype(np.float32)
        f0 = self.rmvpe.decode(hidden, thred=0.03).astype(np.float32)

        def _fit(arr):
            if len(arr) >= n_frames:
                return arr[:n_frames]
            return np.pad(arr, (0, n_frames - len(arr)), mode="edge")

        f0 = _fit(f0)
        vuv_conf = _fit(vuv_conf)

        c50_raw = self.contentvec(audio_t)["last_hidden_state"][0].float().cpu().numpy()
        c50 = c50_raw
        if index_rate > 0.0 and self.faiss_index is not None:
            c50 = self._apply_index_retrieval(c50_raw, index_rate=index_rate)
        c50_t = torch.from_numpy(c50).T.unsqueeze(0)
        content = F.interpolate(c50_t, size=n_frames, mode="linear", align_corners=False)[0].T.numpy()

        wav_48k_t = torch.from_numpy(wav_48k).to(self.device).unsqueeze(0)
        e_t, hf_t = compute_energy_100hz_torch(wav_48k_t, self.sr, n_frames)
        f0_t = torch.from_numpy(f0).to(self.device).unsqueeze(0)
        vuv_t = torch.from_numpy(vuv_conf).to(self.device).unsqueeze(0)
        f0_t, vuv_t, e_t, hf_t, voice_floor_db = clean_hsvc_controls(f0_t, vuv_t, e_t, hf_t)

        # Protect low-energy unvoiced frames (room noise / pauses) from FAISS consonant hallucinations
        if index_rate > 0.0 and self.faiss_index is not None:
            c50_raw_t = torch.from_numpy(c50_raw).T.unsqueeze(0)
            content_raw = F.interpolate(c50_raw_t, size=n_frames, mode="linear", align_corners=False)[0].T.numpy()
            unv_keep = torch.sigmoid((e_t - (voice_floor_db + 6.0)) / 3.0)
            keep_mask = torch.where(f0_t > 1.0, torch.ones_like(unv_keep), unv_keep)[0].cpu().numpy()[:, None]
            content = (content * keep_mask + content_raw * (1.0 - keep_mask)).astype(np.float32)

        f0 = f0_t[0].cpu().numpy()
        vuv_conf = vuv_t[0].cpu().numpy()
        energy_db = e_t[0].cpu().numpy()
        hf_energy_db = hf_t[0].cpu().numpy()

        return content, f0, vuv_conf, energy_db, hf_energy_db

    @torch.inference_mode()
    def convert_array(
        self,
        audio: np.ndarray,
        orig_sr: int,
        speaker_id: Union[int, str] = 0,
        pitch_shift: float = 0.0,
        index_rate: float = 0.0,
        noise_scale: float = 1.0,
        streaming: bool = False,
        chunk_frames: int = 8,
        ref_audio: Optional[Union[str, Tuple[np.ndarray, int]]] = None,
        cleanup_mode: str = "off",
        cleanup_strength: float = 12.0,
        cleanup_stage: str = "input",
        noise_gate_db: float = -100.0,
    ) -> np.ndarray:
        """
        Convert an in-memory waveform to the target speaker at 48 kHz.

        Args:
            audio (np.ndarray): Input mono or stereo audio array.
            orig_sr (int): Sampling rate of ``audio`` in Hz.
            speaker_id (Union[int, str]): Target speaker ID or speaker name (ignored when ``ref_audio`` is given).
            pitch_shift (float): Pitch transposition in semitones.
            index_rate (float): FAISS index retrieval blend ratio in [0, 1].
            noise_scale (float): Aperiodic/breath noise multiplier (default: 1.0).
            streaming (bool): If True, run bounded-context phase-continuous streaming.
            chunk_frames (int): Streaming chunk size in 10 ms frames (default: 8 = 80 ms).
            ref_audio (Optional[Union[str, Tuple[np.ndarray, int]]]): Optional one-shot reference clip.
            cleanup_mode (str): Optional denoiser: ``"off"``, ``"light"`` (FFmpeg), or ``"speech"`` (DeepFilterNet3).
            cleanup_strength (float): Noise reduction limit in dB (1..30).
            cleanup_stage (str): Where to apply cleanup: ``"input"``, ``"output"``, or ``"both"``.
            noise_gate_db (float): Smooth soft-knee background noise gate threshold in dB (<= -95 disables).

        Returns:
            np.ndarray: Clipped mono output waveform at ``self.sr``.
        """
        work_audio = audio
        if cleanup_mode != "off" and cleanup_stage in ("input", "both"):
            from backend.lib.tools.audio_cleanup import cleanup_audio

            work_audio = cleanup_audio(work_audio, orig_sr, cleanup_mode, cleanup_strength)
        if float(noise_gate_db) > -95.0:
            from backend.lib.tools.audio_cleanup import apply_soft_noise_gate

            work_audio = apply_soft_noise_gate(work_audio, orig_sr, threshold_db=float(noise_gate_db))

        ref_timbre = self.extract_reference_timbre(ref_audio) if ref_audio is not None else None
        sid = 0 if ref_timbre is not None else self.resolve_speaker(speaker_id)
        content, f0, vuv_conf, energy_db, hf_energy_db = self.extract_features(
            work_audio, orig_sr, index_rate=index_rate
        )
        if pitch_shift != 0.0:
            f0 = np.where(f0 > 1.0, f0 * (2.0 ** (pitch_shift / 12.0)), 0.0)

        # Auto-chunk long waveforms (>20s) via phase-continuous 10s OLA chunks to prevent GPU OOM on full songs
        if streaming or len(f0) > 2000:
            eff_chunk = chunk_frames if streaming else 1000
            out = self.streamer.stream_full_features(
                content,
                f0,
                vuv_conf,
                energy_db,
                hf_energy_db,
                sid,
                chunk_frames=eff_chunk,
                noise_scale=noise_scale,
                ref_timbre=ref_timbre,
            )
        else:
            c_t = torch.from_numpy(content).unsqueeze(0).to(self.device)
            f0_t = torch.from_numpy(f0).unsqueeze(0).to(self.device)
            vc_t = torch.from_numpy(vuv_conf).unsqueeze(0).to(self.device)
            e_t = torch.from_numpy(energy_db).unsqueeze(0).to(self.device)
            hf_t = torch.from_numpy(hf_energy_db).unsqueeze(0).to(self.device)
            sid_t = torch.tensor([sid], dtype=torch.long, device=self.device)
            out = self.model(
                c_t, f0_t, vc_t, e_t, hf_t, sid_t, noise_scale=noise_scale, ref_timbre=ref_timbre
            )[0, 0].cpu().float().numpy()

        if cleanup_mode != "off" and cleanup_stage in ("output", "both"):
            from backend.lib.tools.audio_cleanup import cleanup_audio

            out = cleanup_audio(out, self.sr, cleanup_mode, cleanup_strength)
        return np.clip(out, -1.0, 1.0)

    def convert_file(
        self,
        input_path: str,
        output_path: str,
        speaker_id: Union[int, str] = 0,
        pitch_shift: float = 0.0,
        index_rate: float = 0.0,
        noise_scale: float = 1.0,
        streaming: bool = False,
        chunk_frames: int = 8,
        ref_audio: Optional[str] = None,
        cleanup_mode: str = "off",
        cleanup_strength: float = 12.0,
        cleanup_stage: str = "input",
        noise_gate_db: float = -100.0,
    ) -> str:
        wav, sr = sf.read(input_path, dtype="float32")
        out = self.convert_array(
            wav,
            sr,
            speaker_id=speaker_id,
            pitch_shift=pitch_shift,
            index_rate=index_rate,
            noise_scale=noise_scale,
            streaming=streaming,
            chunk_frames=chunk_frames,
            ref_audio=ref_audio,
            cleanup_mode=cleanup_mode,
            cleanup_strength=cleanup_strength,
            cleanup_stage=cleanup_stage,
            noise_gate_db=noise_gate_db,
        )
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        sf.write(output_path, out, self.sr, subtype="PCM_16")
        return output_path


def main():
    p = argparse.ArgumentParser(description="HSVC 48 kHz Voice Conversion CLI")
    p.add_argument("--model", required=True, help="Path to HSVC .pth package")
    p.add_argument("--input", required=True, help="Input WAV/FLAC path")
    p.add_argument("--output", required=True, help="Output 48 kHz WAV path")
    p.add_argument("--speaker", default="0", help="Target speaker ID or speaker name from model's speaker_map")
    p.add_argument("--ref-audio", default="", help="Optional one-shot target voice reference WAV/FLAC")
    p.add_argument("--ref-encoder", default="", help="Path to HSVCReferenceEncoder .pth sidecar (required with --ref-audio)")
    p.add_argument("--pitch", type=float, default=0.0, help="Pitch shift in semitones")
    p.add_argument("--index", default="", help="Optional FAISS .index path")
    p.add_argument("--index-rate", type=float, default=0.0, help="FAISS retrieval blend ratio [0..1]")
    p.add_argument("--noise-scale", type=float, default=1.0, help="Aperiodic/breath noise scale [0..1.5]")
    p.add_argument("--cleanup-mode", choices=("off", "light", "speech"), default="off", help="Background denoiser (light=FFmpeg, speech=DeepFilterNet3)")
    p.add_argument("--cleanup-strength", type=float, default=12.0, help="Noise reduction limit in dB [1..30]")
    p.add_argument("--cleanup-stage", choices=("input", "output", "both"), default="input", help="Apply cleanup to input, output (removes dataset noise), or both")
    p.add_argument("--noise-gate-db", type=float, default=-100.0, help="Smooth soft-knee background noise gate threshold in dB (<= -95 disables)")
    p.add_argument("--streaming", action="store_true", help="Use bounded-context phase-continuous streaming")
    p.add_argument("--chunk-frames", type=int, default=8, help="Streaming chunk size in 10ms frames (8 = 80ms)")
    p.add_argument("--target-sr", type=int, default=None, help="Optional zero-shot target sample rate (24000/32000/40000/44100/48000)")
    p.add_argument("--device", default=None, help="cuda or cpu")
    p.add_argument("--list-speakers", action="store_true", help="Print speaker_map and exit")
    args = p.parse_args()

    pipe = HSVCPipeline(
        args.model,
        device=args.device,
        index_path=args.index or None,
        target_sr=args.target_sr,
        ref_encoder_path=args.ref_encoder or None,
    )
    if args.list_speakers:
        print(f"Speakers ({len(pipe.speaker_map)}):", sorted(pipe.speaker_map.items(), key=lambda kv: kv[1])[:40])
        return
    out = pipe.convert_file(
        args.input,
        args.output,
        speaker_id=args.speaker,
        pitch_shift=args.pitch,
        index_rate=args.index_rate,
        noise_scale=args.noise_scale,
        streaming=args.streaming,
        chunk_frames=args.chunk_frames,
        ref_audio=args.ref_audio or None,
        cleanup_mode=args.cleanup_mode,
        cleanup_strength=args.cleanup_strength,
        cleanup_stage=args.cleanup_stage,
        noise_gate_db=args.noise_gate_db,
    )
    print(f"Converted -> {out}")


if __name__ == "__main__":
    main()

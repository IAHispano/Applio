import inspect
import os
import sys

if sys.platform == "darwin":
    os.environ.setdefault("OMP_NUM_THREADS", "1")

import torch
import torch.nn.functional as F
import faiss
import librosa
import numpy as np
from scipy import signal
from torch import Tensor

now_dir = os.getcwd()
sys.path.append(now_dir)

from backend.lib.predictors.f0 import CREPE, FCPE, HSPE, RMVPE, SWIFT

import logging

logging.getLogger("faiss").setLevel(logging.WARNING)


def _supports_broadband_noise_prob(net_g) -> bool:
    """Return True if net_g.forward accepts the causal broadband_noise_prob kwarg."""
    cached = getattr(net_g, "_applio_supports_bb_noise", None)
    if cached is not None:
        return bool(cached)
    try:
        params = inspect.signature(net_g.forward).parameters
        supported = "broadband_noise_prob" in params
    except (TypeError, ValueError, AttributeError):
        supported = False
    try:
        setattr(net_g, "_applio_supports_bb_noise", supported)
    except Exception:
        pass
    return supported


FILTER_ORDER = 5
CUTOFF_FREQUENCY = 48  # Hz
SAMPLE_RATE = 16000  # Hz
bh, ah = signal.butter(
    N=FILTER_ORDER, Wn=CUTOFF_FREQUENCY, btype="high", fs=SAMPLE_RATE
)


class AudioProcessor:
    """
    A class for processing audio signals, specifically for adjusting RMS levels.
    """

    def change_rms(
        source_audio: np.ndarray,
        source_rate: int,
        target_audio: np.ndarray,
        target_rate: int,
        rate: float,
    ):
        """
        Adjust the RMS level of target_audio to match the RMS of source_audio, with a given blending rate.

        Args:
            source_audio: The source audio signal as a NumPy array.
            source_rate: The sampling rate of the source audio.
            target_audio: The target audio signal to adjust.
            target_rate: The sampling rate of the target audio.
            rate: The blending rate between the source and target RMS levels.
        """
        # Calculate RMS of both audio data
        rms1 = librosa.feature.rms(
            y=source_audio,
            frame_length=source_rate // 2 * 2,
            hop_length=source_rate // 2,
        )
        rms2 = librosa.feature.rms(
            y=target_audio,
            frame_length=target_rate // 2 * 2,
            hop_length=target_rate // 2,
        )

        # Interpolate RMS to match target audio length
        rms1 = F.interpolate(
            torch.from_numpy(rms1).float().unsqueeze(0),
            size=target_audio.shape[0],
            mode="linear",
        ).squeeze()
        rms2 = F.interpolate(
            torch.from_numpy(rms2).float().unsqueeze(0),
            size=target_audio.shape[0],
            mode="linear",
        ).squeeze()
        rms2 = torch.maximum(rms2, torch.zeros_like(rms2) + 1e-6)

        # Adjust target audio RMS based on the source audio RMS
        adjusted_audio = (
            target_audio
            * (torch.pow(rms1, 1 - rate) * torch.pow(rms2, rate - 1)).numpy()
        )
        return adjusted_audio


class Autotune:
    """
    A class for applying autotune to a given fundamental frequency (F0) contour.
    """

    def __init__(self):
        """
        Initializes the Autotune class with a set of reference frequencies.
        """
        self.note_dict = [
            49.00,  # G1
            51.91,  # G#1 / Ab1
            55.00,  # A1
            58.27,  # A#1 / Bb1
            61.74,  # B1
            65.41,  # C2
            69.30,  # C#2 / Db2
            73.42,  # D2
            77.78,  # D#2 / Eb2
            82.41,  # E2
            87.31,  # F2
            92.50,  # F#2 / Gb2
            98.00,  # G2
            103.83,  # G#2 / Ab2
            110.00,  # A2
            116.54,  # A#2 / Bb2
            123.47,  # B2
            130.81,  # C3
            138.59,  # C#3 / Db3
            146.83,  # D3
            155.56,  # D#3 / Eb3
            164.81,  # E3
            174.61,  # F3
            185.00,  # F#3 / Gb3
            196.00,  # G3
            207.65,  # G#3 / Ab3
            220.00,  # A3
            233.08,  # A#3 / Bb3
            246.94,  # B3
            261.63,  # C4
            277.18,  # C#4 / Db4
            293.66,  # D4
            311.13,  # D#4 / Eb4
            329.63,  # E4
            349.23,  # F4
            369.99,  # F#4 / Gb4
            392.00,  # G4
            415.30,  # G#4 / Ab4
            440.00,  # A4
            466.16,  # A#4 / Bb4
            493.88,  # B4
            523.25,  # C5
            554.37,  # C#5 / Db5
            587.33,  # D5
            622.25,  # D#5 / Eb5
            659.25,  # E5
            698.46,  # F5
            739.99,  # F#5 / Gb5
            783.99,  # G5
            830.61,  # G#5 / Ab5
            880.00,  # A5
            932.33,  # A#5 / Bb5
            987.77,  # B5
            1046.50,  # C6
        ]

    def autotune_f0(self, f0, f0_autotune_strength):
        """
        Autotunes a given F0 contour by snapping each frequency to the closest reference frequency.

        Args:
            f0: The input F0 contour as a NumPy array.
        """
        autotuned_f0 = np.zeros_like(f0)
        for i, freq in enumerate(f0):
            if freq <= 0:
                continue
            closest_note = min(self.note_dict, key=lambda x: abs(x - freq))
            autotuned_f0[i] = freq + (closest_note - freq) * f0_autotune_strength
        return autotuned_f0


class Pipeline:
    """
    The main pipeline class for performing voice conversion, including preprocessing, F0 estimation,
    voice conversion using a model, and post-processing.
    """

    def __init__(self, tgt_sr, config, *, is_hsvc=False):
        """
        Initializes the Pipeline class with target sampling rate and configuration parameters.

        Args:
            tgt_sr: The target sampling rate for the output audio.
            config: A configuration object containing various parameters for the pipeline.
            is_hsvc: Whether to use the HSVC conditioning and synthesis path.
        """
        self.is_hsvc = is_hsvc
        self.x_pad = config.x_pad
        self.x_query = config.x_query
        self.x_center = config.x_center
        self.x_max = config.x_max
        self.sample_rate = 16000
        self.tgt_sr = tgt_sr
        self.window = 160
        self.t_pad = self.sample_rate * self.x_pad
        self.t_pad_tgt = tgt_sr * self.x_pad
        self.t_pad2 = self.t_pad * 2
        self.t_query = self.sample_rate * self.x_query
        self.t_center = self.sample_rate * self.x_center
        self.t_max = self.sample_rate * self.x_max
        self.time_step = self.window / self.sample_rate * 1000
        self.f0_min = 50
        self.f0_max = 1100
        self.f0_mel_min = 1127 * np.log(1 + self.f0_min / 700)
        self.f0_mel_max = 1127 * np.log(1 + self.f0_max / 700)
        self.device = config.device
        self.autotune = Autotune()
        self.f0_models = {}
        self._last_vuv_conf = None

    def get_f0(
        self,
        x,
        p_len,
        f0_method: str = "rmvpe",
        pitch: int = 0,
        f0_autotune: bool = False,
        f0_autotune_strength: float = 1.0,
        proposed_pitch: bool = False,
        proposed_pitch_threshold: float = 155.0,
    ):
        """
        Estimates the fundamental frequency (F0) of a given audio signal using various methods.

        Args:
            x: The input audio signal as a NumPy array.
            p_len: Desired length of the F0 output.
            f0_up_key: Key to adjust the pitch of the F0 contour.
            f0_method: Method to use for F0 estimation (e.g., "crepe").
            filter_radius: Filter radius for smoothing F0.
            inp_f0: Input F0 contour if provided.
            f0_autotune: Whether to apply autotune to the F0 contour.
            f0_autotune_strength: Strength of autotune.
            proposed_pitch: whether to apply proposed pitch adjustment
            proposed_pitch_threshold: target frequency, 155.0 for male, 255.0 for female
        """
        global f0_mel_min, f0_mel_max
        # FCPE/RMVPE keep their FFT frontend on CPU and neural model on MPS.
        pitch_device = (
            "cpu" if self.device == "mps" and "crepe" in f0_method else self.device
        )
        x = x.astype(np.float32)
        scale = np.quantile(np.abs(x), 0.999)
        if scale > 0:
            x /= scale
        self._last_vuv_conf = None
        if f0_method == "crepe":
            model = CREPE(
                device=pitch_device, sample_rate=self.sample_rate, hop_size=self.window
            )
            f0 = model.get_f0(x, self.f0_min, self.f0_max, p_len, "full")
            del model
        elif f0_method in ("auto", "rmvpe"):
            if "rmvpe" not in self.f0_models:
                self.f0_models["rmvpe"] = RMVPE(
                    device=pitch_device,
                    sample_rate=self.sample_rate,
                    hop_size=self.window,
                )
            rmvpe = self.f0_models["rmvpe"]
            f0 = rmvpe.get_f0(x, filter_radius=0.03)
            self._last_vuv_conf = getattr(rmvpe, "last_vuv_conf", None)
            # An explicitly configured high-register pass owns octave selection.
            if (
                self.is_hsvc
                and f0_method == "auto"
                and self._last_vuv_conf is not None
                and not rmvpe.high_register["enabled"]
            ):
                from backend.architectures.hsvc.pitch import pitch_guide, refine_pitch

                guide = pitch_guide(self.f0_models, x, len(f0))
                if guide is not None:
                    f0, self._last_vuv_conf = refine_pitch(
                        x, f0, self._last_vuv_conf, *guide
                    )
        elif f0_method == "fcpe":
            if "fcpe" not in self.f0_models:
                self.f0_models["fcpe"] = FCPE(
                    device=pitch_device,
                    sample_rate=self.sample_rate,
                    hop_size=self.window,
                )
            f0 = self.f0_models["fcpe"].get_f0(x, p_len, filter_radius=0.006)
        elif f0_method in ("swift", "swiftf0", "swift-f0"):
            if "swift" not in self.f0_models:
                self.f0_models["swift"] = SWIFT(
                    device=pitch_device,
                    sample_rate=self.sample_rate,
                    hop_size=self.window,
                )
            f0 = self.f0_models["swift"].get_f0(
                x,
                p_len=p_len,
                f0_min=self.f0_min,
                f0_max=self.f0_max,
                filter_radius=0.5,
            )
        elif f0_method in ("hspe", "hspe-fast", "hspe_fast"):
            key = "hspe-fast" if f0_method in ("hspe-fast", "hspe_fast") else "hspe"
            variant = "fast" if key == "hspe-fast" else "offline"
            if key not in self.f0_models:
                self.f0_models[key] = HSPE(
                    device=pitch_device,
                    variant=variant,
                    sample_rate=self.sample_rate,
                    hop_size=self.window,
                )
            hspe_model = self.f0_models[key]
            f0 = hspe_model.get_f0(
                x,
                p_len=p_len,
                f0_min=self.f0_min,
                f0_max=self.f0_max,
                filter_radius=0.5,
            )
            self._last_vuv_conf = getattr(hspe_model, "last_vuv_conf", None)

        # f0 adjustments
        if f0_autotune is True:
            f0 = self.autotune.autotune_f0(f0, f0_autotune_strength)
        if proposed_pitch is True:
            limit = 12
            # calculate median f0 of the audio
            valid_f0 = np.where(f0 > 0)[0]
            if len(valid_f0) < 2:
                # no valid f0 detected
                up_key = 0
            else:
                median_f0 = float(
                    np.median(np.interp(np.arange(len(f0)), valid_f0, f0[valid_f0]))
                )
                if median_f0 <= 0 or np.isnan(median_f0):
                    up_key = 0
                else:
                    # calculate proposed shift
                    up_key = max(
                        -limit,
                        min(
                            limit,
                            int(
                                np.round(
                                    12 * np.log2(proposed_pitch_threshold / median_f0)
                                )
                            ),
                        ),
                    )
            print("calculated pitch offset:", up_key)
            f0 *= pow(2, (pitch + up_key) / 12)
        else:
            f0 *= pow(2, pitch / 12)
        # quantizing f0 to 255 buckets to make coarse f0
        f0bak = f0.copy()
        f0_mel = 1127 * np.log(1 + f0 / 700)
        f0_mel[f0_mel > 0] = (f0_mel[f0_mel > 0] - self.f0_mel_min) * 254 / (
            self.f0_mel_max - self.f0_mel_min
        ) + 1
        f0_mel[f0_mel <= 1] = 1
        f0_mel[f0_mel > 255] = 255
        f0_coarse = np.rint(f0_mel).astype(int)

        return f0_coarse, f0bak

    def voice_conversion(
        self,
        model,
        net_g,
        sid,
        audio0,
        pitch,
        pitchf,
        index,
        big_npy,
        index_rate,
        version,
        protect,
        vuv_conf_in=None,
        audio_fullband=None,
        hsvc_controls=None,
        hsvc_state=None,
        embedded_index=None,
    ):
        """
        Performs voice conversion on a given audio segment.

        Args:
            model: The feature extractor model.
            net_g: The generative model for synthesizing speech.
            sid: Speaker ID for the target voice.
            audio0: The input audio segment.
            pitch: Quantized F0 contour for pitch guidance.
            pitchf: Original F0 contour for pitch guidance.
            index: FAISS index for speaker embedding retrieval.
            big_npy: Speaker embeddings stored in a NumPy array.
            index_rate: Blending rate for speaker embedding retrieval.
            version: Model version (Keep to support old models).
            protect: Protection level for preserving the original pitch.
            vuv_conf_in: Optional continuous 100 Hz voicing confidence tensor for HSVC.
            audio_fullband: Optional aligned audio segment at the HSVC model sample rate.
        """
        with torch.no_grad():
            pitch_guidance = pitch != None and pitchf != None
            # prepare source audio
            feats = torch.from_numpy(audio0).float()
            feats = feats.mean(-1) if feats.dim() == 2 else feats
            assert feats.dim() == 1, feats.dim()
            feats = feats.view(1, -1).to(self.device)
            # extract features
            feats = model(feats)["last_hidden_state"]
            feats = (
                model.final_proj(feats[0]).unsqueeze(0) if version == "v1" else feats
            )
            # make a copy for pitch guidance and protection
            feats0 = feats.clone() if pitch_guidance else None
            has_retrieval = bool(index) or (
                embedded_index is not None and index_rate > 0
            )
            if (
                index
            ):  # set by parent function, only true if index is available, loaded, and index rate > 0
                feats = self._retrieve_speaker_embeddings(
                    feats, index, big_npy, index_rate
                )
            elif embedded_index is not None and index_rate > 0:
                if self.is_hsvc:
                    # Avoid double-attenuating unvoiced frames when Applio's own protect slider runs below
                    f0_for_idx = None if (pitch_guidance and protect < 0.5) else pitchf
                    feats = embedded_index.retrieve_torch(
                        feats, index_rate, f0_100=f0_for_idx, adaptive=True
                    )
                else:
                    feats = embedded_index.retrieve_torch(feats, index_rate)
            # feature upsampling (HSVC uses linear interpolation to exact frame count to avoid 20ms staircase & chunk-seam truncation)
            is_hsvc = self.is_hsvc
            if is_hsvc:
                p_len = audio0.shape[0] // self.window
                if pitch_guidance:
                    p_len = min(p_len, pitchf.shape[1])
                feats = F.interpolate(
                    feats.permute(0, 2, 1),
                    size=p_len,
                    mode="linear",
                    align_corners=False,
                ).permute(0, 2, 1)
            else:
                feats = F.interpolate(feats.permute(0, 2, 1), scale_factor=2).permute(
                    0, 2, 1
                )
                # adjust the length if the audio is short
                p_len = min(audio0.shape[0] // self.window, feats.shape[1])
            if pitch_guidance:
                if is_hsvc:
                    feats0 = F.interpolate(
                        feats0.permute(0, 2, 1),
                        size=p_len,
                        mode="linear",
                        align_corners=False,
                    ).permute(0, 2, 1)
                else:
                    feats0 = F.interpolate(
                        feats0.permute(0, 2, 1), scale_factor=2
                    ).permute(0, 2, 1)
                pitch, pitchf = pitch[:, :p_len], pitchf[:, :p_len].float()
                # Pitch protection blending
                if protect < 0.5:
                    pitchff = pitchf.clone()
                    pitchff[pitchf > 0] = 1
                    pitchff[pitchf < 1] = protect
                    feats = feats * pitchff.unsqueeze(-1) + feats0 * (
                        1 - pitchff.unsqueeze(-1)
                    )
                    feats = feats.to(feats0.dtype)
            else:
                pitch, pitchf = None, None
            if is_hsvc:
                from hsvc.audio import (
                    clean_hsvc_controls,
                    compute_energy_100hz_torch,
                )

                if hsvc_controls is not None:
                    f0_in, vuv_conf, energy_db, hf_energy_db, voice_floor_db = (
                        hsvc_controls
                    )
                    f0_in = f0_in[:, :p_len].to(self.device)
                    vuv_conf = vuv_conf[:, :p_len].to(self.device)
                    energy_db = energy_db[:, :p_len].to(self.device)
                    hf_energy_db = hf_energy_db[:, :p_len].to(self.device)
                    voice_floor_db = voice_floor_db.to(self.device)
                else:
                    control_audio, control_sr = (
                        (audio_fullband, net_g.config.sample_rate)
                        if audio_fullband is not None
                        else (audio0, self.sample_rate)
                    )
                    control_tensor = (
                        torch.from_numpy(control_audio).float().to(self.device)
                    )
                    energy_db, hf_energy_db = compute_energy_100hz_torch(
                        control_tensor, control_sr, p_len
                    )
                    f0_in = (
                        pitchf[:, :p_len]
                        if pitchf is not None
                        else torch.zeros((1, p_len), device=self.device)
                    )
                    if vuv_conf_in is not None:
                        vuv_conf = vuv_conf_in[:, :p_len].float()
                        if vuv_conf.shape[1] < p_len:
                            vuv_conf = F.pad(
                                vuv_conf,
                                (0, p_len - vuv_conf.shape[1]),
                                mode="replicate",
                            )
                    else:
                        vuv_conf = (f0_in > 1.0).float()

                    f0_in, vuv_conf, energy_db, hf_energy_db, voice_floor_db = (
                        clean_hsvc_controls(f0_in, vuv_conf, energy_db, hf_energy_db)
                    )

                # Protect low-energy unvoiced pauses/noise from retrieval consonant hallucinations
                if has_retrieval and feats0 is not None:
                    unv_keep = torch.sigmoid((energy_db - (voice_floor_db + 6.0)) / 3.0)
                    keep_mask = torch.where(
                        f0_in > 1.0, torch.ones_like(unv_keep), unv_keep
                    ).unsqueeze(-1)
                    feats = (feats * keep_mask + feats0 * (1.0 - keep_mask)).to(
                        feats0.dtype
                    )

                extra_kwargs = {}
                if hsvc_state is not None:
                    hop_out = net_g.config.hop_in
                    n_samples_out = p_len * hop_out
                    if hsvc_state.get("init_turns") is not None:
                        extra_kwargs["init_turns"] = hsvc_state["init_turns"].to(
                            self.device
                        )
                    if hsvc_state.get("source_f0_sr") is not None:
                        extra_kwargs["source_f0_sr"] = hsvc_state["source_f0_sr"][
                            :, :n_samples_out
                        ].to(self.device)
                    if hsvc_state.get("source_noise") is not None:
                        extra_kwargs["source_noise"] = hsvc_state["source_noise"][
                            :, :n_samples_out
                        ].to(self.device)
                    if hsvc_state.get(
                        "broadband_noise_prob"
                    ) is not None and _supports_broadband_noise_prob(net_g):
                        extra_kwargs["broadband_noise_prob"] = hsvc_state[
                            "broadband_noise_prob"
                        ][:, :p_len].to(self.device)
                elif _supports_broadband_noise_prob(net_g):
                    import hsvc.audio as hsvc_audio

                    compute_bb = getattr(
                        hsvc_audio, "compute_broadband_noise_prob", None
                    )
                    if callable(compute_bb):
                        bb_wav, bb_sr = (
                            (audio_fullband, net_g.config.sample_rate)
                            if audio_fullband is not None
                            else (audio0, self.sample_rate)
                        )
                        bb_prob = compute_bb(
                            bb_wav,
                            bb_sr,
                            p_len,
                            vuv_conf[0, :p_len].detach().cpu().numpy(),
                            energy_db[0, :p_len].detach().cpu().numpy(),
                            causal=True,
                        )
                        extra_kwargs["broadband_noise_prob"] = (
                            torch.from_numpy(bb_prob).unsqueeze(0).to(self.device)
                        )

                audio1 = (
                    net_g(
                        feats[:, :p_len].float(),
                        f0_in.float(),
                        vuv_conf,
                        energy_db,
                        hf_energy_db,
                        sid,
                        **extra_kwargs,
                    )[0, 0]
                    .clamp(-1.0, 1.0)
                    .cpu()
                    .float()
                    .numpy()
                )
            else:
                p_len = torch.tensor([p_len], device=self.device).long()
                audio1 = (
                    (net_g.infer(feats.float(), p_len, pitch, pitchf, sid)[0][0, 0])
                    .data.cpu()
                    .float()
                    .numpy()
                )
            # clean up
            del feats, feats0, p_len
        return audio1

    def _retrieve_speaker_embeddings(self, feats, index, big_npy, index_rate):
        if not len(big_npy):
            return feats
        npy = feats[0].cpu().numpy()
        score, ix = index.search(npy, k=min(8, len(big_npy)))
        # A nonempty IVF index can still return no neighbors for a frame.
        # Ignore padded IDs and keep the original content on empty rows.
        valid = (ix >= 0) & (ix < len(big_npy)) & np.isfinite(score)
        weight = np.square(1.0 / np.maximum(np.where(valid, score, np.inf), 1e-6))
        total = weight.sum(axis=1, keepdims=True)
        weight /= np.where(total > 0, total, 1.0)
        retrieved = np.sum(big_npy[np.where(valid, ix, 0)] * weight[:, :, None], axis=1)
        np.copyto(retrieved, npy, where=total == 0)
        # FAISS scores/index data can promote this array to float64. Metal
        # rejects doubles during transfer, before operator fallback can run.
        if str(self.device).startswith("mps"):
            retrieved = retrieved.astype(np.float32)
        feats = (
            torch.from_numpy(retrieved).unsqueeze(0).to(self.device) * index_rate
            + (1 - index_rate) * feats
        )
        return feats

    def pipeline(
        self,
        model,
        net_g,
        sid,
        audio,
        pitch,
        f0_method,
        file_index,
        index_rate,
        pitch_guidance,
        volume_envelope,
        version,
        protect,
        f0_autotune,
        f0_autotune_strength,
        proposed_pitch,
        proposed_pitch_threshold,
        audio_fullband=None,
        hsvc_clarity=True,
        embedded_index=None,
    ):
        """
        The main pipeline function for performing voice conversion.

        Args:
            model: The feature extractor model.
            net_g: The generative model for synthesizing speech.
            sid: Speaker ID for the target voice.
            audio: The input audio signal.
            input_audio_path: Path to the input audio file.
            pitch: Key to adjust the pitch of the F0 contour.
            f0_method: Method to use for F0 estimation.
            file_index: Path to the FAISS index file for speaker embedding retrieval.
            index_rate: Blending rate for speaker embedding retrieval.
            pitch_guidance: Whether to use pitch guidance during voice conversion.
            tgt_sr: Target sampling rate for the output audio.
            resample_sr: Resampling rate for the output audio.
            version: Model version.
            protect: Protection level for preserving the original pitch.
            hop_length: Hop length for F0 estimation methods.
            f0_autotune: Whether to apply autotune to the F0 contour.
            audio_fullband: Optional source at the HSVC model sample rate for energy controls.
            hsvc_clarity: Preserve short changes in articulation on HSVC renders.
        """
        if file_index != "" and os.path.exists(file_index) and index_rate > 0:
            try:
                index = faiss.read_index(file_index)
                big_npy = index.reconstruct_n(0, index.ntotal)
            except Exception as error:
                print(f"An error occurred reading the FAISS index: {error}")
                index = big_npy = None
        else:
            index = big_npy = None
        active_embedded_index = (
            embedded_index if (index is None and index_rate > 0) else None
        )
        is_hsvc = self.is_hsvc
        audio = signal.filtfilt(bh, ah, audio)
        audio_pad = np.pad(audio, (self.window // 2, self.window // 2), mode="reflect")
        opt_ts = []
        if audio_pad.shape[0] > self.t_max:
            if is_hsvc:
                # A sum of signed samples can cancel on a loud vowel. Choose a quiet
                # region on the 10 ms grid, covering both sides of the crossfade.
                frame_count = len(audio) // self.window
                frames = audio[: frame_count * self.window].reshape(-1, self.window)
                seam_power = np.convolve(
                    np.mean(frames**2, axis=1), np.ones(5), mode="same"
                )
                query_frames = self.t_query // self.window
                center_frames = self.t_center // self.window
                for center in range(center_frames, frame_count, center_frames):
                    # The five-frame power estimate needs two real frames on
                    # either side. A split in the last frame also leaves too
                    # little audio for the 20 ms crossfade and adds 10 ms.
                    start = max(2, center - query_frames)
                    stop = min(frame_count - 2, center + query_frames)
                    if start >= stop:
                        continue
                    split = start + np.argmin(seam_power[start:stop])
                    opt_ts.append(int(split) * self.window)
            else:
                audio_sum = np.zeros_like(audio)
                for i in range(self.window):
                    audio_sum += audio_pad[i : i - self.window]
                for t in range(self.t_center, audio.shape[0], self.t_center):
                    opt_ts.append(
                        t
                        - self.t_query
                        + np.where(
                            np.abs(audio_sum[t - self.t_query : t + self.t_query])
                            == np.abs(
                                audio_sum[t - self.t_query : t + self.t_query]
                            ).min()
                        )[0][0]
                    )
        s = 0
        audio_opt = []
        t = None
        audio_pad = np.pad(audio, (self.t_pad, self.t_pad), mode="reflect")
        p_len = audio_pad.shape[0] // self.window
        sid = torch.tensor(sid, device=self.device).unsqueeze(0).long()
        vuv_conf_full = None
        if pitch_guidance:
            pitch, pitchf = self.get_f0(
                audio_pad,
                p_len,
                f0_method,
                pitch,
                f0_autotune,
                f0_autotune_strength,
                proposed_pitch,
                proposed_pitch_threshold,
            )
            pitch = pitch[:p_len]
            pitchf = pitchf[:p_len]
            pitch = torch.tensor(pitch, device=self.device).unsqueeze(0).long()
            pitchf = torch.tensor(
                pitchf, dtype=torch.float32, device=self.device
            ).unsqueeze(0)
            if self._last_vuv_conf is not None:
                vuv_arr = np.asarray(self._last_vuv_conf, dtype=np.float32)[:p_len]
                if len(vuv_arr) < p_len:
                    vuv_arr = np.pad(vuv_arr, (0, p_len - len(vuv_arr)), mode="edge")
                vuv_conf_full = torch.tensor(
                    vuv_arr, dtype=torch.float32, device=self.device
                ).unsqueeze(0)
        fullband_pad = None
        fullband_hop = 0
        if is_hsvc and audio_fullband is not None:
            fullband_hop = net_g.config.hop_in
            # Match the 16 kHz reflection and slice points on the shared 100 Hz grid.
            pad_samples = (self.t_pad // self.window) * fullband_hop
            sos = signal.butter(
                FILTER_ORDER,
                CUTOFF_FREQUENCY,
                btype="high",
                fs=net_g.config.sample_rate,
                output="sos",
            )
            fullband_pad = np.pad(
                signal.sosfiltfilt(sos, audio_fullband),
                (pad_samples, pad_samples),
                mode="reflect",
            )
        apply_clarity = hsvc_clarity and pitch_guidance and fullband_pad is not None
        if apply_clarity and getattr(index, "nprobe", None) == 1:
            # A single IVF cell often misses close matches for short sounds.
            # Widen only the default search on this in-memory index.
            index.nprobe = min(8, index.nlist)
        xfade = (
            min(self.t_pad_tgt // 2, int(0.02 * self.tgt_sr))
            if (is_hsvc and len(opt_ts) > 0)
            else 0
        )
        # For HSVC, compute energy controls and clean_hsvc_controls ONCE globally across the
        # full track (eliminating chunk-to-chunk loudness/floor steps) and carry coherent
        # harmonic phase + white-noise excitation across chunks on long audio.
        hsvc_full_controls = None
        hsvc_bb_prob_full = None
        hsvc_clean_f0_full = None
        hsvc_phase_turns = None
        hsvc_noise_buf = None
        hsvc_noise_start = 0
        hsvc_prev_start = 0
        hsvc_prev_f0_sr = None
        upsample_source_f0 = None
        if is_hsvc:
            import hsvc.audio as hsvc_audio
            from hsvc.audio import (
                clean_hsvc_controls,
                compute_energy_100hz_torch,
            )

            ctrl_wav, ctrl_sr = (
                (fullband_pad, net_g.config.sample_rate)
                if fullband_pad is not None
                else (audio_pad, self.sample_rate)
            )
            e_full, hf_full = compute_energy_100hz_torch(
                torch.from_numpy(ctrl_wav).float().to(self.device), ctrl_sr, p_len
            )
            f0_full = (
                pitchf[:, :p_len].float()
                if pitch_guidance
                else torch.zeros((1, p_len), device=self.device, dtype=torch.float32)
            )
            if vuv_conf_full is not None:
                vuv_full = vuv_conf_full[:, :p_len].float()
                if vuv_full.shape[1] < p_len:
                    vuv_full = F.pad(
                        vuv_full, (0, p_len - vuv_full.shape[1]), mode="replicate"
                    )
            else:
                vuv_full = (f0_full > 1.0).float()

            f0_c_full, vuv_c_full, e_c_full, hf_c_full, vf_full = clean_hsvc_controls(
                f0_full, vuv_full, e_full, hf_full
            )
            if apply_clarity:
                from backend.architectures.hsvc.articulation import (
                    support_voiced_onsets,
                )

                vuv_c_full = support_voiced_onsets(f0_c_full, vuv_c_full, e_c_full)
            hsvc_full_controls = (f0_c_full, vuv_c_full, e_c_full, hf_c_full, vf_full)
            if _supports_broadband_noise_prob(net_g):
                compute_bb = getattr(hsvc_audio, "compute_broadband_noise_prob", None)
                if callable(compute_bb):
                    bb_full = compute_bb(
                        ctrl_wav,
                        ctrl_sr,
                        p_len,
                        vuv_c_full[0, :p_len].detach().cpu().numpy(),
                        e_c_full[0, :p_len].detach().cpu().numpy(),
                        causal=True,
                    )
                    hsvc_bb_prob_full = (
                        torch.from_numpy(bb_full).unsqueeze(0).to(self.device)
                    )
            if len(opt_ts) > 0:
                from hsvc.source import clean_source_f0, upsample_source_f0

                hsvc_clean_f0_full = clean_source_f0(f0_c_full)
                hsvc_phase_turns = f0_c_full.new_zeros((1, 1), dtype=torch.float64)
                hsvc_noise_buf = f0_c_full.new_empty((1, 0), dtype=torch.float32)

        def _prepare_hsvc_chunk(start_frame: int, end_frame: int):
            nonlocal hsvc_phase_turns, hsvc_noise_buf, hsvc_noise_start, hsvc_prev_start, hsvc_prev_f0_sr
            if hsvc_full_controls is None:
                return None, None
            f0_cf, vuv_cf, e_cf, hf_cf, vf_cf = hsvc_full_controls
            ctrls = (
                f0_cf[:, start_frame:end_frame],
                vuv_cf[:, start_frame:end_frame],
                e_cf[:, start_frame:end_frame],
                hf_cf[:, start_frame:end_frame],
                vf_cf,
            )
            bb_slice = (
                hsvc_bb_prob_full[:, start_frame:end_frame]
                if hsvc_bb_prob_full is not None
                else None
            )
            if hsvc_clean_f0_full is None:
                return ctrls, (
                    {"broadband_noise_prob": bb_slice} if bb_slice is not None else None
                )
            hop_out = net_g.config.hop_in
            halo_s = max(0, start_frame - 1)
            halo_e = min(p_len, end_frame + 1)
            f0_halo = upsample_source_f0(hsvc_clean_f0_full[:, halo_s:halo_e], hop_out)
            off_s = (start_frame - halo_s) * hop_out
            win_samples = (end_frame - start_frame) * hop_out
            chunk_f0_sr = f0_halo[:, off_s : off_s + win_samples]

            if hsvc_prev_f0_sr is not None and start_frame > hsvc_prev_start:
                adv = (start_frame - hsvc_prev_start) * hop_out
                cycles = hsvc_prev_f0_sr[:, :adv].sum(
                    dim=1, keepdim=True, dtype=torch.float64
                )
                hsvc_phase_turns = (
                    hsvc_phase_turns + cycles / float(net_g.config.sample_rate)
                ).remainder(1.0)
            hsvc_prev_start = start_frame
            hsvc_prev_f0_sr = chunk_f0_sr

            drop = (start_frame - hsvc_noise_start) * hop_out
            if drop > 0:
                hsvc_noise_buf = hsvc_noise_buf[:, drop:]
                hsvc_noise_start = start_frame
            need = win_samples - hsvc_noise_buf.shape[-1]
            if need > 0:
                new_n = torch.randn(1, need, dtype=torch.float32, device=self.device)
                hsvc_noise_buf = torch.cat((hsvc_noise_buf, new_n), dim=-1)

            state = {
                "init_turns": hsvc_phase_turns,
                "source_f0_sr": chunk_f0_sr,
                "source_noise": hsvc_noise_buf[:, :win_samples],
            }
            if bb_slice is not None:
                state["broadband_noise_prob"] = bb_slice
            return ctrls, state

        for t in opt_ts:
            t = t // self.window * self.window
            chunk_fullband = None
            start_frame = s // self.window
            end_frame_pitch = (t + self.t_pad2) // self.window
            if fullband_pad is not None:
                end_frame = (t + self.t_pad2 + self.window) // self.window
                chunk_fullband = fullband_pad[
                    start_frame * fullband_hop : end_frame * fullband_hop
                ]
            chunk_ctrls, chunk_state = _prepare_hsvc_chunk(start_frame, end_frame_pitch)
            if pitch_guidance:
                chunk_wav = self.voice_conversion(
                    model,
                    net_g,
                    sid,
                    audio_pad[s : t + self.t_pad2 + self.window],
                    pitch[:, start_frame:end_frame_pitch],
                    pitchf[:, start_frame:end_frame_pitch],
                    index,
                    big_npy,
                    index_rate,
                    version,
                    protect,
                    vuv_conf_in=(
                        vuv_conf_full[:, start_frame:end_frame_pitch]
                        if vuv_conf_full is not None
                        else None
                    ),
                    audio_fullband=chunk_fullband,
                    hsvc_controls=chunk_ctrls,
                    hsvc_state=chunk_state,
                    embedded_index=active_embedded_index,
                )
            else:
                chunk_wav = self.voice_conversion(
                    model,
                    net_g,
                    sid,
                    audio_pad[s : t + self.t_pad2 + self.window],
                    None,
                    None,
                    index,
                    big_npy,
                    index_rate,
                    version,
                    protect,
                    audio_fullband=chunk_fullband,
                    hsvc_controls=chunk_ctrls,
                    hsvc_state=chunk_state,
                    embedded_index=active_embedded_index,
                )
            end_trim = self.t_pad_tgt - xfade
            audio_opt.append(chunk_wav[self.t_pad_tgt : len(chunk_wav) - end_trim])
            s = t
        tail_start_frame = t // self.window if t is not None else 0
        tail_fullband = (
            fullband_pad[tail_start_frame * fullband_hop :]
            if fullband_pad is not None
            else None
        )
        tail_ctrls, tail_state = _prepare_hsvc_chunk(tail_start_frame, p_len)
        if pitch_guidance:
            tail_wav = self.voice_conversion(
                model,
                net_g,
                sid,
                audio_pad[t:],
                pitch[:, tail_start_frame:] if t is not None else pitch,
                pitchf[:, tail_start_frame:] if t is not None else pitchf,
                index,
                big_npy,
                index_rate,
                version,
                protect,
                vuv_conf_in=(
                    (
                        vuv_conf_full[:, tail_start_frame:]
                        if t is not None
                        else vuv_conf_full
                    )
                    if vuv_conf_full is not None
                    else None
                ),
                audio_fullband=tail_fullband,
                hsvc_controls=tail_ctrls,
                hsvc_state=tail_state,
                embedded_index=active_embedded_index,
            )
        else:
            tail_wav = self.voice_conversion(
                model,
                net_g,
                sid,
                audio_pad[t:],
                None,
                None,
                index,
                big_npy,
                index_rate,
                version,
                protect,
                audio_fullband=tail_fullband,
                hsvc_controls=tail_ctrls,
                hsvc_state=tail_state,
                embedded_index=active_embedded_index,
            )
        audio_opt.append(tail_wav[self.t_pad_tgt : -self.t_pad_tgt])
        if xfade > 0 and len(audio_opt) > 1:
            w = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, xfade, dtype=np.float32)))
            merged = audio_opt[0].copy()
            for seg in audio_opt[1:]:
                n_ov = min(xfade, len(merged), len(seg))
                if n_ov > 0:
                    w_ov = (
                        w[:n_ov]
                        if n_ov == xfade
                        else 0.5
                        * (
                            1.0
                            - np.cos(np.linspace(0.0, np.pi, n_ov, dtype=np.float32))
                        )
                    )
                    merged[-n_ov:] = merged[-n_ov:] * (1.0 - w_ov) + seg[:n_ov] * w_ov
                    merged = np.concatenate([merged, seg[n_ov:]])
                else:
                    merged = np.concatenate([merged, seg])
            audio_opt = merged
        else:
            audio_opt = np.concatenate(audio_opt)
        if apply_clarity:
            from backend.architectures.hsvc.articulation import restore_articulation

            # Work on the joined file so local contrast is continuous at seams.
            pad_frames = self.t_pad // self.window
            audio_opt = restore_articulation(
                fullband_pad[pad_samples : pad_samples + len(audio_fullband)],
                audio_opt,
                self.tgt_sr,
                f0_c_full[0, pad_frames : p_len - pad_frames].cpu().numpy(),
                vuv_c_full[0, pad_frames : p_len - pad_frames].cpu().numpy(),
            )
        if volume_envelope != 1:
            audio_opt = AudioProcessor.change_rms(
                audio, self.sample_rate, audio_opt, self.tgt_sr, volume_envelope
            )
        audio_max = np.abs(audio_opt).max() / 0.99
        if audio_max > 1:
            audio_opt /= audio_max
        if pitch_guidance:
            del pitch, pitchf
        del sid
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return audio_opt

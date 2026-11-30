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

from backend.lib.predictors.f0 import CREPE, FCPE, RMVPE, SWIFT

import logging

logging.getLogger("faiss").setLevel(logging.WARNING)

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

    def __init__(self, tgt_sr, config):
        """
        Initializes the Pipeline class with target sampling rate and configuration parameters.

        Args:
            tgt_sr: The target sampling rate for the output audio.
            config: A configuration object containing various parameters for the pipeline.
        """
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
        elif f0_method == "rmvpe":
            if "rmvpe" not in self.f0_models:
                self.f0_models["rmvpe"] = RMVPE(
                    device=pitch_device,
                    sample_rate=self.sample_rate,
                    hop_size=self.window,
                )
            f0 = self.f0_models["rmvpe"].get_f0(x, filter_radius=0.03)
            self._last_vuv_conf = getattr(self.f0_models["rmvpe"], "last_vuv_conf", None)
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
            if (
                index
            ):  # set by parent function, only true if index is available, loaded, and index rate > 0
                feats = self._retrieve_speaker_embeddings(
                    feats, index, big_npy, index_rate
                )
            # feature upsampling (HSVC uses linear interpolation to exact frame count to avoid 20ms staircase & chunk-seam truncation)
            from backend.architectures.hsvc import HSVCGenerator

            is_hsvc = isinstance(net_g, HSVCGenerator)
            if is_hsvc:
                p_len = audio0.shape[0] // self.window
                if pitch_guidance:
                    p_len = min(p_len, pitchf.shape[1])
                feats = F.interpolate(
                    feats.permute(0, 2, 1), size=p_len, mode="linear", align_corners=False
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
                        feats0.permute(0, 2, 1), size=p_len, mode="linear", align_corners=False
                    ).permute(0, 2, 1)
                else:
                    feats0 = F.interpolate(feats0.permute(0, 2, 1), scale_factor=2).permute(
                        0, 2, 1
                    )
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
                from backend.architectures.hsvc.pipeline import (
                    clean_hsvc_controls,
                    compute_energy_100hz_torch,
                )

                control_audio, control_sr = (
                    (audio_fullband, net_g.config.sample_rate)
                    if audio_fullband is not None
                    else (audio0, self.sample_rate)
                )
                control_tensor = torch.from_numpy(control_audio).float().to(self.device)
                energy_db, hf_energy_db = compute_energy_100hz_torch(
                    control_tensor, control_sr, p_len
                )
                f0_in = pitchf[:, :p_len] if pitchf is not None else torch.zeros((1, p_len), device=self.device)
                if vuv_conf_in is not None:
                    vuv_conf = vuv_conf_in[:, :p_len].float()
                    if vuv_conf.shape[1] < p_len:
                        vuv_conf = F.pad(vuv_conf, (0, p_len - vuv_conf.shape[1]), mode="replicate")
                else:
                    vuv_conf = (f0_in > 1.0).float()

                f0_in, vuv_conf, energy_db, hf_energy_db, voice_floor_db = clean_hsvc_controls(
                    f0_in, vuv_conf, energy_db, hf_energy_db
                )

                # Protect low-energy unvoiced pauses/noise from FAISS consonant hallucinations
                if index and feats0 is not None:
                    unv_keep = torch.sigmoid((energy_db - (voice_floor_db + 6.0)) / 3.0)
                    keep_mask = torch.where(f0_in > 1.0, torch.ones_like(unv_keep), unv_keep).unsqueeze(-1)
                    feats = (feats * keep_mask + feats0 * (1.0 - keep_mask)).to(feats0.dtype)

                audio1 = (
                    net_g(feats[:, :p_len].float(), f0_in.float(), vuv_conf, energy_db, hf_energy_db, sid)[0, 0]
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
        npy = feats[0].cpu().numpy()
        score, ix = index.search(npy, k=8)
        weight = np.square(1.0 / np.maximum(score, 1e-6))
        weight /= weight.sum(axis=1, keepdims=True)
        npy = np.sum(big_npy[ix] * np.expand_dims(weight, axis=2), axis=1)
        # FAISS scores/index data can promote this array to float64. Metal
        # rejects doubles during transfer, before operator fallback can run.
        if str(self.device).startswith("mps"):
            npy = npy.astype(np.float32)
        feats = (
            torch.from_numpy(npy).unsqueeze(0).to(self.device) * index_rate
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
        from backend.architectures.hsvc import HSVCGenerator

        is_hsvc = isinstance(net_g, HSVCGenerator)
        audio = signal.filtfilt(bh, ah, audio)
        audio_pad = np.pad(audio, (self.window // 2, self.window // 2), mode="reflect")
        opt_ts = []
        if audio_pad.shape[0] > self.t_max:
            if is_hsvc:
                # A sum of signed samples can cancel on a loud vowel. Choose a quiet
                # region on the 10 ms grid, covering both sides of the crossfade.
                frame_count = len(audio) // self.window
                frames = audio[: frame_count * self.window].reshape(-1, self.window)
                seam_power = np.convolve(np.mean(frames**2, axis=1), np.ones(5), mode="same")
                query_frames = self.t_query // self.window
                center_frames = self.t_center // self.window
                for center in range(center_frames, frame_count, center_frames):
                    start = center - query_frames
                    stop = center + query_frames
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
                            == np.abs(audio_sum[t - self.t_query : t + self.t_query]).min()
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
        xfade = min(self.t_pad_tgt // 2, int(0.02 * self.tgt_sr)) if (is_hsvc and len(opt_ts) > 0) else 0
        for t in opt_ts:
            t = t // self.window * self.window
            chunk_fullband = None
            if fullband_pad is not None:
                start_frame = s // self.window
                end_frame = (t + self.t_pad2 + self.window) // self.window
                chunk_fullband = fullband_pad[
                    start_frame * fullband_hop : end_frame * fullband_hop
                ]
            if pitch_guidance:
                chunk_wav = self.voice_conversion(
                    model,
                    net_g,
                    sid,
                    audio_pad[s : t + self.t_pad2 + self.window],
                    pitch[:, s // self.window : (t + self.t_pad2) // self.window],
                    pitchf[:, s // self.window : (t + self.t_pad2) // self.window],
                    index,
                    big_npy,
                    index_rate,
                    version,
                    protect,
                    vuv_conf_in=(
                        vuv_conf_full[:, s // self.window : (t + self.t_pad2) // self.window]
                        if vuv_conf_full is not None
                        else None
                    ),
                    audio_fullband=chunk_fullband,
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
                )
            end_trim = self.t_pad_tgt - xfade
            audio_opt.append(chunk_wav[self.t_pad_tgt : len(chunk_wav) - end_trim])
            s = t
        tail_fullband = (
            fullband_pad[(s // self.window) * fullband_hop :]
            if fullband_pad is not None
            else None
        )
        if pitch_guidance:
            tail_wav = self.voice_conversion(
                model,
                net_g,
                sid,
                audio_pad[t:],
                pitch[:, t // self.window :] if t is not None else pitch,
                pitchf[:, t // self.window :] if t is not None else pitchf,
                index,
                big_npy,
                index_rate,
                version,
                protect,
                vuv_conf_in=(
                    (vuv_conf_full[:, t // self.window :] if t is not None else vuv_conf_full)
                    if vuv_conf_full is not None
                    else None
                ),
                audio_fullband=tail_fullband,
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
            )
        audio_opt.append(tail_wav[self.t_pad_tgt : -self.t_pad_tgt])
        if xfade > 0 and len(audio_opt) > 1:
            w = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, xfade, dtype=np.float32)))
            merged = audio_opt[0].copy()
            for seg in audio_opt[1:]:
                n_ov = min(xfade, len(merged), len(seg))
                if n_ov > 0:
                    w_ov = w[:n_ov] if n_ov == xfade else 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, n_ov, dtype=np.float32)))
                    merged[-n_ov:] = merged[-n_ov:] * (1.0 - w_ov) + seg[:n_ov] * w_ov
                    merged = np.concatenate([merged, seg[n_ov:]])
                else:
                    merged = np.concatenate([merged, seg])
            audio_opt = merged
        else:
            audio_opt = np.concatenate(audio_opt)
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

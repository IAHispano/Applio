import os
import sys

if sys.platform == "darwin":
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
import time
import torch
import torch.nn.functional as F
import torchaudio.transforms as tat
import numpy as np

now_dir = os.getcwd()
sys.path.append(now_dir)

from backend.realtime.utils.torch import circular_write
from backend.lib.user_config import resolve_logs_path
from backend.realtime.utils.vad import VADProcessor
from backend.realtime.pipeline import create_pipeline, CudaGraphCaptureError

SAMPLE_RATE = 16000
AUDIO_SAMPLE_RATE = 48000


def phase_vocoder(a, b, fade_out, fade_in):
    """
    Performs a phase vocoder crossfade between two audio segments.

    This function blends segment `a` and segment `b` by aligning their phases
    in the frequency domain to prevent phase cancellation during the transition,
    while applying the provided fade-out and fade-in windows.

    Args:
        a (torch.Tensor): The first audio segment.
        b (torch.Tensor): The second audio segment.
        fade_out (torch.Tensor): The fade-out window applied to segment `a`.
        fade_in (torch.Tensor): The fade-in window applied to segment `b`.

    Returns:
        torch.Tensor: The crossfaded audio segment.
    """
    if a.device.type == "mps":
        return phase_vocoder(a.cpu(), b.cpu(), fade_out.cpu(), fade_in.cpu()).to(
            a.device
        )

    # Compute the analysis window as the geometric mean of fade curves
    window = (fade_out * fade_in).sqrt()
    # Transform both windowed segments to the frequency domain (Real FFT)
    fa = torch.fft.rfft(a * window)
    fb = torch.fft.rfft(b * window)
    # Calculate the combined magnitude spectrum
    absab = fa.abs() + fb.abs()
    n = a.shape[0]

    # Compensate for the energy of negative frequencies (except DC and Nyquist components)
    if n % 2 == 0:
        absab[1:-1] *= 2
    else:
        absab[1:] *= 2

    # Extract initial phase and calculate the raw phase difference
    phia = fa.angle()
    deltaphase = fb.angle() - phia

    # Reconstruct the signal using a combination of time-domain crossfade
    # and phase-aligned sinusoidal synthesis (Phase Vocoder)
    return (
        a * (fade_out**2)
        + b * (fade_in**2)
        + (
            absab
            * (
                (
                    # Base frequency grid for each bin
                    2
                    * torch.pi
                    * torch.arange(n // 2 + 1, device=a.device, dtype=a.dtype)
                    +
                    # Phase unwrapping (wrapping delta phase to the [-pi, pi] range)
                    (
                        deltaphase
                        - 2 * torch.pi * (deltaphase / 2 / torch.pi + 0.5).floor()
                    )
                )
                * (torch.arange(n, device=a.device, dtype=a.dtype).unsqueeze(-1) / n)
                + phia  # Continuous phase evolution over time
            ).cos()
        ).sum(-1)
        * window
        / n  # Sum the sinusoidal components (IFFT equivalent) and normalize
    )


class Realtime:
    def __init__(
        self,
        model_path: str = None,
        index_path: str = None,
        f0_method: str = "rmvpe",
        embedder_model: str = None,
        embedder_model_custom: str = None,
        silent_threshold: int = 0,
        vad_enabled: bool = False,
        vad_sensitivity: int = 1,
        vad_frame_ms: int = 30,
        sid: int = 0,
        formant_shifting: bool = False,
        formant_qfrency: float = 1.0,
        formant_timbre: float = 1.0,
        **kwargs,
        # device: str = "cuda",
    ):
        self.sample_rate = SAMPLE_RATE
        self.convert_buffer = None
        self.pitch_buffer = None
        self.pitchf_buffer = None
        self.vuv_buffer = None
        self.audio_48k_buffer = None
        self.return_length = 0
        self.skip_head = 0
        self.silence_front = 0
        # Convert dB to RMS
        self.input_sensitivity = 10 ** (silent_threshold / 20)
        self.window_size = self.sample_rate // 100
        self.kwargs = None
        model_path = resolve_logs_path(model_path)
        index_path = resolve_logs_path(index_path)
        self.model_path = model_path
        self.index_path = index_path
        self.embedder_model = embedder_model
        self.embedder_model_custom = embedder_model_custom

        self.vad = (
            VADProcessor(
                sensitivity_mode=vad_sensitivity,
                sample_rate=self.sample_rate,
                frame_duration_ms=vad_frame_ms,
            )
            if vad_enabled
            else None
        )
        # Formant shifting (same STFT method as offline inference).
        self.formant_shifting = bool(formant_shifting)
        self.formant_qfrency = float(formant_qfrency)
        self.formant_timbre = float(formant_timbre)
        self._formant_shifter = None
        self.kwargs = None
        # Create conversion pipelines
        self.pipeline = create_pipeline(
            model_path,
            index_path,
            f0_method,
            embedder_model,
            embedder_model_custom,
            # device,
            sid,
            device=kwargs.get("device"),
            hsvc_ref_audio=kwargs.get("hsvc_ref_audio"),
            hsvc_ref_encoder=kwargs.get("hsvc_ref_encoder"),
        )
        self.device = self.pipeline.device
        self.dtype = self.pipeline.dtype
        self._is_hsvc = getattr(self.pipeline.vc, "architecture", "rvc") == "hsvc"
        # Clean-audio noise reduction was removed (Voice Focus covers input
        # denoising, and TorchGate is too demanding for realtime).
        self.reduced_noise = None
        # Resampling of inputs and outputs.
        self.resample_in = tat.Resample(
            orig_freq=AUDIO_SAMPLE_RATE, new_freq=self.sample_rate, dtype=torch.float32
        ).to(self.device)
        self.resample_out = tat.Resample(
            orig_freq=self.pipeline.tgt_sr,
            new_freq=AUDIO_SAMPLE_RATE,
            dtype=torch.float32,
        ).to(self.device)

    def realloc(
        self,
        block_frame: int,
        extra_frame: int,
        crossfade_frame: int,
        sola_search_frame: int,
    ):
        # Calculate frame sizes based on DEVICE sample rate (f.e., 48000Hz) and convert to 16000Hz
        block_frame_16k = int(block_frame / AUDIO_SAMPLE_RATE * self.sample_rate)
        crossfade_frame_16k = int(
            crossfade_frame / AUDIO_SAMPLE_RATE * self.sample_rate
        )
        sola_search_frame_16k = int(
            sola_search_frame / AUDIO_SAMPLE_RATE * self.sample_rate
        )
        extra_frame_16k = int(extra_frame / AUDIO_SAMPLE_RATE * self.sample_rate)

        convert_size_16k = (
            block_frame_16k
            + sola_search_frame_16k
            + extra_frame_16k
            + crossfade_frame_16k
        )
        if (
            modulo := convert_size_16k % self.window_size
        ) != 0:  # Compensate for truncation due to hop size in model output.
            convert_size_16k = convert_size_16k + (self.window_size - modulo)
        self.convert_feature_size_16k = convert_size_16k // self.window_size
        self._formant_shifter = None

        self.block_frame_16k = block_frame_16k
        self.skip_head = extra_frame_16k // self.window_size
        self.return_length = self.convert_feature_size_16k - self.skip_head
        self.silence_front = (
            extra_frame_16k - (self.window_size * 5) if self.silence_front else 0
        )
        # Extra context is zero-padded history, not an output delay. Converting
        # the current block immediately avoids seconds of forced startup silence.
        self.warmup_blocks = 0
        # Audio buffer to measure volume between chunks
        audio_buffer_size = block_frame_16k + crossfade_frame_16k
        self.audio_buffer = torch.zeros(
            audio_buffer_size, dtype=self.dtype, device=self.device
        )
        # Audio buffer for conversion without silence
        self.convert_buffer = torch.zeros(
            convert_size_16k, dtype=self.dtype, device=self.device
        )
        # Additional +1 is to compensate for pitch extraction algorithm
        # that can output additional feature.
        self.pitch_buffer = torch.zeros(
            self.convert_feature_size_16k + 1, dtype=torch.int64, device=self.device
        )
        self.pitchf_buffer = torch.zeros(
            self.convert_feature_size_16k + 1, dtype=self.dtype, device=self.device
        )
        self.vuv_buffer = torch.zeros(
            self.convert_feature_size_16k + 1, dtype=self.dtype, device=self.device
        )
        self.audio_48k_buffer = torch.zeros(
            convert_size_16k * (AUDIO_SAMPLE_RATE // self.sample_rate),
            dtype=torch.float32,
            device=self.device,
        )
        if hasattr(self.pipeline, "reset_hsvc_state"):
            self.pipeline.reset_hsvc_state()

    def _apply_formant_shift(self, audio_16k):
        """Process formants with continuous analysis and overlap-add state."""
        if (
            not self.formant_shifting
            or self.formant_timbre == 1.0
            or self.formant_qfrency == 0.0
        ):
            self._formant_shifter = None
            return audio_16k
        try:
            from backend.lib.tools.formant import FormantShifter

            if self._formant_shifter is None:
                self._formant_shifter = FormantShifter(self.sample_rate)
            audio_np = audio_16k.detach().to("cpu").float().numpy()
            shifted = self._formant_shifter.process(
                audio_np,
                quefrency=self.formant_qfrency,
                timbre=self.formant_timbre,
            )
            if shifted is audio_np:
                return audio_16k
            return torch.as_tensor(
                shifted, dtype=audio_16k.dtype, device=audio_16k.device
            )
        except Exception as error:
            self._formant_shifter = None
            print(f"Formant shifting failed, bypassing: {error}")
            return audio_16k

    def inference(
        self,
        audio_input: np.ndarray,
        f0_up_key: int = 0,
        index_rate: float = 0.5,
        protect: float = 0.5,
        volume_envelope: float = 1,
        f0_autotune: bool = False,
        f0_autotune_strength: float = 1,
        proposed_pitch: bool = False,
        proposed_pitch_threshold: float = 155.0,
    ):
        if self.pipeline is None:
            raise RuntimeError("Pipeline is not initialized.")

        if index_rate <= 0:
            self.pipeline.prepare_index(index_rate)

        # Input audio is always float32
        audio_input_48k = torch.as_tensor(
            audio_input, dtype=torch.float32, device=self.device
        )
        if self.audio_48k_buffer is not None:
            circular_write(audio_input_48k, self.audio_48k_buffer)
        audio_input_16k = self.resample_in(audio_input_48k).to(self.dtype)
        audio_input_16k = self._apply_formant_shift(audio_input_16k)
        circular_write(audio_input_16k, self.audio_buffer)

        vol_t = torch.sqrt(torch.square(audio_input_16k).mean())
        vol = max(vol_t.item(), 0)

        # Post-processing (pedalboard) and clean-audio noise reduction were
        # removed; Voice Focus handles input denoising.
        board = None
        reduced_noise = None

        # Advance context even while gated; stale speech must not be replayed.
        circular_write(audio_input_16k, self.convert_buffer)
        is_silence = (
            (
                not self.vad.is_speech(audio_input_16k.cpu().numpy().copy())
                or vol < self.input_sensitivity
            )
            if self.vad is not None
            else vol < self.input_sensitivity
        )

        if is_silence:
            # The caller emits a silent block. Avoid running the embedder,
            # predictor and decoder for an output which would be discarded.
            self.convert_buffer.zero_()
            if self.audio_48k_buffer is not None:
                self.audio_48k_buffer.zero_()
            self.pitch_buffer.zero_()
            self.pitchf_buffer.zero_()
            if self.vuv_buffer is not None:
                self.vuv_buffer.zero_()
            if hasattr(self.pipeline, "reset_hsvc_state"):
                self.pipeline.reset_hsvc_state()
            return audio_input_16k.new_zeros(audio_input.shape[0]), vol, True

        extra_vc_kwargs = (
            {"vuv_buffer": self.vuv_buffer, "audio_48k": self.audio_48k_buffer}
            if getattr(self, "_is_hsvc", False)
            else {}
        )
        audio_model = self.pipeline.voice_conversion(
            self.convert_buffer,
            self.pitch_buffer,
            self.pitchf_buffer,
            f0_up_key,
            index_rate,
            self.convert_feature_size_16k,
            self.silence_front,
            self.skip_head,
            self.return_length,
            protect,
            volume_envelope,
            f0_autotune,
            f0_autotune_strength,
            proposed_pitch,
            proposed_pitch_threshold,
            reduced_noise,
            block_size_16k=self.block_frame_16k,
            **extra_vc_kwargs,
        )

        # RMS matching is already controlled by volume_envelope in the pipeline.
        # Multiplying by input RMS again causes pumping and double attenuation.
        audio_out: torch.Tensor = self.resample_out(audio_model)
        if is_silence:
            audio_out.zero_()
        return audio_out, vol, is_silence

    def __del__(self):
        if hasattr(self, "pipeline"):
            del self.pipeline


class VoiceChanger:
    def __init__(
        self,
        block_frame: int,
        cross_fade_overlap_size: float,
        extra_convert_size: float,
        model_path: str = None,
        index_path: str = None,
        f0_method: str = "rmvpe",
        embedder_model: str = None,
        embedder_model_custom: str = None,
        silent_threshold: int = 0,
        vad_enabled: bool = False,
        vad_sensitivity: int = 1,
        vad_frame_ms: int = 30,
        sid: int = 0,
        formant_shifting: bool = False,
        formant_qfrency: float = 1.0,
        formant_timbre: float = 1.0,
        record_audio: bool = False,
        record_audio_path: str = None,
        export_format: str = "WAV",
        **kwargs,
        # device: str = "cuda",
    ):
        self.soundfile = None
        self.record_audio = record_audio
        self.record_audio_path = record_audio_path
        self.export_format = export_format
        self.block_frame = block_frame
        self.crossfade_frame = int(cross_fade_overlap_size * AUDIO_SAMPLE_RATE)
        self.extra_frame = int(extra_convert_size * AUDIO_SAMPLE_RATE)
        self.sola_search_frame = AUDIO_SAMPLE_RATE // 100
        self.sola_buffer = None
        self.vc_model = Realtime(
            model_path,
            index_path,
            f0_method,
            embedder_model,
            embedder_model_custom,
            silent_threshold,
            vad_enabled,
            vad_sensitivity,
            vad_frame_ms,
            sid,
            formant_shifting,
            formant_qfrency,
            formant_timbre,
            **kwargs,
            # device
        )
        self.device = self.vc_model.device
        print(f"Realtime computation device: {self.device} (FP32).", flush=True)
        self.vc_model.realloc(
            self.block_frame,
            self.extra_frame,
            self.crossfade_frame,
            self.sola_search_frame,
        )
        self.generate_strength()
        self.setup_soundfile_record()

    def generate_strength(self):
        self.fade_in_window: torch.Tensor = (
            torch.sin(
                0.5
                * np.pi
                * torch.linspace(
                    0.0,
                    1.0,
                    steps=self.crossfade_frame,
                    device=self.device,
                    dtype=torch.float32,
                )
            )
            ** 2
        )

        self.fade_out_window: torch.Tensor = 1 - self.fade_in_window
        self.sola_denominator_kernel = torch.ones(
            1, 1, self.crossfade_frame, device=self.device, dtype=torch.float32
        )
        # The size will change from the previous result, so the record will be deleted.
        self.sola_buffer = torch.zeros(
            self.crossfade_frame, device=self.device, dtype=torch.float32
        )
        self._sola_graph_cache = None
        self._tail_remaining = 0

    def _phase_aligned_output(self, audio, block_size):
        """SOLA and phase crossfade with the alignment offset kept on-device."""
        needed = block_size + self.crossfade_frame
        padded = F.pad(
            audio, (0, max(0, needed + self.sola_search_frame - audio.shape[0]))
        )
        conv_input = padded[
            None, None, : self.crossfade_frame + self.sola_search_frame
        ].float()
        numerator = F.conv1d(conv_input, self.sola_buffer[None, None, :])
        denominator = torch.sqrt(
            F.conv1d(conv_input**2, self.sola_denominator_kernel) + 1e-8
        )
        offset = torch.argmax(numerator[0, 0] / denominator[0, 0])
        positions = torch.arange(needed, device=audio.device) + offset
        aligned = padded.index_select(0, positions)
        aligned[: self.crossfade_frame] = phase_vocoder(
            self.sola_buffer,
            aligned[: self.crossfade_frame],
            self.fade_out_window,
            self.fade_in_window,
        )
        self.sola_buffer.copy_(aligned[block_size:needed])
        return aligned[:block_size]

    def _graph_phase_output(self, audio, block_size):
        # Model inference is already captured. Capture the remaining GPU output
        # operations separately, without a host-side alignment-offset read.
        key = (tuple(audio.shape), audio.dtype, audio.device, block_size)
        cache = self._sola_graph_cache
        if cache is None or cache[0] != key:
            self._sola_graph_cache = None
            static_audio = torch.empty_like(audio)
            static_audio.copy_(audio)
            saved = self.sola_buffer.clone()
            original_stream = torch.cuda.current_stream(self.device)
            failed = False
            try:
                for _ in range(3):
                    self._phase_aligned_output(static_audio, block_size)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    output = self._phase_aligned_output(static_audio, block_size)
                cache = (key, static_audio, graph, output)
                self._sola_graph_cache = cache
            except (RuntimeError, torch.OutOfMemoryError) as error:
                failed = True
                self.vc_model.pipeline._graph_failed = True
                raise CudaGraphCaptureError(
                    "CUDA output graph capture failed; restart with eager inference"
                ) from error
            finally:
                torch.cuda.set_stream(original_stream)
                if not failed:
                    self.sola_buffer.copy_(saved)
        cache[1].copy_(audio)
        cache[2].replay()
        return cache[3]

    def setup_soundfile_record(self):
        import soundfile as sf

        self.soundfile = (
            sf.SoundFile(
                self.record_audio_path,
                mode="w",
                samplerate=AUDIO_SAMPLE_RATE,
                channels=1,
                format=self.export_format.lower(),
            )
            if self.record_audio
            else None
        )

    def process_audio(
        self,
        audio_input: np.ndarray,
        f0_up_key: int = 0,
        index_rate: float = 0.5,
        protect: float = 0.5,
        volume_envelope: float = 1,
        f0_autotune: bool = False,
        f0_autotune_strength: float = 1,
        proposed_pitch: bool = False,
        proposed_pitch_threshold: float = 155.0,
        use_phase_vocoder: bool = True,
    ):
        block_size = audio_input.shape[0]

        audio, vol, is_silence = self.vc_model.inference(
            audio_input,
            f0_up_key,
            index_rate,
            protect,
            volume_envelope,
            f0_autotune,
            f0_autotune_strength,
            proposed_pitch,
            proposed_pitch_threshold,
        )

        if is_silence:
            silence_output = np.zeros(block_size, dtype=np.float32)
            # Finish already generated audio instead of cutting it at the
            # microphone gate. A finite fade drains the overlap exactly once.
            remaining = getattr(self, "_tail_remaining", 0)
            if remaining:
                count = min(block_size, remaining)
                start = self.crossfade_frame - remaining
                tail = (
                    self.sola_buffer[start : start + count]
                    * self.fade_out_window[start : start + count]
                )
                silence_output[:count] = tail.detach().cpu().numpy()
                self._tail_remaining = remaining - count
            if not getattr(self, "_tail_remaining", 0):
                self.sola_buffer.zero_()
            if self.record_audio and self.soundfile is not None:
                self.soundfile.write(silence_output)
            return silence_output, vol

        # A new utterance must not replay overlap already drained by the gate.
        remaining = getattr(self, "_tail_remaining", 0)
        if 0 < remaining < self.crossfade_frame:
            self.sola_buffer.zero_()

        if (
            use_phase_vocoder
            and getattr(self.vc_model.pipeline, "_graph_cache", None) is not None
        ):
            self._tail_remaining = self.crossfade_frame
            audio_output = (
                self._graph_phase_output(audio, block_size).detach().cpu().numpy()
            )
            if self.record_audio and self.soundfile is not None:
                self.soundfile.write(audio_output)
            return audio_output, vol

        # HSVC maintains exact harmonic phase and white-noise continuity across consecutive
        # blocks, so when block length aligns with the 10 ms frame clock, consecutive windows
        # are already sample-locked and phase-locked. Bypassing SOLA time-shifting and
        # phase-vocoder FFT smearing eliminates block-boundary dips and metallic phasing.
        is_hsvc_phase_locked = (
            getattr(self.vc_model, "_is_hsvc", False)
            and self.vc_model.block_frame_16k % self.vc_model.window_size == 0
        )
        if is_hsvc_phase_locked:
            if self.sola_buffer.any():
                audio[: self.crossfade_frame] = (
                    self.sola_buffer * self.fade_out_window
                    + audio[: self.crossfade_frame] * self.fade_in_window
                )
        else:
            conv_input = audio[
                None, None, : self.crossfade_frame + self.sola_search_frame
            ].float()
            cor_nom = F.conv1d(conv_input, self.sola_buffer[None, None, :])
            cor_den = torch.sqrt(
                F.conv1d(conv_input**2, self.sola_denominator_kernel) + 1e-8
            )
            sola_offset = torch.argmax(cor_nom[0, 0] / cor_den[0, 0])

            audio = audio[sola_offset:]

            if use_phase_vocoder:
                audio[: self.crossfade_frame] = phase_vocoder(
                    self.sola_buffer,
                    audio[: self.crossfade_frame],
                    self.fade_out_window,
                    self.fade_in_window,
                )
            else:
                # Only the time-domain crossfade needs this host-side decision.
                is_onset = not self.sola_buffer.any()
                if is_onset:
                    # Find voice onset position and apply sin² fade-in, zeroing audio before onset.
                    hop = 160  # ~3.3 ms at 48 kHz
                    n_hops = block_size // hop
                    if n_hops >= 1:
                        hop_energy = (
                            audio[: n_hops * hop]
                            .reshape(n_hops, hop)
                            .abs()
                            .max(dim=1)
                            .values
                        )
                        peak = hop_energy.max().item()
                        onset_sample = 0
                        if peak > 1e-4:
                            above = (hop_energy > 0.1 * peak).nonzero(as_tuple=False)
                            if len(above) > 0:
                                onset_sample = int(above[0].item()) * hop
                    else:
                        onset_sample = 0
                    audio[:onset_sample] = 0.0
                    # Apply sin² fade-in over crossfade_frame duration from onset.
                    fade_len = min(block_size - onset_sample, self.crossfade_frame)
                    if fade_len > 0:
                        audio[
                            onset_sample : onset_sample + fade_len
                        ] *= self.fade_in_window[:fade_len]
                else:
                    audio[: self.crossfade_frame] *= self.fade_in_window
                    audio[: self.crossfade_frame] += (
                        self.sola_buffer * self.fade_out_window
                    )

        # Pad if audio is shorter than block_size + crossfade_frame.
        _need = block_size + self.crossfade_frame
        if audio.shape[0] < _need:
            pad = torch.zeros(
                _need - audio.shape[0], device=audio.device, dtype=audio.dtype
            )
            audio = torch.cat([audio, pad])
        self.sola_buffer[:] = audio[block_size : block_size + self.crossfade_frame]
        self._tail_remaining = self.crossfade_frame
        audio_output = audio[:block_size].detach().cpu().numpy()

        if self.record_audio and self.soundfile is not None:
            self.soundfile.write(audio_output)

        return audio_output, vol

    def warmup(self, **kwargs):
        # Silence gating normally bypasses output resampling and SOLA. Warm
        # those kernels too, so the first spoken block has no cold-start stall.
        model = self.vc_model
        vad, threshold = model.vad, model.input_sensitivity
        model.vad, model.input_sensitivity = None, -1
        completed = False
        try:
            timings = []
            for _ in range(5):
                _, _, perf = self.on_request(
                    np.zeros(self.block_frame, dtype=np.float32), **kwargs
                )
                timings.append(perf[1])
            completed = True
            return max(timings[-3:])
        finally:
            model.vad, model.input_sensitivity = vad, threshold
            if completed:
                model._formant_shifter = None
                for buffer in (
                    model.audio_buffer,
                    model.convert_buffer,
                    model.pitch_buffer,
                    model.pitchf_buffer,
                    model.vuv_buffer,
                    model.audio_48k_buffer,
                    self.sola_buffer,
                ):
                    if buffer is not None:
                        buffer.zero_()
                if hasattr(model.pipeline, "reset_hsvc_state"):
                    model.pipeline.reset_hsvc_state()

    @torch.no_grad()
    def on_request(
        self,
        audio_input: np.ndarray,
        f0_up_key: int = 0,
        index_rate: float = 0.5,
        protect: float = 0.5,
        volume_envelope: float = 1,
        f0_autotune: bool = False,
        f0_autotune_strength: float = 1,
        proposed_pitch: bool = False,
        proposed_pitch_threshold: float = 155.0,
        use_phase_vocoder: bool = True,
    ):
        if self.vc_model is None:
            raise RuntimeError("Voice Changer is not selected.")

        start = (
            time.perf_counter()
        )  # Using perf_counter to measure real-time voice conversion latency.
        result, vol = self.process_audio(
            audio_input,
            f0_up_key,
            index_rate,
            protect,
            volume_envelope,
            f0_autotune,
            f0_autotune_strength,
            proposed_pitch,
            proposed_pitch_threshold,
            use_phase_vocoder,
        )
        end = time.perf_counter()

        return result, vol, [0, (end - start) * 1000, 0]

import inspect
import os
import sys
import types
import numpy as np
import torch
import torch.nn.utils.parametrize
import torch.nn.functional as F
from torch import Tensor
import torchcrepe

now_dir = os.getcwd()
sys.path.append(now_dir)


class CudaGraphCaptureError(RuntimeError):
    """The service must restart before it can safely use eager CUDA inference."""


from backend.realtime.utils.torch import (
    circular_write,
    AudioProcessorTorch,
    IndexWrapper,
)
from backend.realtime.utils.fcpe import RealtimeMel, local_decoder
from backend.configs.config import inference_config
from backend.infer.pipeline import Autotune
from backend.architectures.rvc.synthesizers import Synthesizer
from backend.lib.predictors.f0 import FCPE, HSPE, RMVPE, SWIFT
from backend.lib.utils import (
    load_embedding,
    HubertModelWithFinalProj,
    resolve_index_path,
)
from backend.realtime.precision import enable_experimental_tf32
from backend.infer.wrapper import ONNXRVC


class RealtimeVoiceConverter:
    """
    A class for performing realtime voice conversion using the Retrieval-Based Voice Conversion (RVC) method.
    """

    def __init__(self, weight_root, device=None):
        """
        Initializes the RealtimeVoiceConverter with default configuration, and sets up models and parameters.
        """
        self.config = inference_config()
        if device is not None:
            self.config.device = device
        enable_experimental_tf32(self.config.device, self.config.gpu_name)
        self.tgt_sr = None  # Target sampling rate for the output audio
        self.net_g = None  # Generator network for voice conversion
        self.cpt = None  # Checkpoint for loading model weights
        self.version = None  # Model version
        self.use_f0 = None  # Whether the model uses F0
        # Change this when you need to test FP16, and it may not be faster.
        self.dtype = torch.float32  # torch.float16 if config.is_half else torch.float32
        self.decoder_fp16 = False
        self.onnx_decoder = False
        self.embedded_index = None
        self.architecture = "rvc"
        # load weights and setup model network.
        self.load_model(weight_root)
        self.setup_network()

    def load_model(self, weight_root):
        """
        Loads the model weights from the specified path.

        Args:
            weight_root (str): Path to the model weights.
        """
        self.model_path = weight_root
        self.model_checksum = None
        if os.environ.get("APPLIO_EXPERIMENTAL_ONNX_DECODER") and os.path.isfile(
            weight_root
        ):
            from backend.realtime.onnx_decoder import checkpoint_hash

            self.model_checksum = checkpoint_hash(weight_root)
        self.cpt = (
            torch.load(weight_root, map_location="cpu", weights_only=True)
            if weight_root.endswith(".pth")
            else (
                ONNXRVC(weight_root, device=self.config.device, capture=False)
                if os.path.isfile(weight_root)
                else None
            )
        )
        if (
            self.model_checksum is not None
            and checkpoint_hash(weight_root) != self.model_checksum
        ):
            raise ValueError("Voice checkpoint changed while loading; retry")

    def setup_network(self):
        """
        Sets up the network configuration based on the loaded checkpoint.
        """
        if self.cpt is not None:
            if isinstance(self.cpt, ONNXRVC):
                self.net_g = self.cpt
                self.tgt_sr = self.cpt.tgt_sr
                self.use_f0 = self.cpt.use_f0
                self.version = self.cpt.version
                self.vocoder = self.cpt.vocoder
                self.text_enc_hidden_dim = 768 if self.version == "v2" else 256
                return

            if (
                isinstance(self.cpt, dict)
                and self.cpt.get("architecture") == "hsvc_disc"
            ):
                raise ValueError(
                    "Selected checkpoint is an HSVC discriminator (*_d.pth), not a generator model. "
                    "Please select the generator .pth file instead."
                )

            from backend.architectures.hsvc import is_hsvc_checkpoint, require_hsvc

            if is_hsvc_checkpoint(self.cpt):
                engine = require_hsvc()
                self.checkpoint_embedder = self.cpt.get("embedder_model")
                self.net_g, self.speaker_map = (
                    engine.HSVCGenerator.from_checkpoint_dict(
                        self.cpt, device=self.config.device
                    )
                )
                extract_idx = getattr(engine, "extract_embedded_index", None)
                self.embedded_index = (
                    extract_idx(self.cpt, device=self.config.device)
                    if isinstance(self.cpt.get("feature_index"), dict)
                    and callable(extract_idx)
                    else None
                )
                self.net_g = self.net_g.to(self.dtype).to(self.config.device).eval()
                self.tgt_sr = self.net_g.config.sample_rate
                self.use_f0 = 1
                self.version = "v2"
                self.vocoder = "HSVC"
                self.architecture = "hsvc"
                self.text_enc_hidden_dim = 768
                self.cpt = None
                idx_note = ""
                if self.embedded_index is not None:
                    info = self.embedded_index.summary()
                    idx_note = f", embedded_index={info['num_vectors']} {info['quant'].upper()} ({info['size_mb']:.2f} MB)"
                print(
                    f"[Realtime Auto-Detect] Loaded HSVC ({self.tgt_sr} Hz, embedder={self.checkpoint_embedder or 'contentvec'}{idx_note}) model."
                )
                return

            self.embedded_index = None
            if isinstance(self.cpt, dict) and isinstance(
                self.cpt.get("feature_index"), dict
            ):
                try:
                    from hsvc.vc.index import extract_embedded_index

                    self.embedded_index = extract_embedded_index(
                        self.cpt, device=self.config.device
                    )
                except Exception:
                    self.embedded_index = None

            self.tgt_sr = self.cpt["config"][-1]
            self.cpt["config"][-3] = self.cpt["weight"]["emb_g.weight"].shape[0]
            self.use_f0 = self.cpt.get("f0", 1)

            self.version = self.cpt.get("version", "v1")
            self.text_enc_hidden_dim = 768 if self.version == "v2" else 256
            self.vocoder = self.cpt.get("vocoder", "HiFi-GAN")
            self.net_g = Synthesizer(
                *self.cpt["config"],
                use_f0=self.use_f0,
                text_enc_hidden_dim=self.text_enc_hidden_dim,
                vocoder=self.vocoder,
            )

            self.net_g.load_state_dict(self.cpt["weight"], strict=False)
            strip_parametrizations(self.net_g)
            self.net_g = self.net_g.to(self.dtype).to(self.config.device)
            self.net_g.eval()
            # The network owns its weights now; retaining the CPU checkpoint
            # duplicates the model even when inference runs on an accelerator.
            self.cpt = None
            onnx_path = os.environ.get("APPLIO_EXPERIMENTAL_ONNX_DECODER")
            self.onnx_decoder = bool(onnx_path)
            if onnx_path:
                from backend.realtime.onnx_decoder import (
                    OnnxDecoder,
                    resolve_decoder_path,
                )

                onnx_path = resolve_decoder_path(
                    self.net_g.dec,
                    self.model_path,
                    onnx_path,
                    self.config.device,
                    expected_checkpoint_hash=self.model_checksum,
                )
                self.net_g.dec = OnnxDecoder(
                    self.net_g.dec,
                    self.model_path,
                    onnx_path,
                    self.config.device,
                    expected_checkpoint_hash=self.model_checksum,
                )

    def inference(
        self,
        feats: Tensor,
        p_len: Tensor,
        sid: Tensor,
        pitch: Tensor,
        pitchf: Tensor,
        rate: Tensor = None,
        skip_head: int = None,
    ):
        output = self.net_g.infer(
            feats,
            p_len,
            pitch,
            pitchf,
            sid,
            rate,
            skip_head,
            decoder_fp16=self.decoder_fp16,
        )[0][0, 0]

        return torch.clip(output, -1.0, 1.0, out=output)


class Realtime_Pipeline:
    def __init__(
        self,
        vc: RealtimeVoiceConverter,
        hubert_model: HubertModelWithFinalProj = None,
        index=None,
        big_tsr=None,
        f0_method: str = "swift",
        sid: int = 0,
    ):
        self.vc = vc
        self.hubert_model = hubert_model
        self.index = index
        self.big_tsr = big_tsr
        self.use_f0 = vc.use_f0
        self.version = vc.version
        self.f0_method = f0_method
        self.sample_rate = 16000
        self.tgt_sr = vc.tgt_sr
        self.window = 160
        self.f0_min = 50.0
        self.f0_max = 1100.0
        self.device = vc.config.device
        if getattr(vc, "architecture", "rvc") == "hsvc":
            max_spk = int(vc.net_g.config.num_speakers)
            if sid < 0 or sid >= max_spk:
                print(
                    f"[Warning] Speaker ID {sid} is out of range for this HSVC checkpoint "
                    f"(0..{max_spk - 1}); falling back to sid=0."
                )
                sid = 0
            elif getattr(vc, "speaker_map", None) and sid >= len(vc.speaker_map):
                print(
                    f"[Warning] Speaker ID {sid} refers to an uninitialized speaker slot "
                    f"(trained speakers: 0..{len(vc.speaker_map) - 1})."
                )
        self.sid = sid
        self.torch_sid = torch.tensor([sid], device=self.device, dtype=torch.int64)
        self.autotune = Autotune()
        self.autotune_notes = torch.tensor(
            self.autotune.note_dict, dtype=vc.dtype, device=self.device
        )
        self.resamplers = {}
        self.f0_model = self.setup_f0(self.f0_method)
        self.dtype = vc.dtype
        # Reuse scalar tensors to avoid per-block allocations.
        self._p_len_tensor = torch.zeros(1, device=self.device, dtype=torch.int64)
        self._graph_cache = None
        self._graph_failed = False
        self.reset_hsvc_state()
        gpu_name = (vc.config.gpu_name or "").upper()
        # Local opt-in experiment: preserve FP32 retrieval/synthesis features
        # while autocasting the large HuBERT network on NVIDIA CUDA.
        self.embedder_fp16 = (
            os.environ.get("APPLIO_EXPERIMENTAL_HUBERT_FP16") == "1"
            and str(self.device).startswith("cuda")
            and "NVIDIA" in gpu_name
            and getattr(torch.version, "hip", None) is None
        )
        if self.embedder_fp16:
            print("[Experimental] HuBERT FP16 autocast enabled for realtime.")
        self._gpu_name = gpu_name
        self._update_graph_support()

    def _update_graph_support(self):
        """Re-evaluate CUDA graph eligibility (disabled for HSVC dynamic synthesis)."""
        gpu_name = getattr(self, "_gpu_name", "") or (
            getattr(self.vc.config, "gpu_name", None) or ""
        )
        self._graph_cache = None
        self._graph_supported = (
            getattr(self.vc, "architecture", "rvc") != "hsvc"
            and (
                not getattr(self.vc, "onnx_decoder", False)
                or getattr(self.vc.net_g.dec, "cuda_device", None) is not None
            )
            and str(self.device).startswith("cuda")
            and "NVIDIA" in gpu_name
            and not getattr(torch.version, "hip", None)
            and "ZLUDA" not in gpu_name
            and os.environ.get("APPLIO_DISABLE_CUDA_GRAPHS") != "1"
            # Opt in only for services whose supervisor can recover by
            # replacing the process after an invalid CUDA capture.
            and os.environ.get("APPLIO_ENABLE_CUDA_GRAPHS") == "1"
        )

    def reset_hsvc_state(self):
        """Reset phase, noise, pitch-halo, and loudness-tracker state for HSVC streaming."""
        self._hsvc_init_turns = None
        self._hsvc_source_noise = None
        self._hsvc_prev_f0_sr = None
        self._hsvc_prev_f0_edge = None
        self._hsvc_peak_db = None

    def autotune_f0(self, f0, f0_autotune_strength):
        notes = self.autotune_notes
        nearest = notes[(f0[:, None] - notes[None, :]).abs().argmin(dim=1)]
        # Unvoiced frames must stay unvoiced, including inside a CUDA graph.
        return torch.where(f0 > 0, f0 + (nearest - f0) * f0_autotune_strength, f0)

    def setup_f0(self, f0_method: str = "swift"):
        if not self.use_f0:
            return None
        if f0_method == "rmvpe":

            def _infer_from_audio(self, audio, thred=0.03):
                mel = self.mel_extractor(audio.unsqueeze(0), center=True)
                hidden = self.mel2hidden(mel)
                hidden = hidden.squeeze(0)
                self.last_vuv_conf = hidden.max(dim=1).values
                f0 = self.decode(hidden, thred=thred)
                return f0

            def _to_local_average_cents(self, salience, thred=0.05):
                center = torch.argmax(salience, dim=1)
                salience = torch.nn.functional.pad(salience, (4, 4))
                center += 4
                offsets = torch.arange(-4, 5, device=salience.device)
                idx = center[:, None] + offsets[None, :]
                local_salience = salience[
                    torch.arange(salience.shape[0], device=salience.device)[:, None],
                    idx,
                ]
                product_sum = (local_salience * self.cents_mapping[idx]).sum(dim=1)
                weight_sum = local_salience.sum(dim=1)
                devided = product_sum / weight_sum
                maxx = salience.max(dim=1).values
                devided = torch.where(maxx <= thred, torch.zeros_like(devided), devided)
                return devided

            f0_model = RMVPE(
                device=self.device,
                sample_rate=self.sample_rate,
                hop_size=self.window,
                # The high-register corrector is an offline two-pass method
                # (numpy/librosa) and this path swaps infer_from_audio for a
                # tensor-based variant, so it stays disabled here.
                high_register={"enabled": False},
            )

            f0_model.model.cents_mapping = (
                torch.from_numpy(f0_model.model.cents_mapping).float().to(self.device)
            )
            f0_model.model.infer_from_audio = types.MethodType(
                _infer_from_audio, f0_model.model
            )
            f0_model.model.to_local_average_cents = types.MethodType(
                _to_local_average_cents, f0_model.model
            )
        elif f0_method == "fcpe":
            f0_model = FCPE(
                device=self.device,
                sample_rate=self.sample_rate,
                hop_size=self.window,
            )
            if self.device != "mps":
                f0_model.model.wav2mel.mel_extractor = RealtimeMel(
                    f0_model.model.wav2mel.mel_extractor
                )
            f0_model.model.model.latent2cents_local_decoder = types.MethodType(
                local_decoder, f0_model.model.model
            )
            strip_parametrizations(f0_model.model)
        elif f0_method in ("swift", "swiftf0", "swift-f0"):
            f0_model = SWIFT(
                device=self.device,
                sample_rate=self.sample_rate,
                hop_size=self.window,
            )
        elif f0_method in ("hspe", "hspe-fast", "hspe_fast"):
            variant = "fast" if f0_method in ("hspe-fast", "hspe_fast") else "offline"
            f0_model = HSPE(
                device=self.device,
                variant=variant,
                sample_rate=self.sample_rate,
                hop_size=self.window,
            )
        elif self.f0_method == "crepe":
            f0_model = None

        return f0_model

    def get_f0(
        self,
        x: Tensor,
        pitch: Tensor = None,
        pitchf: Tensor = None,
        f0_up_key: int = 0,
        f0_autotune: bool = False,
        f0_autotune_strength: float = 1.0,
        proposed_pitch: bool = False,
        proposed_pitch_threshold: float = 155.0,
    ):
        """
        Estimates the fundamental frequency (F0) of a given audio signal using various methods.
        """

        if self.f0_method == "rmvpe":
            predictor = self.f0_model.model
            f0 = predictor.infer_from_audio(x, thred=0.03)
            self.f0_model.last_vuv_conf = predictor.last_vuv_conf
        elif self.f0_method == "fcpe":
            f0 = self.f0_model.model.infer(
                x.float().to(self.device).unsqueeze(0),
                sr=self.f0_model.sample_rate,
                decoder_mode="local_argmax",
                threshold=0.006,
            ).squeeze()
        elif self.f0_method in ("swift", "swiftf0", "swift-f0"):
            p_len = x.shape[0] // self.window
            f0 = self.f0_model.get_f0(
                x,
                p_len=p_len,
                f0_min=self.f0_min,
                f0_max=self.f0_max,
                filter_radius=0.5,
            )
            f0 = torch.from_numpy(f0).float().to(self.device)
        elif self.f0_method in ("hspe", "hspe-fast", "hspe_fast"):
            p_len = x.shape[0] // self.window
            f0 = self.f0_model.get_f0(
                x,
                p_len=p_len,
                f0_min=self.f0_min,
                f0_max=self.f0_max,
                filter_radius=0.5,
            )
            f0 = torch.from_numpy(f0).float().to(self.device)
        elif self.f0_method == "crepe":
            f0, pd = torchcrepe.predict(
                x.float()
                .to("cpu" if self.device == "mps" else self.device)
                .unsqueeze(dim=0),
                self.sample_rate,
                self.window,
                self.f0_min,
                self.f0_max,
                model="full",
                batch_size=512,
                device="cpu" if self.device == "mps" else self.device,
                return_periodicity=True,
            )
            pd = torchcrepe.filter.median(pd, 3)
            f0 = torchcrepe.filter.mean(f0, 3)
            f0[pd < 0.1] = 0
            f0 = f0[0]

        f0 = torch.as_tensor(f0, dtype=torch.float32, device=self.device)
        # f0 adjustments
        if f0_autotune is True:
            f0 = self.autotune_f0(f0, f0_autotune_strength)
        elif proposed_pitch is True:
            limit = 12
            _f0 = f0.cpu().numpy().copy()
            # calculate median f0 of the audio
            valid_f0 = np.where(_f0 > 0)[0]
            if len(valid_f0) < 2:
                # no valid f0 detected
                up_key = 0
            else:
                median_f0 = float(
                    np.median(np.interp(np.arange(len(_f0)), valid_f0, _f0[valid_f0]))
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
            print(
                "calculated pitch offset:", up_key
            )  # Might need to hide so terminal output doesn't become a mess
            f0 *= 2 ** ((f0_up_key + up_key) / 12)
        else:
            f0 *= 2 ** (f0_up_key / 12)

        # Convert to Tensor for computational use
        # f0 = torch.from_numpy(f0).to(self.device).float()

        # quantizing f0 to 255 buckets to make coarse f0
        f0_mel = 1127.0 * torch.log(1.0 + f0 / 700.0)
        f0_mel = torch.clip(
            (f0_mel - self.f0_min) * 254 / (self.f0_max - self.f0_min) + 1,
            1,
            255,
            out=f0_mel,
        )
        f0_coarse = torch.round(f0_mel, out=f0_mel).long()

        if pitch is not None and pitchf is not None:
            # Trim unreliable boundary frames before writing to cache.
            f0_interior = f0_coarse[3:-1] if f0_coarse.shape[0] > 4 else f0_coarse
            f0f_interior = f0[3:-1] if f0.shape[0] > 4 else f0
            circular_write(f0_interior, pitch)
            circular_write(f0f_interior, pitchf)
        else:
            pitch = f0_coarse
            pitchf = f0

        return pitch.unsqueeze(0), pitchf.unsqueeze(0)

    def _voice_conversion(
        self,
        audio: Tensor,
        pitch: Tensor = None,
        pitchf: Tensor = None,
        f0_up_key: int = 0,
        index_rate: float = 0.5,
        p_len: int = 0,
        silence_front: int = 0,
        skip_head: int = None,
        return_length: int = None,
        protect: float = 0.5,
        volume_envelope: float = 1,
        f0_autotune: bool = False,
        f0_autotune_strength: float = 1,
        proposed_pitch: bool = False,
        proposed_pitch_threshold: float = 155.0,
        reduced_noise=None,
        block_size_16k: int = None,
        return_decoder_inputs: bool = False,
        vuv_buffer: Tensor = None,
        audio_48k: Tensor = None,
    ):
        """
        Performs realtime voice conversion on a given audio segment.
        """
        with torch.no_grad():
            assert audio.dim() == 1, audio.dim()
            feats = audio.view(1, -1).to(self.device)

            formant_length = int(np.ceil(return_length * 1.0))

            if self.use_f0:
                # Extract F0 from the most recent audio window only.
                shift = (block_size_16k or skip_head * self.window) // self.window
                f0_frame = (
                    block_size_16k + 800
                    if block_size_16k
                    else skip_head * self.window + 800
                )
                if self.f0_method == "rmvpe":
                    f0_frame = 5120 * ((f0_frame - 1) // 5120 + 1) - 160
                elif self.f0_method == "fcpe":
                    # Chunk duration should control latency, not pitch quality.
                    # Keep the default 250ms block's 300ms analysis history even
                    # when streaming much smaller blocks; no lookahead is added.
                    f0_frame = max(f0_frame, 4800)
                elif self.f0_method in ("hspe", "hspe-fast", "hspe_fast"):
                    # Keep at least 400ms of past context for dilated TCN/GRU
                    # reverb modeling without adding lookahead.
                    f0_frame = max(f0_frame, 6400)
                f0_frame = min(f0_frame, audio.shape[0])

                f0_coarse_new, f0_new = self.get_f0(
                    audio[-f0_frame:],
                    None,
                    None,
                    f0_up_key,
                    f0_autotune,
                    f0_autotune_strength,
                    proposed_pitch,
                    proposed_pitch_threshold,
                )
                # Remove batch dimension.
                f0_coarse_new = f0_coarse_new.squeeze(0)
                f0_new = f0_new.squeeze(0)

                # Shift pitch cache left by one block and append new frames (trimmed [3:-1]).
                if shift > 0:
                    pitch[:-shift] = pitch[shift:].clone()
                    pitchf[:-shift] = pitchf[shift:].clone()
                    if vuv_buffer is not None:
                        vuv_buffer[:-shift] = vuv_buffer[shift:].clone()
                interior_coarse = (
                    f0_coarse_new[3:-1] if f0_coarse_new.shape[0] > 4 else f0_coarse_new
                )
                interior_f = f0_new[3:-1] if f0_new.shape[0] > 4 else f0_new
                pitch[-interior_coarse.shape[0] :] = interior_coarse
                pitchf[-interior_f.shape[0] :] = interior_f
                if vuv_buffer is not None:
                    vuv_raw = getattr(self.f0_model, "last_vuv_conf", None)
                    if (
                        self.f0_method in ("rmvpe", "hspe", "hspe-fast", "hspe_fast")
                        and vuv_raw is not None
                    ):
                        vuv_new = torch.as_tensor(
                            vuv_raw, device=self.device, dtype=self.dtype
                        )
                        interior_vuv = (
                            vuv_new[3:-1] if vuv_new.shape[0] > 4 else vuv_new
                        )
                    else:
                        interior_vuv = (interior_f > 1.0).to(self.dtype)
                    vuv_buffer[-interior_vuv.shape[0] :] = interior_vuv
            else:
                pitch, pitchf = None, None

            # extract features
            with torch.autocast(
                "cuda", dtype=torch.float16, enabled=self.embedder_fp16
            ):
                feats = self.hubert_model(feats)["last_hidden_state"]
            feats = feats.to(self.dtype)
            feats = (
                self.hubert_model.final_proj(feats[0]).unsqueeze(0)
                if self.version == "v1"
                else feats
            )

            is_hsvc = getattr(self.vc, "architecture", "rvc") == "hsvc"
            embedded_index = getattr(self.vc, "embedded_index", None)
            use_external_index = bool(
                self.index and self.big_tsr is not None and index_rate > 0
            )
            use_embedded_index = (
                (not use_external_index)
                and (embedded_index is not None)
                and (index_rate > 0)
            )
            has_retrieval = use_external_index or use_embedded_index

            feats = torch.cat((feats, feats[:, -1:, :]), 1)
            # make a copy for pitch guidance, protection, and HSVC pause protection
            feats0 = (
                feats.detach().clone()
                if self.use_f0 and (protect < 0.5 or (is_hsvc and has_retrieval))
                else None
            )

            try:
                if use_external_index:
                    feats = self._retrieve_speaker_embeddings(
                        skip_head, feats, self.index, self.big_tsr, index_rate
                    )
                elif use_embedded_index:
                    skip_offset = skip_head // 2
                    feats[0][skip_offset:] = embedded_index.retrieve_torch(
                        feats[0][skip_offset:], index_rate
                    )
            except AssertionError:
                print("The index file structure is incompatible with the model.")
                self.index = self.big_tsr = None
                has_retrieval = False

            # feature upsampling (HSVC uses linear interpolation to avoid 20ms staircase artifacts)
            if is_hsvc:
                feats = F.interpolate(
                    feats.permute(0, 2, 1),
                    scale_factor=2,
                    mode="linear",
                    align_corners=False,
                ).permute(0, 2, 1)[:, :p_len, :]
            else:
                feats = F.interpolate(feats.permute(0, 2, 1), scale_factor=2).permute(
                    0, 2, 1
                )[:, :p_len, :]

            if self.use_f0:
                if feats0 is not None:
                    if is_hsvc:
                        feats0 = F.interpolate(
                            feats0.permute(0, 2, 1),
                            scale_factor=2,
                            mode="linear",
                            align_corners=False,
                        ).permute(0, 2, 1)[:, :p_len, :]
                    else:
                        feats0 = F.interpolate(
                            feats0.permute(0, 2, 1), scale_factor=2
                        ).permute(0, 2, 1)[:, :p_len, :]
                pitch_p = pitch[-p_len:].unsqueeze(0)
                pitchf_p = pitchf[-p_len:].unsqueeze(0) * (
                    formant_length / return_length
                )

                # Pitch protection blending
                if protect < 0.5:
                    pitchff = pitchf_p.detach().clone()
                    pitchff[pitchf_p > 0] = 1
                    pitchff[pitchf_p < 1] = protect
                    feats = feats * pitchff.unsqueeze(-1) + feats0 * (
                        1 - pitchff.unsqueeze(-1)
                    )
                    feats = feats.to(feats0.dtype)
            else:
                pitch_p, pitchf_p = None, None

            pitchf_p = pitchf_p.to(self.dtype) if self.use_f0 else None
            # Trim oldest context so model output covers only the current block.
            # Match the legacy float32 rate rounding without a GPU .item()
            # synchronization inside the synthesizer.
            head = int(
                feats.shape[1] * (1.0 - float(np.float32(return_length / p_len)))
            )
            if is_hsvc:
                from hsvc.audio import (
                    clean_hsvc_controls,
                    compute_energy_100hz_torch,
                )
                from hsvc.source import clean_source_f0, upsample_source_f0

                if audio_48k is not None:
                    energy_db, hf_energy_db = compute_energy_100hz_torch(
                        audio_48k, 48000, p_len
                    )
                else:
                    energy_db, hf_energy_db = compute_energy_100hz_torch(
                        audio, self.sample_rate, p_len
                    )
                f0_in = (
                    pitchf_p
                    if pitchf_p is not None
                    else torch.zeros((1, p_len), device=self.device, dtype=self.dtype)
                )
                if vuv_buffer is not None and vuv_buffer.shape[0] >= p_len:
                    vuv_conf = vuv_buffer[-p_len:].unsqueeze(0).float()
                else:
                    vuv_raw = getattr(self.f0_model, "last_vuv_conf", None)
                    if vuv_raw is not None and len(vuv_raw) >= p_len:
                        vuv_conf = torch.as_tensor(
                            vuv_raw[-p_len:], device=self.device, dtype=torch.float32
                        ).unsqueeze(0)
                    else:
                        vuv_conf = (f0_in > 1.0).float()

                # Track a smooth running peak across blocks so voice_floor_db does not jump
                # erratically between quiet and loud sliding windows.
                cur_peak = (
                    float(torch.quantile(energy_db, 0.98).item())
                    if p_len >= 8
                    else float(energy_db.max().item())
                )
                if self._hsvc_peak_db is None:
                    self._hsvc_peak_db = max(cur_peak, -30.0)
                elif cur_peak > self._hsvc_peak_db:
                    self._hsvc_peak_db = 0.5 * self._hsvc_peak_db + 0.5 * cur_peak
                else:
                    self._hsvc_peak_db = max(
                        -36.0, 0.95 * self._hsvc_peak_db + 0.05 * cur_peak
                    )

                f0_in, vuv_conf, energy_db, hf_energy_db, voice_floor_db = (
                    clean_hsvc_controls(
                        f0_in,
                        vuv_conf,
                        energy_db,
                        hf_energy_db,
                        calibrate_quiet=False,
                        active_peak_db=self._hsvc_peak_db,
                    )
                )
                if has_retrieval and feats0 is not None:
                    unv_keep = torch.sigmoid((energy_db - (voice_floor_db + 6.0)) / 3.0)
                    keep_mask = torch.where(
                        f0_in > 1.0, torch.ones_like(unv_keep), unv_keep
                    ).unsqueeze(-1)
                    feats = (
                        feats.float() * keep_mask + feats0.float() * (1.0 - keep_mask)
                    ).to(feats.dtype)

                hop_out = self.vc.net_g.config.hop_in
                window_samples = p_len * hop_out
                step_16k = block_size_16k if block_size_16k else skip_head * self.window
                advance_samples = int(round(step_16k * hop_out / float(self.window)))
                shift_frames = max(0, step_16k // self.window)
                # Use exact integer head for HSVC so frame alignment does not drift by 1 frame
                # from float32 rounding of (1 - return_length / p_len).
                hsvc_head = max(0, p_len - return_length)
                start_s = hsvc_head * hop_out

                # Carry 1-frame left pitch halo so clean_source_f0 & linear upsampling stay
                # phase-consistent across consecutive sliding windows.
                if self._hsvc_prev_f0_edge is not None:
                    f0_halo = torch.cat((self._hsvc_prev_f0_edge, f0_in), dim=-1)
                    source_f0_sr = upsample_source_f0(
                        clean_source_f0(f0_halo), hop_out
                    )[:, hop_out : hop_out + window_samples]
                else:
                    source_f0_sr = upsample_source_f0(clean_source_f0(f0_in), hop_out)

                if (
                    self._hsvc_init_turns is None
                    or self._hsvc_source_noise is None
                    or self._hsvc_source_noise.shape[-1] != window_samples
                ):
                    self._hsvc_init_turns = f0_in.new_zeros((1, 1), dtype=torch.float64)
                    self._hsvc_source_noise = torch.randn(
                        1, window_samples, device=self.device, dtype=torch.float32
                    )
                else:
                    if self._hsvc_prev_f0_sr is not None and advance_samples > 0:
                        # Anchor harmonic phase directly at the crossfade midpoint between the
                        # previous block's tail (start_s + advance_samples) and this block's
                        # output start (start_s). Unlike anchoring at buffer frame 0, this makes
                        # seam phase immune to RMVPE/clean_hsvc_controls revising earlier frames.
                        prev_len = self._hsvc_prev_f0_sr.shape[-1]
                        overlap_avail = max(
                            0,
                            min(
                                prev_len - (start_s + advance_samples),
                                window_samples - start_s,
                            ),
                        )
                        anchor_off = overlap_avail // 2
                        prev_anchor = min(
                            prev_len, start_s + advance_samples + anchor_off
                        )
                        cur_anchor = min(window_samples, start_s + anchor_off)
                        prev_cycles = self._hsvc_prev_f0_sr[:, :prev_anchor].sum(
                            dim=1, keepdim=True, dtype=torch.float64
                        )
                        cur_cycles = source_f0_sr[:, :cur_anchor].sum(
                            dim=1, keepdim=True, dtype=torch.float64
                        )
                        self._hsvc_init_turns = (
                            self._hsvc_init_turns
                            + (prev_cycles - cur_cycles) / float(self.tgt_sr)
                        ).remainder(1.0)
                    if 0 < advance_samples < window_samples:
                        new_noise = torch.randn(
                            1, advance_samples, device=self.device, dtype=torch.float32
                        )
                        self._hsvc_source_noise = torch.cat(
                            (self._hsvc_source_noise[:, advance_samples:], new_noise),
                            dim=-1,
                        )
                    elif advance_samples >= window_samples:
                        self._hsvc_source_noise = torch.randn(
                            1, window_samples, device=self.device, dtype=torch.float32
                        )

                self._hsvc_prev_f0_sr = source_f0_sr.detach()
                if 0 < shift_frames <= p_len:
                    self._hsvc_prev_f0_edge = (
                        f0_in[:, shift_frames - 1 : shift_frames].detach().clone()
                    )
                else:
                    self._hsvc_prev_f0_edge = None

                net_dtype = next(self.vc.net_g.parameters()).dtype
                hsvc_extra = {}
                supports_bb = getattr(self.vc.net_g, "_applio_supports_bb_noise", None)
                if supports_bb is None:
                    try:
                        supports_bb = (
                            "broadband_noise_prob"
                            in inspect.signature(self.vc.net_g.forward).parameters
                        )
                    except (TypeError, ValueError, AttributeError):
                        supports_bb = False
                    try:
                        setattr(self.vc.net_g, "_applio_supports_bb_noise", supports_bb)
                    except Exception:
                        pass
                if supports_bb:
                    import hsvc.audio as hsvc_audio

                    compute_bb = getattr(
                        hsvc_audio, "compute_broadband_noise_prob", None
                    )
                    if callable(compute_bb):
                        bb_wav, bb_sr = (
                            (audio_48k, 48000)
                            if audio_48k is not None
                            else (audio, self.sample_rate)
                        )
                        bb_prob = compute_bb(
                            bb_wav.detach().cpu().float().numpy(),
                            bb_sr,
                            p_len,
                            vuv_conf[0, :p_len].detach().cpu().float().numpy(),
                            energy_db[0, :p_len].detach().cpu().float().numpy(),
                            causal=True,
                        )
                        hsvc_extra["broadband_noise_prob"] = (
                            torch.from_numpy(bb_prob)
                            .unsqueeze(0)
                            .to(device=self.device, dtype=net_dtype)
                        )
                y_full = self.vc.net_g(
                    feats.to(net_dtype),
                    f0_in.to(net_dtype),
                    vuv_conf.to(net_dtype),
                    energy_db.to(net_dtype),
                    hf_energy_db.to(net_dtype),
                    self.torch_sid,
                    init_turns=self._hsvc_init_turns,
                    source_f0_sr=source_f0_sr,
                    source_noise=self._hsvc_source_noise,
                    **hsvc_extra,
                )[0, 0]
                end_s = min(y_full.shape[0], start_s + return_length * hop_out)
                out_audio = torch.clip(y_full[start_s:end_s], -1.0, 1.0)
                return self._finish_audio(
                    out_audio, audio, return_length, volume_envelope, reduced_noise
                )
            self._p_len_tensor.fill_(p_len)
            if return_decoder_inputs:
                latent, f0, speaker = self.vc.net_g.infer_latent(
                    feats,
                    self._p_len_tensor,
                    pitch_p,
                    pitchf_p,
                    self.torch_sid,
                    None,
                    head,
                )[:3]
                decoder = self.vc.net_g.dec
                # Preserve the regular decoder's excitation precision policy.
                with torch.autocast(
                    "cuda", dtype=torch.float16, enabled=self.vc.decoder_fp16
                ):
                    source = decoder.source(f0, decoder.upp)[0].transpose(1, 2)
                return latent, source, speaker
            out_audio = self.vc.inference(
                feats,
                self._p_len_tensor,
                self.torch_sid,
                pitch_p,
                pitchf_p,
                None,
                head,
            )
            return self._finish_audio(
                out_audio, audio, return_length, volume_envelope, reduced_noise
            )

    def _finish_audio(
        self, out_audio, audio, return_length, volume_envelope, reduced_noise
    ):
        with torch.no_grad():
            # Match output RMS to the current block's input RMS.
            if volume_envelope < 1:
                rms_src = audio[-(return_length * self.window) :]
                out_audio = AudioProcessorTorch.change_rms(
                    rms_src,
                    self.sample_rate,
                    out_audio,
                    self.tgt_sr,
                    volume_envelope,
                    device=self.device,
                    dtype=self.dtype,
                )

            if reduced_noise is not None:
                out_audio = reduced_noise(out_audio.unsqueeze(0)).squeeze(0)

        return out_audio.float()

    def prepare_index(self, index_rate):
        """Load retrieval data only while it is used, outside CUDA capture."""
        if self.index is None:
            return
        if index_rate <= 0:
            if self.index.load_attempted or self.big_tsr is not None:
                # Captured graphs can retain the retrieval tensors as well.
                self._graph_cache = None
                self.big_tsr = None
                self.index.unload()
        elif not self.index.load_attempted:
            self._graph_cache = None
            self.big_tsr, _ = self.index.read_index_tensor()

    def voice_conversion(self, audio, pitch=None, pitchf=None, *args, **kwargs):
        index_rate = args[1] if len(args) > 1 else kwargs.get("index_rate", 0.5)
        self.prepare_index(index_rate)
        # Graphs eliminate hundreds of host kernel submissions per block. Keep
        # eager execution for CPU/AMD and noise effects that transfer audio
        # to the CPU.
        proposed = args[10] if len(args) > 10 else kwargs.get("proposed_pitch", False)
        noise = args[12] if len(args) > 12 else kwargs.get("reduced_noise")
        if (
            not self._graph_supported
            or self._graph_failed
            or self.f0_method not in ("fcpe", "rmvpe")
            or proposed
            or noise is not None
        ):
            self._graph_cache = None
            return self._voice_conversion(audio, pitch, pitchf, *args, **kwargs)
        key = (
            audio.data_ptr(),
            pitch.data_ptr() if pitch is not None else None,
            pitchf.data_ptr() if pitchf is not None else None,
            tuple(args),
            tuple(sorted(kwargs.items())),
            id(self.vc.net_g),
            id(self.hubert_model),
            id(self.f0_model),
            id(self.big_tsr),
            id(getattr(self.vc, "embedded_index", None)),
            id(self.torch_sid),
            self.vc.decoder_fp16,
            self.embedder_fp16,
            torch.backends.cuda.matmul.allow_tf32,
            torch.backends.cudnn.allow_tf32,
            torch.backends.cudnn.benchmark,
        )
        if self._graph_cache is None or self._graph_cache[0] != key:
            self._graph_cache = None  # Release the previous graph's workspace.
            saved_pitch = pitch.clone() if pitch is not None else None
            saved_pitchf = pitchf.clone() if pitchf is not None else None
            original_stream = torch.cuda.current_stream(self.device)
            try:
                for _ in range(3):
                    self._voice_conversion(
                        audio,
                        pitch,
                        pitchf,
                        *args,
                        **kwargs,
                        return_decoder_inputs=getattr(self.vc, "onnx_decoder", False),
                    )
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    output = self._voice_conversion(
                        audio,
                        pitch,
                        pitchf,
                        *args,
                        **kwargs,
                        return_decoder_inputs=getattr(self.vc, "onnx_decoder", False),
                    )
                self._graph_cache = (key, graph, output)
            except (RuntimeError, torch.OutOfMemoryError) as error:
                self._graph_failed = True
                raise CudaGraphCaptureError(
                    "CUDA graph capture failed; restart with eager inference"
                ) from error
            finally:
                # torch.cuda.graph's context can fail in capture_end before it
                # restores its side stream. Eager fallback must use the caller's
                # stream, even after a capture was invalidated.
                torch.cuda.set_stream(original_stream)
                if saved_pitch is not None and not self._graph_failed:
                    pitch.copy_(saved_pitch)
                    pitchf.copy_(saved_pitchf)
        if self._graph_cache is None:
            return self._voice_conversion(audio, pitch, pitchf, *args, **kwargs)
        self._graph_cache[1].replay()
        output = self._graph_cache[2]
        if getattr(self.vc, "onnx_decoder", False):
            output = self.vc.net_g.dec.run_decoder(*output)[0, 0]
            output = torch.clip(output, -1.0, 1.0)
            return_length = args[5] if len(args) > 5 else kwargs["return_length"]
            volume = args[7] if len(args) > 7 else kwargs.get("volume_envelope", 1)
            return self._finish_audio(output, audio, return_length, volume, None)
        return output

    def _retrieve_speaker_embeddings(
        self,
        skip_head,
        feats: torch.Tensor,
        index: IndexWrapper,
        big_tsr: torch.Tensor,
        index_rate: float,
    ):
        #     npy = npy.astype(np.float32)
        #     npy = npy.astype(np.float16)
        #     torch.from_numpy(npy).unsqueeze(0).to(self.device) * index_rate
        #     + (1 - index_rate) * feats[0][skip_offset:]
        skip_offset = skip_head // 2
        tsr = feats[0][skip_offset:]
        score, ix = index.search(tsr, k=8)
        weight = (1 / score).square()
        weight /= weight.sum(dim=1, keepdim=True)
        query = (big_tsr[ix] * weight.unsqueeze(2)).sum(dim=1)

        feats[0][skip_offset:] = (
            query.unsqueeze(0) * index_rate
            + (1.0 - index_rate) * feats[0][skip_offset:]
        )
        return feats


def create_pipeline(
    model_path: str = None,
    index_path: str = None,
    f0_method: str = "swift",
    embedder_model: str = None,
    embedder_model_custom: str = None,
    # device: str = "cuda",
    sid: int = 0,
    device: str = None,
    hsvc_ref_audio: str = None,
    hsvc_ref_encoder: str = None,
):
    """
    Initialize real-time voice conversion pipeline.
    """
    ref_audio = str(hsvc_ref_audio).strip() if hsvc_ref_audio else ""
    if ref_audio and not model_path:
        from backend.architectures.hsvc.tts import resolve_hsvc_v5_base

        model_path = str(resolve_hsvc_v5_base())

    vc = RealtimeVoiceConverter(model_path, device=device)
    if getattr(vc, "architecture", "rvc") == "hsvc":
        expected_embedder = getattr(vc, "checkpoint_embedder", None)
        _known_embedders = {
            "contentvec",
            "spin",
            "spin-v2",
            "chinese-hubert-base",
            "japanese-hubert-base",
            "korean-hubert-base",
        }
        if (
            expected_embedder in _known_embedders
            and embedder_model != "custom"
            and embedder_model != expected_embedder
        ):
            print(
                f"[HSVC Realtime] Auto-selecting checkpoint embedder '{expected_embedder}' "
                f"(overriding selected '{embedder_model}')."
            )
            embedder_model = expected_embedder
        if ref_audio:
            import soundfile as sf
            from hsvc.vc.speaker_encoder import HSVCReferenceEncoder
            from backend.architectures.hsvc.tts import resolve_hsvc_ref_encoder

            ref_enc_path = resolve_hsvc_ref_encoder(hsvc_ref_encoder)
            ref_encoder = HSVCReferenceEncoder.from_package(
                str(ref_enc_path), device=vc.config.device
            )
            ref_wav, ref_sr = sf.read(ref_audio, dtype="float32", always_2d=True)
            ref_wav = ref_wav.mean(axis=1)
            with torch.inference_mode():
                ref_global, ref_proto = ref_encoder.encode_audio(ref_wav, ref_sr)
                vc.net_g.inject_reference_timbre(ref_global, ref_proto, sid=int(sid))
            print(
                f"[HSVC Realtime One-Shot] Injected timbre from '{os.path.basename(ref_audio)}' into slot sid={sid}."
            )
    index = IndexWrapper(
        resolve_index_path(index_path),
        device=vc.config.device,
        dtype=vc.dtype,
    )
    # Keep only the path until a positive retrieval strength is used.
    big_tsr = None

    hubert_model = load_embedding(embedder_model, embedder_model_custom)
    strip_parametrizations(hubert_model)
    hubert_model = hubert_model.to(vc.dtype).to(vc.config.device)
    hubert_model.eval()

    pipeline = Realtime_Pipeline(
        vc,
        hubert_model,
        index,
        big_tsr,
        f0_method,
        sid,
    )

    return pipeline


def strip_parametrizations(module: torch.nn.Module):
    """
    Remove all parametrizations (e.g., weight norm) from a module and log each removal.
    """
    for name, submodule in module.named_modules():
        if hasattr(submodule, "weight_g") and hasattr(submodule, "weight_v"):
            torch.nn.utils.remove_weight_norm(submodule)
        if hasattr(submodule, "parametrizations"):
            for pname, plist in list(submodule.parametrizations.items()):
                torch.nn.utils.parametrize.remove_parametrizations(
                    submodule, pname, leave_parametrized=True
                )

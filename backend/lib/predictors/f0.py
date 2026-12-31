import os
import json
import torch

from backend.lib.predictors.chunking import extract_pitch
import numpy as np
import librosa
from backend.lib.user_config import load_config

# Defaults for the "rmvpe_high_register" section of the per-user config.json
# (edited from the Settings tab; see assets/config_template.json).
HIGH_REGISTER_DEFAULTS = {"enabled": False, "mode": "true_pitch", "f0_ceil": 1250.0}


def load_high_register_settings():
    # Missing file, malformed JSON or missing keys fall back to the defaults
    # (corrector disabled), so RMVPE keeps stock behaviour outside the UI.
    settings = dict(HIGH_REGISTER_DEFAULTS)
    try:
        section = load_config().get("rmvpe_high_register")
        if isinstance(section, dict):
            settings.update(section)
    except (FileNotFoundError, json.JSONDecodeError):
        pass
    return settings


class RMVPE:
    def __init__(
        self,
        device,
        model_name="rmvpe.pt",
        sample_rate=16000,
        hop_size=160,
        high_register=None,
    ):
        self.device = device
        self.sample_rate = sample_rate
        self.hop_size = hop_size
        # high_register: settings for the high-register corrector (keys:
        # enabled, mode, f0_ceil). None reads them from the per-user config;
        # callers pass a dict to override (extraction pins the mode, realtime
        # disables it).
        if high_register is None:
            high_register = load_high_register_settings()
        self.high_register = {**HIGH_REGISTER_DEFAULTS, **high_register}
        if (
            torch.cuda.is_available()
            and str(self.device).startswith("cuda")
            and (
                getattr(torch.version, "hip", None) is not None
                or "AMD" in torch.cuda.get_device_name(self.device).upper()
                or "RADEON" in torch.cuda.get_device_name(self.device).upper()
                or torch.cuda.get_device_name(self.device).endswith("[ZLUDA]")
            )
        ):
            if getattr(torch.version, "hip", None) is None:
                torch.backends.cudnn.enabled = False
                torch.backends.cudnn.benchmark = False
        from backend.lib.predictors.RMVPE import RMVPE0Predictor

        self.model = RMVPE0Predictor(
            os.path.join("models", "predictors", model_name),
            device=self.device,
        )

    def get_f0(self, x, filter_radius=0.03):
        f0, vuv = self.model.infer_from_audio_with_vuv(x, thred=filter_radius)
        if self.high_register["enabled"]:
            f0_fixed = self._fix_high_register(x, f0, filter_radius)
            # Lift confidence on frames newly voiced by the octave-down high-register guide
            newly_voiced = (f0 <= 0) & (f0_fixed > 0)
            if np.any(newly_voiced):
                vuv = vuv.copy()
                vuv[newly_voiced] = np.maximum(vuv[newly_voiced], 0.85)
            f0 = f0_fixed
        self.last_vuv_conf = vuv
        return f0

    def _fix_high_register(self, x, normal, thred, gate=150.0):
        # rmvpe.pt cannot track fundamentals above ~1040 Hz: its training data
        # (vocal pitch corpora) tops out near C6, so for higher notes the
        # salience net confidently reports f/2 or f/3 instead. A second rmvpe
        # pass on octave-down-resampled audio reads those registers correctly;
        # it is used only to fix the octave class of the normal pass, keeping
        # the normal 10 ms contour wherever it already agrees.
        # Mode "true_pitch" (default) writes the true pitch, capped at f0_ceil
        # (default 1250 Hz) because RVC models trained on stock rmvpe labels
        # cannot synthesize above that and collapse; above the ceiling stock's
        # octave-down drive is kept (the vocoder folds its harmonics back up).
        # Mode "fold" is a compatibility mode for such models: it fixes only
        # wrong-pitch-class frames, using half the true pitch so every drive
        # stays in the model's trained register.
        ceil = float(self.high_register["f0_ceil"])
        guide = self._half_speed_guide(x, len(normal), thred)
        out = normal.copy()
        nv, gv = normal > 0, guide > 0
        both = nv & gv
        c_keep = np.full(len(normal), 1e9)
        c_double = np.full(len(normal), 1e9)
        c_keep[both] = np.abs(1200.0 * np.log2(normal[both] / guide[both]))
        c_double[both] = np.abs(1200.0 * np.log2(2.0 * normal[both] / guide[both]))
        agree = both & (c_keep < gate)
        cand_dbl = both & ~agree & (c_double < gate)
        if self.high_register["mode"] == "fold":
            fold_other = (both & ~agree & ~cand_dbl) & (guide >= 990.0)
            fold_fill = (~nv) & gv & (guide >= 900.0)
            out[fold_other] = guide[fold_other] / 2.0
            out[fold_fill] = guide[fold_fill] / 2.0
            return out
        dbl = cand_dbl & (guide >= 460.0) & (2.0 * normal <= ceil)
        other = (both & ~agree & ~cand_dbl) & (guide >= 990.0) & (guide <= ceil)
        filled = (~nv) & gv & (guide >= 460.0) & (guide <= ceil)
        out[dbl] = 2.0 * normal[dbl]
        out[other] = guide[other]
        out[filled] = guide[filled]
        return out

    def _half_speed_guide(self, x, n_target, thred):
        """Assemble a bounded octave-down guide on the normal pitch frame clock."""
        return extract_pitch(
            x,
            lambda window: self._half_speed_window(window, thred),
            self.sample_rate,
            self.hop_size,
        )[:n_target]

    def _half_speed_window(self, x, thred):
        """Build the octave guide locally so resampling cannot double a full track."""
        n_target = len(x) // self.hop_size + 1
        y = np.asarray(x, dtype=np.float32)
        y2 = librosa.resample(
            y,
            orig_sr=self.sample_rate,
            target_sr=2 * self.sample_rate,
            res_type="soxr_vhq",
        )
        f0h = self.model.infer_from_audio(y2, thred=thred)
        pos = np.arange(n_target) * 2.0
        j0 = np.minimum(np.floor(pos).astype(int), len(f0h) - 1)
        j1 = np.minimum(j0 + 1, len(f0h) - 1)
        w = pos - np.floor(pos)
        v0, v1 = f0h[j0] > 0, f0h[j1] > 0
        voiced = np.where(w == 0, v0, v0 & v1)
        lg0 = np.log2(np.where(f0h[j0] > 0, f0h[j0], 1.0))
        lg1 = np.log2(np.where(f0h[j1] > 0, f0h[j1], 1.0))
        lg = (1 - w) * lg0 + w * lg1
        return np.where(voiced, 2.0 ** (lg + 1.0), 0.0)


class CREPE:
    def __init__(self, device, sample_rate=16000, hop_size=160):
        self.device = device
        self.sample_rate = sample_rate
        self.hop_size = hop_size

    def get_f0(self, x, f0_min=50, f0_max=1100, p_len=None, model="full"):
        """Extract CREPE with bounded audio and decoder memory, including on CPU."""
        return extract_pitch(
            x,
            lambda window: self._infer_window(window, f0_min, f0_max, model),
            self.sample_rate,
            self.hop_size,
        )

    @torch.inference_mode()
    def _infer_window(self, x, f0_min, f0_max, model):
        """Predict and smooth a contextual CREPE window without gradient tracking."""
        import torchcrepe

        if not torch.is_tensor(x):
            x = torch.from_numpy(x)

        batch_size = 512

        f0, pd = torchcrepe.predict(
            x.float().to(self.device).unsqueeze(dim=0),
            self.sample_rate,
            self.hop_size,
            f0_min,
            f0_max,
            model=model,
            batch_size=batch_size,
            device=self.device,
            return_periodicity=True,
        )
        pd = torchcrepe.filter.median(pd, 3)
        f0 = torchcrepe.filter.mean(f0, 3)
        f0[pd < 0.1] = 0
        f0 = f0[0].cpu().numpy()

        return f0


class FCPE:
    def __init__(self, device, sample_rate=16000, hop_size=160):
        from torchfcpe import spawn_infer_model_from_pt

        self.device = device
        self.sample_rate = sample_rate
        self.hop_size = hop_size
        self.model = spawn_infer_model_from_pt(
            os.path.join("models", "predictors", "fcpe.pt"),
            self.device,
            bundled_model=True,
        )
        if str(device) == "mps":
            from backend.lib.tools.device import CPUSpectralTransform

            self.model.wav2mel.mel_extractor = CPUSpectralTransform(
                self.model.wav2mel.mel_extractor
            )

    def get_f0(self, x, p_len=None, filter_radius=0.006):
        """Keep FCPE spectral features and attention bounded for long recordings."""
        return extract_pitch(
            x,
            lambda window: self._infer_window(window, filter_radius),
            self.sample_rate,
            self.hop_size,
        )

    @torch.inference_mode()
    def _infer_window(self, x, filter_radius):
        """Infer one window and immediately move its contour back to CPU."""
        if not torch.is_tensor(x):
            x = torch.from_numpy(x)

        f0 = (
            self.model.infer(
                x.float().to(self.device).unsqueeze(0),
                sr=self.sample_rate,
                decoder_mode="local_argmax",
                threshold=filter_radius,
            )
            .squeeze()
            .cpu()
            .numpy()
        )

        return f0


class SWIFT:
    def __init__(
        self,
        device="cpu",
        model_name="swift.onnx",
        sample_rate=16000,
        hop_size=160,
    ):
        self.device = device
        self.sample_rate = sample_rate
        self.hop_size = hop_size
        model_path = os.path.join("models", "predictors", model_name)
        from backend.lib.predictors.Swift import SwiftPredictor

        self.model = SwiftPredictor(
            model_path=model_path,
            device=self.device,
        )

    def get_f0(self, x, p_len=None, f0_min=50, f0_max=1100, filter_radius=0.5):
        return self.model.infer_from_audio(
            x,
            sample_rate=self.sample_rate,
            p_len=p_len,
            hop_size=self.hop_size,
            f0_min=f0_min,
            f0_max=f0_max,
            thred=filter_radius,
        )


Swift = SWIFT
SwiftF0 = SWIFT


class HSPE:
    def __init__(
        self,
        device="cpu",
        variant="offline",
        model_name=None,
        sample_rate=16000,
        hop_size=160,
    ):
        self.device = device
        self.variant = variant
        self.sample_rate = sample_rate
        self.hop_size = hop_size
        self.last_vuv_conf = None
        if model_name is None:
            model_name = (
                "hspe_fast_v2.1.0.onnx"
                if str(variant).strip().lower() in ("fast", "hspe-fast", "hspe_fast")
                else "hspe_offline_v2.1.0.onnx"
            )
        model_path = os.path.join("models", "predictors", model_name)
        from backend.lib.predictors.HSPE import HSPEPredictor

        self.model = HSPEPredictor(
            model_path=model_path,
            variant=variant,
            device=self.device,
        )

    def get_f0(self, x, p_len=None, f0_min=50, f0_max=1100, filter_radius=0.5):
        f0, vuv = self.model.infer_from_audio_with_vuv(
            x,
            sample_rate=self.sample_rate,
            p_len=p_len,
            hop_size=self.hop_size,
            f0_min=f0_min,
            f0_max=f0_max,
            thred=filter_radius,
        )
        self.last_vuv_conf = vuv
        return f0

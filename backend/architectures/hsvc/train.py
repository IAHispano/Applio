"""Production training & Applio experiment-directory fine-tuning entrypoint for HSVC.

Supports two modes:
  1. Applio Experiment Mode (`--exp-dir logs/<model_name>`):
     Directly reads Applio's standard `sliced_audios/`, `f0_voiced/` (or `f0/`), and `extracted/`
     directories produced by Applio's Preprocess & Extract steps, fine-tunes from `hsvc_base_48k.pth`
     (with frozen GRL content bottleneck + pretrained DualDomainDiscriminator), supports
     Applio's Stop Training PID tracking, Fresh Training (`--cleanup`), Resume, GPU Caching,
     TensorBoard logging, Save-Every-Epoch / Save-Only-Latest, and exports `<exp_dir>/<model_name>.pth`
     ready for auto-detected Inference & Realtime!
  2. Manifest Mode (`--manifest manifest.json --feat-dir features/`):
     Multi-speaker pretraining or custom dataset fine-tuning.
"""

import argparse
import copy
import datetime
import glob
import hashlib
import json
import os
import sys
import time

import numpy as np
import soundfile as sf
import soxr
import torch
import torch.nn.functional as F
import torchaudio
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from tqdm import tqdm

sys.path.insert(0, os.getcwd())
from backend.architectures.hsvc.pipeline import compute_energy_100hz_torch
from backend.architectures.hsvc import (
    DualDomainDiscriminator,
    HardenedSpectralSpeakerCritic,
    HSVCConfig,
    HSVCGenerator,
    HSVCLoss,
    UtteranceSpeakerAdversary,
    compute_10ms_log_rms,
)
from backend.train.losses import discriminator_loss, feature_loss, generator_loss


def linear_upsample_content(c50: np.ndarray, n_frames: int) -> np.ndarray:
    t = torch.from_numpy(c50.astype(np.float32)).T.unsqueeze(0)
    return F.interpolate(t, size=n_frames, mode="linear", align_corners=False)[0].T.numpy()


def _format_duration(seconds: float) -> str:
    sec = max(0, int(round(seconds)))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


class EpochRecorder:
    """Records elapsed time per epoch in Applio RVC's terminal logging format."""

    def __init__(self):
        self.last_time = time.time()

    def record(self) -> str:
        now_time = time.time()
        elapsed_time = round(now_time - self.last_time, 1)
        self.last_time = now_time
        elapsed_time_str = str(datetime.timedelta(seconds=int(elapsed_time)))
        current_time = datetime.datetime.now().strftime("%H:%M:%S")
        return f"time={current_time} | training_speed={elapsed_time_str}"


def _compute_sub_f0_noise_loss(
    y_hat: torch.Tensor,
    y_ref: torch.Tensor,
    f0_100hz: torch.Tensor,
    energy_db: torch.Tensor,
    sr: int,
    hop_in: int,
) -> torch.Tensor:
    """Penalize excess sub-fundamental noise energy (60 Hz .. 0.72*f0) on voiced singing frames."""
    n_fft = 2048 if sr >= 32000 else 1024
    hop = hop_in  # 10 ms frame alignment with f0_100hz
    win = torch.hann_window(n_fft, device=y_hat.device, dtype=torch.float32)
    sg = torch.stft(y_hat[:, 0].float(), n_fft, hop, n_fft, win, center=True, return_complex=True).abs().pow(2)
    sr_p = torch.stft(y_ref[:, 0].float(), n_fft, hop, n_fft, win, center=True, return_complex=True).abs().pow(2)
    T = min(sg.shape[-1], f0_100hz.shape[-1])
    sg, sr_p = sg[..., :T], sr_p[..., :T]
    f0_t = f0_100hz[:, :T].float()
    e_t = energy_db[:, :T].float()

    voiced_high = (f0_t > 220.0) & (e_t > -50.0)
    if not voiced_high.any():
        return y_hat.new_tensor(0.0)

    freqs = torch.linspace(0.0, sr / 2.0, n_fft // 2 + 1, device=y_hat.device, dtype=torch.float32).view(1, -1, 1)
    sub_mask = (freqs >= 60.0) & (freqs <= (0.72 * f0_t).unsqueeze(1)) & voiced_high.unsqueeze(1)
    if not sub_mask.any():
        return y_hat.new_tensor(0.0)

    # One-sided log-power excess penalty: never let noise branch leak louder than GT below f0
    sub_g = torch.log(sg.clamp_min(1e-10))
    sub_r = torch.log(sr_p.clamp_min(1e-10))
    excess = F.relu(sub_g - sub_r - 0.35)
    return (excess * sub_mask.float()).sum() / sub_mask.float().sum().clamp_min(1.0)


def _resolve_device(device_arg: str, gpu_arg: str) -> str:
    if gpu_arg is not None and str(gpu_arg).strip() != "":
        g = str(gpu_arg).strip()
        if g == "-" or not torch.cuda.is_available():
            return "cpu"
        first_gpu = g.split("-")[0].split(",")[0].strip()
        if first_gpu.isdigit():
            return f"cuda:{first_gpu}"
        return "cuda"
    if device_arg.startswith("cuda") and not torch.cuda.is_available():
        return "cpu"
    return device_arg


def _register_pid(exp_dir: str, add: bool = True):
    """Register/unregister process PID in Applio's config.json so Stop Training works cleanly."""
    if not exp_dir or not os.path.isdir(exp_dir):
        return
    cfg_path = os.path.join(exp_dir, "config.json")
    try:
        data = {}
        if os.path.isfile(cfg_path):
            with open(cfg_path, "r", encoding="utf-8") as f:
                data = json.load(f)
        pids = list(data.get("process_pids", []))
        pid = os.getpid()
        if add:
            if pid not in pids:
                pids.append(pid)
            data["process_pids"] = pids
        else:
            pids = [p for p in pids if p != pid]
            if pids:
                data["process_pids"] = pids
            else:
                data.pop("process_pids", None)
        with open(cfg_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=4)
    except Exception:
        pass


def _cleanup_exp_dir(exp_dir: str, model_name: str):
    """Delete previous HSVC weights, resume checkpoints, and tensorboard logs for Fresh Training."""
    if not exp_dir or not os.path.isdir(exp_dir):
        return
    patterns = [
        os.path.join(exp_dir, f"{model_name}*.pth"),
        os.path.join(exp_dir, "G_hsvc*.pt"),
        os.path.join(exp_dir, "events.out.tfevents.*"),
        os.path.join(exp_dir, "eval", "events.out.tfevents.*"),
    ]
    removed = 0
    for pat in patterns:
        for fp in glob.glob(pat):
            try:
                os.remove(fp)
                removed += 1
            except OSError:
                pass
    if removed:
        print(f"[HSVC] Fresh training cleanup removed {removed} previous file(s).", flush=True)


class ApplioExpHSVCDataset(Dataset):
    """Reads directly from an Applio `logs/<model_name>/` experiment directory.

    Automatically detects single-speaker or multi-speaker datasets via Applio's
    `filelist.txt` or `<sid>_<idx>.wav` filename prefixes so leaving Pretrained
    empty in Gradio trains a full multi-speaker HSVC pretrained model seamlessly.
    """

    def __init__(
        self,
        exp_dir: str,
        sr: int = 48000,
        hop_in: int = 480,
        crop_frames: int = 80,
        silence_aug_prob: float = 0.18,
        gain_aug_db: float = 0.0,
        sid: int = 0,
        cache_in_ram: bool = False,
        multi_speaker: bool = False,
    ):
        self.sr = sr
        self.hop_in = hop_in
        self.crop_frames = crop_frames
        self.silence_aug_prob = silence_aug_prob
        self.gain_aug_db = float(gain_aug_db)
        self.default_sid = sid
        self.cache_in_ram = cache_in_ram
        self._cache = {}

        wav_dir = os.path.join(exp_dir, "sliced_audios")
        feat_dir = os.path.join(exp_dir, "extracted")
        f0_dir = os.path.join(exp_dir, "f0_voiced")
        if not os.path.isdir(f0_dir):
            f0_dir = os.path.join(exp_dir, "f0")

        # Map stem -> sid from filelist.txt if present (Applio multi-speaker convention)
        filelist_sids = {}
        fl_path = os.path.join(exp_dir, "filelist.txt")
        if multi_speaker and os.path.isfile(fl_path):
            try:
                with open(fl_path, "r", encoding="utf-8") as fl:
                    for line in fl:
                        parts = line.strip().split("|")
                        if len(parts) >= 5 and parts[4].isdigit():
                            base = os.path.splitext(os.path.basename(parts[0]))[0]
                            if not base.startswith("mute"):
                                filelist_sids[base] = int(parts[4])
            except Exception:
                pass

        self.items = []
        self.total_duration_s = 0.0
        sids_seen = set()
        for wp in sorted(glob.glob(os.path.join(wav_dir, "*.wav"))):
            stem = os.path.splitext(os.path.basename(wp))[0]
            if stem.startswith("mute"):
                continue
            fp = os.path.join(feat_dir, f"{stem}.npy")
            f0p = os.path.join(f0_dir, f"{stem}.wav.npy")
            if not os.path.exists(f0p):
                f0p = os.path.join(f0_dir, f"{stem}.npy")
            if os.path.exists(fp) and os.path.exists(f0p):
                item_sid = self.default_sid
                if multi_speaker:
                    if stem in filelist_sids:
                        item_sid = filelist_sids[stem]
                    else:
                        prefix = stem.split("_")[0]
                        item_sid = int(prefix) if prefix.isdigit() else self.default_sid
                self.items.append((wp, fp, f0p, item_sid))
                sids_seen.add(item_sid)
                try:
                    self.total_duration_s += sf.info(wp).duration
                except Exception:
                    pass
        if not self.items:
            raise FileNotFoundError(
                f"No aligned (sliced_audios, extracted, f0_voiced) files found in {exp_dir}. "
                "Run Preprocess and Extract Features first."
            )
        self.unique_sids = sorted(sids_seen)
        self.max_sid = max(self.unique_sids) if self.unique_sids else 0
        try:
            first_sr = sf.info(self.items[0][0]).samplerate
            if first_sr != self.sr:
                print(
                    f"[HSVC] Warning: sliced_audios/ is {first_sr} Hz while training at {self.sr} Hz "
                    f"(resampling on the fly; frequencies above {first_sr / 2000.0:.1f} kHz will be empty).",
                    flush=True,
                )
        except Exception:
            pass

    def __len__(self):
        return len(self.items)

    def _load_item(self, idx):
        if self.cache_in_ram and idx in self._cache:
            return self._cache[idx]
        wp, fp, f0p, item_sid = self.items[idx]
        wav, file_sr = sf.read(wp, dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        if file_sr != self.sr:
            wav = soxr.resample(wav, file_sr, self.sr, quality="HQ").astype(np.float32)

        c50 = np.load(fp).astype(np.float32)
        f0 = np.load(f0p).astype(np.float32)
        n_frames = min(len(wav) // self.hop_in, len(f0))
        if n_frames < 10:
            n_frames = max(10, len(wav) // self.hop_in)
            wav = np.pad(wav, (0, max(0, n_frames * self.hop_in - len(wav))))
            f0 = np.pad(f0, (0, max(0, n_frames - len(f0))), mode="edge")
        wav = wav[: n_frames * self.hop_in]
        f0 = f0[:n_frames]
        vuv_conf = (f0 > 1.0).astype(np.float32)
        content = linear_upsample_content(c50, n_frames)

        e_t, hf_t = compute_energy_100hz_torch(torch.from_numpy(wav).unsqueeze(0), self.sr, n_frames)
        energy_db = e_t[0].numpy()
        hf_energy_db = hf_t[0].numpy()
        loaded = (content, f0, vuv_conf, energy_db, hf_energy_db, wav, item_sid)
        if self.cache_in_ram:
            self._cache[idx] = loaded
        return loaded

    def __getitem__(self, idx):
        content, f0, vuv_conf, energy_db, hf_energy_db, wav, item_sid = self._load_item(idx)
        return _crop_and_augment(
            content, f0, vuv_conf, energy_db, hf_energy_db, wav, item_sid,
            self.hop_in, self.crop_frames, self.silence_aug_prob, self.gain_aug_db,
        )


def _crop_and_augment(content, f0, vuv_conf, energy_db, hf_energy_db, wav, sid, hop_in, C, silence_aug_prob, gain_aug_db=0.0):
    n_frames = len(f0)
    if n_frames >= C:
        start = np.random.randint(0, n_frames - C + 1)
        end = start + C
        content, f0, vuv_conf = content[start:end], f0[start:end], vuv_conf[start:end]
        energy_db, hf_energy_db = energy_db[start:end], hf_energy_db[start:end]
        wav = wav[start * hop_in : end * hop_in]
    else:
        pad = C - n_frames
        content = np.pad(content, ((0, pad), (0, 0)), mode="constant")
        f0 = np.pad(f0, (0, pad), mode="constant")
        vuv_conf = np.pad(vuv_conf, (0, pad), mode="constant")
        energy_db = np.pad(energy_db, (0, pad), mode="constant", constant_values=-100.0)
        hf_energy_db = np.pad(hf_energy_db, (0, pad), mode="constant", constant_values=-100.0)
        wav = np.pad(wav, (0, pad * hop_in), mode="constant")

    if gain_aug_db > 0.0:
        peak = float(np.max(np.abs(wav)))
        max_gain_db = min(gain_aug_db, 20.0 * np.log10(0.96 / max(peak, 1e-4)))
        g_db = float(np.random.uniform(-gain_aug_db, max(-gain_aug_db, max_gain_db)))
        lin_g = float(10.0 ** (g_db / 20.0))
        wav = (wav * lin_g).astype(np.float32)
        energy_db = np.clip(energy_db + g_db, -120.0, 0.0).astype(np.float32)
        hf_energy_db = np.clip(hf_energy_db + g_db, -120.0, 0.0).astype(np.float32)

    if np.random.rand() < silence_aug_prob and C >= 30:
        sil_len = np.random.randint(12, min(28, C - 4))
        sil_start = np.random.randint(0, C - sil_len)
        sil_end = sil_start + sil_len
        f0, vuv_conf = f0.copy(), vuv_conf.copy()
        energy_db, hf_energy_db, wav = energy_db.copy(), hf_energy_db.copy(), wav.copy()
        if np.random.rand() < 0.5:
            content = content.copy()
            content[sil_start:sil_end] = 0.0
        f0[sil_start:sil_end] = 0.0
        vuv_conf[sil_start:sil_end] = 0.0
        floor_db = np.random.uniform(-100.0, -72.0)
        energy_db[sil_start:sil_end] = floor_db
        hf_energy_db[sil_start:sil_end] = floor_db
        fade_n = min(240, (sil_end - sil_start) * hop_in // 4)
        s_samp, e_samp = sil_start * hop_in, sil_end * hop_in
        wav[s_samp:e_samp] = 0.0
        if s_samp >= fade_n:
            wav[s_samp - fade_n : s_samp] *= np.linspace(1.0, 0.0, fade_n, dtype=np.float32)
        if e_samp + fade_n <= len(wav):
            wav[e_samp : e_samp + fade_n] *= np.linspace(0.0, 1.0, fade_n, dtype=np.float32)

    return (
        torch.from_numpy(content.copy()),
        torch.from_numpy(f0.copy()),
        torch.from_numpy(vuv_conf.copy()),
        torch.from_numpy(energy_db.copy()),
        torch.from_numpy(hf_energy_db.copy()),
        torch.from_numpy(wav.copy()).unsqueeze(0),
        int(sid),
    )


class CachedHSVCDataset(Dataset):
    """Loads pre-extracted 48 kHz audio and aligned 100 Hz .npz features (flat or 256-bucket sharded)."""

    def __init__(self, items, feat_dir: str, hop_in: int = 480, crop_frames: int = 80, silence_aug_prob: float = 0.18, gain_aug_db: float = 3.0):
        self.items = []
        for it in items:
            cid = it["id"]
            b = hashlib.md5(cid.encode("utf-8")).hexdigest()[:2]
            fp = os.path.join(feat_dir, b, f"{cid}.npz")
            if not os.path.exists(fp):
                fp = os.path.join(feat_dir, f"{cid}.npz")
            if os.path.exists(fp):
                self.items.append((it, fp))
        self.hop_in = hop_in
        self.crop_frames = crop_frames
        self.silence_aug_prob = silence_aug_prob
        self.gain_aug_db = float(gain_aug_db)
        self.total_duration_s = float(sum(it.get("duration", 0.0) for it, _ in self.items))
        self.unique_sids = sorted({int(it["sid"]) for it, _ in self.items})
        self.max_sid = max(self.unique_sids) if self.unique_sids else 0

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        it, fp = self.items[idx]
        wav, _ = sf.read(it["path"], dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        d = np.load(fp)
        n_frames = int(d["n_frames"])
        wav = wav[: n_frames * self.hop_in]
        if "content_q" in d.files:
            c50 = d["content_q"].astype(np.float32) * d["content_scale"].astype(np.float32)[:, None]
        else:
            c50 = d["content_50hz"].astype(np.float32)
        content = linear_upsample_content(c50, n_frames)
        f0 = d["f0_100hz"].astype(np.float32)[:n_frames]
        vuv_conf = d["vuv_conf"].astype(np.float32)[:n_frames]
        energy_db = d["energy_db"].astype(np.float32)[:n_frames]
        hf_energy_db = d["hf_energy_db"].astype(np.float32)[:n_frames]
        return _crop_and_augment(
            content, f0, vuv_conf, energy_db, hf_energy_db, wav, int(it["sid"]),
            self.hop_in, self.crop_frames, self.silence_aug_prob, self.gain_aug_db,
        )


@torch.no_grad()
def update_ema(ema_model: torch.nn.Module, model: torch.nn.Module, decay: float = 0.995):
    for ep, p in zip(ema_model.parameters(), model.parameters()):
        ep.data.mul_(decay).add_(p.data, alpha=1.0 - decay)


def train_hsvc(
    output_dir: str,
    model_name: str = "hsvc_model",
    exp_dir: str = "",
    manifest_path: str = "",
    feat_dir: str = "",
    config_path: str = "backend/architectures/hsvc/configs/48000_base.json",
    base_package: str = "",
    base_discriminator: str = "",
    epochs: int = 0,
    steps: int = 800,
    save_every_epoch: int = 10,
    save_only_latest: bool = False,
    save_every_weights: bool = True,
    cleanup: bool = False,
    cache_data_in_gpu: bool = False,
    fp16_export: bool = False,
    sample_rate: int = 0,
    batch_size: int = 6,
    device: str = "cuda",
    content_anchor_weight: float = -1.0,
    content_anchor_hinge: float = -1.0,
):
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    elif device.startswith("cuda"):
        device = "cpu"

    with open(config_path) as f:
        cfg_json = json.load(f)
    os.makedirs(output_dir, exist_ok=True)
    if cleanup:
        _cleanup_exp_dir(output_dir, model_name)

    _register_pid(exp_dir or output_dir, add=True)
    tb = None

    try:
        from backend.architectures.hsvc.tensorboard_logger import HSVCTensorBoardLogger

        tcfg = cfg_json["train"]
        mcfg = HSVCConfig.from_dict(cfg_json["model"])
        torch.manual_seed(tcfg["seed"])
        np.random.seed(tcfg["seed"])

        finetune_mode = bool(base_package and os.path.isfile(base_package))
        if not finetune_mode:
            mcfg.use_spec_res = False
            if sample_rate and int(sample_rate) != mcfg.sample_rate:
                for k, v in HSVCConfig.stft_params_for_sr(int(sample_rate), ref_sr=mcfg.ref_sample_rate).items():
                    setattr(mcfg, k, v)

        # Build dataset first so scratch pretraining can auto-size num_speakers from Gradio multi-speaker datasets
        speaker_map = {model_name: 0}
        manifest = None
        if exp_dir:
            ds = ApplioExpHSVCDataset(
                exp_dir,
                sr=int(sample_rate) if (finetune_mode and sample_rate) else mcfg.sample_rate,
                hop_in=(int(sample_rate) // 100) if (finetune_mode and sample_rate) else mcfg.hop_in,
                crop_frames=tcfg["crop_frames"],
                silence_aug_prob=tcfg["silence_aug_prob"],
                gain_aug_db=float(tcfg.get("gain_aug_db", 3.0)),
                sid=0,
                cache_in_ram=bool(cache_data_in_gpu),
                multi_speaker=(not finetune_mode),
            )
            if (not finetune_mode) and len(ds.unique_sids) > 1:
                speaker_map = {f"spk_{s}": s for s in ds.unique_sids}
                mcfg.num_speakers = max(mcfg.num_speakers, ds.max_sid + 64)
            num_workers = 0 if cache_data_in_gpu else 2
            loader = DataLoader(
                ds,
                batch_size=min(batch_size, len(ds)),
                shuffle=True,
                num_workers=num_workers,
                pin_memory=device.startswith("cuda"),
                drop_last=False,
            )
            use_swap = (not finetune_mode) and (len(ds.unique_sids) > 1)
            if epochs > 0:
                steps = max(1, epochs * max(1, len(loader)))
        else:
            with open(manifest_path) as f:
                manifest = json.load(f)
            speaker_map = manifest.get("speaker_to_id", {model_name: 0})
            ds = CachedHSVCDataset(
                manifest["train"],
                feat_dir,
                hop_in=mcfg.hop_in,
                crop_frames=tcfg["crop_frames"],
                silence_aug_prob=tcfg["silence_aug_prob"],
                gain_aug_db=float(tcfg.get("gain_aug_db", 3.0)),
            )
            if not finetune_mode:
                mcfg.num_speakers = max(mcfg.num_speakers, int(manifest.get("num_speakers", ds.max_sid + 1)) + 64)
            weights = [2.5 if str(it.get("domain", "")).startswith("singing") else 1.0 for it, _ in ds.items]
            sampler = WeightedRandomSampler(weights, num_samples=max(len(ds) * 4, batch_size * 4), replacement=True)
            loader = DataLoader(ds, batch_size=batch_size, sampler=sampler, num_workers=4, pin_memory=device.startswith("cuda"), drop_last=True)
            use_swap = (not finetune_mode) and (len(ds.unique_sids) > 1)

        if finetune_mode:
            net_g, spk_map = HSVCGenerator.from_package(base_package, device=device)
            if sample_rate and int(sample_rate) != net_g.config.sample_rate:
                net_g.adapt_sample_rate(int(sample_rate))
                print(
                    f"[HSVC] Adapted universal pretrained ({net_g.config.ref_sample_rate} Hz) -> "
                    f"{net_g.config.sample_rate} Hz (hop={net_g.config.hop_in}/{net_g.config.hop_dec}, fft={net_g.config.n_fft_dec})",
                    flush=True,
                )
            mcfg = net_g.config
            net_g.train()
            n_trained = max(1, len(spk_map))
            if exp_dir:
                with torch.no_grad():
                    net_g.timbre_bank.global_emb.weight[0] = net_g.timbre_bank.global_emb.weight[:n_trained].mean(dim=0)
                    net_g.timbre_bank.proto_values.weight[0] = net_g.timbre_bank.proto_values.weight[:n_trained].mean(dim=0)
            # Preserve GRL-purified speaker-invariant content bottleneck!
            for mod in (net_g.content_norm, net_g.content_down):
                for p in mod.parameters():
                    p.requires_grad_(False)
            print(f"[HSVC] Fine-tuning from base package: {base_package}", flush=True)
        else:
            net_g = HSVCGenerator(mcfg).to(device)
            print(
                f"[HSVC] Pretraining from scratch ({config_path}, sr={mcfg.sample_rate} Hz, "
                f"speakers={len(speaker_map)}, swap={'on' if use_swap else 'off'}, use_spec_res={mcfg.use_spec_res})",
                flush=True,
            )

        ema_g = copy.deepcopy(net_g).eval()
        for p in ema_g.parameters():
            p.requires_grad_(False)

        net_d = DualDomainDiscriminator().to(device)
        if base_discriminator and os.path.isfile(base_discriminator):
            d_ck = torch.load(base_discriminator, map_location="cpu", weights_only=False)
            net_d.load_state_dict(d_ck.get("model", d_ck.get("net_d", d_ck)))
            print(f"[HSVC] Loaded pretrained DualDomainDiscriminator: {base_discriminator}", flush=True)

        criterion = HSVCLoss(sr=mcfg.sample_rate, hop_in=mcfg.hop_in).to(device)

        ca_weight = float(tcfg.get("content_anchor_weight", 6.0)) if content_anchor_weight < 0 else float(content_anchor_weight)
        ca_hinge = float(tcfg.get("content_anchor_hinge", 0.84)) if content_anchor_hinge < 0 else float(content_anchor_hinge)
        content_anchor = None
        cv_resampler = None
        spk_adv = None
        spk_critic = None
        optim_sc = None

        if use_swap:
            spk_adv = UtteranceSpeakerAdversary(mcfg.bottleneck_dim, mcfg.num_speakers).to(device)
            spk_critic = HardenedSpectralSpeakerCritic(mcfg.num_speakers, sr=mcfg.sample_rate).to(device)
            optim_sc = torch.optim.AdamW(spk_critic.parameters(), lr=1e-3, betas=(0.9, 0.99), weight_decay=1e-4)
            spk_f0_lists = {}
            seen_per_spk = {}
            if exp_dir:
                for _, _, f0p, item_sid in ds.items:
                    if seen_per_spk.get(item_sid, 0) >= 12:
                        continue
                    seen_per_spk[item_sid] = seen_per_spk.get(item_sid, 0) + 1
                    f0_v = np.load(f0p).astype(np.float32)
                    v = f0_v[f0_v > 50.0]
                    if len(v) > 5:
                        spk_f0_lists.setdefault(int(item_sid), []).append(float(np.median(v)))
            else:
                for it, fp in ds.items:
                    item_sid = int(it["sid"])
                    if seen_per_spk.get(item_sid, 0) >= 12:
                        continue
                    seen_per_spk[item_sid] = seen_per_spk.get(item_sid, 0) + 1
                    f0_v = np.load(fp)["f0_100hz"]
                    v = f0_v[f0_v > 50.0]
                    if len(v) > 5:
                        spk_f0_lists.setdefault(item_sid, []).append(float(np.median(v)))
            spk_med_f0 = torch.full((mcfg.num_speakers,), 180.0, device=device)
            for k, vals in spk_f0_lists.items():
                spk_med_f0[k] = float(np.median(vals))
            valid_sids_t = torch.tensor(sorted(spk_f0_lists.keys()) or ds.unique_sids, dtype=torch.long, device=device)
            if ca_weight > 0.0:
                try:
                    from backend.lib.utils import load_embedding

                    content_anchor = load_embedding("contentvec").to(device).eval()
                    for p in content_anchor.parameters():
                        p.requires_grad_(False)
                    cv_resampler = torchaudio.transforms.Resample(mcfg.sample_rate, 16000).to(device)
                    print(f"[HSVC] Hinged ContentVec phonetic anchor enabled (weight={ca_weight}, hinge={ca_hinge})", flush=True)
                except Exception as exc:
                    print(f"[HSVC] Could not load ContentVec anchor ({exc}); continuing without phonetic anchor.", flush=True)
            optim_g = torch.optim.AdamW(list(net_g.parameters()) + list(spk_adv.parameters()), lr=tcfg["learning_rate"], betas=tuple(tcfg["betas"]), weight_decay=tcfg["weight_decay"])
        elif not finetune_mode:
            backbone_named_params = []
            backbone_init = None
            optim_g = torch.optim.AdamW(net_g.parameters(), lr=tcfg["learning_rate"], betas=tuple(tcfg["betas"]), weight_decay=tcfg["weight_decay"])
        else:
            backbone_named_params = [
                (n, p) for n, p in net_g.named_parameters() if p.requires_grad and not n.startswith("timbre_bank.")
            ]
            backbone_init = {n: p.detach().clone() for n, p in backbone_named_params}
            optim_g = torch.optim.AdamW(
                [
                    {"params": net_g.timbre_bank.parameters(), "lr": tcfg["finetune_timbre_lr"]},
                    {"params": [p for _, p in backbone_named_params], "lr": tcfg["finetune_backbone_lr"]},
                ],
                betas=tuple(tcfg["betas"]),
                weight_decay=tcfg["weight_decay"],
            )
        if use_swap:
            backbone_named_params = []
            backbone_init = None

        l2_sp_weight = float(tcfg.get("finetune_l2_sp_weight", 5e-4)) if finetune_mode else 0.0
        ft_adv_max = float(tcfg.get("finetune_adv_weight", 0.35))
        ft_disc_lr = float(tcfg.get("finetune_disc_lr", 5e-5))

        optim_d = torch.optim.AdamW(net_d.parameters(), lr=ft_disc_lr if finetune_mode else tcfg["disc_learning_rate"], betas=tuple(tcfg["betas"]), weight_decay=tcfg["weight_decay"])
        sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(optim_g, T_max=max(steps, 1), eta_min=tcfg["finetune_backbone_lr"] * 0.1)
        sched_d = torch.optim.lr_scheduler.CosineAnnealingLR(optim_d, T_max=max(steps, 1), eta_min=5e-6 if finetune_mode else 1e-5)

        step = 0
        epoch_idx = 0
        lowest_value = {"step": 0, "value": float("inf"), "epoch": 0}
        resume_ckpt = os.path.join(output_dir, "G_hsvc_latest.pt")
        if (not cleanup) and os.path.isfile(resume_ckpt):
            try:
                ck = torch.load(resume_ckpt, map_location="cpu", weights_only=False)
                net_g.load_state_dict(ck["net_g"])
                ema_g.load_state_dict(ck["ema_g"])
                net_d.load_state_dict(ck["net_d"])
                if use_swap and "spk_adv" in ck and "spk_critic" in ck:
                    spk_adv.load_state_dict(ck["spk_adv"])
                    spk_critic.load_state_dict(ck["spk_critic"])
                    if "optim_sc" in ck:
                        optim_sc.load_state_dict(ck["optim_sc"])
                optim_g.load_state_dict(ck["optim_g"])
                optim_d.load_state_dict(ck["optim_d"])
                step = int(ck.get("step", 0))
                epoch_idx = int(ck.get("epoch", 0))
                if isinstance(ck.get("lowest_value"), dict):
                    lowest_value.update(ck["lowest_value"])
                print(f"[HSVC] Resumed training from epoch {epoch_idx}, step {step}.", flush=True)
            except Exception as e:
                print(f"[HSVC] Could not resume from {resume_ckpt} ({e}); starting fresh.", flush=True)

        disc_samples = tcfg["disc_frames"] * mcfg.hop_in
        adv_warmup = 0 if (finetune_mode and base_discriminator and os.path.isfile(base_discriminator)) else (50 if finetune_mode else tcfg["adv_warmup_steps"])
        dataset_length_str = _format_duration(getattr(ds, "total_duration_s", 0.0))
        creation_date = datetime.datetime.now().isoformat()

        def _make_meta(ep: int, st: int) -> dict:
            return {
                "model_name": model_name,
                "epoch": ep,
                "step": st,
                "creation_date": creation_date,
                "dataset_length": dataset_length_str,
                "author": "Applio HSVC",
            }

        def _save_resume(ep: int, st: int):
            payload = {
                "epoch": ep,
                "step": st,
                "lowest_value": lowest_value,
                "net_g": net_g.state_dict(),
                "ema_g": ema_g.state_dict(),
                "net_d": net_d.state_dict(),
                "optim_g": optim_g.state_dict(),
                "optim_d": optim_d.state_dict(),
            }
            if use_swap and spk_adv is not None and spk_critic is not None and optim_sc is not None:
                payload["spk_adv"] = spk_adv.state_dict()
                payload["spk_critic"] = spk_critic.state_dict()
                payload["optim_sc"] = optim_sc.state_dict()
            torch.save(payload, resume_ckpt)
            if not save_only_latest:
                torch.save(payload, os.path.join(output_dir, f"G_hsvc_{ep}e_{st}s.pt"))

        def _export_disc(path: str, st: int):
            torch.save({"architecture": "hsvc_disc", "step": st, "model": net_d.state_dict()}, path)

        t0 = time.time()
        tb_dir = os.path.join(output_dir, "eval")
        os.makedirs(tb_dir, exist_ok=True)
        tb = HSVCTensorBoardLogger(tb_dir, sample_rate=mcfg.sample_rate, hop_in=mcfg.hop_in)
        tb.log_run_summary(
            {
                "Model Name": model_name,
                "Architecture": f"HSVC ({'Fine-Tune' if finetune_mode else 'Pretrain from Scratch'})",
                "Sample Rate": f"{mcfg.sample_rate} Hz (use_spec_res={mcfg.use_spec_res})",
                "Parameters": f"G={sum(p.numel() for p in net_g.parameters())/1e6:.2f}M · D={sum(p.numel() for p in net_d.parameters())/1e6:.2f}M",
                "Dataset": f"{len(ds):,} clips ({dataset_length_str}) · {len(speaker_map)} speaker(s)",
                "Training": f"{steps:,} steps · batch_size={batch_size} · swap={'on' if use_swap else 'off'}",
                "Device": torch.cuda.get_device_name(0) if device.startswith("cuda") and torch.cuda.is_available() else device,
            },
            use_swap=use_swap,
        )
        print(
            f"[HSVC] Training '{model_name}' on {device} for {steps} steps "
            f"({len(ds)} clips, {dataset_length_str}, batch_size={batch_size})...",
            flush=True,
        )

        use_amp = device.startswith("cuda")
        amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
        use_scaler = use_amp and (amp_dtype == torch.float16)
        scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
        epoch_recorder = EpochRecorder()
        preview_sample = None
        last_swap_tb = {}
        last_loss_g_val = 0.0
        saved_ep_paths = set()
        while step < steps:
            epoch_idx += 1
            ep_loss_g_sum = 0.0
            ep_batches = 0
            with tqdm(
                total=min(len(loader), max(1, steps - step)),
                leave=False,
                mininterval=0.5,
            ) as pbar:
                for batch in loader:
                    if step >= steps:
                        break
                    step_t0 = time.perf_counter()
                    content, f0, vuv_conf, energy_db, hf_energy_db, wave, sid = [b.to(device, non_blocking=True) for b in batch]
                    active_mask = (energy_db > -55.0).float()
                    if preview_sample is None:
                        preview_sample = (
                            content[:1].detach().cpu(),
                            f0[:1].detach().cpu(),
                            vuv_conf[:1].detach().cpu(),
                            energy_db[:1].detach().cpu(),
                            hf_energy_db[:1].detach().cpu(),
                            wave[:1].detach().cpu(),
                            sid[:1].detach().cpu(),
                        )

                    if use_swap and (step < 70000 or step % 2 == 0):
                        spk_critic.requires_grad_(True); spk_critic.train()
                        sc_logits_real, _ = spk_critic(wave, active_mask, apply_specaug=True)
                        loss_sc = F.cross_entropy(sc_logits_real, sid, label_smoothing=0.1)
                        optim_sc.zero_grad(set_to_none=True); loss_sc.backward(); optim_sc.step()
                        with torch.no_grad():
                            spk_critic.eval()
                            _, clean_emb = spk_critic(wave, active_mask, apply_specaug=False)
                            spk_critic.update_centroids(clean_emb, sid)
                        last_swap_tb["speaker_critic_acc"] = float((sc_logits_real.argmax(-1) == sid).float().mean().item())

                    if (not finetune_mode) and np.random.rand() < 0.35:
                        c_scale = 1.0 + 0.05 * torch.randn(content.shape[0], 1, content.shape[-1], device=device)
                        content_g = content * c_scale + 0.025 * torch.randn_like(content)
                    else:
                        content_g = content

                    with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
                        y_hat, z_content, _ = net_g(content_g, f0, vuv_conf, energy_db, hf_energy_db, sid, return_bottleneck=True)

                    total_s = wave.shape[-1]
                    d_start = int(np.random.randint(0, total_s - disc_samples + 1)) if total_s > disc_samples else 0
                    wave_d, yhat_d = wave[..., d_start : d_start + disc_samples], y_hat[..., d_start : d_start + disc_samples]

                    if finetune_mode:
                        adv_weight = ft_adv_max * min(1.0, max(0.0, (step - adv_warmup) / 200.0))
                    else:
                        adv_weight = min(1.0, max(0.0, (step - adv_warmup) / 1000.0))
                    loss_d_val = 0.0
                    grad_norm_d = None
                    if step >= adv_warmup:
                        with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
                            y_d_r, y_d_g, _, _ = net_d(wave_d, yhat_d.detach())
                            loss_d, _, _ = discriminator_loss(y_d_r, y_d_g)
                        loss_d_val = float(loss_d.item())
                        # Adaptive D throttling during fine-tuning prevents D from overpowering G on 40+ epochs
                        if (not finetune_mode) or (loss_d_val >= 0.35):
                            optim_d.zero_grad(set_to_none=True)
                            if use_scaler:
                                scaler.scale(loss_d).backward()
                                scaler.unscale_(optim_d)
                                grad_norm_d = float(torch.nn.utils.clip_grad_norm_(net_d.parameters(), 10.0))
                                scaler.step(optim_d)
                            else:
                                loss_d.backward()
                                grad_norm_d = float(torch.nn.utils.clip_grad_norm_(net_d.parameters(), 10.0))
                                optim_d.step()

                    losses = criterion(wave, y_hat, energy_db=energy_db)
                    loss_g1 = (
                        28.0 * losses["mel"] + 8.0 * losses["stft_mag"] + 4.0 * losses["stft_sc"]
                        + 6.0 * losses["delta"] + 3.0 * losses["rms"] + 35.0 * losses["silence"]
                    )
                    if finetune_mode:
                        loss_sub_f0 = _compute_sub_f0_noise_loss(y_hat, wave, f0, energy_db, mcfg.sample_rate, mcfg.hop_in)
                        loss_g1 = loss_g1 + 2.5 * loss_sub_f0
                        if backbone_init is not None and l2_sp_weight > 0.0:
                            l2_sp = sum((p - backbone_init[n]).pow(2).sum() for n, p in backbone_named_params)
                            loss_g1 = loss_g1 + l2_sp_weight * l2_sp
                    if use_swap:
                        grl_ramp = min(1.0, step / 4000.0)
                        grl_lam = float(tcfg.get("grl_weight", 0.25)) * grl_ramp
                        u_logits = spk_adv(z_content.float(), active_mask, lambd=grl_lam)
                        loss_grl = F.cross_entropy(u_logits, sid)
                        spk_critic.requires_grad_(False); spk_critic.eval()
                        sc_logits_r, sc_emb_r = spk_critic(y_hat, active_mask, apply_specaug=False)
                        loss_spk_r = (
                            0.35 * F.cross_entropy(sc_logits_r, sid, label_smoothing=0.1)
                            + 1.5 * (1.0 - F.cosine_similarity(sc_emb_r, spk_critic.centroids[sid], dim=-1)).mean()
                        )
                        loss_g1 = loss_g1 + 0.80 * loss_grl + (0.45 if adv_weight > 0.0 else 0.25) * loss_spk_r
                        last_swap_tb["grl_loss"] = float(loss_grl.item())
                        last_swap_tb["grl_lambda"] = float(grl_lam)

                    adv_gen_val = 0.0
                    feat_match_val = 0.0
                    if step >= adv_warmup and adv_weight > 0.0:
                        net_d.requires_grad_(False)
                        with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
                            _, y_d_g, fmap_r, fmap_g = net_d(wave_d, yhat_d)
                        l_gen = generator_loss(y_d_g)[0]
                        l_fm = feature_loss(fmap_r, fmap_g)
                        adv_gen_val = float(l_gen.item())
                        feat_match_val = float(l_fm.item())
                        loss_g1 = loss_g1 + adv_weight * (l_gen + 1.5 * l_fm)
                        net_d.requires_grad_(True)

                    optim_g.zero_grad(set_to_none=True)
                    if use_scaler:
                        scaler.scale(loss_g1).backward()
                    else:
                        loss_g1.backward()

                    if use_swap and step >= tcfg["swap_start_steps"] and (step % tcfg.get("swap_every", 2) == 0):
                        from backend.architectures.hsvc.pretrain import compute_band_log_energy

                        rand_idx = torch.randint(0, len(valid_sids_t), (sid.shape[0],), device=device)
                        tgt_sid = valid_sids_t[rand_idx]
                        tgt_sid = torch.where(tgt_sid == sid, valid_sids_t[(rand_idx + 1) % len(valid_sids_t)], tgt_sid)
                        use_unshifted = ((step // max(1, int(tcfg.get("swap_every", 2)))) % 2 == 0)
                        if use_unshifted:
                            ratio = torch.ones_like(sid, dtype=torch.float32)
                        else:
                            ratio = (spk_med_f0[tgt_sid] / spk_med_f0[sid].clamp_min(60.0)).clamp(0.65, 1.55)
                        with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
                            y_swap = net_g(content_g, f0 * ratio.unsqueeze(1), vuv_conf, energy_db, hf_energy_db, tgt_sid)
                        sc_logits_s, sc_emb_s = spk_critic(y_swap, active_mask, apply_specaug=True)
                        loss_swap_ce = F.cross_entropy(sc_logits_s, tgt_sid, label_smoothing=0.1)
                        loss_swap_cos = (1.0 - F.cosine_similarity(sc_emb_s, spk_critic.centroids[tgt_sid], dim=-1)).mean()
                        loss_swap_rms_48k = F.l1_loss(compute_10ms_log_rms(y_swap, mcfg.hop_in), compute_10ms_log_rms(wave, mcfg.hop_in))
                        if cv_resampler is not None:
                            ys_16k_all = cv_resampler(y_swap[:, 0].float())
                            with torch.no_grad():
                                w_16k_all = cv_resampler(wave[:, 0].float())
                            loss_swap_rms_16k = F.l1_loss(
                                compute_10ms_log_rms(ys_16k_all.unsqueeze(1), 160),
                                compute_10ms_log_rms(w_16k_all.unsqueeze(1), 160),
                            )
                            loss_swap_rms = 2.0 * loss_swap_rms_48k + 1.5 * loss_swap_rms_16k
                        else:
                            ys_16k_all = w_16k_all = None
                            loss_swap_rms = 2.0 * loss_swap_rms_48k
                        e_sub_s, e_low_s, e_mid_s, e_hf_s = compute_band_log_energy(y_swap, sr=mcfg.sample_rate, frame_mask_bt=active_mask)
                        with torch.no_grad():
                            e_sub_w, e_low_w, e_mid_w, e_hf_w = compute_band_log_energy(wave, sr=mcfg.sample_rate, frame_mask_bt=active_mask)
                        hf_tilt_s, hf_tilt_w = e_hf_s - e_mid_s, e_hf_w - e_mid_w
                        loss_swap_hf = (
                            1.2 * F.relu(hf_tilt_s - hf_tilt_w - 2.0).mean()
                            + 0.4 * F.relu(hf_tilt_w - hf_tilt_s - 6.0).mean()
                            + 0.8 * F.relu(e_hf_s - e_hf_w - 3.0).mean()
                        )
                        if use_unshifted:
                            voiced_mask = ((f0 > 50.0) & (energy_db > -45.0)).float()
                            ev_sub_s, ev_low_s, _, _ = compute_band_log_energy(y_swap, sr=mcfg.sample_rate, frame_mask_bt=voiced_mask)
                            with torch.no_grad():
                                ev_sub_w, ev_low_w, _, _ = compute_band_log_energy(wave, sr=mcfg.sample_rate, frame_mask_bt=voiced_mask)
                            f0_has_sub = ((f0 > 50.0) & (f0 < 165.0) & (energy_db > -45.0)).float().mean(dim=1) > 0.12
                            f0_has_low = voiced_mask.mean(dim=1) > 0.15
                            loss_sub = (F.relu((ev_sub_w - ev_sub_s) - 9.0) * f0_has_sub.float()).sum() / f0_has_sub.float().sum().clamp_min(1.0)
                            loss_low = (F.relu((ev_low_w - ev_low_s) - 6.0) * f0_has_low.float()).sum() / f0_has_low.float().sum().clamp_min(1.0)
                            loss_swap_low = 1.0 * loss_sub + 0.6 * loss_low
                            last_swap_tb["swap_sub_gap_db"] = float((ev_sub_s - ev_sub_w).mean().item())
                        else:
                            loss_swap_low = torch.tensor(0.0, device=device)
                        net_d.requires_grad_(False)
                        with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
                            _, y_d_s, _, _ = net_d(wave_d, y_swap[..., d_start : d_start + disc_samples])
                        loss_swap_adv = generator_loss(y_d_s)[0]
                        net_d.requires_grad_(True)
                        swap_ramp = min(1.0, (step - tcfg["swap_start_steps"]) / 3000.0)
                        swap_loss = (
                            0.70 * loss_swap_ce
                            + 2.8 * loss_swap_cos
                            + loss_swap_rms
                            + 1.5 * loss_swap_adv
                            + 1.5 * loss_swap_hf
                            + 1.2 * loss_swap_low
                        )
                        if content_anchor is not None and ys_16k_all is not None:
                            n_ca = min(6, y_swap.shape[0])
                            with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
                                cv_swap = content_anchor(ys_16k_all[:n_ca])["last_hidden_state"]
                                with torch.no_grad():
                                    cv_ref = content_anchor(w_16k_all[:n_ca])["last_hidden_state"]
                            m_cv = F.interpolate(active_mask[:n_ca].unsqueeze(1), size=cv_swap.shape[1], mode="nearest")[:, 0]
                            cos_c = F.cosine_similarity(cv_swap.float(), cv_ref.float(), dim=-1)
                            loss_swap_content = (F.relu(ca_hinge - cos_c) * m_cv).sum() / m_cv.sum().clamp_min(1.0)
                            swap_loss = swap_loss + ca_weight * loss_swap_content
                            last_swap_tb["swap_phonetic_cos"] = float((cos_c * m_cv).sum().item() / m_cv.sum().clamp_min(1.0).item())
                        last_swap_tb["swap_target_acc"] = float((sc_logits_s.argmax(-1) == tgt_sid).float().mean().item())
                        last_swap_tb["swap_hf_gap_db"] = float((e_hf_s - e_hf_w).mean().item())
                        last_swap_tb["swap_rms_loss"] = float(loss_swap_rms.item())
                        last_swap_tb["swap_adv_loss"] = float(loss_swap_adv.item())
                        if use_scaler:
                            scaler.scale(swap_ramp * swap_loss).backward()
                        else:
                            (swap_ramp * swap_loss).backward()

                    if use_scaler:
                        scaler.unscale_(optim_g)
                        grad_norm_g = float(torch.nn.utils.clip_grad_norm_(net_g.parameters(), 10.0))
                        scaler.step(optim_g)
                        scaler.update()
                    else:
                        grad_norm_g = float(torch.nn.utils.clip_grad_norm_(net_g.parameters(), 10.0))
                        optim_g.step()
                    sched_g.step()
                    if step >= adv_warmup:
                        sched_d.step()
                    update_ema(ema_g, net_g, decay=min(0.995 if finetune_mode else tcfg["ema_decay"], (1.0 + step) / (10.0 + step)))
                    step += 1
                    step_ms = (time.perf_counter() - step_t0) * 1000.0
                    last_loss_g_val = float(loss_g1.item())
                    ep_loss_g_sum += last_loss_g_val
                    ep_batches += 1

                    if tb.enabled and (step == 1 or step % 25 == 0 or step == steps):
                        tb.log_step_scalars(
                            step=step,
                            losses=losses,
                            loss_g_total=last_loss_g_val,
                            loss_d=loss_d_val,
                            adv_gen=adv_gen_val,
                            feat_match=feat_match_val,
                            adv_weight=adv_weight,
                            optim_g=optim_g,
                            optim_d=optim_d,
                            grad_norm_g=grad_norm_g,
                            grad_norm_d=grad_norm_d,
                            step_ms=step_ms,
                            batch_audio_sec=float(wave.shape[0] * wave.shape[-1]) / float(mcfg.sample_rate),
                            epoch=epoch_idx,
                            wave_sample=wave[0],
                            yhat_sample=y_hat[0],
                            energy_sample=energy_db[0],
                            swap_metrics=last_swap_tb if use_swap else None,
                        )

                    if tb.enabled and preview_sample is not None and (step == 1 or step % 500 == 0 or step == steps):
                        swap_sid_p = None
                        if use_swap and len(valid_sids_t) > 1:
                            src_s = int(preview_sample[6][0].item())
                            alt = [int(x) for x in valid_sids_t.tolist() if int(x) != src_s]
                            if alt:
                                swap_sid_p = torch.tensor([alt[0]], dtype=torch.long)
                        tb.log_media_preview(step, ema_g, *preview_sample, swap_sid_1=swap_sid_p)

                    pbar.set_description_str(f"epoch={epoch_idx} | step={step}", refresh=False)
                    pbar.update(1)
                pbar.refresh()

            avg_ep_loss_g = ep_loss_g_sum / max(1, ep_batches)
            if avg_ep_loss_g < lowest_value["value"]:
                lowest_value["value"] = avg_ep_loss_g
                lowest_value["epoch"] = epoch_idx
                lowest_value["step"] = step
            lowest_value_rounded = round(lowest_value["value"], 3)
            record = f"{model_name} | epoch={epoch_idx} | step={step} | {epoch_recorder.record()}"
            if epoch_idx > 1:
                record = (
                    record
                    + f" | lowest_value={lowest_value_rounded} (epoch {lowest_value['epoch']} and step {lowest_value['step']})"
                )
            print(record, flush=True)

            if save_every_epoch > 0 and epoch_idx % save_every_epoch == 0:
                _save_resume(epoch_idx, step)
                if tb.enabled and preview_sample is not None and (step % 500 != 0):
                    swap_sid_p = None
                    if use_swap and len(valid_sids_t) > 1:
                        src_s = int(preview_sample[6][0].item())
                        alt = [int(x) for x in valid_sids_t.tolist() if int(x) != src_s]
                        if alt:
                            swap_sid_p = torch.tensor([alt[0]], dtype=torch.long)
                    tb.log_media_preview(step, ema_g, *preview_sample, swap_sid_1=swap_sid_p)
                if save_every_weights:
                    ep_path = os.path.join(output_dir, f"{model_name}_{epoch_idx}e_{step}s.pth")
                    ema_g.export_package(ep_path, speaker_map=speaker_map, fp16=fp16_export, metadata=_make_meta(epoch_idx, step))
                    saved_ep_paths.add(ep_path)
                    if not finetune_mode:
                        d_ep_path = os.path.join(output_dir, f"{model_name}_{epoch_idx}e_{step}s_d.pth")
                        _export_disc(d_ep_path, step)

        _save_resume(epoch_idx, step)
        final_meta = _make_meta(epoch_idx, step)
        final_ep_path = os.path.join(output_dir, f"{model_name}_{epoch_idx}e_{step}s.pth")
        if final_ep_path not in saved_ep_paths:
            ema_g.export_package(final_ep_path, speaker_map=speaker_map, fp16=fp16_export, metadata=final_meta)
        pkg_path = os.path.join(output_dir, f"{model_name}.pth")
        ema_g.export_package(pkg_path, speaker_map=speaker_map, fp16=fp16_export, metadata=final_meta)
        if not finetune_mode:
            disc_path = os.path.join(output_dir, f"{model_name}_d.pth")
            _export_disc(disc_path, step)
            print(f"[HSVC] Exported pretrained Discriminator -> {disc_path}", flush=True)
        try:
            sr_label = "44.1k" if mcfg.sample_rate == 44100 else f"{mcfg.sample_rate // 1000}k"
            with open(os.path.join(output_dir, "model_info.json"), "w", encoding="utf-8") as mf:
                json.dump(
                    {
                        **final_meta,
                        "architecture": "HSVC",
                        "vocoder": "HSVC",
                        "sr": sr_label,
                        "embedder_model": "contentvec",
                    },
                    mf,
                    indent=2,
                )
        except Exception:
            pass
        lowest_value_rounded = round(lowest_value["value"], 3)
        print(
            f"Training has been successfully completed with {epoch_idx} epoch, {step} steps and {round(last_loss_g_val, 3)} loss gen.",
            flush=True,
        )
        print(
            f"Lowest generator loss: {lowest_value_rounded} at epoch {lowest_value['epoch']}, step {lowest_value['step']}",
            flush=True,
        )
        print(f"Model {model_name} trained successfully.", flush=True)
        return pkg_path
    finally:
        if tb is not None:
            tb.close()
        _register_pid(exp_dir or output_dir, add=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Applio HSVC Trainer")
    p.add_argument("--exp-dir", default="", help="Applio experiment directory (e.g. logs/my-voice)")
    p.add_argument("--model-name", default="hsvc_model")
    p.add_argument("--manifest", default="")
    p.add_argument("--feat-dir", default="")
    p.add_argument("--output-dir", default="")
    p.add_argument("--config", default="backend/architectures/hsvc/configs/48000_base.json")
    p.add_argument("--base-package", default="models/pretraineds/hsvc/hsvc_base_48k.pth")
    p.add_argument("--base-discriminator", default="models/pretraineds/hsvc/hsvc_base_48k_d.pth")
    p.add_argument("--epochs", type=int, default=0)
    p.add_argument("--steps", type=int, default=800)
    p.add_argument("--save-every-epoch", type=int, default=10)
    p.add_argument("--save-only-latest", action="store_true", default=False)
    p.add_argument("--save-every-weights", action="store_true", default=False)
    p.add_argument("--cleanup", action="store_true", default=False)
    p.add_argument("--cache-data-in-gpu", action="store_true", default=False)
    p.add_argument("--fp16-export", action="store_true", default=False)
    p.add_argument("--sample-rate", type=int, default=0, help="Target sample rate (24000/32000/40000/44100/48000); 0 keeps base SR")
    p.add_argument("--batch-size", type=int, default=6)
    p.add_argument("--gpu", default="", help="Applio GPU specifier (e.g. '0', '0-1', or '-' for CPU)")
    p.add_argument("--device", default="cuda")
    p.add_argument("--content-anchor-weight", type=float, default=-1.0, help="Hinged ContentVec phonetic anchor weight during multi-speaker pretraining (-1 uses config default 6.0; 0 disables)")
    p.add_argument("--content-anchor-hinge", type=float, default=-1.0, help="Hinged ContentVec cosine floor (-1 uses config default 0.84)")
    args = p.parse_args()
    out_dir = args.output_dir or args.exp_dir or os.path.join("logs", args.model_name)
    resolved_dev = _resolve_device(args.device, args.gpu)
    train_hsvc(
        output_dir=out_dir,
        model_name=args.model_name,
        exp_dir=args.exp_dir,
        manifest_path=args.manifest,
        feat_dir=args.feat_dir,
        config_path=args.config,
        base_package=args.base_package,
        base_discriminator=args.base_discriminator,
        epochs=args.epochs,
        steps=args.steps,
        save_every_epoch=args.save_every_epoch,
        save_only_latest=args.save_only_latest,
        save_every_weights=args.save_every_weights,
        cleanup=args.cleanup,
        cache_data_in_gpu=args.cache_data_in_gpu,
        fp16_export=args.fp16_export,
        sample_rate=args.sample_rate,
        batch_size=args.batch_size,
        device=resolved_dev,
        content_anchor_weight=args.content_anchor_weight,
        content_anchor_hinge=args.content_anchor_hinge,
    )

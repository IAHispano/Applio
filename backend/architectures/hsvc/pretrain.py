"""HSVC Multi-Speaker & Multilingual Base Pretraining Pipeline.

Trains a compact 48 kHz (or any configured sample rate) HSVC base model from scratch or warm-started
from an existing HSVC checkpoint on any custom multi-speaker, multilingual, speech, or singing corpus.

Key training recipe (HSVC-Base-48k v2):
  - `use_spec_res=False` from step 0 (eliminates 200 Hz STFT comb lines permanently)
  - Fast partial-seek FLAC/WAV + compact int8+scale ContentVec DataLoader (auto-resamples non-target SR)
  - Hierarchical XLS-R temperature-based language sampling: P_i = h_i^alpha / sum_j(h_j^alpha)
    with configurable speech/singing balance (auto-normalizes for speech-only or singing-only corpora)
  - Hinged frozen ContentVec phonetic anchor (`weight * ReLU(hinge - cos_c)`) so cross-speaker swaps
    preserve crisp phonemes without fighting genuine timbre conversion
  - Cross-speaker swap training + SpecAugment-hardened Speaker Critic + Utterance GRL bottleneck
  - Synced +/-4 dB loudness augmentation & silence-boundary augmentation (<-105 dBFS noise floor)
  - Resumable checkpoints + clean FP32, FP16, and Discriminator package exports.
"""

import argparse
import copy
import hashlib
import json
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
import soxr
import torch
import torch.nn.functional as F
import torchaudio
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

sys.path.insert(0, os.getcwd())
from backend.architectures.hsvc import (
    DualDomainDiscriminator,
    HardenedSpectralSpeakerCritic,
    HSVCConfig,
    HSVCGenerator,
    HSVCLoss,
    UtteranceSpeakerAdversary,
    compute_10ms_log_rms,
)
from backend.architectures.hsvc.tensorboard_logger import HSVCTensorBoardLogger
from backend.lib.utils import load_embedding
from backend.train.losses import discriminator_loss, feature_loss, generator_loss


def load_content_50hz(npz_data) -> np.ndarray:
    if "content_q" in npz_data.files:
        cq = npz_data["content_q"].astype(np.float32)
        sc = npz_data["content_scale"].astype(np.float32)[:, None]
        return cq * sc
    return npz_data["content_50hz"].astype(np.float32)


def linear_upsample_content(c50: np.ndarray, n_frames: int) -> np.ndarray:
    t = torch.from_numpy(c50).T.unsqueeze(0)
    return F.interpolate(t, size=n_frames, mode="linear", align_corners=False)[0].T.numpy()


class PretrainHSVCDataset(Dataset):
    def __init__(
        self,
        items: List[dict],
        feat_dir: str,
        fallback_feat_dir: str = "",
        sample_rate: int = 48000,
        hop_in: int = 480,
        crop_frames: int = 80,
        silence_aug_prob: float = 0.18,
        gain_aug_db: float = 4.0,
    ):
        self.items: List[Tuple[dict, str]] = []
        self.sample_rate = sample_rate
        self.hop_in = hop_in
        self.crop_frames = crop_frames
        self.silence_aug_prob = silence_aug_prob
        self.gain_aug_db = gain_aug_db
        for it in items:
            cid = it["id"]
            b = hashlib.md5(cid.encode("utf-8")).hexdigest()[:2]
            fp = os.path.join(feat_dir, b, f"{cid}.npz")
            if not os.path.exists(fp):
                fp = os.path.join(feat_dir, f"{cid}.npz")
            if not os.path.exists(fp) and fallback_feat_dir:
                fp = os.path.join(fallback_feat_dir, b, f"{cid}.npz")
                if not os.path.exists(fp):
                    fp = os.path.join(fallback_feat_dir, f"{cid}.npz")
            if os.path.exists(fp):
                self.items.append((it, fp))

    def __len__(self) -> int:
        return len(self.items)

    def _read_crop_audio(self, path: str, start_frame: int, num_frames: int) -> np.ndarray:
        info = sf.info(path)
        target_samples = num_frames * self.hop_in
        if info.samplerate == self.sample_rate:
            wav, _ = sf.read(path, start=start_frame * self.hop_in, frames=target_samples, dtype="float32")
        else:
            src_hop = info.samplerate / 100.0
            s0 = int(round(start_frame * src_hop))
            n_src = int(round(num_frames * src_hop)) + 16
            wav, sr = sf.read(path, start=s0, frames=n_src, dtype="float32")
            if wav.ndim > 1:
                wav = wav.mean(axis=1)
            wav = soxr.resample(wav, sr, self.sample_rate, quality="HQ").astype(np.float32)
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        if len(wav) < target_samples:
            wav = np.pad(wav, (0, target_samples - len(wav)), mode="constant")
        return wav[:target_samples].astype(np.float32)

    def __getitem__(self, idx: int):
        for attempt in range(5):
            try:
                return self._load_item(idx)
            except Exception:
                if attempt == 4:
                    raise
                idx = int(np.random.randint(0, len(self.items)))

    def _load_item(self, idx: int):
        it, fp = self.items[idx]
        d = np.load(fp)
        n_frames = int(d["n_frames"])
        c50 = load_content_50hz(d)
        C = self.crop_frames

        if n_frames >= C:
            start = np.random.randint(0, n_frames - C + 1)
            end = start + C
            wav = self._read_crop_audio(it["path"], start, C)
            content = linear_upsample_content(c50, n_frames)[start:end]
            f0 = d["f0_100hz"].astype(np.float32)[start:end]
            vuv_conf = d["vuv_conf"].astype(np.float32)[start:end]
            energy_db = d["energy_db"].astype(np.float32)[start:end]
            hf_energy_db = d["hf_energy_db"].astype(np.float32)[start:end]
        else:
            wav = self._read_crop_audio(it["path"], 0, n_frames)
            content = linear_upsample_content(c50, n_frames)
            f0 = d["f0_100hz"].astype(np.float32)[:n_frames]
            vuv_conf = d["vuv_conf"].astype(np.float32)[:n_frames]
            energy_db = d["energy_db"].astype(np.float32)[:n_frames]
            hf_energy_db = d["hf_energy_db"].astype(np.float32)[:n_frames]
            pad = C - n_frames
            content = np.pad(content, ((0, pad), (0, 0)), mode="constant")
            f0 = np.pad(f0, (0, pad), mode="constant")
            vuv_conf = np.pad(vuv_conf, (0, pad), mode="constant")
            energy_db = np.pad(energy_db, (0, pad), mode="constant", constant_values=-100.0)
            hf_energy_db = np.pad(hf_energy_db, (0, pad), mode="constant", constant_values=-100.0)
            wav = np.pad(wav, (0, pad * self.hop_in), mode="constant")

        if self.gain_aug_db > 0.0:
            peak = float(np.max(np.abs(wav)))
            max_gain_db = min(self.gain_aug_db, 20.0 * np.log10(0.96 / max(peak, 1e-4)))
            g_db = float(np.random.uniform(-self.gain_aug_db, max(-self.gain_aug_db, max_gain_db)))
            lin_g = float(10.0 ** (g_db / 20.0))
            wav = (wav * lin_g).astype(np.float32)
            energy_db = np.clip(energy_db + g_db, -120.0, 0.0).astype(np.float32)
            hf_energy_db = np.clip(hf_energy_db + g_db, -120.0, 0.0).astype(np.float32)

        if np.random.rand() < self.silence_aug_prob and C >= 30:
            sil_len = np.random.randint(12, min(26, C - 4))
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
            fade_n = min(240, (sil_end - sil_start) * self.hop_in // 4)
            s_s, e_s = sil_start * self.hop_in, sil_end * self.hop_in
            wav[s_s:e_s] = 0.0
            if s_s >= fade_n:
                wav[s_s - fade_n : s_s] *= np.linspace(1.0, 0.0, fade_n, dtype=np.float32)
            if e_s + fade_n <= len(wav):
                wav[e_s : e_s + fade_n] *= np.linspace(0.0, 1.0, fade_n, dtype=np.float32)

        return (
            torch.from_numpy(content.copy()),
            torch.from_numpy(f0.copy()),
            torch.from_numpy(vuv_conf.copy()),
            torch.from_numpy(energy_db.copy()),
            torch.from_numpy(hf_energy_db.copy()),
            torch.from_numpy(wav.copy()).unsqueeze(0),
            int(it["sid"]),
        )


def compute_xlsr_sampling_weights(
    items: List[Tuple[dict, str]],
    sampling_alpha: float = 0.5,
    singing_ratio: float = 0.25,
) -> Tuple[List[float], Dict[str, float], Dict[str, int]]:
    """Compute hierarchical XLS-R temperature-sampled clip weights across languages and speech/singing modes."""

    def _infer_lang_and_mode(it: dict) -> Tuple[str, str]:
        lang = str(it.get("lang", "")).lower().strip()
        dom = str(it.get("domain", "speech_custom"))
        if not lang:
            sty = str(it.get("style", "")).lower()
            spk = str(it.get("speaker", "")).lower()
            if dom == "singing_multilingual":
                prefix = sty.split("_")[0]
                lang = {
                    "english": "en", "spanish": "es", "chinese": "zh", "japanese": "ja",
                    "korean": "ko", "french": "fr", "german": "de", "italian": "it", "russian": "ru",
                }.get(prefix, "en")
            elif dom == "singing_lyrical":
                lang = "zh"
            elif spk.startswith(("es_", "ru_", "ar_", "hi_", "ta_", "tr_", "vi_", "th_", "pt_")):
                lang = spk.split("_")[0]
            else:
                lang = "en"
        mode = "singing" if dom.lower().startswith("singing") else "speech"
        return lang, mode

    hours_by_ml: Dict[Tuple[str, str], float] = {}
    counts_by_mld: Dict[Tuple[str, str, str], int] = {}
    dom_counts: Dict[str, int] = {}
    item_meta: List[Tuple[str, str, str]] = []

    for it, _ in items:
        lang, mode = _infer_lang_and_mode(it)
        dom = str(it.get("domain", "speech_custom"))
        dur_h = float(it.get("duration", 4.0)) / 3600.0
        hours_by_ml[(mode, lang)] = hours_by_ml.get((mode, lang), 0.0) + dur_h
        counts_by_mld[(mode, lang, dom)] = counts_by_mld.get((mode, lang, dom), 0) + 1
        dom_counts[dom] = dom_counts.get(dom, 0) + 1
        item_meta.append((mode, lang, dom))

    has_speech = any(m == "speech" for (m, _) in hours_by_ml)
    has_singing = any(m == "singing" for (m, _) in hours_by_ml)
    if has_speech and has_singing:
        mode_share = {"speech": 1.0 - singing_ratio, "singing": singing_ratio}
    elif has_singing:
        mode_share = {"speech": 0.0, "singing": 1.0}
    else:
        mode_share = {"speech": 1.0, "singing": 0.0}

    lang_prob_by_ml: Dict[Tuple[str, str], float] = {}
    for mode in ("speech", "singing"):
        langs = {l: h for (m, l), h in hours_by_ml.items() if m == mode and h > 0.0}
        if not langs:
            continue
        raw_w = {l: (h ** sampling_alpha) for l, h in langs.items()}
        tot_w = sum(raw_w.values())
        for l, rw in raw_w.items():
            lang_prob_by_ml[(mode, l)] = mode_share[mode] * (rw / tot_w)

    en_speech_style_share = {
        "speech_ears_expressive": 0.36,
        "speech_vctk": 0.22,
        "speech_studio_hifi": 0.20,
        "speech_expressive": 0.16,
        "speech_uk_dialects": 0.06,
    }
    en_singing_style_share = {
        "singing_techniques": 0.45,
        "singing_multilingual": 0.55,
    }

    mld_prob: Dict[Tuple[str, str, str], float] = {}
    for mode, lang in lang_prob_by_ml:
        p_ml = lang_prob_by_ml[(mode, lang)]
        doms = [d for (m, l, d) in counts_by_mld if m == mode and l == lang]
        if mode == "speech" and lang == "en" and len(doms) > 1 and any(d in en_speech_style_share for d in doms):
            sub = {d: en_speech_style_share.get(d, 0.08) for d in doms}
            s_tot = sum(sub.values())
            for d, sw in sub.items():
                mld_prob[(mode, lang, d)] = p_ml * (sw / s_tot)
        elif mode == "singing" and lang == "en" and len(doms) > 1 and any(d in en_singing_style_share for d in doms):
            sub = {d: en_singing_style_share.get(d, 0.20) for d in doms}
            s_tot = sum(sub.values())
            for d, sw in sub.items():
                mld_prob[(mode, lang, d)] = p_ml * (sw / s_tot)
        else:
            tot_c = sum(counts_by_mld[(mode, lang, d)] for d in doms)
            for d in doms:
                mld_prob[(mode, lang, d)] = p_ml * (counts_by_mld[(mode, lang, d)] / max(tot_c, 1))

    weights = [mld_prob[(m, l, d)] / max(counts_by_mld[(m, l, d)], 1) for (m, l, d) in item_meta]
    eff_lang_pct: Dict[str, float] = {}
    for (_, l), p in lang_prob_by_ml.items():
        eff_lang_pct[l] = eff_lang_pct.get(l, 0.0) + p * 100.0
    return weights, eff_lang_pct, dom_counts


@torch.no_grad()
def update_ema(ema_model: torch.nn.Module, model: torch.nn.Module, decay: float) -> None:
    for ep, p in zip(ema_model.parameters(), model.parameters()):
        ep.data.mul_(decay).add_(p.data, alpha=1.0 - decay)


def compute_band_log_energy(
    wav_b1t: torch.Tensor,
    sr: int = 48000,
    n_fft: int = 2048,
    hop: int = 480,
    frame_mask_bt: Optional[torch.Tensor] = None,
):
    """Frame-masked per-utterance log-power (dB) in sub (60-150 Hz), low (150-320 Hz), mid (320-8000 Hz), and HF (8000-20000 Hz)."""
    x = wav_b1t[:, 0].float()
    win = torch.hann_window(n_fft, device=x.device, dtype=x.dtype)
    S = torch.stft(x, n_fft=n_fft, hop_length=hop, win_length=n_fft, window=win, return_complex=True)
    pwr = S.real.pow(2) + S.imag.pow(2)
    T_s = pwr.shape[2]
    if frame_mask_bt is not None:
        m = F.interpolate(frame_mask_bt.float().unsqueeze(1), size=T_s, mode="nearest")[:, 0]
        denom = m.sum(dim=1).clamp_min(1.0)
    else:
        m = None
        denom = None
    freqs = torch.linspace(0.0, sr * 0.5, pwr.shape[1], device=x.device)
    m_sub = (freqs >= 60.0) & (freqs <= 150.0)
    m_low = (freqs > 150.0) & (freqs <= 320.0)
    m_mid = (freqs > 320.0) & (freqs <= min(8000.0, sr * 0.45))
    m_hf = (freqs > 8000.0) & (freqs <= min(20000.0, sr * 0.48))
    scale = 10.0 / float(np.log(10.0))

    def _band(bmask):
        bp = pwr[:, bmask, :].mean(dim=1)
        avg_p = ((bp * m).sum(dim=1) / denom) if m is not None else bp.mean(dim=1)
        return torch.log(avg_p + 1e-10) * scale

    e_sub = _band(m_sub)
    e_low = _band(m_low)
    e_mid = _band(m_mid)
    e_hf = _band(m_hf) if m_hf.any() else e_mid
    return e_sub, e_low, e_mid, e_hf


def warm_start_checkpoint(net_g: HSVCGenerator, net_d: DualDomainDiscriminator, g_path: str, d_path: str = "") -> None:
    """Load compatible pretrained backbone/decoder weights while cleanly initializing expanded speaker tables."""
    ck = torch.load(g_path, map_location="cpu", weights_only=False)
    sd = ck.get("weight", ck.get("model", ck))
    cur = net_g.state_dict()
    loaded = 0
    skipped = []
    for k, v in sd.items():
        if k in cur and cur[k].shape == v.shape and "global_emb" not in k and "proto_values" not in k and "spk_emb" not in k:
            cur[k].copy_(v.to(dtype=cur[k].dtype))
            loaded += 1
        elif k in cur and ("global_emb.weight" in k or "proto_values.weight" in k) and cur[k].shape[1:] == v.shape[1:]:
            vf = v.to(device=cur[k].device, dtype=torch.float32)
            mean = vf.mean(dim=0, keepdim=True)
            std = vf.std(dim=0, keepdim=True).clamp_min(1e-3)
            init = mean + 0.15 * std * torch.randn_like(cur[k], dtype=torch.float32)
            cur[k].copy_(init.to(dtype=cur[k].dtype))
            skipped.append(f"{k}(reinit:{tuple(cur[k].shape)})")
        else:
            skipped.append(k)
    net_g.load_state_dict(cur)
    print(f"[WarmStart] Loaded {loaded} generator tensors from {g_path} (reinit/skipped {len(skipped)})", flush=True)
    if d_path and os.path.exists(d_path):
        ck_d = torch.load(d_path, map_location="cpu", weights_only=False)
        sd_d = ck_d.get("model", ck_d.get("weight", ck_d))
        net_d.load_state_dict(sd_d, strict=False)
        print(f"[WarmStart] Loaded discriminator weights from {d_path}", flush=True)


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Pretrain an HSVC multi-speaker base model on any prepared manifest.")
    parser.add_argument("--manifest", type=str, required=True, help="Path to manifest.json built by prepare_pretrain.py.")
    parser.add_argument("--feat-dir", type=str, required=True, help="Directory with sharded .npz features.")
    parser.add_argument("--fallback-feat-dir", type=str, default="", help="Optional secondary feature lookup directory.")
    parser.add_argument("--out-dir", type=str, required=True, help="Output directory for checkpoints and exported packages.")
    parser.add_argument("--export-prefix", type=str, default="hsvc_base_48k", help="Base filename for exported .pth packages.")
    parser.add_argument("--config", type=str, default="backend/architectures/hsvc/configs/48000_base.json")
    parser.add_argument("--steps", type=int, default=150000)
    parser.add_argument("--batch-size", type=int, default=None, help="Override config batch_size.")
    parser.add_argument("--num-workers", type=int, default=6)
    parser.add_argument("--init-from", type=str, default="", help="Optional generator .pth to warm-start from.")
    parser.add_argument("--init-disc", type=str, default="", help="Optional discriminator .pth to warm-start from.")
    parser.add_argument("--resume", action="store_true", help="Resume from <out-dir>/latest_ckpt.pt.")
    parser.add_argument("--save-every", type=int, default=10000)
    parser.add_argument("--log-every", type=int, default=1000)
    parser.add_argument("--tb-log-every", type=int, default=50, help="TensorBoard scalar logging interval (steps).")
    parser.add_argument("--tb-media-every", type=int, default=2000, help="TensorBoard audio/spectrogram preview interval (steps).")
    parser.add_argument("--swap-every", type=int, default=2)
    parser.add_argument("--content-noise", type=float, default=0.05)
    parser.add_argument("--content-anchor-weight", type=float, default=6.0)
    parser.add_argument("--content-anchor-hinge", type=float, default=0.84)
    parser.add_argument("--grl-lambda", type=float, default=0.25)
    parser.add_argument("--embedder", type=str, default="contentvec")
    parser.add_argument("--sampling-alpha", type=float, default=0.5, help="XLS-R language temperature alpha (0.5 balanced, 1.0 proportional).")
    parser.add_argument("--singing-ratio", type=float, default=0.25, help="Global sampling share reserved for singing domains.")
    args = parser.parse_args(argv)

    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out_dir, exist_ok=True)
    with open(args.config, encoding="utf-8") as f:
        cfg_json = json.load(f)
    with open(args.manifest, encoding="utf-8") as f:
        manifest = json.load(f)

    tcfg = cfg_json["train"]
    if args.batch_size is not None:
        tcfg["batch_size"] = int(args.batch_size)
    mcfg = HSVCConfig.from_dict(cfg_json["model"])
    mcfg.use_spec_res = False
    mcfg.num_speakers = max(mcfg.num_speakers, int(manifest["num_speakers"]) + 64)

    torch.manual_seed(tcfg["seed"])
    np.random.seed(tcfg["seed"])

    net_g = HSVCGenerator(mcfg).to(device)
    net_d = DualDomainDiscriminator().to(device)
    if (not args.resume) and args.init_from and os.path.exists(args.init_from):
        warm_start_checkpoint(net_g, net_d, args.init_from, args.init_disc)

    ema_g = copy.deepcopy(net_g).eval()
    for p in ema_g.parameters():
        p.requires_grad_(False)

    spk_adv = UtteranceSpeakerAdversary(mcfg.bottleneck_dim, mcfg.num_speakers).to(device)
    spk_critic = HardenedSpectralSpeakerCritic(mcfg.num_speakers, sr=mcfg.sample_rate).to(device)
    criterion = HSVCLoss(sr=mcfg.sample_rate, hop_in=mcfg.hop_in).to(device)

    content_anchor = None
    cv_resampler = None
    if args.content_anchor_weight > 0.0:
        content_anchor = load_embedding(args.embedder).to(device).eval()
        for p in content_anchor.parameters():
            p.requires_grad_(False)
        cv_resampler = torchaudio.transforms.Resample(mcfg.sample_rate, 16000).to(device)

    params_g = sum(p.numel() for p in net_g.parameters()) / 1e6
    params_d = sum(p.numel() for p in net_d.parameters()) / 1e6
    print(f"[HSVC-Pretrain] Params G={params_g:.2f}M, D={params_d:.2f}M | Speakers={manifest['num_speakers']}", flush=True)

    ds = PretrainHSVCDataset(
        manifest["train"],
        args.feat_dir,
        fallback_feat_dir=args.fallback_feat_dir,
        sample_rate=mcfg.sample_rate,
        hop_in=mcfg.hop_in,
        crop_frames=tcfg["crop_frames"],
        silence_aug_prob=tcfg["silence_aug_prob"],
        gain_aug_db=4.0,
    )
    if len(ds) == 0:
        raise RuntimeError(f"No matching .npz feature files found in {args.feat_dir} for manifest {args.manifest}")
    print(f"[HSVC-Pretrain] Cached training clips: {len(ds):,}", flush=True)

    weights, eff_lang_pct, dom_counts = compute_xlsr_sampling_weights(
        ds.items,
        sampling_alpha=float(args.sampling_alpha),
        singing_ratio=float(args.singing_ratio),
    )
    print(
        f"[HSVC-Pretrain] XLS-R Sampling (alpha={args.sampling_alpha:.2f}, singing={args.singing_ratio * 100:.0f}%): "
        + ", ".join(f"{l}:{pct:.1f}%" for l, pct in sorted(eff_lang_pct.items(), key=lambda kv: -kv[1])),
        flush=True,
    )
    sampler = WeightedRandomSampler(weights, num_samples=max(500000, len(ds)), replacement=True)
    loader = DataLoader(
        ds,
        batch_size=tcfg["batch_size"],
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=(device == "cuda"),
        drop_last=True,
        persistent_workers=(args.num_workers > 0),
        prefetch_factor=(4 if args.num_workers > 0 else None),
    )

    spk_f0_lists: Dict[int, List[float]] = {}
    seen_per_spk: Dict[int, int] = {}
    for it, fp in ds.items:
        s = int(it["sid"])
        if seen_per_spk.get(s, 0) >= 12:
            continue
        seen_per_spk[s] = seen_per_spk.get(s, 0) + 1
        f0_v = np.load(fp)["f0_100hz"]
        v = f0_v[f0_v > 50.0]
        if len(v) > 5:
            spk_f0_lists.setdefault(s, []).append(float(np.median(v)))
    spk_med_f0 = torch.full((mcfg.num_speakers,), 180.0, device=device)
    for k, vals in spk_f0_lists.items():
        spk_med_f0[k] = float(np.median(vals))
    valid_sids_t = torch.tensor(sorted(spk_f0_lists.keys()) or [0], dtype=torch.long, device=device)
    print(f"[HSVC-Pretrain] Domains: {dom_counts} | Active F0 speakers: {len(valid_sids_t)}", flush=True)

    optim_g = torch.optim.AdamW(
        list(net_g.parameters()) + list(spk_adv.parameters()),
        lr=tcfg["learning_rate"],
        betas=tuple(tcfg["betas"]),
        weight_decay=tcfg["weight_decay"],
    )
    optim_d = torch.optim.AdamW(net_d.parameters(), lr=tcfg["disc_learning_rate"], betas=tuple(tcfg["betas"]), weight_decay=tcfg["weight_decay"])
    optim_sc = torch.optim.AdamW(spk_critic.parameters(), lr=1e-3, betas=(0.9, 0.99), weight_decay=1e-4)

    sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(optim_g, T_max=args.steps, eta_min=tcfg["learning_rate"] * 0.05)
    sched_d = torch.optim.lr_scheduler.CosineAnnealingLR(optim_d, T_max=args.steps, eta_min=tcfg["disc_learning_rate"] * 0.05)

    step = 0
    ckpt_path = os.path.join(args.out_dir, "latest_ckpt.pt")
    if args.resume and os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        net_g.load_state_dict(ck["net_g"])
        ema_g.load_state_dict(ck["ema_g"])
        net_d.load_state_dict(ck["net_d"])
        spk_adv.load_state_dict(ck["spk_adv"])
        spk_critic.load_state_dict(ck["spk_critic"])
        optim_g.load_state_dict(ck["optim_g"])
        optim_d.load_state_dict(ck["optim_d"])
        optim_sc.load_state_dict(ck["optim_sc"])
        sched_g.load_state_dict(ck["sched_g"])
        sched_d.load_state_dict(ck["sched_d"])
        step = int(ck["step"])
        print(f"[HSVC-Pretrain] Resumed from step {step}!", flush=True)

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    net_g.train()
    net_d.train()
    spk_adv.train()

    disc_samples = tcfg["disc_frames"] * mcfg.hop_in
    has_warm = bool(args.init_from and os.path.exists(args.init_from))
    adv_warmup = 1500 if has_warm else tcfg["adv_warmup_steps"]
    swap_start = 4000 if has_warm else tcfg["swap_start_steps"]
    can_swap = len(valid_sids_t) >= 2

    t_start = time.time()
    step_times: List[float] = []
    last_swap_acc = 0.0
    last_swap_csim = 0.0
    last_sc_acc = 0.0
    amp_dtype = torch.bfloat16 if (device == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    tb = HSVCTensorBoardLogger(args.out_dir, sample_rate=mcfg.sample_rate, hop_in=mcfg.hop_in)
    lang_summary = ", ".join(f"{l}:{pct:.1f}%" for l, pct in sorted(eff_lang_pct.items(), key=lambda kv: -kv[1])[:8])
    tb.log_run_summary(
        {
            "Export Prefix": args.export_prefix,
            "Architecture": "HSVC Base Pretrain (Multi-Speaker)",
            "Sample Rate": f"{mcfg.sample_rate} Hz (use_spec_res={mcfg.use_spec_res})",
            "Parameters": f"G={params_g:.2f}M · D={params_d:.2f}M",
            "Dataset": f"{len(ds):,} clips · {manifest['num_speakers']} speakers",
            "Language Mix": lang_summary or "single",
            "Training": f"{args.steps:,} steps · batch_size={tcfg['batch_size']} · swap={'on' if can_swap else 'off'}",
            "Device": torch.cuda.get_device_name(0) if device == "cuda" else device,
        },
        use_swap=can_swap,
    )

    preview_sample = None
    last_swap_tb: Dict[str, float] = {}

    try:
        while step < args.steps:
            for batch in loader:
                if step >= args.steps:
                    break
                ts = time.time()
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

                if step < 70000 or (step % 2 == 0):
                    spk_critic.requires_grad_(True)
                    spk_critic.train()
                    sc_logits_real, _ = spk_critic(wave, active_mask, apply_specaug=True)
                    loss_sc = F.cross_entropy(sc_logits_real, sid, label_smoothing=0.1)
                    optim_sc.zero_grad(set_to_none=True)
                    loss_sc.backward()
                    optim_sc.step()
                    with torch.no_grad():
                        spk_critic.eval()
                        _, clean_emb = spk_critic(wave, active_mask, apply_specaug=False)
                        spk_critic.update_centroids(clean_emb, sid)
                    last_sc_acc = (sc_logits_real.argmax(-1) == sid).float().mean().item()
                    last_swap_tb["speaker_critic_acc"] = float(last_sc_acc)

                if args.content_noise > 0.0 and np.random.rand() < 0.35:
                    c_scale = 1.0 + args.content_noise * torch.randn(content.shape[0], 1, content.shape[-1], device=device)
                    content_g = content * c_scale + (0.5 * args.content_noise) * torch.randn_like(content)
                else:
                    content_g = content

                with torch.amp.autocast(device, dtype=amp_dtype, enabled=(device == "cuda")):
                    y_hat, z_content, _ = net_g(content_g, f0, vuv_conf, energy_db, hf_energy_db, sid, return_bottleneck=True)

                total_s = wave.shape[-1]
                d_start = int(np.random.randint(0, total_s - disc_samples + 1)) if total_s > disc_samples else 0
                wave_d = wave[..., d_start : d_start + disc_samples]
                yhat_d = y_hat[..., d_start : d_start + disc_samples]

                adv_weight = min(1.0, max(0.0, (step - adv_warmup) / 1000.0))
                loss_d_val = 0.0
                grad_norm_d = None
                if step >= adv_warmup:
                    with torch.amp.autocast(device, dtype=amp_dtype, enabled=(device == "cuda")):
                        y_d_r, y_d_g, _, _ = net_d(wave_d, yhat_d.detach())
                        loss_d, _, _ = discriminator_loss(y_d_r, y_d_g)
                    optim_d.zero_grad(set_to_none=True)
                    loss_d.backward()
                    grad_norm_d = float(torch.nn.utils.clip_grad_norm_(net_d.parameters(), 10.0))
                    optim_d.step()
                    loss_d_val = float(loss_d.item())

                losses = criterion(wave, y_hat, energy_db=energy_db)
                loss_spec = (
                    28.0 * losses["mel"]
                    + 8.0 * losses["stft_mag"]
                    + 4.0 * losses["stft_sc"]
                    + 6.0 * losses["delta"]
                    + 3.0 * losses["rms"]
                    + 35.0 * losses["silence"]
                )
                grl_ramp = min(1.0, step / 4000.0)
                grl_lam = args.grl_lambda * grl_ramp
                u_logits = spk_adv(z_content.float(), active_mask, lambd=grl_lam)
                loss_grl = F.cross_entropy(u_logits, sid)
                last_swap_tb["grl_loss"] = float(loss_grl.item())
                last_swap_tb["grl_lambda"] = float(grl_lam)

                spk_critic.requires_grad_(False)
                spk_critic.eval()
                sc_logits_r, sc_emb_r = spk_critic(y_hat, active_mask, apply_specaug=False)
                loss_spk_r = (
                    0.35 * F.cross_entropy(sc_logits_r, sid, label_smoothing=0.1)
                    + 1.5 * (1.0 - F.cosine_similarity(sc_emb_r, spk_critic.centroids[sid], dim=-1)).mean()
                )

                loss_adv_val = 0.0
                feat_match_val = 0.0
                if adv_weight > 0.0:
                    net_d.requires_grad_(False)
                    with torch.amp.autocast(device, dtype=amp_dtype, enabled=(device == "cuda")):
                        _, y_d_g, fmap_r, fmap_g = net_d(wave_d, yhat_d)
                    l_gen, _ = generator_loss(y_d_g)
                    l_fm = feature_loss(fmap_r, fmap_g)
                    loss_g1 = loss_spec + 0.80 * loss_grl + 0.45 * loss_spk_r + adv_weight * (l_gen + 1.5 * l_fm)
                    loss_adv_val = float(l_gen.item())
                    feat_match_val = float(l_fm.item())
                    net_d.requires_grad_(True)
                else:
                    loss_g1 = loss_spec + 0.80 * loss_grl + 0.25 * loss_spk_r

                optim_g.zero_grad(set_to_none=True)
                loss_g1.backward()

                if can_swap and step >= swap_start and (step % args.swap_every == 0):
                    rand_idx = torch.randint(0, len(valid_sids_t), (sid.shape[0],), device=device)
                    tgt_sid = valid_sids_t[rand_idx]
                    tgt_sid = torch.where(tgt_sid == sid, valid_sids_t[(rand_idx + 1) % len(valid_sids_t)], tgt_sid)
                    # 50% unshifted-pitch swaps prevent high singers from zeroing out low male fundamentals!
                    use_unshifted = ((step // max(1, args.swap_every)) % 2 == 0)
                    if use_unshifted:
                        ratio = torch.ones_like(sid, dtype=torch.float32)
                    else:
                        ratio = (spk_med_f0[tgt_sid] / spk_med_f0[sid].clamp_min(60.0)).clamp(0.65, 1.55)
                    with torch.amp.autocast(device, dtype=amp_dtype, enabled=(device == "cuda")):
                        y_swap = net_g(content_g, f0 * ratio.unsqueeze(1), vuv_conf, energy_db, hf_energy_db, tgt_sid)
                    sc_logits_s, sc_emb_s = spk_critic(y_swap, active_mask, apply_specaug=True)
                    loss_swap_ce = F.cross_entropy(sc_logits_s, tgt_sid, label_smoothing=0.1)
                    loss_swap_cos = (1.0 - F.cosine_similarity(sc_emb_s, spk_critic.centroids[tgt_sid], dim=-1)).mean()
                    last_swap_acc = (sc_logits_s.argmax(-1) == tgt_sid).float().mean().item()

                    # Dual RMS matching: full-band 48k (preserves 0.98+ RMS & silence) + 16k speech-band (blocks HF cheat)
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

                    # Strictly active/voiced-masked band energy (never touches quiet/unvoiced pauses!)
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
                    with torch.amp.autocast(device, dtype=amp_dtype, enabled=(device == "cuda")):
                        _, y_d_s, _, _ = net_d(wave_d, y_swap[..., d_start : d_start + disc_samples])
                    loss_swap_adv = generator_loss(y_d_s)[0]
                    net_d.requires_grad_(True)
                    swap_ramp = min(1.0, (step - swap_start) / 3000.0)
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
                        with torch.amp.autocast(device, dtype=amp_dtype, enabled=(device == "cuda")):
                            cv_swap = content_anchor(ys_16k_all[:n_ca])["last_hidden_state"]
                            with torch.no_grad():
                                cv_ref = content_anchor(w_16k_all[:n_ca])["last_hidden_state"]
                        m_cv = F.interpolate(active_mask[:n_ca].unsqueeze(1), size=cv_swap.shape[1], mode="nearest")[:, 0]
                        cos_c = F.cosine_similarity(cv_swap.float(), cv_ref.float(), dim=-1)
                        loss_swap_content = (F.relu(args.content_anchor_hinge - cos_c) * m_cv).sum() / m_cv.sum().clamp_min(1.0)
                        last_swap_csim = float((cos_c * m_cv).sum().item() / m_cv.sum().clamp_min(1.0).item())
                        swap_loss = swap_loss + args.content_anchor_weight * loss_swap_content
                        last_swap_tb["swap_phonetic_cos"] = last_swap_csim
                    last_swap_tb["swap_target_acc"] = float(last_swap_acc)
                    last_swap_tb["swap_hf_gap_db"] = float((e_hf_s - e_hf_w).mean().item())
                    last_swap_tb["swap_rms_loss"] = float(loss_swap_rms.item())
                    last_swap_tb["swap_adv_loss"] = float(loss_swap_adv.item())
                    (swap_ramp * swap_loss).backward()

                grad_norm_g = float(torch.nn.utils.clip_grad_norm_(net_g.parameters(), 10.0))
                optim_g.step()
                sched_g.step()
                if step >= adv_warmup:
                    sched_d.step()
                update_ema(ema_g, net_g, decay=min(tcfg["ema_decay"], (1.0 + step) / (20.0 + step)))

                step += 1
                step_dt = time.time() - ts
                step_times.append(step_dt)

                if tb.enabled and (step == 1 or step % max(1, args.tb_log_every) == 0 or step == args.steps):
                    tb.log_step_scalars(
                        step=step,
                        losses=losses,
                        loss_g_total=float(loss_g1.item()),
                        loss_d=loss_d_val,
                        adv_gen=loss_adv_val,
                        feat_match=feat_match_val,
                        adv_weight=adv_weight,
                        optim_g=optim_g,
                        optim_d=optim_d,
                        grad_norm_g=grad_norm_g,
                        grad_norm_d=grad_norm_d,
                        step_ms=step_dt * 1000.0,
                        batch_audio_sec=float(wave.shape[0] * wave.shape[-1]) / float(mcfg.sample_rate),
                        wave_sample=wave[0],
                        yhat_sample=y_hat[0],
                        energy_sample=energy_db[0],
                        swap_metrics=last_swap_tb if can_swap else None,
                    )

                if tb.enabled and preview_sample is not None and (step == 1 or step % max(1, args.tb_media_every) == 0 or step == args.steps):
                    swap_sid_p = None
                    swap_ratio_p = 1.0
                    if can_swap and len(valid_sids_t) > 1:
                        src_s = int(preview_sample[6][0].item())
                        alt = [int(x) for x in valid_sids_t.tolist() if int(x) != src_s]
                        if alt:
                            tgt_s = alt[0]
                            swap_sid_p = torch.tensor([tgt_s], dtype=torch.long)
                            swap_ratio_p = float((spk_med_f0[tgt_s] / spk_med_f0[src_s].clamp_min(60.0)).clamp(0.65, 1.55).item())
                    tb.log_media_preview(step, ema_g, *preview_sample, swap_sid_1=swap_sid_p, swap_f0_ratio=swap_ratio_p)

                if step % args.log_every == 0 or step == args.steps:
                    vram_mb = (torch.cuda.max_memory_allocated() / (1024**2)) if device == "cuda" else 0.0
                    ms = 1000.0 * float(np.mean(step_times[-100:]))
                    eta_h = ((args.steps - step) * (ms / 1000.0)) / 3600.0
                    print(
                        f"[HSVC-Pretrain] step={step}/{args.steps} mel={losses['mel'].item():.3f} "
                        f"stft={losses['stft_mag'].item():.3f} sil={losses['silence'].item():.5f} "
                        f"sc={last_sc_acc:.2f} swap={last_swap_acc:.2f} csw={last_swap_csim:.3f} "
                        f"adv={loss_adv_val:.2f} d={loss_d_val:.2f} ms={ms:.1f} vram={vram_mb:.0f}MB ETA={eta_h:.1f}h",
                        flush=True,
                    )

                if step % args.save_every == 0 or step == args.steps:
                    ema_g.export_package(os.path.join(args.out_dir, f"{args.export_prefix}.pth"), speaker_map=manifest["speaker_to_id"])
                    ema_g.export_package(
                        os.path.join(args.out_dir, f"{args.export_prefix}_fp16.pth"),
                        speaker_map=manifest["speaker_to_id"],
                        fp16=True,
                    )
                    torch.save(
                        {"architecture": "hsvc_disc", "step": step, "model": net_d.state_dict()},
                        os.path.join(args.out_dir, f"{args.export_prefix}_d.pth"),
                    )
                    torch.save(
                        {
                            "step": step,
                            "net_g": net_g.state_dict(),
                            "ema_g": ema_g.state_dict(),
                            "net_d": net_d.state_dict(),
                            "spk_adv": spk_adv.state_dict(),
                            "spk_critic": spk_critic.state_dict(),
                            "optim_g": optim_g.state_dict(),
                            "optim_d": optim_d.state_dict(),
                            "optim_sc": optim_sc.state_dict(),
                            "sched_g": sched_g.state_dict(),
                            "sched_d": sched_d.state_dict(),
                        },
                        ckpt_path,
                    )
                    print(f"  [Saved milestone @ step {step}] -> {args.out_dir}", flush=True)
    finally:
        tb.close()

    print(f"[HSVC-Pretrain] COMPLETE ({args.steps} steps in {(time.time() - t_start) / 3600:.2f}h)!", flush=True)


if __name__ == "__main__":
    main()

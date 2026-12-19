"""Generate test inputs and expected results from the unmodified upstream engine."""

import json

import faiss
import numpy as np
import soundfile as sf
import torch
import torchcrepe
from baseline import fixtures, load, normalized, portable, source
from rvc.configs.config import inference_config
from rvc.infer.infer import VoiceConverter
from rvc.lib.algorithm.discriminators import MultiPeriodDiscriminator
from rvc.lib.algorithm.synthesizers import Synthesizer
from rvc.lib.predictors.f0 import CREPE, FCPE, RMVPE, SWIFT
from rvc.lib.tools.formant import FormantShifter
from rvc.lib.utils import load_audio_infer, load_embedding
from rvc.train.losses import discriminator_loss, feature_loss, generator_loss, kl_loss
from rvc.train.mel_processing import MultiScaleMelSpectrogramLoss, mel_spectrogram_torch
from scipy import signal


def save(name, value):
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    np.save(fixtures / name, value)


def indexes():
    rng = np.random.default_rng(42)
    for dim, n, k in [(2, 4, 0), (2, 6, 2), (4, 160, 4), (768, 240, 6), (768, 24, 0)]:
        vectors = rng.normal(size=(n, dim)).astype(np.float32)
        queries = rng.normal(size=(12, dim)).astype(np.float32)
        index = faiss.index_factory(dim, f"IVF{k},Flat" if k else "Flat")
        index.train(vectors)
        index.add(vectors)
        prefix = f"faiss_{dim}_{n}"
        faiss.write_index(index, str(fixtures / f"{prefix}.index"))
        score, ids = index.search(queries, 8)
        save(prefix + "_q", queries)
        with np.errstate(over="ignore"):
            weights = (1 / score) ** 2
            weights /= weights.sum(axis=1, keepdims=True)
        save(prefix + "_result", (vectors[ids] * weights[..., None]).sum(axis=1))


def training(name, net, disc, phone, pitch, hz, spec, cfg):
    """Fixed weights and batch, including real adversarial gradients."""
    net.train()
    disc.requires_grad_(False)
    lengths = torch.LongTensor([32])
    sr = cfg["data"]["sample_rate"]
    t = torch.arange(32 * (sr // 100)) / sr
    real = (0.18 * torch.sin(t * (2 * np.pi * 187)))[None, None]
    save(name + "_real", real)
    save(name + "_spec", spec)
    torch.manual_seed(456)
    fake, _, _, mask, (_, zp, mean, lp, _, lq) = net(
        phone, lengths, pitch, hz, spec, lengths, torch.LongTensor([0])
    )
    save(name + "_generated", fake)
    scores_real, scores_fake, fmap_real, fmap_fake = disc(real, fake)
    d = discriminator_loss(scores_real, scores_fake)[0]
    adv = generator_loss(scores_fake)[0]
    fm = feature_loss(fmap_real, fmap_fake)
    kl = kl_loss(zp, lq, mean, lp, mask) * cfg["train"]["c_kl"]
    c_mel = cfg["train"]["c_mel"]
    if name == "refine":
        mel = MultiScaleMelSpectrogramLoss(sample_rate=sr)(real, fake) * c_mel / 3
    else:

        def transform(wave):
            data = cfg["data"]
            return mel_spectrogram_torch(
                wave.squeeze(1),
                data["filter_length"],
                data["n_mel_channels"],
                sr,
                data["hop_length"],
                data["win_length"],
                data["mel_fmin"],
                data["mel_fmax"],
            )

        mel = torch.nn.functional.l1_loss(transform(real), transform(fake)) * c_mel
    save(name + "_losses", torch.stack([d, adv, fm, mel, kl]))
    (adv + fm + mel + kl).backward()
    for key, param in net.named_parameters():
        key = portable(key)
        if key in (
            "enc_p.emb_phone.weight",
            "enc_q.pre.weight",
            "dec.conv_post.weight",
            "dec.conv_post.weight_v",
            "emb_g.weight",
        ):
            save(name + "_grad_" + key + ".npy", param.grad)


def synthesis():
    torch.manual_seed(42)
    phone = torch.randn(1, 32, 768)
    pitch = torch.randint(1, 255, (1, 32))
    hz = torch.linspace(100.0, 310.0, 32).unsqueeze(0)
    hz[:, :4] = 0
    lengths = torch.LongTensor([32])
    sid = torch.LongTensor([0])
    save("p", phone)
    save("pitch", pitch)
    save("f", hz)
    for sr, vocoder, folder, name in [
        (40000, "HiFi-GAN", "hifi-gan", "hifi"),
        (32000, "RefineGAN", "refinegan", "refine"),
        (32000, "MRF HiFi-GAN", None, "mrf"),
        (40000, "HiFi-GAN", None, "nof0"),
    ]:
        cfg = json.loads((source / f"rvc/configs/{sr}.json").read_text())
        model = cfg["model"]
        data = cfg["data"]
        use_f0 = name != "nof0"
        config = [
            data["filter_length"] // 2 + 1,
            32,
            *[
                model[k]
                for k in (
                    "inter_channels",
                    "hidden_channels",
                    "filter_channels",
                    "n_heads",
                    "n_layers",
                    "kernel_size",
                    "p_dropout",
                    "resblock",
                    "resblock_kernel_sizes",
                    "resblock_dilation_sizes",
                    "upsample_rates",
                    "upsample_initial_channel",
                    "upsample_kernel_sizes",
                    "spk_embed_dim",
                    "gin_channels",
                )
            ],
            sr,
        ]
        if folder:
            template = f"rvc/models/pretraineds/{folder}/f0{{}}{sr // 1000}k.pth"
            state = load(template.format("G"))["model"]
            config[-3] = state["emb_g.weight"].shape[0]
        net = Synthesizer(*config, use_f0=use_f0, vocoder=vocoder)
        if folder:
            net.load_state_dict(normalized(state))
            del state
        net.eval()
        weights = {
            portable(k): v
            for k, v in net.state_dict().items()
            if not k.startswith("enc_q")
        }
        torch.save(
            {
                "weight": weights,
                "config": config,
                "sr": sr,
                "f0": int(use_f0),
                "version": "v2",
                "vocoder": vocoder,
            },
            fixtures / f"{name}.pth",
        )
        with torch.no_grad():
            torch.manual_seed(101)
            out, mask, (z, zp, mean, logs) = net.infer(
                phone, lengths, pitch if use_f0 else None, hz if use_f0 else None, sid
            )
            for k, v in {
                "out": out,
                "z": z,
                "zp": zp,
                "mean": mean,
                "logs": logs,
            }.items():
                save(name + "_" + k, v)
            if folder:
                spec = torch.randn(1, config[0], 32)
                if name == "hifi":
                    save("spec", spec)
                    torch.manual_seed(32)
                    g = net.emb_g(sid).unsqueeze(-1)
                    q, _, _, mask = net.enc_q(spec, lengths, g=g)
                    save("posterior", q)
                    save("forward_flow", net.flow(q, mask, g=g))
                disc = MultiPeriodDiscriminator(
                    version="v3" if name == "refine" else "v2"
                )
                disc.load_state_dict(normalized(load(template.format("D"))["model"]))
                if name == "hifi":
                    for j, branch in enumerate(disc.discriminators):
                        save(f"disc{j}", branch(out)[0])
        if folder:
            training(name, net, disc, phone, pitch, hz, spec, cfg)
            del disc
        del net, weights


@torch.no_grad()
def predictors():
    t = np.arange(20000) / 16000
    x = (
        (
            0.4 * np.sin(2 * np.pi * (178 * t + 15 * np.sin(t * 5)))
            + 0.07 * np.cos(2 * np.pi * 440 * t)
        )
        * np.minimum(1, t * 20)
        * np.clip(10 - 10 * t, 0, 1)
    )
    x = x.astype(np.float32)
    save("speech", x)
    sf.write(fixtures / "speech.wav", x, 16000, subtype="FLOAT")
    b, a = signal.butter(5, 48, btype="high", fs=16000)
    save("filter", signal.filtfilt(b, a, x.astype(np.float64)).copy())
    hub = load_embedding("contentvec").eval()
    vec = hub(torch.from_numpy(x)[None])["last_hidden_state"]
    save("hubert", vec)
    save("hubert_v1", hub.final_proj(vec))
    del hub
    for name, cls in [
        ("rmvpe", RMVPE),
        ("fcpe", FCPE),
        ("swift", SWIFT),
        ("crepe", CREPE),
    ]:
        save(name, cls("cpu").get_f0(x))
    frames = next(torchcrepe.preprocess(torch.tensor(x).unsqueeze(0), 16000, 160))
    save("crepe_logits", torchcrepe.infer(frames, model="full"))


@torch.no_grad()
def convert():
    cfg = inference_config()
    cfg.device = "cpu"
    vc = VoiceConverter(cfg)
    audio = load_audio_infer(str(fixtures / "speech.wav"), 16000)
    save(
        "formant", FormantShifter(16000).process_file(audio, quefrency=1.5, timbre=1.15)
    )
    vc.get_vc(str(fixtures / "hifi.pth"), 0)
    vc.load_hubert("contentvec")

    # Model instantiation consumes random numbers in Python. Synchronize at
    # the latent sample so the waveform comparison measures the conversion.
    def reset_rng(*_):
        torch.manual_seed(230)

    vc.net_g.enc_p.register_forward_hook(reset_rng)
    for name, index in [
        ("reference", ""),
        ("retrieved", str(fixtures / "faiss_768_240.index")),
    ]:
        out = vc.vc.pipeline(
            model=vc.hubert_model,
            net_g=vc.net_g,
            sid=0,
            audio=audio,
            pitch=2,
            f0_method="rmvpe",
            file_index=index,
            index_rate=0.3,
            pitch_guidance=True,
            volume_envelope=0.7,
            version="v2",
            protect=0.33,
            f0_autotune=False,
            f0_autotune_strength=1.0,
            proposed_pitch=False,
            proposed_pitch_threshold=155.0,
        )
        save(name, out)


if __name__ == "__main__":
    for job in (indexes, synthesis, predictors, convert):
        print(f"Generating {job.__name__} fixtures", flush=True)
        job()

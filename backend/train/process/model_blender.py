import os
import torch
from backend.lib.user_config import get_logs_dir
from collections import OrderedDict


def extract(ckpt):
    a = ckpt["model"]
    opt = OrderedDict()
    opt["weight"] = {}
    for key in a.keys():
        if "enc_q" in key:
            continue
        opt["weight"][key] = a[key]
    return opt


def model_blender(name, path1, path2, ratio):
    try:
        message = f"Model {path1} and {path2} are merged with alpha {ratio}."
        ckpt1 = torch.load(path1, map_location="cpu", weights_only=True)
        ckpt2 = torch.load(path2, map_location="cpu", weights_only=True)

        arch1 = str(ckpt1.get("architecture", "rvc")).lower()
        arch2 = str(ckpt2.get("architecture", "rvc")).lower()
        is_hsvc1 = arch1 in ("hsvc", "harmonix")
        is_hsvc2 = arch2 in ("hsvc", "harmonix")
        if is_hsvc1 != is_hsvc2:
            return "Fail to merge the models. Cannot blend RVC and HSVC models.", None

        def _resolve_sr(ckpt):
            raw = ckpt.get("sr")
            if raw is None and isinstance(ckpt.get("config"), dict):
                raw = ckpt["config"].get("sample_rate")
            return str(raw).lower().replace("k", "000")

        sr1 = _resolve_sr(ckpt1)
        sr2 = _resolve_sr(ckpt2)

        if sr1 != sr2:
            print(
                f"Sample rate of {path1} {sr1} does not match the sample rate of {path2} {sr2}."
            )
            return "The sample rates of the two models are not the same.", None

        cfg = ckpt1["config"]
        cfg_f0 = ckpt1.get("f0", 1)
        cfg_version = ckpt1.get("version", "v2")
        cfg_sr = ckpt1.get("sr", sr1) if is_hsvc1 else sr1
        vocoder = "HSVC" if is_hsvc1 else ckpt1.get("vocoder", "HiFi-GAN")
        speaker_map = ckpt1.get("speaker_map", {}) if is_hsvc1 else None
        embedder_model = ckpt1.get("embedder_model", "contentvec") if is_hsvc1 else None
        speakers_id = ckpt1.get("speakers_id", 1) if is_hsvc1 else None

        if "model" in ckpt1:
            ckpt1 = extract(ckpt1)["weight"]
        else:
            ckpt1 = ckpt1["weight"]
        if "model" in ckpt2:
            ckpt2 = extract(ckpt2)["weight"]
        else:
            ckpt2 = ckpt2["weight"]

        if sorted(list(ckpt1.keys())) != sorted(list(ckpt2.keys())):
            return (
                "Fail to merge the models. The model architectures are not the same.",
                None,
            )

        opt = OrderedDict()
        opt["weight"] = {}
        for key in ckpt1.keys():
            if not ckpt1[key].is_floating_point():
                opt["weight"][key] = ckpt1[key]
            elif (
                key
                in (
                    "emb_g.weight",
                    "timbre_bank.global_emb.weight",
                    "timbre_bank.proto_values.weight",
                )
                and ckpt1[key].shape != ckpt2[key].shape
            ):
                min_shape0 = min(ckpt1[key].shape[0], ckpt2[key].shape[0])
                opt["weight"][key] = (
                    ratio * (ckpt1[key][:min_shape0].float())
                    + (1 - ratio) * (ckpt2[key][:min_shape0].float())
                ).half()
            else:
                opt["weight"][key] = (
                    ratio * (ckpt1[key].float()) + (1 - ratio) * (ckpt2[key].float())
                ).half()

        opt["config"] = cfg
        opt["sr"] = cfg_sr
        opt["f0"] = cfg_f0
        opt["version"] = cfg_version
        opt["info"] = message
        opt["vocoder"] = vocoder
        if is_hsvc1:
            opt["architecture"] = "hsvc"
            opt["speaker_map"] = speaker_map or {}
            opt["embedder_model"] = embedder_model
            opt["speakers_id"] = speakers_id

        torch.save(opt, os.path.join(get_logs_dir(), f"{name}.pth"))
        print(message)
        return message, os.path.join(get_logs_dir(), f"{name}.pth")
    except Exception as error:
        message = f"An error occurred blending the models: {error}"
        print(message)
        return message, None

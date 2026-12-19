"""Check a benchmark directory against the upstream engine. Run outside timed trials."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys

import faiss
import numpy as np
import soundfile as sf
import torch

from benchmark import ROOT, spectral_error


def training_outputs(native, original):
    def manifest(folder):
        # The two implementations enumerate the input directory differently.
        files = {}
        for wav in (folder / "sliced_audios").glob("*.wav"):
            x, sr = sf.read(wav, dtype="float32")
            assert sr == 48000
            files[sha256(x.tobytes()).digest()] = wav.stem
        assert len(files) == 64
        return files

    a, b = manifest(native), manifest(original)
    assert a.keys() == b.keys()
    metrics = {}
    for part in ["extracted", "f0", "f0_voiced"]:
        suffix = ".npy" if part == "extracted" else ".wav.npy"
        x, y = [
            np.concatenate(
                [np.load(folder / part / (files[k] + suffix)) for k in sorted(files)]
            )
            for folder, files in ((native, a), (original, b))
        ]
        assert x.shape == y.shape
        metrics[part] = dict(
            frames=len(x), max=float(np.max(abs(x - y))), mae=float(np.mean(abs(x - y)))
        )
        if part == "f0":
            np.testing.assert_array_equal(x, y)
        elif part == "f0_voiced":
            np.testing.assert_array_equal(x == 0, y == 0)
            assert np.mean(abs(x - y)) < 0.01 and np.max(abs(x - y)) < 3
        else:
            np.testing.assert_allclose(x, y, atol=1e-4, rtol=1e-5)
            for d, features in ((native, x), (original, y)):
                idx = faiss.read_index(str(d / (d.name + ".index")))
                assert (idx.ntotal, idx.d) == x.shape
                # Independently clustered IVF partitions may differ. Verify
                # that both complete tables can be reconstructed by FAISS.
                rows = idx.reconstruct_n(0, idx.ntotal)
                assert sorted(r.tobytes() for r in rows) == sorted(
                    r.tobytes() for r in features
                )
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", type=Path)
    args = parser.parse_args()
    source = Path(os.environ["APPLIO_PYTHON_SOURCE"]).resolve()
    exe = Path(os.environ.get("APPLIO_BIN", ROOT / "target/release/applio")).resolve()
    dest = args.benchmark.resolve()
    out = dest / "quality"
    out.mkdir(exist_ok=True)
    os.environ.update(
        APPLIO_LOGS_DIR=str(out),
        APPLIO_ROOT=str(ROOT),
        APPLIO_CONFIG_FILE=str(dest / "config.json"),
        APPLIO_OFFLINE="1",
        APPLIO_CODE_ROOT=str(ROOT),
    )
    sys.path.insert(0, str(source))
    os.chdir(source)
    from rvc.infer.infer import VoiceConverter
    from rvc.lib.tools.inspect_checkpoint import inspect_checkpoint
    from rvc.lib.tools.analyzer import calculate_features
    from rvc.train.process.model_blender import model_blender
    from rvc.train.process.change_info import change_info
    import librosa

    def cli(*args):
        return json.loads(
            subprocess.check_output(
                [exe, "--json", "--device", "cuda", "--seed", "230", *args]
            )
        )["result"]

    def weights(a, b):
        lhs, rhs = [
            torch.load(f, map_location="cpu", weights_only=True)["weight"]
            for f in (a, b)
        ]
        assert lhs.keys() == rhs.keys()
        for key in lhs:
            assert torch.equal(lhs[key], rhs[key]), key
        return len(lhs)

    native = dest / "logs/Rust225"
    original = dest / "logs/Python225"
    model = native / "Rust225_5e_160s.pth"
    old = original / "Python225_5e_160s.pth"
    results = training_outputs(native, original)
    print(results, flush=True)
    for path in (old, model):
        meta = cli("inspect-model", "--pth-path", path)
        ref = inspect_checkpoint(str(path))
        assert meta == ref, {
            k: (meta.get(k), v) for k, v in ref.items() if meta.get(k) != v
        }
        full = cli("model-information", "--pth-path", path)
        assert (
            full["epoch"] == 5 and full["step"] == 160 and full["vocoder"] == "HiFi-GAN"
        )

    model_blender("pyblend", str(old), str(model), 0.35)
    cli(
        "model-blender",
        "--model-name",
        "rsblend",
        "--pth-path-1",
        old,
        "--pth-path-2",
        model,
        "--ratio",
        "0.35",
    )
    results["blend_tensors"] = weights(out / "pyblend.pth", out / "rsblend.pth")
    change_info(str(old), "test", "pyinfo")
    cli(
        "change-info",
        "--pth-path",
        old,
        "--info",
        "test",
        "--output-path",
        out / "rsinfo.pth",
    )
    results["info_tensors"] = weights(out / "pyinfo/pyinfo.pth", out / "rsinfo.pth")
    assert cli("model-information", "--pth-path", out / "rsinfo.pth")["info"] == "test"
    cli(
        "export-model",
        "--pth-path",
        original / "G_2333333.pth",
        "--output-path",
        out / "rsexport.pth",
        "--step",
        "160",
        "--epoch",
        "5",
    )
    results["export_tensors"] = weights(old, out / "rsexport.pth")
    print(results, flush=True)

    inputs = sorted(
        dest / p.name.removeprefix("rust_model_") for p in dest.glob("rust_model_*.wav")
    )
    assert len(inputs) == 5
    info = cli(
        "audio-analyzer", "--input-path", inputs[0], "--output-path", out / "plot.png"
    )
    _, _, *features = calculate_features(*librosa.load(inputs[0]))
    errors = [
        float(abs(info[k] - v.mean()))
        for k, v in zip(("centroid_hz", "bandwidth_hz", "rolloff_hz"), features)
    ]
    results["analysis_abs_hz"] = errors
    assert max(errors) < 1, errors

    vc = VoiceConverter()
    vc.cleanup_model = lambda: None
    for tag, voice, method, index in [
        ("rust", model, "rmvpe", None),
        ("legacy", old, "rmvpe", original / "Python225.index"),
        ("fcpe", old, "fcpe", None),
        ("swift", old, "swift", None),
    ]:
        vc.get_vc(str(voice), 0)

        def reseed(*_):
            torch.manual_seed(230)

        hook = vc.net_g.enc_p.register_forward_hook(reseed)
        for src in inputs if method == "rmvpe" else inputs[:1]:
            paths = [out / f"{tag}_{engine}_{src.name}" for engine in ("py", "rs")]
            vc.convert_audio(
                str(src),
                str(paths[0]),
                str(voice),
                str(index or ""),
                pitch=2,
                f0_method=method,
                index_rate=0.3,
                volume_envelope=0.7,
                protect=0.33,
            )
            cli(
                "infer",
                "--input-path",
                src,
                "--output-path",
                paths[1],
                "--pth-path",
                voice,
                "--f0-method",
                method,
                "--pitch",
                "2",
                "--volume-envelope",
                "0.7",
                *(["--index-path", index] if index else []),
            )
            x, y = [sf.read(p)[0] for p in paths]
            assert x.shape == y.shape
            error = spectral_error(*paths)
            metrics = dict(
                rms_error=float(np.mean((x - y) ** 2) ** 0.5), log_mel_mae=error
            )
            print(tag, src.name, metrics, flush=True)
            results.setdefault(tag, []).append(metrics)
            assert error < 0.005
        hook.remove()
    (out / "results.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()

"""Read the Rust outputs in the original Python frameworks."""

import os
import subprocess
from pathlib import Path
from unittest.mock import patch

import faiss
import numpy as np
import onnx
import onnxruntime as ort
import torch
from baseline import fixtures, load, normalized, project
from onnx import TensorProto, helper
from rvc.lib.algorithm.synthesizers import Synthesizer


def roundtrip():
    expected = load(fixtures / "hifi.pth")
    actual = load(fixtures / "rust-export.pth")
    for key in expected:
        if key == "weight":
            assert actual[key].keys() == expected[key].keys()
            for name, value in expected[key].items():
                assert torch.equal(actual[key][name], value), name
        else:
            assert actual[key] == expected[key], key
    for original in fixtures.glob("faiss_*.index"):
        queries = np.load(fixtures / f"{original.stem}_q.npy")
        d, i = faiss.read_index(str(original)).search(queries, 8)
        out_d, out_i = faiss.read_index(
            str(fixtures / ("rust_" + original.name))
        ).search(queries, 8)
        np.testing.assert_array_equal(out_i, i)
        np.testing.assert_allclose(out_d, d, rtol=1e-6)


def exported(name, half):
    exe = Path(os.environ.get("APPLIO_BIN", project / "target/debug/applio"))
    path = fixtures / (name + ("_half" if half else "") + ".onnx")
    voice = fixtures / f"{name}.pth"
    cmd = [exe, "model-onnx-export", "--pth-path", voice, "--output-path", path]
    if half:
        cmd.append("--is-half")
    subprocess.run(cmd, check=True)
    onnx.checker.check_model(path, full_check=True)
    # Disable source noise on both sides only in the comparison copy.
    graph = onnx.load(path)
    graph.graph.initializer.append(
        helper.make_tensor("zero_test", TensorProto.FLOAT, [], [0.0])
    )
    for node in graph.graph.node:
        if node.op_type in ("RandomNormalLike", "RandomUniformLike"):
            node.op_type = "Mul"
            node.input.append("zero_test")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    sess = ort.InferenceSession(
        graph.SerializeToString(), opts, providers=["CPUExecutionProvider"]
    )
    del graph
    ck = load(voice)
    net = Synthesizer(*ck["config"], use_f0=ck["f0"], vocoder=ck["vocoder"]).eval()
    missing, extra = net.load_state_dict(normalized(ck["weight"]), strict=False)
    assert not extra and all(key.startswith("enc_q.") for key in missing)
    torch.manual_seed(101)
    for n, skip in [(7, 0), (32, 6), (73, 0)]:
        x = torch.randn(1, n, 768)
        pitch = torch.randint(1, 255, (1, n))
        hz = torch.linspace(118.0, 335.0, n)[None]
        hz[:, :2] = 0
        args = {
            "phone": x.numpy(),
            "phone_lengths": np.array([n], np.int64),
            "sid": np.array([0], np.int64),
            "rate": np.array([1.0 - skip / n], np.float32),
        }
        if ck["f0"]:
            args.update(pitch=pitch.numpy(), nsff0=hz.numpy())
        out = sess.run(["audio"], args)[0]
        with (
            torch.no_grad(),
            patch("torch.randn_like", torch.zeros_like),
            patch("torch.rand", torch.zeros),
        ):
            ref = net.infer(
                x,
                torch.tensor([n]),
                pitch if ck["f0"] else None,
                hz if ck["f0"] else None,
                torch.tensor([0]),
                skip_head=skip,
            )[0].numpy()
        print(
            path.name,
            n,
            skip,
            out.shape,
            "max error",
            np.abs(out - ref).max(),
            flush=True,
        )
        assert np.isfinite(out).all()
        np.testing.assert_allclose(out, ref, rtol=1e-4, atol=0.003 if half else 0.0001)


if __name__ == "__main__":
    roundtrip()
    for name in ("hifi", "refine", "mrf", "nof0"):
        exported(name, False)
    exported("hifi", True)

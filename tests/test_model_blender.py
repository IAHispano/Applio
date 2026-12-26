import os
import sys
import tempfile
import unittest

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from backend.train.process.model_blender import model_blender


class ModelBlenderResultTest(unittest.TestCase):
    """model_blender must always return (message, path).

    core.py unpacks `msg, path = ...` and the voice blender tab has two
    outputs, so a bare string on a failed blend crashed the CLI.
    """

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        os.environ["APPLIO_LOGS_DIR"] = self.tmp.name
        self.addCleanup(os.environ.pop, "APPLIO_LOGS_DIR", None)

    def _model(self, name, sr, layer="dec.conv.weight"):
        path = os.path.join(self.tmp.name, name)
        weight = {"emb_g.weight": torch.ones(2, 3), layer: torch.ones(2, 3)}
        torch.save(
            {"weight": weight, "config": [], "sr": sr, "f0": 1, "version": "v2"},
            path,
        )
        return path

    def test_sample_rate_mismatch(self):
        a = self._model("a.pth", "40k")
        b = self._model("b.pth", "48k")
        message, path = model_blender("out", a, b, 0.5)
        self.assertIn("sample rates", message)
        self.assertIsNone(path)

    def test_different_architectures(self):
        a = self._model("a.pth", "40k")
        b = self._model("b.pth", "40k", layer="dec.other.weight")
        message, path = model_blender("out", a, b, 0.5)
        self.assertIn("architectures", message)
        self.assertIsNone(path)

    def test_missing_file(self):
        a = self._model("a.pth", "40k")
        missing = os.path.join(self.tmp.name, "missing.pth")
        message, path = model_blender("out", a, missing, 0.5)
        self.assertIn("error", message)
        self.assertIsNone(path)

    def test_blend(self):
        a = self._model("a.pth", "40k")
        b = self._model("b.pth", "40k")
        message, path = model_blender("out", a, b, 0.5)
        self.assertIn("merged", message)
        self.assertEqual(os.path.basename(path), "out.pth")
        self.assertTrue(os.path.isfile(path))

    def test_rvc_and_hsvc_mismatch_returns_tuple(self):
        rvc_path = self._model("rvc.pth", "48k")
        hsvc_path = os.path.join(self.tmp.name, "hsvc.pth")
        torch.save(
            {
                "architecture": "hsvc",
                "weight": {"timbre_bank.global_emb.weight": torch.ones(2, 4)},
                "config": {"sample_rate": 48000},
                "sr": "48k",
                "f0": 1,
                "version": "v1",
                "speaker_map": {"s0": 0},
            },
            hsvc_path,
        )
        message, path = model_blender("out", rvc_path, hsvc_path, 0.5)
        self.assertIn("Cannot blend RVC and HSVC", message)
        self.assertIsNone(path)

    def test_hsvc_blend_preserves_metadata_and_integer_buffers(self):
        p1 = os.path.join(self.tmp.name, "hsvc1.pth")
        p2 = os.path.join(self.tmp.name, "hsvc2.pth")
        for idx, p in enumerate((p1, p2), start=1):
            torch.save(
                {
                    "architecture": "hsvc",
                    "weight": {
                        "timbre_bank.global_emb.weight": torch.full(
                            (idx + 1, 4), float(idx)
                        ),
                        "step_buf": torch.tensor([7], dtype=torch.int64),
                    },
                    "config": {"sample_rate": 48000},
                    "sr": "48k",
                    "f0": 1,
                    "version": "v1",
                    "embedder_model": "spin-v2",
                    "speaker_map": {"spk0": 0},
                },
                p,
            )
        message, path = model_blender("hsvc_blend", p1, p2, 0.25)
        self.assertIn("merged", message)
        self.assertTrue(os.path.isfile(path))
        blended = torch.load(path, map_location="cpu", weights_only=True)
        self.assertEqual(blended["architecture"], "hsvc")
        self.assertEqual(blended["embedder_model"], "spin-v2")
        self.assertEqual(blended["weight"]["step_buf"].dtype, torch.int64)
        self.assertEqual(
            tuple(blended["weight"]["timbre_bank.global_emb.weight"].shape), (2, 4)
        )


if __name__ == "__main__":
    unittest.main()

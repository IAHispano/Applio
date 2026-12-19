import os
import sys
import tempfile
import unittest

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from frontend.callbacks import run_model_blender_script as model_blender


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


if __name__ == "__main__":
    unittest.main()

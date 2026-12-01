"""Integration tests for HSVC-native single-pass prepare and FAISS index generation in Applio."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest

import faiss
import numpy as np


class TestApplioHSVCPrepareIntegration(unittest.TestCase):
    def test_extract_index_supports_hsvc_sharded_npz(self):
        with tempfile.TemporaryDirectory() as tmp:
            exp_dir = os.path.join(tmp, "demo_hsvc_model")
            feat_bucket = os.path.join(exp_dir, "hsvc_prepared", "features", "ab")
            os.makedirs(feat_bucket, exist_ok=True)

            rng = np.random.default_rng(123)
            for idx in range(3):
                c50 = rng.standard_normal((60, 768)).astype(np.float32)
                scale = np.maximum(np.max(np.abs(c50), axis=1, keepdims=True), 1e-6) / 127.0
                cq = np.clip(np.round(c50 / scale), -127, 127).astype(np.int8)
                np.savez(
                    os.path.join(feat_bucket, f"clip_{idx}.npz"),
                    content_q=cq,
                    content_scale=scale.squeeze(1).astype(np.float16),
                    n_frames=np.int32(120),
                )

            script = os.path.abspath(
                os.path.join(os.path.dirname(__file__), "..", "backend", "train", "process", "extract_index.py")
            )
            res = subprocess.run(
                [sys.executable, script, exp_dir, "Auto"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, msg=res.stderr + "\n" + res.stdout)
            idx_path = os.path.join(exp_dir, "demo_hsvc_model.index")
            self.assertTrue(os.path.isfile(idx_path))
            index = faiss.read_index(idx_path)
            self.assertEqual(index.d, 768)
            self.assertEqual(index.ntotal, 180)

    def test_core_exports_hsvc_prepare(self):
        import core

        self.assertTrue(callable(core.run_hsvc_prepare_script))


if __name__ == "__main__":
    unittest.main()

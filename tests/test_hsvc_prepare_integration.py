"""Integration tests for HSVC-native single-pass prepare and FAISS index generation in Applio."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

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
                scale = (
                    np.maximum(np.max(np.abs(c50), axis=1, keepdims=True), 1e-6) / 127.0
                )
                cq = np.clip(np.round(c50 / scale), -127, 127).astype(np.int8)
                np.savez(
                    os.path.join(feat_bucket, f"clip_{idx}.npz"),
                    content_q=cq,
                    content_scale=scale.squeeze(1).astype(np.float16),
                    n_frames=np.int32(120),
                )

            script = os.path.abspath(
                os.path.join(
                    os.path.dirname(__file__),
                    "..",
                    "backend",
                    "train",
                    "process",
                    "extract_index.py",
                )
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

    def test_hsvc_prepare_and_train_launch_engine_cli(self):
        import core

        def run_help(command, **kwargs):
            result = subprocess.run(
                [*command, "--help"], capture_output=True, text=True
            )
            self.assertEqual(result.returncode, 0, msg=result.stderr)
            return result

        with tempfile.TemporaryDirectory() as tmp, patch.object(core, "logs_path", tmp):
            with patch.object(core, "run_quiet", side_effect=run_help) as run:
                result = core.run_hsvc_prepare_script("demo", tmp, "auto", 1, gpu="-")
                self.assertIn("prepared", result)
                run.assert_called_once()
                cmd = run.call_args.args[0]
                self.assertIn("auto", cmd)
                self.assertIn("spin-v2", cmd)

            with patch.object(
                core, "run_quiet", side_effect=run_help
            ) as run, patch.object(core, "run_index_script"):
                result = core.run_train_script(
                    model_name="demo",
                    save_every_epoch=1,
                    save_only_latest=True,
                    save_every_weights=False,
                    total_epoch=1,
                    sample_rate="auto",
                    batch_size=1,
                    gpu="-",
                    pretrained=False,
                    cleanup=False,
                    architecture="HSVC",
                )
                self.assertIn("trained successfully", result)
                run.assert_called_once()
                self.assertIn("auto", run.call_args.args[0])

    def test_voice_converter_preserves_speaker_map_on_get_vc(self):
        from backend.infer.infer import VoiceConverter

        vc = VoiceConverter()
        self.assertIsNone(vc.speaker_map)

        def fake_setup(self_rep):
            self_rep.cpt = {"architecture": "hsvc"}
            self_rep.tgt_sr = 48000
            self_rep.n_spk = 1
            self_rep.speaker_map = {"p225": 0}
            self_rep.version = "v2"
            self_rep.use_f0 = 1
            self_rep.vocoder = "HSVC"
            self_rep.text_enc_hidden_dim = 768

        with tempfile.TemporaryDirectory() as tmp:
            dummy = os.path.join(tmp, "dummy.pth")
            with open(dummy, "wb") as f:
                f.write(b"")
            with patch.object(
                VoiceConverter, "load_model", lambda _self, _path: None
            ), patch.object(VoiceConverter, "setup_network", fake_setup):
                vc.get_vc(dummy, sid=0)

        self.assertEqual(vc.speaker_map, {"p225": 0})
        vc.cleanup_model()
        self.assertIsNone(vc.speaker_map)


if __name__ == "__main__":
    unittest.main()

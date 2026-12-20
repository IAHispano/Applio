"""Integration tests for the UI's persistent queries and audio transport."""

import os
import subprocess
import sys
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from frontend import applio_engine as engine
from frontend.callbacks import run_model_information_script


class BridgeTest(unittest.TestCase):
    def test_metadata_refresh_and_independent_workers(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(os.environ, APPLIO_LOGS_DIR=tmp),
        ):
            engine.close_control()
            self.addCleanup(engine.close_control)
            self.addCleanup(engine.stop_infer)
            path = Path(tmp) / "音.pth"
            index = path.with_suffix(".index")
            index.touch()
            for count in (2, 12):
                torch.save(
                    {
                        "weight": {"a": torch.ones(count)},
                        "speakers_id": count,
                        "model_name": "音" * count,
                    },
                    path,
                )
                result = engine.query(
                    "catalog", pthPath=str(path), includeSpeakers=True
                )
                self.assertEqual(result["matched"], str(index))
                self.assertEqual(engine.speaker_ids(result), list(range(count)))
                self.assertEqual(
                    run_model_information_script(path),
                    engine.call("model-information", pth_path=path)["message"],
                )
            control = engine._control
            self.assertEqual(engine.offline("ping")["type"], "pong")
            # No waiting on the conversion worker, even with its request lock held.
            with (
                engine._offline._lock,
                patch.object(engine._offline, "request", side_effect=AssertionError),
            ):
                self.assertEqual(engine.get_speakers_id(path), list(range(12)))
            engine.stop_infer()
            self.assertIs(control, engine._control)
            path.unlink()
            self.assertEqual(engine.get_speakers_id(path), [0])
            self.assertEqual(engine.query("catalog")["model"], [])
            control.terminate()
            control.process.wait(timeout=10)
            self.assertEqual(engine.query("catalog")["model"], [])
            self.assertIsNot(engine._control, control)

    def test_binary_request_failure_keeps_next_header_aligned(self):
        with engine.Worker("realtime-worker", "--device", "cpu") as worker:
            self.assertTrue(worker.ready["pcm_f32le"])
            with self.assertRaisesRegex(engine.EngineError, "open a voice"):
                worker.audio_block(b"\x00\n\r\xff" * 192000)
            for audio in (b"\x01", bytes(192001 * 4)):
                with self.assertRaises(ValueError):
                    worker.audio_block(audio)
            self.assertEqual(worker.request("ping", timeout=5)["type"], "pong")

            self.assertEqual(worker.request("shutdown", timeout=5)["type"], "stopped")

    def test_bad_reply_terminates_worker(self):
        script = """
import sys
print('{"type":"ready"}', flush=True)
sys.stdin.readline()
print('malformed', flush=True)
sys.stdin.readline()
"""
        child = subprocess.Popen(
            [sys.executable, "-c", script],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        with (
            patch.object(engine, "_spawn", return_value=child),
            engine.Worker("worker") as worker,
        ):
            with self.assertRaisesRegex(
                engine.EngineError, "Invalid Applio worker response"
            ):
                worker.request("ping", timeout=5)
            child.wait(timeout=5)
            with self.assertRaises(engine.EngineError):
                worker.request("ping", timeout=5)

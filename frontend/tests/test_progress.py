import io
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import wave

from frontend.applio_engine import EXE, binary, call
from frontend.terminal import TerminalCapture


class EngineTest(unittest.TestCase):
    def test_debug_build_does_not_override_release(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(os.environ, CARGO_TARGET_DIR=tmp, APPLIO_BIN=""),
        ):
            release = Path(tmp) / "release" / EXE
            debug = Path(tmp) / "debug" / EXE
            for path in (release, debug):
                path.parent.mkdir()
                path.touch()
            os.utime(release, (10, 10))
            self.assertEqual(Path(binary()), release.resolve())
            os.environ["APPLIO_BIN"] = str(debug)
            self.assertEqual(Path(binary()), debug)

    def test_worker_progress_and_terminal_view(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            session = root / "session.log"
            session.with_suffix(".size").write_text("74 24")
            audio = root / "audio"
            audio.mkdir()
            for i in range(3):
                with wave.open(str(audio / f"{i}.wav"), "wb") as file:
                    file.setparams((1, 2, 40000, 0, "NONE", ""))
                    file.writeframes(b"\x00\x10" * 40000)
            with (
                patch.dict(
                    os.environ,
                    APPLIO_TERMINAL_LOG=str(session),
                    APPLIO_LOGS_DIR=str(root / "logs"),
                    APPLIO_PROGRESS="always",
                ),
                patch("sys.stderr", new_callable=io.StringIO) as stderr,
            ):
                result = call(
                    "preprocess",
                    model_name="test",
                    sample_rate=40000,
                    dataset_path=audio,
                    cut_preprocess="Skip",
                    normalization_mode="none",
                    cpu_cores=2,
                )
            self.assertEqual(result["result"]["files"], 3)
            raw = stderr.getvalue()
            self.assertIn("\rPreprocessing", raw)
            self.assertIn("█", raw)
            self.assertNotIn("�", raw)
            session.write_bytes(raw.encode())
            view = TerminalCapture.read(SimpleNamespace(path=session))
            self.assertEqual(view.count("100%"), 1)
            self.assertIn("3/3", view)
            self.assertNotIn("1/3", view)
            self.assertTrue(all(len(line) < 74 for line in raw.splitlines()))

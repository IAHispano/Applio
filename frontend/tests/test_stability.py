"""Regression tests for settings, uploads and pretrained pair publication."""

from concurrent.futures import ThreadPoolExecutor
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

import torch

from frontend import applio_engine as engine
from frontend import preferences


class StabilityTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        engine.close_control()
        patch_env = patch.dict(
            os.environ,
            APPLIO_CONFIG_FILE=str(self.root / "config.json"),
            APPLIO_MODELS_DIR=str(self.root / "models"),
            APPLIO_ROOT=tmp.name,
            APPLIO_OFFLINE="1",
        )
        patch_env.start()
        self.addCleanup(patch_env.stop)
        self.addCleanup(engine.close_control)

    def test_concurrent_settings_preserve_nested_fields(self):
        path = self.root / "config.json"
        with engine.Worker("worker", "--device", "cpu") as second:
            preferences.save_preferences(language="日本語", realtime={"device": 4})
            with ThreadPoolExecutor(max_workers=8) as pool:
                list(
                    pool.map(
                        lambda i: (
                            preferences.save_preferences(realtime={str(i): i})
                            if i % 2
                            else second.request(
                                "preferences", changes={"realtime": {str(i): i}}
                            )
                        ),
                        range(32),
                    )
                )
            data = preferences.read_preferences()
            self.assertEqual(data["language"], "日本語")
            self.assertEqual(data["realtime"]["device"], 4)
            self.assertEqual(data["realtime"]["input_device"], "")
            self.assertTrue(all(data["realtime"][str(i)] == i for i in range(32)))
            # Force an I/O failure before publishing a change.
            lock = path.with_suffix(".json.lock")
            lock.unlink()
            lock.mkdir()
            with self.assertRaises(engine.EngineError):
                preferences.save_preferences(language="en")
            self.assertEqual(preferences.read_preferences(), data)
            lock.rmdir()
            self.assertEqual(list(self.root.iterdir()), [path])
            path.write_text("{", encoding="utf-8")
            with self.assertRaisesRegex(engine.EngineError, "invalid JSON"):
                preferences.save_preferences(language="en")
            self.assertEqual(path.read_bytes(), b"{")

    def test_incomplete_upload_preserves_destination(self):
        from frontend.library import import_file

        dest = self.root / "voice.pth"
        dest.write_bytes(b"original")
        with self.assertRaises(FileNotFoundError):
            import_file(self.root / "missing", dest)
        self.assertEqual(dest.read_bytes(), b"original")
        self.assertEqual(list(self.root.iterdir()), [dest])

    def test_bad_second_checkpoint_preserves_both_pretraineds(self):
        models = self.root / "models"
        custom = models / "pretraineds/custom"
        custom.mkdir(parents=True)
        for name in ("G.pth", "D.pth"):
            (custom / name).write_bytes(b"original")
        weights = {"model": {"x": torch.ones(1)}}
        torch.save(weights, self.root / "G.pth")
        (self.root / "D.pth").write_bytes(b"truncated")
        handler = partial(SimpleHTTPRequestHandler, directory=str(self.root))
        with (
            ThreadingHTTPServer(("127.0.0.1", 0), handler) as server,
            patch.dict(
                os.environ,
                APPLIO_MODELS_DIR=str(models),
                NO_PROXY="127.0.0.1",
                no_proxy="127.0.0.1",
            ),
        ):
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            base = f"http://127.0.0.1:{server.server_port}"
            urls = dict(generator=base + "/G.pth", discriminator=base + "/D.pth")
            try:
                os.environ["APPLIO_OFFLINE"] = "1"
                with self.assertRaisesRegex(engine.EngineError, "offline"):
                    engine.call("download-pretrained", **urls)
                del os.environ["APPLIO_OFFLINE"]
                with self.assertRaisesRegex(engine.EngineError, "invalid D checkpoint"):
                    engine.call("download-pretrained", **urls)
                for name in ("G.pth", "D.pth"):
                    self.assertEqual((custom / name).read_bytes(), b"original")
                torch.save({"model": {}}, self.root / "D.pth")
                with self.assertRaisesRegex(engine.EngineError, "no weights"):
                    engine.call("download-pretrained", **urls)
                self.assertEqual((custom / "G.pth").read_bytes(), b"original")
                torch.save(weights, self.root / "D.pth")
                result = engine.call("download-pretrained", **urls)["result"]
                self.assertEqual(result["files"], ["G.pth", "D.pth"])
                for name in result["files"]:
                    self.assertEqual(
                        (custom / name).read_bytes(), (self.root / name).read_bytes()
                    )
            finally:
                server.shutdown()
                thread.join()

    def test_release_order_and_offline_mode(self):
        from assets import version_checker

        with (
            patch.dict(os.environ, APPLIO_OFFLINE="1"),
            patch.object(version_checker.httpx, "get") as get,
        ):
            self.assertIsNone(version_checker.obtain_tag_name())
            get.assert_not_called()
        for local, tag, status in [
            ("4.0.0", "v3.10.0", "newer"),
            ("3.9", "v3.10.0", "older"),
            ("3.10", "v3.10.0", "is the latest"),
            ("3.10", "invalid", "Could not compare"),
        ]:
            with (
                patch.object(version_checker, "load_local_version", return_value=local),
                patch.object(version_checker, "obtain_tag_name", return_value=tag),
            ):
                self.assertIn(status, version_checker.compare_version())

    def test_plugin_update_is_staged_and_preserves_user_files(self):
        from frontend.tabs.plugins import plugins_core as plugins
        from zipfile import ZipFile

        installed = self.root / "installed"
        installed.mkdir()
        archive = self.root / "download.zip"
        folder = installed / "demo"
        with (
            patch.object(plugins, "plugins_path", installed),
            patch.object(plugins, "restart_applio") as restart,
            patch.object(plugins.gr, "Info"),
            patch.dict(os.environ, APPLIO_OFFLINE="1"),
        ):
            with ZipFile(archive, "w") as out:
                out.writestr("demo/plugin.py", "first")
                out.writestr("unrelated/data", "ignored")
            plugins.save_plugin_dropbox(str(archive))
            self.assertFalse((installed / "unrelated").exists())
            (folder / "settings").write_text("keep", encoding="utf-8")
            with ZipFile(archive, "w") as out:
                out.writestr("demo/plugin.py", "second")
                out.writestr("demo/requirements.txt", "example")
            with self.assertRaisesRegex(RuntimeError, "offline"):
                plugins.save_plugin_dropbox(str(archive))
            self.assertEqual((folder / "plugin.py").read_text(), "first")
            with ZipFile(archive, "w") as out:
                out.writestr("demo/plugin.py", "third")
            plugins.save_plugin_dropbox(str(archive))
            self.assertEqual((folder / "plugin.py").read_text(), "third")
            self.assertEqual((folder / "settings").read_text(), "keep")
            self.assertEqual(preferences.read_preferences()["plugins"], ["demo"])
            self.assertEqual(restart.call_count, 2)

    def test_offline_pretrained_catalog(self):
        from frontend.tabs.download import download

        self.assertEqual(download.fetch_pretrained_data(), {})
        catalog = {"Titan": {"40k": {"G": "model/G.pth", "D": "model/D.pth"}}}
        cache = self.root / "models/pretraineds/custom/pretrains.json"
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(catalog), encoding="utf-8")
        self.assertEqual(download.fetch_pretrained_data(), catalog)

    def test_native_presets_and_training_catalog(self):
        for name in ("../escape", "/absolute", "a\\b", "C:drive"):
            with self.assertRaises(engine.EngineError):
                engine.query("preset", folder="presets", name=name, values={"pitch": 3})
        engine.query("preset", folder="presets", name="音", values={"pitch": 4})
        self.assertEqual(engine.query("preset", folder="presets")["names"], ["音"])
        self.assertEqual(
            engine.query("preset", folder="presets", name="音")["values"], {"pitch": 4}
        )
        with self.assertRaises(engine.EngineError):
            engine.query("preset", folder="../logs", name="test", values={})
        for name in [
            "assets/datasets/音/take.WAV",
            "assets/audios/voice.flac",
            "assets/audios/voice_output.wav",
            "logs/test/test_10e_32s.pth",
            "logs/test/test_2e_6s.pth",
            "logs/test/G_6.pth",
            "logs/test/test.index",
            "logs/test/.tmpabc/partial.pth",
        ]:
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
        files = engine.query("training_files")
        self.assertEqual(files["datasets"], [str(Path("assets/datasets/音"))])
        self.assertEqual(files["models"], ["test"])
        self.assertEqual(len(files["pth"]), 3)
        self.assertEqual(len(files["index"]), 1)
        self.assertEqual(
            engine.query("audio_files")["files"],
            [str(Path("assets/audios/voice.flac"))],
        )
        self.assertEqual(
            [Path(p).name for p in engine.query("catalog")["model"]],
            ["test_2e_6s.pth", "test_10e_32s.pth"],
        )

import os
import sys
import tempfile
import unittest
import zipfile
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


class FailedDownloadTest(unittest.TestCase):
    """A broken zip must not make the next model downloads fail."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.logs = os.path.realpath(tmp.name)
        self.zips = os.path.join(self.logs, "zips")
        os.makedirs(self.zips)

        env = mock.patch.dict(os.environ, {"APPLIO_LOGS_DIR": self.logs})
        env.start()
        self.addCleanup(env.stop)

        from backend.lib.tools import model_download

        self.module = model_download
        zips_path = mock.patch.object(model_download, "zips_path", self.zips)
        zips_path.start()
        self.addCleanup(zips_path.stop)

    def download(self, name, content=None):
        def fake_download(url):
            path = os.path.join(self.zips, name)
            if content is not None:
                with open(path, "wb") as f:
                    f.write(content)
            else:
                with zipfile.ZipFile(path, "w") as f:
                    f.writestr("weights.pth", b"model")
            return "downloaded"

        with mock.patch.object(self.module, "download_from_url", fake_download):
            return self.module.model_download_pipeline("url")

    def test_next_download_works_after_a_broken_zip(self):
        # e.g. a share link that returns a web page instead of the file
        self.assertEqual(self.download("Bad.zip", b"<html></html>"), "Error")
        self.assertEqual(os.listdir(self.zips), [])

        model = os.path.join(self.logs, "Good", "Good.pth")
        self.assertEqual(self.download("Good.zip"), ([model], []))
        self.assertTrue(os.path.isfile(model))


if __name__ == "__main__":
    unittest.main()

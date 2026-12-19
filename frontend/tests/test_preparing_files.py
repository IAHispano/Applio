import builtins
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from frontend.applio_engine import call


class GenerateFilelistEncodingTest(unittest.TestCase):
    """filelist.txt must be UTF-8: the trainer reads it back with encoding="utf-8".

    A model named with Arabic letters (logs/<name>) put non-cp1252 characters
    into the absolute paths written to the list; with the Windows ANSI default
    the write raised UnicodeEncodeError, and with cp936/cp932 it produced bytes
    the UTF-8 reader rejects.
    """

    def test_non_ascii_model_dir_round_trips(self):
        real_open = builtins.open

        def ansi_open(file, mode="r", *args, **kwargs):
            # Emulate a Windows western-locale default for text mode
            if "b" not in mode and kwargs.get("encoding") is None and not args[1:2]:
                kwargs["encoding"] = "cp1252"
            return real_open(file, mode, *args, **kwargs)

        with tempfile.TemporaryDirectory() as tmp:
            model_path = os.path.join(tmp, "نموذج_صوت")
            for sub, ext in (
                ("sliced_audios", ".wav"),
                ("extracted", ".npy"),
                ("f0", ".wav.npy"),
                ("f0_voiced", ".wav.npy"),
            ):
                os.makedirs(os.path.join(model_path, sub))
                with real_open(os.path.join(model_path, sub, "0_1" + ext), "wb"):
                    pass

            builtins.open = ansi_open
            try:
                call(
                    "filelist",
                    model_path=model_path,
                    sample_rate=40000,
                    include_mutes=0,
                )
            finally:
                builtins.open = real_open

            with real_open(
                os.path.join(model_path, "filelist.txt"), encoding="utf-8"
            ) as f:
                lines = [line.strip().split("|") for line in f]

        self.assertEqual(len(lines), 1)
        self.assertIn("نموذج_صوت", lines[0][0])
        self.assertEqual(lines[0][4], "0")


if __name__ == "__main__":
    unittest.main()

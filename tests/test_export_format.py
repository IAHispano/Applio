import os
import shutil
import sys
import tempfile
import unittest

import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from backend.infer.infer import VoiceConverter


class ExportFormatTest(unittest.TestCase):
    """Every format in the Export Format list must give a file.

    soundfile cannot write M4A, so that choice only printed an error and the
    interface was given the path of a file that did not exist.
    """

    def _export(self, source_name, output_format):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        source = os.path.join(tmp.name, source_name)
        audio = 0.3 * np.sin(2 * np.pi * 440 * np.arange(40000) / 40000)
        sf.write(source, audio, 40000, format="WAV")
        target = os.path.join(tmp.name, f"song_output.{output_format.lower()}")
        result = VoiceConverter.convert_audio_format(source, target, output_format)
        self.assertEqual(result, target)
        return target

    def test_soundfile_formats(self):
        for output_format in ("MP3", "FLAC", "OGG"):
            with self.subTest(output_format):
                target = self._export("song_output.wav", output_format)
                self.assertEqual(sf.info(target).format, output_format)

    @unittest.skipUnless(shutil.which("ffmpeg"), "needs ffmpeg")
    def test_m4a(self):
        # "core.py infer --output-path song_output.m4a" writes the WAV there first.
        for source_name in ("song_output.wav", "song_output.m4a"):
            with self.subTest(source_name):
                target = self._export(source_name, "M4A")
                with open(target, "rb") as file:
                    self.assertEqual(file.read(12)[4:], b"ftypM4A ")


if __name__ == "__main__":
    unittest.main()

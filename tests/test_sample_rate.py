import os
import sys
import tempfile
import unittest
import wave

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from backend.lib.sample_rate import resolve_sample_rate


def write_wav(path, rate):
    with wave.open(path, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(b"\x00\x00" * (rate // 10))


class ResolveSampleRateTest(unittest.TestCase):
    def test_auto_uses_highest_supported_source_rate(self):
        with tempfile.TemporaryDirectory() as tmp:
            os.makedirs(os.path.join(tmp, "0"))
            write_wav(os.path.join(tmp, "0", "a.wav"), 44100)
            write_wav(os.path.join(tmp, "0", "b.wav"), 32000)
            self.assertEqual(resolve_sample_rate("auto", tmp), 44100)

            os.remove(os.path.join(tmp, "0", "a.wav"))
            self.assertEqual(resolve_sample_rate("AUTO", tmp), 32000)

    def test_explicit_values_and_fallbacks(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(resolve_sample_rate("48000", tmp), 48000)
            self.assertEqual(resolve_sample_rate(40000, tmp), 40000)
            self.assertEqual(
                resolve_sample_rate("auto", os.path.join(tmp, "missing")), 40000
            )

            corrupt = os.path.join(tmp, "bad.wav")
            with open(corrupt, "wb"):
                pass
            self.assertEqual(resolve_sample_rate("auto", tmp), 40000)

    def test_invalid_value_is_rejected(self):
        with self.assertRaises(ValueError):
            resolve_sample_rate("not-a-rate")
        with self.assertRaises(ValueError):
            resolve_sample_rate(True)


if __name__ == "__main__":
    unittest.main()

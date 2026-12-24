import os
import sys
import tempfile
import unittest

import numpy as np
from scipy.io import wavfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from backend.train.preprocess.preprocess import preprocess_training_set

SAMPLE_RATE = 40000


def preprocess(dataset, model):
    preprocess_training_set(
        dataset, SAMPLE_RATE, 1, model, "Skip", False, 3.0, 0.3, "none"
    )


class PreprocessRerunTest(unittest.TestCase):
    """A second dataset under the same model name must not reuse old features."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = tmp.name
        self.model = os.path.join(self.tmp, "model")

    def make_dataset(self, name, count, level):
        folder = os.path.join(self.tmp, name)
        os.makedirs(folder)
        audio = np.full(SAMPLE_RATE, level, dtype=np.float32)
        for i in range(count):
            wavfile.write(os.path.join(folder, f"{i}.wav"), SAMPLE_RATE, audio)
        return folder

    def files(self, folder):
        return sorted(os.listdir(os.path.join(self.model, folder)))

    def test_old_slices_and_features_are_removed(self):
        preprocess(self.make_dataset("first", 2, 0.1), self.model)
        self.assertEqual(self.files("sliced_audios"), ["0_0_0.wav", "0_1_0.wav"])

        # What feature extraction leaves behind for the first dataset
        for folder, ext in (("extracted", "npy"), ("f0", "wav.npy")):
            os.makedirs(os.path.join(self.model, folder))
            for name in ("0_0_0", "0_1_0"):
                np.save(os.path.join(self.model, folder, f"{name}.{ext}"), [1.0])
        os.makedirs(os.path.join(self.model, "f0_voiced"))
        np.save(os.path.join(self.model, "f0_voiced", "0_0_0.wav.npy"), [1.0])
        weights = os.path.join(self.model, "model_10e_100s.pth")
        open(weights, "wb").close()

        preprocess(self.make_dataset("second", 1, 0.2), self.model)

        self.assertEqual(self.files("sliced_audios"), ["0_0_0.wav"])
        for folder in ("extracted", "f0", "f0_voiced"):
            self.assertEqual(self.files(folder), [])
        self.assertTrue(os.path.exists(weights))
        _, audio = wavfile.read(os.path.join(self.model, "sliced_audios", "0_0_0.wav"))
        self.assertAlmostEqual(float(audio.max()), 0.2, places=5)

    def test_dataset_inside_the_model_folder_is_kept(self):
        preprocess(self.make_dataset("first", 2, 0.1), self.model)
        slices = os.path.join(self.model, "sliced_audios")

        preprocess(slices, self.model)

        self.assertEqual(self.files("sliced_audios"), ["0_0_0.wav", "0_1_0.wav"])


if __name__ == "__main__":
    unittest.main()

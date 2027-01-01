import contextlib
import io
import os
import sys
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np
from scipy.io import wavfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from backend.train.data_utils import (
    BUCKET_BOUNDARIES,
    DistributedBucketSampler,
    TextAudioLoaderMultiNSFsid,
)
from backend.train.preprocess.preprocess import PreProcess

# sample rate -> hop length, as in backend/configs
HOP_LENGTHS = {24000: 240, 32000: 320, 40000: 400, 44100: 441, 48000: 480}


class TrainClipLengthsTest(unittest.TestCase):
    """Preprocessed clips of up to 9 seconds must reach the training batches."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = tmp.name

    def write_clip(self, sample_rate, seconds, index=0):
        """Writes a clip the way the 'Skip' mode of preprocess does."""
        audio = np.random.default_rng(index).uniform(
            -0.5, 0.5, round(sample_rate * seconds)
        )
        pp = PreProcess(sample_rate, self.tmp)
        pp.process_audio_segment(audio, 0, index, 0, "none")
        return os.path.join(pp.gt_wavs_dir, f"0_{index}_0.wav")

    def dataset(self, sample_rate, paths):
        filelist = os.path.join(self.tmp, "filelist.txt")
        with open(filelist, "w", encoding="utf-8") as f:
            for path in paths:
                # One feature for every two spectrogram frames, one pitch per frame
                frames = round(wavfile.read(path)[1].shape[0] / sample_rate * 100)
                np.save(path + ".phone.npy", np.zeros((frames // 2, 8), np.float32))
                np.save(path + ".f0.npy", np.ones(frames + 1, np.float32))
                f0 = path + ".f0.npy"
                f.write(f"{path}|{path}.phone.npy|{f0}|{f0}|0\n")
        return TextAudioLoaderMultiNSFsid(
            SimpleNamespace(
                training_files=filelist,
                max_wav_value=32768.0,
                sample_rate=sample_rate,
                filter_length=2048,
                hop_length=HOP_LENGTHS[sample_rate],
                win_length=2048,
            )
        )

    def used(self, dataset):
        sampler = DistributedBucketSampler(
            dataset, 1, list(BUCKET_BOUNDARIES), num_replicas=1, rank=0
        )
        return sorted(i for batch in sampler for i in batch)

    def test_clips_up_to_nine_seconds_are_used(self):
        for sample_rate in HOP_LENGTHS:
            with self.subTest(sample_rate=sample_rate):
                seconds = [0.4, 3.0, 6.7, 7.0, 9.0]
                dataset = self.dataset(
                    sample_rate,
                    [self.write_clip(sample_rate, s, i) for i, s in enumerate(seconds)],
                )
                self.assertEqual(self.used(dataset), [0, 1, 2, 3, 4])
                for index, length in enumerate(dataset.lengths):
                    # The spectrogram is one frame shorter at 44.1 kHz (odd hop)
                    self.assertAlmostEqual(length, dataset[index][0].shape[1], delta=1)

    def test_sixteen_bit_clips_are_measured_the_same(self):
        # Most of the silent clips in logs/mute are 16-bit
        path = os.path.join(self.tmp, "mute.wav")
        wavfile.write(path, 40000, np.zeros(3 * 40000, np.int16))
        self.assertEqual(self.dataset(40000, [path]).lengths, [300])

    def test_start_of_longer_clips_is_used_with_a_warning(self):
        path = self.write_clip(40000, 12.0)
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            dataset = self.dataset(40000, [path, self.write_clip(40000, 3.0, 1)])
        self.assertIn("1 of 2 audio segments are longer than 9", output.getvalue())
        self.assertEqual(self.used(dataset), [0, 1])

        spec, wav, phone, *_ = dataset[0]
        self.assertEqual((spec.shape[1], phone.shape[0]), (900, 900))
        np.testing.assert_array_equal(
            wav[0].numpy(), wavfile.read(path)[1][: 9 * 40000]
        )


if __name__ == "__main__":
    unittest.main()

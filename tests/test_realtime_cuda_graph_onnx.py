import os
import sys
import unittest
from contextlib import nullcontext
from unittest import mock

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

# The realtime module pulls in torchcrepe and the ONNX/FCPE stack at import
# time; none of it is exercised here.
for _name in ("torchcrepe", "faiss", "librosa", "torchaudio"):
    sys.modules.setdefault(_name, mock.MagicMock())

from backend.realtime.pipeline import Realtime_Pipeline


class CudaGraphOnnxDecoderTest(unittest.TestCase):
    """The CUDA-graph replay path with an ONNX decoder finishes the block.

    With APPLIO_ENABLE_CUDA_GRAPHS=1 and an ONNX decoder running on CUDA, the
    replayed decoder inputs go through _finish_audio, which takes five
    arguments; the call site passed six and raised TypeError on every block.
    """

    def test_replay_runs_decoder_and_finishes_block(self):
        pipe = Realtime_Pipeline.__new__(Realtime_Pipeline)
        pipe._graph_supported = True
        pipe._graph_failed = False
        pipe._graph_cache = None
        pipe.f0_method = "rmvpe"
        pipe.device = "cpu"
        pipe.hubert_model = pipe.f0_model = pipe.big_tsr = pipe.torch_sid = None
        pipe.embedder_fp16 = False
        pipe.index = None

        decoded = torch.ones(1, 1, 8)
        pipe.vc = mock.MagicMock()
        pipe.vc.onnx_decoder = True
        pipe.vc.decoder_fp16 = False
        pipe.vc.net_g.dec.run_decoder.return_value = decoded
        pipe._voice_conversion = mock.MagicMock(return_value=(1, 2, 3))

        audio = torch.zeros(16)
        # return_length (args[5]) and volume_envelope (args[7]) as passed by
        # the realtime callback; the rest is unused on this path.
        args = (0, 0.0, 0, 0, 0, 4, 0, 1.0)
        with mock.patch.object(torch.cuda, "CUDAGraph"), mock.patch.object(
            torch.cuda, "graph", return_value=nullcontext()
        ), mock.patch.object(torch.cuda, "current_stream"), mock.patch.object(
            torch.cuda, "set_stream"
        ):
            out = pipe.voice_conversion(audio, None, None, *args)

        self.assertEqual(out.shape, (8,))
        pipe.vc.net_g.dec.run_decoder.assert_called_once_with(1, 2, 3)


if __name__ == "__main__":
    unittest.main()

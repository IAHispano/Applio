"""Regression tests for AMD/ROCm phase-decomposed dilated conv1d in backend.lib.zluda."""

import pytest
import torch
import torch.nn.functional as F

from backend.lib.zluda import _conv1d_phases


@pytest.mark.parametrize(
    "in_ch,out_ch,kernel,pad,dilation,groups,length,use_bias",
    [
        # HSVC causal dilated depthwise ConvNeXt blocks (pad=0 after manual left-pad!)
        (16, 16, 7, 0, 2, 16, 37, True),
        (16, 16, 7, 0, 4, 16, 53, True),
        (16, 16, 7, 0, 8, 16, 97, False),
        # HiFi-GAN / NSF same-padded ResBlocks
        (12, 12, 3, 3, 3, 1, 64, True),
        (12, 12, 3, 5, 5, 1, 63, True),
        # Arbitrary asymmetric / small / grouped convs
        (8, 12, 5, 2, 3, 4, 41, True),
        (4, 6, 3, 0, 3, 1, 7, False),
        # Exact minimal valid output length (L_out == 1)
        (4, 4, 3, 0, 4, 1, 9, True),
    ],
)
def test_conv1d_phases_matches_native_conv1d(
    in_ch, out_ch, kernel, pad, dilation, groups, length, use_bias
):
    torch.manual_seed(0)
    x = torch.randn(2, in_ch, length)
    w = torch.randn(out_ch, in_ch // groups, kernel)
    b = torch.randn(out_ch) if use_bias else None

    ref = F.conv1d(x, w, b, stride=1, padding=pad, dilation=dilation, groups=groups)
    got = _conv1d_phases(x, w, b, pad, dilation, groups, conv1d_fn=F.conv1d)
    assert got.shape == ref.shape
    torch.testing.assert_close(got, ref, atol=1e-5, rtol=1e-5)


def test_conv1d_phases_handles_non_contiguous_input():
    torch.manual_seed(1)
    x = torch.randn(2, 41, 8).transpose(1, 2)  # non-contiguous [B, C, T]
    assert not x.is_contiguous()
    w = torch.randn(8, 1, 7)
    b = torch.randn(8)
    ref = F.conv1d(x, w, b, stride=1, padding=0, dilation=4, groups=8)
    got = _conv1d_phases(x, w, b, 0, 4, 8, conv1d_fn=F.conv1d)
    assert got.shape == ref.shape
    torch.testing.assert_close(got, ref, atol=1e-5, rtol=1e-5)


def test_conv1d_phases_short_input_falls_back_to_native_error():
    x = torch.randn(1, 4, 5)
    w = torch.randn(4, 4, 3)
    with pytest.raises(RuntimeError):
        _conv1d_phases(x, w, None, pad=0, dilation=4, groups=1, conv1d_fn=F.conv1d)

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check the seven-token draft FFN storage contract on CPU."""

import pytest
import torch

from vllm.models.kimi_k3.amd.specialized_decode.draft import mx_ffn
from vllm.models.kimi_k3.amd.specialized_decode.runtime.tiled import pack


def test_mx_ffn_packets():
    # 513 tiles exercises the last partial batch in the builder.
    col = torch.arange(128).view(1, -1)
    row = torch.arange(513 * 16).view(-1, 1)
    x = ((col + 13 * row) % 85 - 42).float()
    x *= torch.exp2(((row + col // 32) % 18 - 9).float())
    x[0, :32] = 0.0
    x[0, 0] = -0.0
    x[0, 32:36] = torch.tensor([448.0, -448.0, 1 / 512, -0.0])
    x = x.bfloat16()
    original = pack(x)
    buf = mx_ffn.pack(original)
    assert buf.dtype == torch.uint8 and buf.shape == (x.numel() * 33 // 32,)
    assert buf.is_contiguous() and buf.data_ptr() % 16 == 0
    assert torch.equal(original.view(torch.int16), pack(x).view(torch.int16))
    assert buf[0] == 128  # negative zero

    # Reference groups are ordinary rows prior to the native permutation.
    rows = x.float().view(-1, 32)
    peak = rows.abs().amax(1, keepdim=True)
    exp = torch.where(peak == 0, 0.0, torch.ceil(torch.log2(peak / 448.0)))
    quantized = (rows / exp.exp2()).to(torch.float8_e4m3fn)
    ref = pack((quantized.float() * exp.exp2()).bfloat16().view_as(x))
    # The kernel reads four 32-column MFMA fragments per row. Byte q
    # of header lane%16 scales eight elements from half q%2 of vector q//2.
    values = buf[: x.numel()].view(torch.float8_e4m3fn).view(-1, 2, 64, 2, 8)
    codes = buf[x.numel() :].view(-1, 16, 4)
    assert torch.equal(codes, (exp + 127).byte().reshape_as(codes))
    want = ref.view(-1, 4, 64, 8)
    lanes = torch.arange(64) % 16
    for q in range(4):
        scale = (codes[:, lanes, q].float() - 127).exp2()
        got = values[:, q // 2, :, q % 2].float() * scale.unsqueeze(-1)
        assert torch.equal(
            got.bfloat16().view(torch.int16), want[:, q].view(torch.int16)
        )


def test_mx_ffn_range():
    raw = torch.zeros((16, 128), dtype=torch.bfloat16)
    raw[0, :32] = 448 * 2.0**-117
    raw[0, 32:64] = 448 * 2.0**119
    assert mx_ffn.pack(pack(raw))[raw.numel() :][:4].tolist() == [10, 246, 127, 127]
    for bad in (float("nan"), float("inf"), 2.0**-125, torch.finfo(torch.bfloat16).max):
        raw[1, :32] = bad
        with pytest.raises(ValueError, match="safe MXFP8 range"):
            mx_ffn.pack(pack(raw))
    for bad_layout in (raw[:0], raw[:, :-1], raw[:-1], raw[:, ::2], raw.float()):
        with pytest.raises(ValueError, match="16x128"):
            mx_ffn.pack(bad_layout)

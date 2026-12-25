# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU storage and identity checks for the optional TP8 MXFP8 K1 descriptor."""

from types import SimpleNamespace

import pytest
import torch

from vllm.models.kimi_k3.amd.specialized_decode.runtime import mx_input as mx
from vllm.models.kimi_k3.amd.specialized_decode.runtime.bf16_pack import PackedInput


def test_mx_input_lanes():
    # Distinguish each quarter, MFMA half, scale byte, wave and row.
    n = 3
    src = torch.arange(n * 16 * 7168).view(n, 16, 7168)
    src = ((src * 23) % 503 - 251).to(torch.bfloat16)
    src[0, 0, :32] = 0
    src[0, 0, 32:64] = 448
    src[0, 0, 64:96] = 450
    dst = torch.empty(n, 7, 8, 2, 4, 16, 16, dtype=torch.uint8)
    sc = torch.empty(n, 2, 8, 4, 16, 4, dtype=torch.uint8)
    assert mx._pack_part(src, dst, sc)
    assert sc[0, 0, 0, :, 0, 0].tolist()[:3] == [1, 127, 128]
    assert not sc[:, 1, :, :, :, 3].any()
    # Addressing of one 64-lane wave in the decoder. The scalar reference
    # uses frexp so it is independent of the packer's log2 path.
    f = src.float().view(n, 16, 7, 8, 4, 32)
    m, e = torch.frexp(f.abs().amax(-1))
    exp = torch.where(m == 0, -126, e - 9 + (m > 0.875))
    assert torch.equal(
        sc.permute(0, 4, 1, 5, 2, 3).reshape(n, 16, 8, 8, 4)[:, :, :7], exp + 127
    )
    fp = torch.ldexp(f, -exp.unsqueeze(-1)).to(torch.float8_e4m3fn)
    decoded = dst.permute(0, 5, 1, 2, 3, 4, 6).reshape_as(f)
    assert torch.equal(decoded, fp.view(torch.uint8))
    # Index all eight 16-byte fragments as the hardware does. In particular
    # lane group d supplies the scale for columns 32*d..32*d+31, while its
    # payload halves use scales from groups d//2 and 2+d//2 respectively.
    lane = torch.arange(64)
    d, r = lane // 16, lane % 16
    for half in range(2):
        k = 16 * d + 64 * half
        scales = sc[0, 0, 0, 2 * half + d // 2, r, 0].int() - 127
        values = src[0, r[:, None], k[:, None] + torch.arange(16)].float()
        expected = torch.ldexp(values, -scales[:, None]).to(torch.float8_e4m3fn)
        assert torch.equal(dst[0, 0, 0, half].view(64, 16), expected.view(torch.uint8))
    for invalid in (torch.nan, torch.inf, -torch.inf):
        src[-1, -1, -1] = invalid
        assert not mx._pack_part(src, dst, sc)


@pytest.mark.parametrize("column", [-1, 78, 106, 122])
def test_mx_input_descriptor(column):
    assert mx.PREFIX_BYTES == 74_651_136
    assert mx.PAYLOAD_BYTES == 45_072_384
    assert mx.EXTRA_BYTES == 46_682_112
    weight = torch.ones((6288, 7168), dtype=torch.bfloat16)
    # This outlier needs the BF16 codec's biased column.
    if column >= 0:
        weight[0, column] = 2.0**-32
    weight[-1, -1] = -2
    prefix = PackedInput.prepare(weight, column)
    valid = torch.tensor(True)
    x = mx._append(prefix, weight, column, weight.device, valid)
    assert valid
    data = x.for_weight(weight, column)
    assert data.data_ptr() % 256 == 0
    assert data.nbytes == 121_333_248 and data.dtype == torch.int32
    assert torch.equal(data[: prefix.data.numel()], prefix.data)
    raw = data.view(torch.uint8)
    fp = raw[mx.PREFIX_BYTES : mx.PREFIX_BYTES + mx.PAYLOAD_BYTES]
    sc = raw[mx.PREFIX_BYTES + mx.PAYLOAD_BYTES :]
    # -2 / 2**-7 = -256, an exact E4M3 value. Check the final DMA tile.
    assert fp[-1] == 0xF8 and sc[-2:].tolist() == [120, 0]
    if column >= 0:
        # The actual small value rounds to 0. Adding the BF16 column bias
        # to the original would silently corrupt the MX projection.
        assert weight[0, column] == 2.0**-32
        half, lane = divmod(column, 64)
        assert (
            fp.view(393, 7, 8, 2, 4, 16, 16)[0, 0, 0, half, lane // 16, 0, lane % 16]
            == 0
        )
    with pytest.raises(RuntimeError, match="column"):
        x.for_weight(weight, 1)
    with pytest.raises(RuntimeError, match="projection"):
        x.for_weight(weight.view_as(weight), column)
    with pytest.raises(ValueError, match="packed BF16"):
        mx._append(prefix._replace(data=data), weight, column, weight.device, valid)
    data[-1] = 0
    with pytest.raises(RuntimeError, match="MX input"):
        x.for_weight(weight, column)
    weight[0, 0] = 1
    with pytest.raises(RuntimeError, match="projection"):
        x.for_weight(weight, column)


def test_mx_input_staging(monkeypatch):
    # Check all local shifts, including mixed TP layouts. Never publish a
    # partial triple if a later row is invalid or allocation fails.
    device = torch.device("cpu")
    rows = [PackedInput(torch.empty(0), 0, None, torch.empty(0)) for _ in range(3)]
    layers = [
        SimpleNamespace(layer=SimpleNamespace(layer_idx=i), input_weight=lambda: 0)
        for i in (4, 5, 6)
    ]
    head = SimpleNamespace(
        key=SimpleNamespace(), layer=layers[0].layer, layers=layers, packed_inputs=rows
    )

    def append(row, weight, column, device, valid):
        assert column == head.key.pack_column
        return row

    monkeypatch.setattr(mx, "_append", append)
    for column in range(-1, 128):
        head.key.pack_column = column
        staged = mx.pack_inputs(head, device)
        assert staged == rows and staged is not rows
    for column in (-2, 128):
        head.key.pack_column = column
        with pytest.raises(ValueError):
            mx.pack_inputs(head, device)
    head.key.pack_column = -1
    layers[2].layer.layer_idx = 7
    with pytest.raises(ValueError):
        mx.pack_inputs(head, device)
    layers[2].layer.layer_idx = 6

    def invalid(row, weight, column, device, valid):
        if row is rows[-1]:
            valid.fill_(False)
        return row

    monkeypatch.setattr(mx, "_append", invalid)
    with pytest.raises(ValueError, match="Non-finite"):
        mx.pack_inputs(head, device)
    assert head.packed_inputs is rows

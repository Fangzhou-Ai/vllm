# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Optional MXFP8 K1 weights appended to the exact packed BF16 descriptor."""

from typing import NamedTuple

import torch

from .bf16_pack import PackedInput
from .w13_scale import _identity

_GROUPS = 6288 // 16
PREFIX_BYTES = _GROUPS * 56 * 848 * 4
PAYLOAD_BYTES = _GROUPS * 56 * 2048
EXTRA_BYTES = PAYLOAD_BYTES + _GROUPS * 16 * 256


class MXInput(NamedTuple):
    """One owner for both layouts. The exact prefix serves ordinary launches."""

    row: PackedInput
    identity: tuple

    def for_weight(self, weight: torch.Tensor, column: int = -1) -> torch.Tensor:
        data = self.row.for_weight(weight, column)
        if self.identity != _identity(data):
            raise RuntimeError("KDA MX input changed after packing")
        return data


def _pack_part(src, dst, codes):
    # Quantize original weights. ColumnRetry biases only the BF16 codec.
    n = len(src)
    raw = src.float().view(n, 16, 7, 8, 4, 32)
    peak = raw.abs().amax(-1, keepdim=True)
    exp = torch.ceil(torch.log2(peak * (1.0 / 448.0))).clamp_(-126, 126)
    fp = (raw / torch.exp2(exp)).clamp_(-448, 448).to(torch.float8_e4m3fn)
    # GFX950 MFMA uses the scale for K[32*g:32*g+32] from lane group g.
    # The same lanes supply data at K=16*g and K=64+16*g. The scale
    # supplier and operand supplier can differ. Leave the scale order intact.
    lanes = fp.view(torch.uint8).view(n, 16, 7, 8, 2, 4, 16)
    dst.copy_(lanes.permute(0, 2, 3, 4, 5, 1, 6))
    sc = torch.zeros((n, 16, 8, 8, 4), device=src.device, dtype=torch.uint8)
    sc[:, :, :7] = (exp.squeeze(-1) + 127).to(torch.uint8)
    codes.copy_(sc.view(n, 16, 2, 4, 8, 4).permute(0, 2, 4, 5, 1, 3))
    return torch.isfinite(peak).all()


def _append(row, weight, column, device, valid):
    exact = row.for_weight(weight, column)
    if (
        weight.device != device
        or exact.device != device
        or exact.dtype != torch.int32
        or exact.shape != (PREFIX_BYTES // 4,)
        or not exact.is_contiguous()
        or not exact.data_ptr()
    ):
        raise ValueError("Expected one TP8 packed BF16 KDA projection")
    words = (PREFIX_BYTES + EXTRA_BYTES) // 4
    # CPU tests may have sub-256-byte allocator alignment.
    buf = torch.empty(
        words + (63 if device.type == "cpu" else 0), device=device, dtype=torch.int32
    )
    offset = (-buf.data_ptr() % 256) // 4
    if not buf.data_ptr() or offset + words > buf.numel():
        raise ValueError("Expected 256-byte aligned KDA MX storage")
    data = buf.narrow(0, offset, words)
    data[: exact.numel()].copy_(exact)
    extra = data[exact.numel() :].view(torch.uint8)
    dst = extra[:PAYLOAD_BYTES].view(_GROUPS, 7, 8, 2, 4, 16, 16)
    codes = extra[PAYLOAD_BYTES:].view(_GROUPS, 2, 8, 4, 16, 4)
    # Bound transient FP32 storage and synchronize just once for the group.
    src = weight.detach().view(_GROUPS, 16, 7168)
    for i in range(0, _GROUPS, 16):
        part = slice(i, i + 16)
        valid &= _pack_part(src[part], dst[part], codes[part])
    return MXInput(row._replace(data=data), _identity(data))


def pack_inputs(head, device) -> list[MXInput]:
    """Stage one complete KDA triple privately before the TP vote."""
    rows = head.packed_inputs
    column = head.key.pack_column
    first = head.layer.layer_idx
    if (
        rows is None
        or len(rows) != 3
        or len(head.layers) != 3
        or first not in range(4, 89, 4)
        or type(column) is not int
        or not -1 <= column < 128
        or any(type(row) is not PackedInput for row in rows)
        or any(k.layer.layer_idx != first + n for n, k in enumerate(head.layers))
    ):
        raise ValueError("Expected three consecutive packed KDA layers")
    valid = torch.ones((), dtype=torch.bool, device=device)
    packed = [
        _append(row, kernel.input_weight(), column, device, valid)
        for row, kernel in zip(rows, head.layers)
    ]
    if not valid.item():
        raise ValueError("Non-finite BF16 KDA projection")
    return packed

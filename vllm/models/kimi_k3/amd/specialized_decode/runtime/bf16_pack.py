# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Lossless BF16 projection storage for the TP8 KDA run kernel."""

from typing import NamedTuple

import torch

_SHAPE = (6288, 7168)


def _lanes(x: torch.Tensor) -> torch.Tensor:
    # Tile, lane, MFMA quarter, word, half. Lane l gets row l % 16.
    return x.reshape(-1, 16, 4, 4, 8).permute(0, 3, 1, 2, 4).reshape(-1, 64, 4, 4, 2)


def _pack(weight: torch.Tensor) -> torch.Tensor:
    """Encode each 16 x 128 BF16 tile in 848 dwords (formerly 1024).

    Each row has one unsigned 15-bit base, 128 unsigned 12-bit differences
    and 128 signs. Store two differences per dword and fold the final two
    words of each MFMA operand into the spare bits and a third word.
    """
    if (
        weight.shape != _SHAPE
        or weight.dtype != torch.bfloat16
        or not weight.is_contiguous()
    ):
        raise ValueError("Expected a contiguous KDA BF16 input projection")
    tiles = weight.numel() // (16 * 128)
    payload = torch.empty(tiles * 848, dtype=torch.int32, device=weight.device)
    planes, signs, bases = payload.split((tiles * 768, tiles * 64, tiles * 16))
    shifts = torch.arange(15, -1, -1, dtype=torch.int32, device=weight.device)
    spans = []
    start = 0
    # Bound temporary allocations. One synchronization per shard.
    for rows in weight.view(torch.int16).split(256):
        raw = rows.view(-1, 16, 56, 128).transpose(1, 2).reshape(-1, 16, 128)
        index = slice(start, start + len(raw))
        start += len(raw)
        mag = raw.int() & 0x7FFF
        base, limit = torch.aminmax(mag, dim=-1)
        spans.append((limit - base).max())
        lo, hi = _lanes(mag - base[..., None]).unbind(-1)
        a, b, c, d = (lo | (hi << 16)).unbind(-1)
        dst = planes.view(-1, 3, 64, 4)[index]
        dst[:, 0] = a | ((c & 0x0F000F00) << 4)
        dst[:, 1] = b | ((d & 0x0F000F00) << 4)
        dst[:, 2] = (c & 0x00FF00FF) | ((d & 0x00FF00FF) << 8)
        # Place each sign at bit 15 or 31 after a left shift by the word index.
        low, high = (_lanes(raw).reshape(-1, 64, 16, 2) < 0).unbind(-1)
        flags = low.int() | (high.int() << 16)
        signs.view(-1, 64)[index] = (flags << shifts).sum(-1, dtype=torch.int32)
        bases.view(-1, 16)[index] = base | (base << 16)
    if torch.stack(spans).max().item() > 4095:
        raise ValueError("KDA BF16 row span exceeds 12 bits")
    return payload


class PackedInput(NamedTuple):
    """A run retains its payload and original weight throughout graph replay."""

    source: torch.Tensor
    address: int
    version: int | None
    data: torch.Tensor

    @classmethod
    def prepare(cls, weight: torch.Tensor) -> "PackedInput":
        version = None if weight.is_inference() else weight._version
        return cls(weight, weight.data_ptr(), version, _pack(weight))

    def for_weight(self, weight: torch.Tensor) -> torch.Tensor:
        # As elsewhere in specialized decode, weight reload is unsupported.
        # Reject stale sources while writing eager or captured descriptors.
        if (
            weight is not self.source
            or weight.data_ptr() != self.address
            or weight.shape != _SHAPE
            or weight.dtype != torch.bfloat16
            or not weight.is_contiguous()
            or (self.version is not None and weight._version != self.version)
        ):
            raise RuntimeError("KDA input projection changed after packing")
        return self.data

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Private TP8 MXFP8 routed up and optional shared down weights for C1 joins."""

from typing import NamedTuple

import torch

from .w13_scale import _identity

# Each descriptor starts with the unchanged local BF16 matrix, followed by
# E4M3 data and E8M0 scales. UP packs four scales per dword, SD uses one.
_UP_BYTES = 896 * 3584 * 3 + 56 * 7 * 64 * 4
_SD_BYTES = 7168 * 768 * 3 + 448 * 6 * 64 * 4
_SHAPES = {"w_up": (896, 3584), "ln_w": (3584,), "w_sd": (7168, 768)}


def _up_shard(weight, rank, row_sharded):
    if row_sharded:
        return weight
    if weight.shape != (7168, 3584):
        raise ValueError("Expected replicated routed up weight")
    return weight.narrow(0, rank * 896, 896)


def _pack(weight, dst, valid, gain=None):
    rows, cols = weight.shape
    groups, chunks = rows // 16, cols // 128
    size = rows * cols
    src = weight.detach().view(groups, 16, cols)
    dst[: 2 * size].view(torch.bfloat16).view_as(src).copy_(src)
    payload = dst[2 * size : 3 * size].view(groups, chunks, 2, 4, 16, 16)
    codes = dst[3 * size :]
    if gain is not None:
        gain = gain.detach().float()
        codes = codes.view(groups, 7, 4, 16, 4)
    else:
        codes = codes.view(torch.int32).view(groups, 6, 4, 16)
    # At most 256 rows of FP32 weights at a time. The latent RMS factor
    # remains dynamic. Fold only the static norm gain before quantizing.
    for start in range(0, groups, 16):
        part = slice(start, start + 16)
        raw = src[part].float()
        if gain is not None:
            raw.mul_(gain)
        n = len(raw)
        raw = raw.view(n, 16, chunks, 4, 32)
        peak = raw.abs().amax(-1)
        valid &= torch.isfinite(peak).all()
        ex = torch.ceil(torch.log2(peak / 448.0)).clamp_(-126, 126)
        raw.div_(ex.exp2().unsqueeze(-1)).clamp_(-448, 448)
        fp = raw.to(torch.float8_e4m3fn).view(torch.uint8)
        # Lane group g supplies data at 16*g and 64+16*g, but the scale
        # is for K=32*g. Keep the four K steps in UP selector order.
        lanes = fp.view(n, 16, chunks, 2, 4, 16)
        payload[part].copy_(lanes.permute(0, 2, 3, 4, 1, 5))
        sc = (ex + 127).to(torch.uint8)
        if gain is not None:
            codes[part].copy_(sc.view(n, 16, 7, 4, 4).permute(0, 2, 4, 1, 3))
        else:
            codes[part].copy_(sc.permute(0, 2, 3, 1))


class MXUp(NamedTuple):
    first: int
    mode: int
    sources: tuple[tuple[torch.Tensor, ...], ...]
    data: torch.Tensor
    identities: tuple[tuple, ...]

    @classmethod
    def prepare(cls, layers, rank, device, mode):
        if len(layers) != 4:
            raise ValueError("Expected a full K2 MX up group")
        first = layers[0].layer_idx
        if not 0 <= rank < 8 or [m.layer_idx for m in layers] != list(
            range(first, first + 4)
        ):
            raise ValueError("Expected four consecutive TP8 layers")
        sources = []
        for layer in layers:
            m = layer.mlp
            up = _up_shard(
                m.routed_expert_up_proj.weight,
                rank,
                getattr(m.routed_output_transform, "row_sharded", False),
            )
            row: tuple[torch.Tensor, ...] = (up, m.routed_expert_norm.weight)
            if mode >= 2:
                row += (m.shared_experts.down_proj.weight,)
            sources.append(row)
        return cls.pack(first, tuple(sources), device, mode)

    @classmethod
    def pack(cls, first, sources, device, mode):
        if (
            first not in range(3, 88, 4)
            or type(mode) is not int
            or mode not in (1, 2)
            or len(sources) != 4
        ):
            raise ValueError("Invalid K2 MX up group")
        for row in sources:
            if len(row) != 2 + int(mode >= 2):
                raise ValueError("Unexpected K2 MX up weight count")
            for name, t in zip(_SHAPES, row, strict=False):
                if (
                    t.device != device
                    or t.dtype != torch.bfloat16
                    or t.shape != _SHAPES[name]
                    or not t.is_contiguous()
                    or not t.data_ptr()
                    or t.data_ptr() % 16
                ):
                    raise ValueError(f"Expected aligned BF16 {name}")
        original = tuple(_identity(t) for row in sources for t in row)
        width = _UP_BYTES + (_SD_BYTES if mode >= 2 else 0)
        buf = torch.empty(
            4 * width + (255 if device.type == "cpu" else 0),
            dtype=torch.uint8,
            device=device,
        )
        offset = -buf.data_ptr() % 256
        if not buf.data_ptr() or offset + 4 * width > len(buf):
            raise ValueError("Expected aligned K2 MX up storage")
        data = buf[offset : offset + 4 * width].view(4, width)
        valid = torch.ones((), dtype=torch.bool, device=device)
        for row, dst in zip(sources, data, strict=True):
            _pack(row[0], dst[:_UP_BYTES], valid, row[1])
            if mode >= 2:
                _pack(row[2], dst[_UP_BYTES:], valid)
        if not valid.item():
            raise ValueError("Non-finite K2 MX up or shared down projection")
        return cls(first, mode, sources, data, (*original, _identity(data)))

    def redirect(self, rows, mode, at):
        """Rewrite only validated copies of the scored join descriptors."""
        if (
            mode != self.mode
            or len(rows) != 4
            or self.data.storage_offset() + self.data.nbytes
            > self.data.untyped_storage().nbytes()
            or self.identities
            != (
                *(_identity(t) for src in self.sources for t in src),
                _identity(self.data),
            )
            or any(
                row[at("slot")] != self.first + i
                or row[at("skip_k1")] != int(i == 0)
                or any(
                    row[at(name)] != t.data_ptr()
                    for name, t in zip(_SHAPES, src, strict=False)
                )
                for i, (row, src) in enumerate(zip(rows, self.sources, strict=True))
            )
        ):
            raise RuntimeError("K2 MX up layout changed during capture")
        for i, row in enumerate(rows):
            addr = self.data.data_ptr() + i * self.data.stride(0)
            row[at("w_up")] = addr
            if mode >= 2:
                row[at("w_sd")] = addr + _UP_BYTES

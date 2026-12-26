# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MFMA-native BF16 weight views for narrow Kimi K3.1 TP8 verification."""

import os
from typing import NamedTuple

import torch

DSA_PROJECTIONS = ("w_qkv", "w_g", "w_ik", "w_iv", "w_qb", "w_iq")


def pack(weight: torch.Tensor) -> torch.Tensor:
    """(16 rows, 32 columns) -> (64 lanes, 8 adjacent bf16s per lane).

    The wave reads a contiguous 1 KiB tile. Lane l gets row l % 16,
    columns 8*(l // 16) through 8*(l // 16)+7. No arithmetic or conversion.
    Retain the outer shape for the launchers' tensor validation.
    """
    rows, cols = weight.shape
    if rows % 16 or cols % 128 or weight.dtype != torch.bfloat16:
        raise ValueError(
            f"Expected 16x128-aligned BF16 matrix, got {weight.shape} {weight.dtype}"
        )
    return (
        weight.detach()
        .reshape(rows // 16, 16, cols // 32, 4, 8)
        .permute(0, 2, 3, 1, 4)
        .contiguous()
        .view(rows, cols)
    )


def prepare(kernels, config, dcp: int, logger) -> None:
    """Build the retained copies after loading and before graph capture."""
    mode = os.getenv("K31_TILE_BF16", "off")
    if mode == "off":
        return
    if mode not in ("kda", "dsa", "both"):
        raise ValueError("K31_TILE_BF16 must be off, kda, dsa or both")
    if dcp != 1 or config.q != 8 or tuple(config.widths) != (8,) or config.wide:
        raise ValueError("K31_TILE_BF16 requires DCP1, max_num_seqs=1 and K=7")
    from .dsa import DsaM1Layer, pre_weights
    from .layers import WholeLayer

    kda = [k for k in kernels[8].values() if isinstance(k, WholeLayer)]
    dsa = [k for k in kernels[8].values() if isinstance(k, DsaM1Layer) and k.pre]
    if mode != "kda" and not dsa:
        raise ValueError("DSA tiles require the D1a path (VLLM_KIMI_SD_DSA_PROLOGUE=1)")
    size = 0
    if mode != "dsa":
        for k in kda:
            k.tiled_w_in = pack(k.layer.self_attn.in_proj_qkvgfab.weight)
            size += k.tiled_w_in.nbytes
    if mode != "kda":
        for layer in dsa:
            weights = pre_weights(layer.wrapper)
            layer.tiled_pre = {name: pack(weights[name]) for name in DSA_PROJECTIONS}
            size += sum(w.nbytes for w in layer.tiled_pre.values())
    logger.info("K31_TILE_BF16=%s, retained %.3f GiB per rank", mode, size / 2**30)


# The entry and every KDA row use these K2 fields in the same slots.
_K2_SHAPES = {
    "w_gate": (896, 7168),
    "w_ld": (3584, 7168),
    "w_sgu": (1536, 7168),
}


_O_SHAPE = (7168, 1536)
O_GROUP_BYTES = 4 * 7168 * 1536 * 2


class _K2Ref(NamedTuple):
    """Keep allocations alive and detect replacements while writing descriptors."""

    tensor: torch.Tensor
    address: int
    shape: tuple[int, int]
    version: int | None

    @classmethod
    def retain(cls, t, shape, device):
        if (
            t.device != device
            or t.dtype != torch.bfloat16
            or t.shape != shape
            or not t.is_contiguous()
            or not t.data_ptr()
            or t.data_ptr() % 16
        ):
            raise ValueError(f"Expected aligned contiguous BF16 {shape} on {device}")
        version = None if t.is_inference() else t._version
        return cls(t, t.data_ptr(), shape, version)

    def check(self, device):
        t = self.tensor
        if (
            t.device != device
            or t.dtype != torch.bfloat16
            or t.shape != self.shape
            or not t.is_contiguous()
            or t.data_ptr() != self.address
            or (self.version is not None and self.version != t._version)
        ):
            raise RuntimeError("K2 weight changed after tiling")
        return self.address


def _k2_weight(name, t, rank, device):
    # A raw descriptor points at the full, replicated gate and latent down.
    # The tiled readers start at row zero of their own contiguous TP eighth.
    shape = _K2_SHAPES[name]
    original = _K2Ref.retain(t, shape, device)
    if name in ("w_gate", "w_ld"):
        rows = shape[0] // 8
        t = t.narrow(0, rank * rows, rows)
    tile = _K2Ref.retain(pack(t), tuple(t.shape), device)
    return original, tile


# Each retained rank-local slab starts with its original BF16 tiles. E4M3
# lanes take one byte per element, with two 4-byte scale words per wave.
_MX_SHAPES = {"w_ld": (448, 7168), "w_sgu": (1536, 7168)}
_MX_EXTRA = 7168 + 256  # bytes per output row
MX_GROUP_BYTES = 4 * (448 + 1536) * _MX_EXTRA


def _mx_tile(name, tile, device, valid):
    """Construct one complete slab without mutating the BF16 fallback."""
    tile.check(device)
    # The optional layer-zero slab uses the shared gate layout, outside
    # the ordinary K2Tiles.with_mx set of latent and shared projections.
    rows, cols = (8448, 7168) if name == "dense_gu" else _MX_SHAPES[name]
    if tile.shape != (rows, cols):
        raise ValueError("Expected rank-local K2 tiles")
    groups = rows // 16
    parts = 2 if name == "w_ld" else 1
    chunks = 56 // parts
    width = cols + _MX_EXTRA // 2
    padding = 127 if device.type == "cpu" else 0
    buf = torch.empty(rows * width + padding, device=device, dtype=torch.bfloat16)
    offset = (-buf.data_ptr() % 256) // 2
    if not buf.data_ptr() or offset > padding:
        raise ValueError("Expected 256-byte aligned K2 MX storage")
    slab = buf.narrow(0, offset, rows * width)
    slab[: rows * cols].copy_(tile.tensor.view(-1))
    extra = slab[rows * cols :].view(torch.uint8)
    dst = extra[: rows * cols].view(groups, 56, 2, 4, 16, 16)
    codes = extra[rows * cols :].view(groups, 2, 8, 4, 16, 4)
    # Invert the existing tile permutation. The replicated latent weight
    # has already been narrowed to the correct TP eighth. Form one E8M0
    # scale per 32 original K columns, padding each K split independently.
    src = tile.tensor.view(groups, 224, 4, 16, 8)
    for start in range(0, groups, 16):
        ix = slice(start, start + 16)
        n = len(src[ix])
        raw = (
            src[ix].permute(0, 3, 1, 2, 4).reshape(n, 16, parts, chunks, 4, 32).float()
        )
        peak = raw.abs().amax(-1)
        valid &= torch.isfinite(peak).all()
        ex = torch.ceil(torch.log2(peak / 448.0)).clamp_(-126, 126)
        fp = (raw / ex.exp2().unsqueeze(-1)).clamp_(-448, 448).to(torch.float8_e4m3fn)
        # Each 128-byte K chunk splits into two 64-byte halves, then
        # four 16-byte lane fragments. The scale order stays unchanged.
        pay = fp.view(torch.uint8).view(n, 16, 56, 2, 4, 16)
        dst[ix].copy_(pay.permute(0, 2, 3, 4, 1, 5))
        sc = torch.full(
            (n, 16, parts, 64 // parts, 4), 127, dtype=torch.uint8, device=device
        )
        sc[:, :, :, :chunks, :] = (ex + 127).to(torch.uint8)
        codes[ix].copy_(sc.view(n, 16, 2, 4, 8, 4).permute(0, 2, 4, 5, 1, 3))
    return _K2Ref.retain(slab.view(rows, width), (rows, width), device)


class K2Tiles(NamedTuple):
    """One joined exit's DSA and KDA rows, retained across graph replays."""

    first: int
    device: torch.device
    layers: list[dict[str, tuple[_K2Ref, _K2Ref]]]
    mx_addresses: tuple[int, ...] = ()
    o_addresses: tuple[int, ...] = ()

    @classmethod
    def prepare(cls, layers, rank, device):
        if len(layers) != 4:
            raise ValueError("Expected one DSA and three KDA layers")
        first = layers[0].layer_idx
        if not 0 <= rank < 8 or [m.layer_idx for m in layers] != list(
            range(first, first + 4)
        ):
            raise ValueError("Expected one DSA and three KDA layers at TP8")
        tiles = []
        for layer in layers:
            m = layer.mlp
            weights = {
                "w_gate": m.gate.weight,
                "w_ld": m.routed_expert_down_proj.weight,
                "w_sgu": m.shared_experts.gate_up_proj.weight,
            }
            tiles.append(
                {name: _k2_weight(name, w, rank, device) for name, w in weights.items()}
            )
        return cls(first, device, tiles)

    def with_mx(self):
        """Privately stage all eight slabs. Install after TP agreement."""
        if self.mx_addresses or len(self.layers) != 4:
            raise ValueError("Expected ordinary tiled K2 rows")
        valid = torch.ones((), dtype=torch.bool, device=self.device)
        packed = []
        for row in self.layers:
            updated = row.copy()
            for name in _MX_SHAPES:
                src, tile = row[name]
                src.check(self.device)
                updated[name] = src, _mx_tile(name, tile, self.device, valid)
            packed.append(updated)
        if not valid.item():
            raise ValueError("Non-finite K2 projection")
        addresses = tuple(
            row[name][1].address for row in packed for name in ("w_ld", "w_sgu")
        )
        return self._replace(layers=packed, mx_addresses=addresses)

    def with_o(self, layers):
        """Attach four private O tiles without modifying the original MX group."""
        if (
            self.first not in range(3, 88, 4)
            or (self.first + 1) % 12 == 0
            or len(self.layers) != 4
            or len(self.mx_addresses) != 8
            or self.o_addresses
            or [m.layer_idx for m in layers] != list(range(self.first, self.first + 4))
        ):
            raise ValueError("Expected a regular four-layer K2 MX group")
        packed = []
        pointers: list[int] = []
        for layer, row in zip(layers, self.layers, strict=True):
            if row.keys() != _K2_SHAPES.keys():
                raise ValueError("Unexpected K2 tile layout")
            weight = layer.self_attn.o_proj.weight
            src = _K2Ref.retain(weight, _O_SHAPE, self.device)
            dst = _K2Ref.retain(pack(weight), _O_SHAPE, self.device)
            packed.append(dict(row, w_o=(src, dst)))
            pointers.extend((src.address, dst.address))
        addresses = sorted(pointers)
        if any(b - a < O_GROUP_BYTES // 4 for a, b in zip(addresses, addresses[1:])):
            raise ValueError("Overlapping O projections")
        return self._replace(layers=packed, o_addresses=tuple(pointers))

    def rows(self, rows, *, mx_gate: bool = False, o_tile: bool = False):
        """Only the captured, scored exit receives these private descriptors."""
        from vllm.models.kimi_k3.amd.specialized_decode.mono import run

        if bool(self.mx_addresses) != mx_gate:
            raise RuntimeError("K2 MX layout changed")
        if bool(self.o_addresses) != o_tile or (
            o_tile and (not mx_gate or len(self.o_addresses) != 8)
        ):
            raise RuntimeError("K2 O layout changed")
        expected = _K2_SHAPES.keys() | {"w_o"} if o_tile else _K2_SHAPES.keys()
        if len(rows) != 4 or len(rows) != len(self.layers):
            raise RuntimeError("K2 tile group changed")
        at = run.ROW_FIELDS.index
        out = []
        for i, (row, tiles) in enumerate(zip(rows, self.layers)):
            if (
                tiles.keys() != expected
                or len(row) != run.ROW_WORDS
                or row[at("slot")] != self.first + i
                or row[at("skip_k1")] != int(i == 0)
            ):
                raise RuntimeError("K2 descriptor order changed")
            packed = row.copy()
            for name, (src, dst) in tiles.items():
                if row[at(name)] != src.check(self.device):
                    raise RuntimeError(f"K2 {name} source changed")
                if name == "w_o" and (
                    row[at("bw")]
                    or src.shape != _O_SHAPE
                    or dst.shape != _O_SHAPE
                    or any(
                        ref.tensor.storage_offset() * 2 + O_GROUP_BYTES // 4
                        > ref.tensor.untyped_storage().nbytes()
                        for ref in (src, dst)
                    )
                    or self.o_addresses[2 * i : 2 * i + 2] != (src.address, dst.address)
                ):
                    raise RuntimeError("K2 O descriptor changed")
                if mx_gate and name in _MX_SHAPES:
                    n, k = _MX_SHAPES[name]
                    buf = dst.tensor
                    if (
                        src.shape != _K2_SHAPES[name]
                        or len(self.mx_addresses) != 8
                        or dst.address
                        != self.mx_addresses[2 * i + int(name == "w_sgu")]
                        or dst.shape != (n, k + _MX_EXTRA // 2)
                        or dst.address % 256
                        or buf.storage_offset() * 2 + buf.nbytes
                        > buf.untyped_storage().nbytes()
                    ):
                        raise RuntimeError(f"K2 {name} MX storage changed")
                packed[at(name)] = dst.check(self.device)
            out.append(packed)
        return out

    @property
    def nbytes(self):
        return sum(dst.tensor.nbytes for row in self.layers for _, dst in row.values())

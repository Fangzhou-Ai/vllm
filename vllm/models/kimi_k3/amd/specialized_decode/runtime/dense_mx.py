# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Optional MXFP8 descriptors for the layer-zero lookup and its two KDA rows."""

import os
from dataclasses import replace
from typing import TYPE_CHECKING, NamedTuple

import torch

from vllm.logger import init_logger

from . import mx_input, tiled
from .bf16_pack import PackedInput
from .peer import tp_agree

if TYPE_CHECKING:
    from ..mono.run import RunBuild

logger = init_logger(__name__)


class DenseMX(NamedTuple):
    """Only the joined lookup reads the suffixes. Ordinary KDA uses the prefix."""

    base: "RunBuild"
    key: "RunBuild"
    inputs: list[mx_input.MXInput]
    tiles: tuple
    gate_up: tuple[tiled._K2Ref, tiled._K2Ref] | None = None

    def redirect(self, joined, rows):
        """Validate the private copy created by DenseEntry.prepend at capture."""
        from vllm.models.kimi_k3.amd.specialized_decode.mono import run

        at = run.ROW_FIELDS.index
        names = ("w_gate", "w_ld", "w_sgu") if self.key.dense_mx >= 2 else ()
        if (
            joined is not self.base
            or len(rows) != 4
            or len(self.inputs) != 2
            or len(self.tiles) != 2
            or (self.gate_up is not None) != (self.key.dense_mx == 3)
        ):
            raise RuntimeError("Dense MX lookup descriptor changed")
        if self.gate_up is not None:
            src, dst = self.gate_up
            device = self.inputs[0].row.source.device
            first = rows[0]
            if (
                len(first) != run.ROW_WORDS
                or first[at("slot")]
                or first[at("bw")]
                or first[at("skip_k1")]
                or first[at("w_sgu")] != src.check(device)
            ):
                raise RuntimeError("Dense MX layer-zero row changed")
            first[at("w_sgu")] = dst.check(device)
        for slot, (block, tiles) in enumerate(zip(self.inputs, self.tiles), 1):
            row = rows[slot]
            data = block.for_weight(block.row.source)
            if (
                len(row) != run.ROW_WORDS
                or row[at("slot")] != slot
                or row[at("bw")]
                or row[at("skip_k1")]
                or row[at("w_in")] != data.data_ptr()
                or tuple(tiles) != names
            ):
                raise RuntimeError("Dense MX KDA row changed")
            for name, (src, dst) in tiles.items():
                if row[at(name)] != src.check(data.device):
                    raise RuntimeError(f"Dense MX {name} source changed")
                row[at(name)] = dst.check(data.device)
        return self.key


def _stage(kernel, old, rank, device, valid, mode):
    block = mx_input._append(old, kernel.input_weight(), -1, device, valid)
    tiles = {}
    if mode >= 2:
        mlp = kernel.layer.mlp
        weights = {
            "w_gate": mlp.gate.weight,
            "w_ld": mlp.routed_expert_down_proj.weight,
            "w_sgu": mlp.shared_experts.gate_up_proj.weight,
        }
        for name, weight in weights.items():
            src, dst = tiled._k2_weight(name, weight, rank, device)
            if name != "w_gate":
                dst = tiled._mx_tile(name, dst, device, valid)
            tiles[name] = src, dst
    return block, tiles


def _prepare(first, mode):
    from vllm.models.kimi_k3.amd.specialized_decode.mono import run

    from .runs import compile_run

    head = first.dense_head
    runner = first.runner
    base = head.dense_exit
    old = head.packed_inputs
    if (
        base is not first.dense_lookup.key
        or base != run.dense_grid_key(run._dense_entry())
        or runner.world != 8
        or not 0 <= runner.rank < 8
        or head.width != 8
        or head.key.pack_column != -1
        or head.dense_mx is not None
        or old is None
        or len(old) != 2
        or any(type(row) is not PackedInput for row in old)
        or any(k.tiled_w_in is not None for k in head.layers)
        or [k.layer.layer_idx for k in head.layers] != [1, 2]
        or os.getenv("COMPILE_ONLY") == "1"
        or torch.cuda.is_current_stream_capturing()
    ):
        raise ValueError("Expected the admitted TP8 dense lookup before capture")
    key = replace(base, dense_mx=mode)
    compile_run(run, key, dense_lookup=True)
    device = runner.epoch.device
    valid = torch.ones((), dtype=torch.bool, device=device)
    blocks, tiles = zip(
        *(
            _stage(k, row, runner.rank, device, valid, mode)
            for k, row in zip(head.layers, old)
        )
    )
    gate_up = None
    if mode == 3:
        if not first.first or first.width != 8 or first.dense_tail is None:
            raise ValueError("Expected the layer-zero dense tail")
        # DenseEntry.prepend uses this already tiled matrix. Retain it for
        # dense_pair and unjoined fallback. Redirect only the private row.
        source = tiled._K2Ref.retain(first.dense_tail[1]["w_gu"], (8448, 7168), device)
        gate_up = source, tiled._mx_tile("dense_gu", source, device, valid)
    if not valid.item():
        raise ValueError("Non-finite dense MX weight")
    return DenseMX(base, key, list(blocks), tiles, gate_up)


def configure(first, cpu):
    """Called once after all ranks have admitted the ordinary lookup."""
    request = os.getenv("K31_DENSE_MX", "0")
    if tp_agree(request == "2", cpu):
        mode = 2
    elif tp_agree(request == "1", cpu):
        mode = 1
    elif tp_agree(request == "3", cpu):
        mode = 3
    else:
        if request != "0":
            logger.warning("K31_DENSE_MX needs a common TP8 setting of 1, 2 or 3")
        return
    candidate = None
    try:
        candidate = _prepare(first, mode)
    except Exception as exc:
        logger.warning("K31_DENSE_MX unavailable on this rank (%s)", exc)
    if tp_agree(candidate is not None, cpu):
        assert candidate is not None
        first.dense_head.packed_inputs = candidate.inputs
        first.dense_head.dense_mx = candidate
        logger.info(
            "K31_DENSE_MX=%d admitted for KDA layers 1 and 2%s",
            mode,
            " and layer 0 gate/up" if mode == 3 else "",
        )
    else:
        logger.warning("K31_DENSE_MX disabled on all ranks")

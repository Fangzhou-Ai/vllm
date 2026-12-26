# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Optional C1 target embedding lookup and step-start operation."""

import torch

from vllm.triton_utils import tl, triton


@triton.jit(debug=True)
def _embed_begin(
    ids,
    table,
    dst,
    epoch,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
    projection=None,
    out=None,
    receipts=None,
    NWORDS: tl.constexpr = 0,
):
    pid = tl.program_id(0)
    if pid == 0:
        tl.store(epoch, (tl.load(epoch).to(tl.int64) + 1).to(tl.int32))
    row = pid // (7168 // BLOCK)
    token = tl.load(ids + row)
    valid = (token >= 0) & (token < N)
    tl.device_assert(valid, "Kimi C1 embedding index outside vocabulary")
    token = tl.where(valid, token, 0)
    lane = tl.arange(0, BLOCK)
    # Only 13 of 224 workgroups clear the 1,664 pairs. The next launch
    # orders the entire clear ahead of both nonzero layer-slot tags.
    if receipts is not None:
        tl.static_assert(NWORDS % BLOCK == 0 and NWORDS <= 8 * 7168)
        if pid < NWORDS // BLOCK:
            tl.store(receipts + pid * BLOCK + lane, 0)
    col = pid % (7168 // BLOCK) * BLOCK + lane
    vector = tl.load(table + token * 7168 + col)
    tl.store(dst + pid * BLOCK + lane, vector)
    if projection is not None:
        projected = tl.load(projection + token * 6288 + col, mask=col < 6288, other=0)
        tl.store(out + row * 6288 + col, projected, mask=col < 6288)


def embed_begin(ids, table, epoch, receipts=None):
    block = 256
    dst = table.new_empty((8, 7168))
    _embed_begin[(8 * 7168 // block,)](
        ids,
        table,
        dst,
        epoch,
        table.shape[0],
        block,
        receipts=receipts,
        NWORDS=0 if receipts is None else receipts.numel(),
        num_warps=1,
    )
    return dst


def embed_panel(ids, table, epoch, projection, receipts=None):
    # This graph owns both outputs. The table is immutable across captures.
    dst = table.new_empty((8, 7168))
    panel = projection.new_empty((8, 6288))
    _embed_begin[(224,)](
        ids,
        table,
        dst,
        epoch,
        table.shape[0],
        256,
        projection,
        panel,
        receipts=receipts,
        NWORDS=0 if receipts is None else receipts.numel(),
        num_warps=1,
    )
    return dst, panel


def target_table(ids, embedding, runner):
    """Only the unmodified replicated BF16 target with a plain mono epoch."""
    table = getattr(embedding, "_sd_full_weight", None)
    epoch = runner.epoch
    if (
        runner.akr_k1 is not None
        or runner.akr_k2 is not None
        or runner.dcp != 1
        or runner.num_spec != 7
        or ids.shape != (8,)
        or ids.dtype != torch.int32
        or not ids.is_contiguous()
        or not ids.is_cuda
        or table is None
        or getattr(embedding, "_sd_lookup", None) is not embedding.forward
        or embedding._forward_pre_hooks
        or embedding._forward_hooks
        or table.shape != (163840, 7168)
        or table.dtype != torch.bfloat16
        or not table.is_contiguous()
        or table.device != ids.device
        or epoch.shape != (1,)
        or epoch.device != ids.device
        or epoch.dtype != torch.int32
    ):
        return None
    return table


def try_embed(ids, embedding, runner):
    table = target_table(ids, embedding, runner)
    if table is None:
        return None
    return embed_begin(
        ids, table, runner.epoch, getattr(runner, "early_lse_words", None)
    )

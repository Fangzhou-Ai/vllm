# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""C1 postprocessing for the guarded Kimi verification path."""

import torch

from vllm.logger import init_logger
from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.input_batch import _post_update_kernel
from vllm.v1.worker.mamba_utils import (
    _TEMPORAL_TILES,
    MambaSpecDecodeGPUContext,
    _copy_mamba_state_block,
)

logger = init_logger(__name__)


@triton.jit
def _post_verify_c1(
    idx,
    computed,
    last,
    bins,
    bin_stride,
    sampled,
    sample_stride,
    count,
    rejected,
    starts,
    all_ids,
    all_stride,
    total,
    seq_lens,
    accepted,
    snapshot,
    state_idx,
    tables,
    table_stride: tl.int64,
    bases,
    block_strides,
    elem_sizes,
    inner_sizes,
    widths,
    groups,
    dim_rows,
    dim_strides,
    BLOCK: tl.constexpr,
    COPY: tl.constexpr,
    DIM_FIRST: tl.constexpr,
    TILES: tl.constexpr,
):
    # C1 has one slot, one fully scheduled verify and no padding. Before the
    # forward pass, prepare_pos_seq_lens wrote seq_lens = computed + query_len.
    # Use this read-only value in every CTA. Only CTA (0,0,0) writes request
    # state, so there is no inter-CTA dependence on the advanced counter.
    state = tl.program_id(1)
    tile = tl.program_id(2)
    n = tl.maximum(tl.load(count), 1)
    new = tl.load(seq_lens) - tl.load(rejected)
    src = tl.load(state_idx)
    running = new - n + 1
    aligned = (new // BLOCK) * BLOCK
    copy = aligned >= running
    bias = aligned - running
    dst = aligned // BLOCK - 1
    same = src == dst

    if state == 0 and tile == 0:
        # Preserve the V2 snapshot even when a same-block copy resets the
        # live accepted count. The original update serializes repeated IDs.
        tl.store(snapshot, n)
        tl.store(accepted, tl.where(copy & same, 1, n))
        _post_update_kernel(
            idx,
            computed,
            last,
            bins,
            bin_stride,
            sampled,
            sample_stride,
            count,
            rejected,
            starts,
            all_ids,
            all_stride,
            total,
            None,
            None,
            0,
        )

    if copy and not (same and bias == 0):
        _copy_mamba_state_block(
            state,
            0,
            src,
            dst,
            bias,
            tables,
            table_stride,
            bases,
            block_strides,
            elem_sizes,
            inner_sizes,
            widths,
            groups,
            dim_rows,
            dim_strides,
            tile,
            COPY,
            DIM_FIRST,
            TILES,
        )


def try_update(runner, idx, sampled, count, rejected, starts, lens):
    """Called after output-copy dispatch with the same verified C1 tensors."""
    from vllm.models.kimi_k3.amd.specialized_decode.model_state import KimiK3ModelState

    state = runner.model_state
    if (
        type(state) is not KimiK3ModelState
        or not state._align_mode
        or state.recoverssm is not None
        or not runner.is_last_pp_rank
        or runner.pp_handler is not None
        or runner.pcp_manager is not None
        or runner.dcp_size != 1
        or runner.max_num_reqs != 1
        or runner.batch_sharder is not None
        or runner.adaptive_verification is not None
        or runner.sampler is None
        or runner.sampler.req_states is not runner.req_states
        or idx.shape != (1,)
        or sampled.shape != (1, 8)
        or sampled.stride(1) != 1
        or count.shape != (1,)
        or rejected.shape != (1,)
        or starts.shape != (2,)
        or not starts.is_contiguous()
        or lens.shape != (1,)
        or lens.dtype != torch.int32
    ):
        return False
    ctx = state._mamba_ctx
    if (
        type(ctx) is not MambaSpecDecodeGPUContext
        or not ctx.is_initialized
        or ctx.num_states < 1
        or ctx.block_size < 8
        or ctx.num_accepted_tokens_out.shape != (1,)
        or state.num_accepted_tokens_gpu.shape != (1,)
        or state._mamba_state_idx_gpu.shape != (1,)
    ):
        return False
    req = runner.req_states
    bins = runner.sampler.penalties_state.output_bin_counts
    ids = req.all_token_ids.gpu
    _post_verify_c1[(1, ctx.num_states, _TEMPORAL_TILES)](
        idx,
        req.num_computed_tokens.gpu,
        req.last_sampled_tokens,
        bins,
        bins.stride(0) if bins is not None else 0,
        sampled,
        sampled.stride(0),
        count,
        rejected,
        starts,
        ids,
        ids.stride(0),
        req.total_len.gpu,
        lens,
        state.num_accepted_tokens_gpu,
        ctx.num_accepted_tokens_out,
        state._mamba_state_idx_gpu,
        ctx.block_table_ptrs,
        ctx.block_table_stride_req,
        ctx.state_base_addrs,
        ctx.state_block_strides,
        ctx.state_elem_sizes,
        ctx.state_inner_sizes,
        ctx.state_conv_widths,
        ctx.state_group_indices,
        ctx.state_dim_row_count,
        ctx.state_dim_row_stride,
        BLOCK=ctx.block_size,
        COPY=1024,
        DIM_FIRST=is_conv_state_dim_first(),
        TILES=_TEMPORAL_TILES,
        num_warps=1,
    )
    logger.info_once("K31_VERIFY_POST fused C1 request and Mamba state updates")
    return True

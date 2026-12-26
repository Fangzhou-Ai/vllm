# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""C1 postprocessing for the guarded Kimi verification path."""

import os

import torch

from vllm.logger import init_logger
from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
from vllm.models.kimi_k3.amd.ops.query_handoff import wait_row
from vllm.models.kimi_k3.amd.specialized_decode.levers import query_ticket
from vllm.models.kimi_k3.amd.specialized_decode.levers.dflash_pad import (
    PAD_SLOT_ID,
    _prepare_c1_kernel,
    _query_buffers,
)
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
    OFFSET: tl.constexpr = 0,
):
    # C1 has one slot, one fully scheduled verify and no padding. Before the
    # forward pass, prepare_pos_seq_lens wrote seq_lens = computed + query_len.
    # Use this read-only value in every CTA. Only state 0, tile 0 writes request
    # state, so there is no inter-CTA dependence on the advanced counter.
    state = tl.program_id(1)
    tile = tl.program_id(2) - OFFSET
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


@triton.jit
def _post_verify_query_c1(
    idx, computed, last, bins, bin_stride, sampled, sample_stride, count,
    rejected, starts, all_ids, all_stride, total, seq_lens, accepted, snapshot,
    state_idx, tables, table_stride: tl.int64, bases, block_strides, elem_sizes,
    inner_sizes, widths, groups, dim_rows, dim_strides,
    inputs, positions, padding, q_starts, q_lens, slots, ctx_pos, ctx_slots,
    sample_idx, sample_pos, idx_map, temp, seeds, target_pos, prefill,
    input_temp, input_seeds, table, stride, mask_token, block_size,
    max_tokens, max_len, n_states, n_query,
    INTERLEAVE: tl.constexpr, PAD: tl.constexpr,
    BLOCK: tl.constexpr, COPY: tl.constexpr, DIM_FIRST: tl.constexpr,
    TILES: tl.constexpr,
):  # fmt: skip
    # The first plane prepares the entire query. Other planes keep the
    # original (state, temporal tile) mapping. They have disjoint outputs.
    state = tl.program_id(1)
    if tl.program_id(2) == 0:
        if state < n_query:
            # C1 slot 0. Use the exact source of _post_update_kernel's last
            # token so this CTA never reads another CTA's output. On count
            # zero the DFlash kernel reads prefill instead.
            bonus = sampled + tl.maximum(tl.load(count) - 1, 0)
            _prepare_c1_kernel(
                inputs, positions, padding, q_starts, q_lens, slots, ctx_pos, ctx_slots,
                sample_idx, sample_pos, idx_map, temp, seeds, target_pos, starts, idx,
                bonus, prefill, count, rejected, input_temp, input_seeds, table, stride,
                mask_token, block_size, max_tokens, max_len,
                INTERLEAVE=INTERLEAVE, PAD=PAD, BLOCK=256,
            )  # fmt: skip
    elif state < n_states:
        _post_verify_c1(
            idx, computed, last, bins, bin_stride, sampled, sample_stride, count,
            rejected, starts, all_ids, all_stride, total, seq_lens, accepted, snapshot,
            state_idx, tables, table_stride, bases, block_strides, elem_sizes,
            inner_sizes, widths, groups, dim_rows, dim_strides,
            BLOCK=BLOCK, COPY=COPY, DIM_FIRST=DIM_FIRST, TILES=TILES, OFFSET=1,
        )  # fmt: skip


@triton.jit(do_not_specialize=["generation"])
def _post_verify_query_c1_acquire(
    words, generation,
    idx, computed, last, bins, bin_stride, sampled, sample_stride, count,
    rejected, starts, all_ids, all_stride, total, seq_lens, accepted, snapshot,
    state_idx, tables, table_stride: tl.int64, bases, block_strides, elem_sizes,
    inner_sizes, widths, groups, dim_rows, dim_strides,
    inputs, positions, padding, q_starts, q_lens, slots, ctx_pos, ctx_slots,
    sample_idx, sample_pos, idx_map, temp, seeds, target_pos, prefill,
    input_temp, input_seeds, table, stride, mask_token, block_size,
    max_tokens, max_len, n_states, n_query,
    INTERLEAVE: tl.constexpr, PAD: tl.constexpr,
    BLOCK: tl.constexpr, COPY: tl.constexpr, DIM_FIRST: tl.constexpr,
    TILES: tl.constexpr,
):  # fmt: skip
    _post_verify_query_c1(
        idx, computed, last, bins, bin_stride, sampled, sample_stride, count,
        rejected, starts, all_ids, all_stride, total, seq_lens, accepted, snapshot,
        state_idx, tables, table_stride, bases, block_strides, elem_sizes,
        inner_sizes, widths, groups, dim_rows, dim_strides, inputs, positions,
        padding, q_starts, q_lens, slots, ctx_pos, ctx_slots, sample_idx, sample_pos,
        idx_map, temp, seeds, target_pos, prefill, input_temp, input_seeds, table,
        stride, mask_token, block_size, max_tokens, max_len, n_states, n_query,
        INTERLEAVE, PAD, BLOCK, COPY, DIM_FIRST, TILES,
    )  # fmt: skip
    # Exactly eight previously idle CTAs on the query plane.
    state = tl.program_id(1)
    if (tl.program_id(2) == 0) & (state >= n_query) & (state < n_query + 8):
        wait_row(words, state - n_query, generation)


@triton.jit(do_not_specialize=["generation"])
def _post_verify_query_c1_acquire_mapped(
    host_ids, host_count, words, generation,
    idx, computed, last, bins, bin_stride, sampled, sample_stride, count,
    rejected, starts, all_ids, all_stride, total, seq_lens, accepted, snapshot,
    state_idx, tables, table_stride: tl.int64, bases, block_strides, elem_sizes,
    inner_sizes, widths, groups, dim_rows, dim_strides,
    inputs, positions, padding, q_starts, q_lens, slots, ctx_pos, ctx_slots,
    sample_idx, sample_pos, idx_map, temp, seeds, target_pos, prefill,
    input_temp, input_seeds, table, stride, mask_token, block_size,
    max_tokens, max_len, n_states, n_query,
    INTERLEAVE: tl.constexpr, PAD: tl.constexpr,
    BLOCK: tl.constexpr, COPY: tl.constexpr, DIM_FIRST: tl.constexpr,
    TILES: tl.constexpr,
):  # fmt: skip
    _post_verify_query_c1_acquire(
        words, generation,
        idx, computed, last, bins, bin_stride, sampled, sample_stride, count,
        rejected, starts, all_ids, all_stride, total, seq_lens, accepted, snapshot,
        state_idx, tables, table_stride, bases, block_strides, elem_sizes,
        inner_sizes, widths, groups, dim_rows, dim_strides, inputs, positions,
        padding, q_starts, q_lens, slots, ctx_pos, ctx_slots, sample_idx, sample_pos,
        idx_map, temp, seeds, target_pos, prefill, input_temp, input_seeds, table,
        stride, mask_token, block_size, max_tokens, max_len, n_states, n_query,
        INTERLEAVE, PAD, BLOCK, COPY, DIM_FIRST, TILES,
    )  # fmt: skip
    # Plane zero uses rows [0, n_query) and eight ticket waiters.
    # The next row publishes the same sample and count to a host-only row.
    if (tl.program_id(2) == 0) & (tl.program_id(1) == n_query + 8):
        ids = tl.arange(0, 8)
        n = tl.load(count)
        token = tl.load(sampled + ids, mask=ids < n, other=0)
        tl.store(host_ids + ids, token)
        tl.store(host_count, n)


def _query(runner, batch, idx, sampled, count, starts, lens):
    """Only the eager, single-group DSpark proposal after a verified C1 step."""
    from vllm.models.kimi_k3.amd.specialized_decode.levers import is_active
    from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator

    spec = runner.speculator
    if (
        not is_active()
        or os.getenv("K31_DFLASH_PAD") != "1"
        or type(spec) is not DSparkSpeculator
        or spec.pcp_manager is not None
        or spec.dcp_size != 1
        or spec.dp_size != 1
        or spec.max_num_reqs != 1
        or spec.num_speculative_steps != 7
        or spec.num_query_per_req != 7
        or not spec.sample_from_anchor
        or len(spec.draft_kv_cache_group_ids) != 1
        or spec.input_buffers is spec.target_input_buffers
        or batch.idx_mapping is not idx
        or batch.query_start_loc is not starts
        or batch.seq_lens is not lens
        or sampled.dtype != torch.int64
        or sampled.device.type != "cuda"
        or torch.cuda.is_current_stream_capturing()
    ):
        return None
    gid = spec.draft_kv_cache_group_ids[0]
    bt = spec.block_tables
    if not 0 <= gid < len(bt.input_block_tables):
        return None
    req = runner.req_states
    sampling = runner.sampler.sampling_states
    # DFlashSpeculator.propose's positional arguments to prepare_dflash_inputs,
    # excluding num_rejected. It holds the single-use mark so must not be in it.
    return _query_plan((
        spec.input_buffers, bt.slot_mappings[gid], spec.context_positions,
        spec._context_slot_mappings[0], spec.sample_indices, spec.sample_pos,
        spec.sample_idx_mapping, spec.temperature, spec.seeds, batch, count,
        req.last_sampled_tokens, req.next_prefill_tokens, sampling.temperature.gpu,
        sampling.seeds.gpu, bt.input_block_tables[gid], bt.block_sizes[gid],
        bt.cp_rank, spec.dcp_size, bt.cp_interleave, spec.parallel_drafting_token_id,
        spec.num_query_per_req, spec.num_speculative_steps, spec.max_num_reqs,
        spec.max_num_tokens, spec.max_model_len, spec.sample_from_anchor,
        batch.num_reqs,
    ))  # fmt: skip


def _query_plan(expected):
    (
        ib, slots, ctx_pos, ctx_slots, idx, pos, idx_map, temp, seeds, batch, count,
        last, prefill, input_temp, input_seeds, table, block_size, cp_rank, cp_size,
        interleave, mask_token, nq, k, max_reqs, capacity, max_len, anchor, num_reqs,
    ) = expected  # fmt: skip
    if (
        num_reqs != 1
        or batch.num_reqs != 1
        or batch.num_tokens != 8
        or batch.idx_mapping_np.shape != (1,)
        or batch.idx_mapping_np[0] != 0
        or max_reqs != 1
        or cp_rank != 0
        or cp_size != 1
        or not anchor
        or nq != 7
        or k != 7
        or capacity < 1024
        or ib.max_num_tokens < capacity
        or slots.numel() < capacity
        or ctx_pos.numel() < 8
        or ctx_slots.numel() < 8
        or min(idx.numel(), pos.numel(), idx_map.numel()) < 7
        or not slots.is_contiguous()
        or not ctx_slots.is_contiguous()
        or table.ndim != 2
        or table.shape[0] != 1
        or table.shape[1] == 0
        or table.stride() != (table.shape[1], 1)
    ):
        return None
    extra = (
        ib.input_ids, ib.positions, ib.is_padding, ib.query_start_loc, ib.seq_lens,
        slots, ctx_pos, ctx_slots, idx, pos, idx_map, temp, seeds, batch.positions,
        prefill, input_temp, input_seeds, table, table.stride(0), mask_token,
        block_size, capacity, max_len,
    )  # fmt: skip
    return expected, extra, interleave, 1 + (capacity - 7 + 255) // 256


def try_update(
    runner, idx, sampled, count, rejected, starts, lens, batch=None, *, warmup=False
):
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
    plan = None
    if batch is not None:
        plan = _query(runner, batch, idx, sampled, count, starts, lens)
    if warmup and plan is None:
        return False
    _launch(runner, idx, sampled, count, rejected, starts, lens, plan, warmup=warmup)
    return True


def _launch(runner, idx, sampled, count, rejected, starts, lens, plan, *, warmup=False):
    state = runner.model_state
    ctx = state._mamba_ctx
    req = runner.req_states
    bins = runner.sampler.penalties_state.output_bin_counts
    ids = req.all_token_ids.gpu
    kernel = _post_verify_c1
    grid = (1, ctx.num_states, _TEMPORAL_TILES)
    extra = ()
    options = {}
    if plan is not None:
        expected, extra, interleave, n_query = plan
        kernel = _post_verify_query_c1
        extra += (ctx.num_states, n_query)
        options = dict(INTERLEAVE=interleave, PAD=PAD_SLOT_ID)
        grid = (1, max(n_query, ctx.num_states), _TEMPORAL_TILES + 1)
    ticket = None
    if plan is not None and not warmup:
        ticket = query_ticket.claim(runner, expected[9], ctx.num_states, n_query)
        if ticket is not None:
            kernel = _post_verify_query_c1_acquire
    args = (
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
        *extra,
    )
    options.update(
        BLOCK=ctx.block_size,
        COPY=1024,
        DIM_FIRST=is_conv_state_dim_first(),
        TILES=_TEMPORAL_TILES,
        num_warps=1,
    )
    if warmup:
        kernel.warmup(*args, **options, grid=grid)
        if (
            plan is not None
            and ctx.num_states >= n_query + 8
            and query_ticket.enabled()
            and query_ticket.supported(idx.device)
        ):
            # Compile both signatures. No live publication or poll.
            from vllm.models.kimi_k3.amd.specialized_decode.levers import ctxkv

            words = idx.new_empty((8, 64), dtype=torch.int32)
            _post_verify_query_c1_acquire.warmup(words, 17, *args, **options, grid=grid)
            ctxkv.warmup_release(runner.speculator, words)
            if os.getenv("K31_MAPPED_OUTPUT") == "1" and grid[2] == 17:
                from . import mapped_output

                mapped_output.warmup(
                    runner,
                    (ctx.num_states, n_query),
                    _post_verify_query_c1_acquire_mapped,
                    (words, 17, *args),
                    options,
                )
        return
    if ticket is None:
        kernel[grid](*args, **options)
    else:
        destination = None
        if grid[2] == 17 and hasattr(runner, "_sd_host_output"):
            from . import mapped_output

            destination = mapped_output.reserve(
                runner, (ctx.num_states, n_query), sampled, count, rejected
            )
        if destination is None:
            kernel[grid](*ticket.args, *args, **options)
        else:
            output, row = destination
            _post_verify_query_c1_acquire_mapped[grid](
                *row[0].device, *ticket.args, *args, **options
            )
            # Never expose a slot on an interrupted launch or retry a state update.
            output._sd_host_row = row
        rejected._sd_ctx_acquired = ticket
    if plan is not None:
        # DSpark.prepare_propose updates draft-logit ownership only on this
        # route. No query inputs or destinations are modified before propose.
        rejected._sd_query_done = (
            expected,
            _query_buffers(expected[0], expected[9]),
            torch.cuda.current_stream(),
        )
        logger.info_once("K31_VERIFY_QUERY prepared DSpark inputs in C1 post")
    logger.info_once("K31_VERIFY_POST fused C1 request and Mamba state updates")

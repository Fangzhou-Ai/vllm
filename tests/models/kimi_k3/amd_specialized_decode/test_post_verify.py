# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import pytest
import torch


def _state(cls, **fields):
    obj = cls.__new__(cls)
    vars(obj).update(fields)
    return obj


def _fixture(device):
    from vllm.models.kimi_k3.amd.specialized_decode.levers import post_verify as pv
    from vllm.models.kimi_k3.amd.specialized_decode.model_state import KimiK3ModelState

    def vec(vals, dtype=torch.int32):
        return torch.tensor(vals, dtype=dtype, device=device)

    # Two temporal tiles and padding past each logical 9000-byte page.
    pool = torch.arange(12 * 9216, device=device).to(torch.uint8).reshape(12, 9216)
    table = torch.arange(12, dtype=torch.int32, device=device)
    ctx = pv.MambaSpecDecodeGPUContext.__new__(pv.MambaSpecDecodeGPUContext)
    vars(ctx).update(
        is_initialized=True,
        block_size=1280,
        num_states=1,
        num_accepted_tokens_out=vec([-1]),
        block_table_ptrs=vec([table.data_ptr()], torch.int64),
        block_table_stride_req=12,
        state_base_addrs=vec([pool.data_ptr()], torch.int64),
        state_block_strides=vec([9216], torch.int64),
        state_elem_sizes=vec([4]),
        state_inner_sizes=vec([2250], torch.int64),
        state_conv_widths=vec([0]),
        state_group_indices=vec([0]),
        state_dim_row_count=vec([0]),
        state_dim_row_stride=vec([0], torch.int64),
    )
    model = _state(
        KimiK3ModelState,
        _align_mode=True,
        recoverssm=None,
        _mamba_ctx=ctx,
        num_accepted_tokens_gpu=vec([-2]),
        _mamba_state_idx_gpu=vec([2]),
    )
    req = NS(
        num_computed_tokens=NS(gpu=vec([0])),
        last_sampled_tokens=vec([[0]], torch.int64),
        all_token_ids=NS(gpu=torch.zeros((1, 4096), dtype=torch.int32, device=device)),
        total_len=NS(gpu=vec([1])),
    )
    sampler = NS(req_states=req, penalties_state=NS(output_bin_counts=vec([[0] * 16])))
    r = NS(
        model_state=model,
        is_last_pp_rank=True,
        pp_handler=None,
        pcp_manager=None,
        dcp_size=1,
        max_num_reqs=1,
        batch_sharder=None,
        adaptive_verification=None,
        sampler=sampler,
        req_states=req,
    )
    args = (
        vec([0], torch.int64),
        vec([[7, 7, 4, 3, 14, 9, 7, 0]], torch.int64),
        vec([7]),
        vec([1]),
        vec([0, 8]),
        vec([8]),
    )
    return r, args, table, pool


@torch.inference_mode()
def test_post_verify_guards():
    from vllm.models.kimi_k3.amd.specialized_decode.levers import post_verify as pv
    from vllm.models.kimi_k3.amd.specialized_decode.levers import runner

    r, args, table, pool = _fixture("cpu")
    state = r.model_state
    ctx = state._mamba_ctx
    idx, sampled, count, rejected, starts, lens = args
    with patch.object(pv, "_post_verify_c1") as launch:
        for obj, k, bad in [
            (r, "pp_handler", object()),
            (r, "is_last_pp_rank", False),
            (r, "pcp_manager", object()),
            (r, "dcp_size", 8),
            (r, "max_num_reqs", 2),
            (r, "batch_sharder", object()),
            (r, "adaptive_verification", object()),
            (r, "sampler", None),
            (r, "req_states", object()),
            (state, "recoverssm", object()),
            (state, "_align_mode", False),
            (state, "_mamba_ctx", None),
            (ctx, "is_initialized", False),
            (ctx, "num_states", 0),
            (ctx, "block_size", 4),
        ]:
            with patch.object(obj, k, bad):
                assert not pv.try_update(r, *args)
        for i, bad in [
            (0, idx.repeat(2)),
            (1, sampled[:, :7]),
            (2, count.repeat(2)),
            (3, rejected.repeat(2)),
            (4, starts[:1]),
            (5, lens.long()),
        ]:
            invalid = list(args)
            invalid[i] = bad
            assert not pv.try_update(r, *invalid)
        launch.__getitem__.assert_not_called()
        stock = Mock()
        post = runner._wrap_postprocess_sampled(stock)
        mark = (idx, sampled, count, starts, lens)
        with patch.object(runner, "preparation_on", return_value=True):
            rejected._sd_verify_post = mark
            post(r, *args[:-1])
            assert not hasattr(rejected, "_sd_verify_post")
            stock.assert_not_called()
            assert launch[(1, 1, pv._TEMPORAL_TILES)].call_count == 1
            post(r, *args[:-1])
            rejected._sd_verify_post = mark
            post(r, idx.clone(), *args[1:-1])
            rejected._sd_verify_post = mark
            post(r, *args[:-1], sampled)
            assert stock.call_count == 3
            assert launch[(1, 1, pv._TEMPORAL_TILES)].call_count == 1


@pytest.mark.skipif(
    not torch.version.hip or not torch.cuda.is_available(), reason="requires ROCm"
)
@torch.inference_mode()
def test_post_verify_replay():
    from vllm.models.kimi_k3.amd.specialized_decode.levers import post_verify as pv

    r, args, table, pool = _fixture("cuda")
    idx, sampled, count, rejected, starts, lens = args
    req = r.req_states
    bins = r.sampler.penalties_state.output_bin_counts
    state = r.model_state
    ctx = state._mamba_ctx
    assert pv.try_update(r, *args)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        assert pv.try_update(r, *args)
    for n in range(1, 9):
        for src in (2, 3):
            for old in (3839, 3840 - n, 3900):
                pool.random_(0, 256)
                before = pool.clone()
                req.all_token_ids.gpu.fill_(-1)
                req.total_len.gpu.fill_(old + 1)
                bins.zero_()
                count.fill_(n)
                rejected.fill_(8 - n)
                lens.fill_(old + 8)
                req.num_computed_tokens.gpu.fill_(old)
                state._mamba_state_idx_gpu.fill_(src)
                g.replay()
                if old < 3840:
                    before[2, :9000].copy_(before[src + 3839 - old, :9000])
                assert torch.equal(pool, before)
                assert int(state.num_accepted_tokens_gpu[0]) == (
                    1 if old < 3840 and src == 2 else n
                )
                assert int(ctx.num_accepted_tokens_out[0]) == n
                assert int(req.total_len.gpu[0]) == old + 1 + n
                assert int(req.num_computed_tokens.gpu[0]) == old + n
                assert torch.equal(req.last_sampled_tokens[0, 0], sampled[0, n - 1])
                assert torch.equal(
                    req.all_token_ids.gpu[0, old + 1 : old + n + 1], sampled[0, :n]
                )
                assert int(bins[0, 7]) == sum(j < n for j in (0, 1, 6))

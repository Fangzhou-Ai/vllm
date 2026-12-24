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


def _query_args(device, count, rejected, last):
    from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers

    dev = torch.device(device)
    batch = InputBatch.make_dummy(1, 8, InputBuffers(1, 8, dev), is_padding=False)
    batch.positions.copy_(torch.arange(1275, 1283, device=dev))
    batch.seq_lens.fill_(1283)

    def buf(n, dtype=torch.int64):
        return torch.full((n,), -37, dtype=dtype, device=dev)

    table = torch.arange(41, dtype=torch.int32, device=dev).view(1, -1)
    table[0, 40] = 0
    return (
        InputBuffers(1, 1035, dev), buf(1035), buf(10), buf(10), buf(9), buf(9),
        buf(9), buf(2, torch.float32), buf(2), batch, count, rejected, last,
        buf(1, torch.int32).fill_(193), buf(1, torch.float32).fill_(0.75),
        buf(1).fill_(5151), table, 32, 0, 1, 1, 771, 7, 7, 1, 1031, 1312, True, 1,
    )  # fmt: skip


def test_query_plan_and_reuse():
    from vllm.models.kimi_k3.amd.specialized_decode.levers import (
        dflash_pad,
        post_verify,
    )

    count = torch.tensor([4], dtype=torch.int32)
    args = _query_args("cpu", count, count.clone(), torch.tensor([5]))
    expected = args[:11] + args[12:]
    plan = post_verify._query_plan(expected)
    assert plan is not None
    assert plan[-1] == 5  # One query plane worker and four 256-token padding tiles.
    for i, invalid in (
        (1, args[1][:1030]),
        (3, args[3][:7]),
        (4, args[4][:6]),
        (15, expected[15].T),
        (17, 1),
        (18, 2),
        (21, 8),
        (22, 5),
        (23, 2),
        (24, 1023),
        (24, 1036),
        (26, False),
        (27, 2),
    ):
        changed = (*expected[:i], invalid, *expected[i + 1 :])
        assert post_verify._query_plan(changed) is None
    # Fresh row aliases from propose are valid. Other rows and new inputs
    # must cause ordinary preparation even if the values compare equal.
    views = list(args)
    for i in (1, 3):
        views[i] = args[i][:]
    assert dflash_pad._same_prepare(expected, tuple(views))
    for i in (1, 3, 10, 12, 16, 21):
        altered_views = list(views)
        altered_views[i] = args[i].clone() if i != 21 else args[i] + 1
        assert not dflash_pad._same_prepare(expected, tuple(altered_views))


@pytest.mark.skipif(
    not torch.version.hip or not torch.cuda.is_available(), reason="requires ROCm"
)
@torch.inference_mode()
def test_verify_query_counts():
    from vllm.models.kimi_k3.amd.specialized_decode.levers import (
        dflash_pad,
        post_verify,
    )
    from vllm.v1.worker.gpu.spec_decode.dflash.speculator import prepare_dflash_inputs

    runner, tensors, table, pool = _fixture("cuda")
    _, sampled, count, rejected, _, _ = tensors
    req = runner.req_states
    args = _query_args("cuda", count, rejected, req.last_sampled_tokens)
    batch = args[9]
    plan = post_verify._query_plan(args[:11] + args[12:])
    assert plan is not None
    for n in range(9):
        count.fill_(n)
        rejected.fill_(8 - n if n else 0)
        req.last_sampled_tokens.fill_(-1)
        req.total_len.gpu.fill_(1276)
        req.num_computed_tokens.gpu.fill_(1275)
        post_verify._launch(
            runner, batch.idx_mapping, sampled, count, rejected,
            batch.query_start_loc, batch.seq_lens, plan,
        )  # fmt: skip
        assert dflash_pad._take_query(args, {})
        assert not dflash_pad._take_query(args, {})
        observed = [x.clone() for x in plan[1][:13]]
        assert int(args[0].input_ids[0]) == (int(sampled[0, n - 1]) if n else 193)
        # Use the freshly updated last token to run the original second launch.
        prepare_dflash_inputs(*args)
        for actual, reference in zip(observed, plan[1][:13]):
            assert torch.equal(actual, reference)
    # A mismatch invalidates the mark even if the next call matches.
    post_verify._launch(
        runner, batch.idx_mapping, sampled, count, rejected,
        batch.query_start_loc, batch.seq_lens, plan,
    )  # fmt: skip
    changed = (*args[:21], 999, *args[22:])
    assert not dflash_pad._take_query(changed, {})
    assert not dflash_pad._take_query(args, {})


@torch.inference_mode()
def test_verify_warmup_compiles_without_launching(monkeypatch):
    from vllm.models.kimi_k3.amd.specialized_decode import levers
    from vllm.models.kimi_k3.amd.specialized_decode.levers import (
        post_verify,
        runner,
        verify_ids,
    )
    from vllm.v1.worker.gpu.input_batch import InputBuffers

    r, tensors, _, _pool = _fixture("cpu")
    _, _, count, rejected, _, _ = tensors
    req = r.req_states
    values = _query_args("cpu", count, rejected, req.last_sampled_tokens)
    plan = post_verify._query_plan(values[:11] + values[12:])
    assert plan is not None
    r.cudagraph_manager = object()
    r.decode_query_len = 8
    r.speculator = NS(draft_kv_cache_group_ids=[1])
    r.block_tables = NS(input_block_tables=[None, values[16]])
    r.input_buffers = InputBuffers(1, 8, torch.device("cpu"))
    req.draft_tokens = torch.empty((1, 7), dtype=torch.int64)
    req.prefill_len = NS(gpu=torch.empty(1, dtype=torch.int32))
    r._sd_prep = NS(
        active=False,
        rejoin=True,
        bt=r.block_tables,
        draft=[1],
        gt=1,
        staging=[torch.empty_like(values[16])],
    )
    for key in ("IDS", "TABLE", "POST", "QUERY"):
        monkeypatch.setenv(f"K31_VERIFY_{key}", "1")
    monkeypatch.delenv("K31_CONTEXT_FC", raising=False)
    monkeypatch.delenv("K31_VERIFY_WARMUP", raising=False)
    capture = runner._wrap_capture_model(lambda *a, **kw: 137)
    with (
        patch.object(runner, "is_active", return_value=True),
        patch.object(runner, "_single_target_graph", return_value=True),
        patch.object(levers, "lever_on", return_value=True),
        patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
        patch.object(post_verify, "is_conv_state_dim_first", return_value=False),
        patch.object(post_verify, "_query", return_value=None) as prepare,
        patch.object(post_verify, "_post_verify_c1") as ordinary,
        patch.object(post_verify, "_post_verify_query_c1") as query,
        patch.object(verify_ids, "_combine_verify_ids_commit") as commit,
    ):
        assert capture(r) == 137
        monkeypatch.setenv("K31_VERIFY_WARMUP", "1")
        assert capture(r, profile_only=True) == 137
        prepare.assert_not_called()
        assert capture(r) == 137
        query.warmup.assert_not_called()
        commit.warmup.assert_not_called()
        prepare.return_value = plan
        assert capture(r) == 137
        query.warmup.assert_called_once()
        commit.warmup.assert_called_once()
        assert query.warmup.call_args.kwargs["grid"] == (
            1,
            5,
            post_verify._TEMPORAL_TILES + 1,
        )
        assert commit.warmup.call_args.kwargs["grid"] == (2,)
        assert commit.warmup.call_args.args[7] is r._sd_prep.staging[0]
        assert commit.warmup.call_args.args[8] is values[16]
        assert not hasattr(query.warmup.call_args.args[8], "_sd_query_done")
        for kernel in ordinary, query, commit:
            kernel.__getitem__.assert_not_called()

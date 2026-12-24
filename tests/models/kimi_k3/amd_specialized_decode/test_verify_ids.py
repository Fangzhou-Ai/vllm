# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch


def _fake(cls, **fields):
    obj = cls.__new__(cls)
    vars(obj).update(fields)
    return obj


def _runner():
    return NS(
        max_num_reqs=1,
        decode_query_len=8,
        pcp_manager=None,
        batch_sharder=None,
        adaptive_verification=None,
        fast_prefill=None,
    )


def _inputs(device):
    return (
        torch.arange(16, dtype=torch.int32, device=device),
        torch.tensor([[91]], device=device),
        torch.tensor([[1, 3, 5, -1, 7, 9, 11]], device=device),
        torch.tensor([471517], dtype=torch.int32, device=device),
        torch.tensor([471509], dtype=torch.int32, device=device),
        torch.empty(8, dtype=torch.int64, device=device),
        7,
        8,
        1,
    )


def test_verify_ids_guards():
    from vllm.models.kimi_k3.amd.specialized_decode.levers import verify_ids as vi

    runner = _runner()
    args = _inputs("cpu")
    indices = args[5]
    for name, value in [
        ("max_num_reqs", 2),
        ("decode_query_len", 7),
        ("pcp_manager", object()),
        ("batch_sharder", object()),
        ("adaptive_verification", object()),
        ("fast_prefill", object()),
    ]:
        with patch.object(runner, name, value):
            assert vi.prepare(runner, *args) is None
    for ix, bad in [
        (0, args[0][:7]),
        (0, args[0].long()),
        (0, args[0][::2]),
        (2, args[2][:, :6]),
        (6, 6),
        (7, 7),
        (8, 0),
    ]:
        invalid = list(args)
        invalid[ix] = bad
        assert vi.prepare(runner, *invalid) is None
    assert not hasattr(indices, "_sd_verify_ids")
    launch = vi.prepare(runner, *args)
    assert callable(launch)
    samples = indices._sd_verify_ids
    assert samples.dtype == torch.int32 and samples.shape == (8,)
    assert not hasattr(indices.clone(), "_sd_verify_ids")
    with patch.object(vi, "_combine_verify_ids") as kernel:
        launch()
        call = kernel[(1,)]
        assert call.call_count == 1
        assert call.call_args.args[-1] is samples

    logits = torch.empty((8, 163840), dtype=torch.bfloat16)
    prefix = args[4]
    states = NS(num_logprobs=[vi.NO_LOGPROBS])
    sampler = _fake(
        vi.Sampler,
        compute_nans=False,
        return_sampling_mask=False,
        trace_replay_state=None,
        logits_processors=[None] * 3,
        sampling_states=states,
        req_states=NS(prefill_len=NS(gpu=prefix)),
    )
    sampled = torch.arange(8).view(1, -1)
    count = torch.tensor([4], dtype=torch.int32)
    v = _fake(
        vi.RejectionSampler,
        num_speculative_steps=7,
        enable_adaptive_verification=False,
        watermark_key=None,
        fly_window_size=0,
        sampler=sampler,
        _verify=Mock(return_value=(logits, sampled, count)),
    )
    cache = _fake(vi.DraftLogitsCache, row_mapping=None)
    b = NS(
        num_reqs=1,
        num_reqs_after_padding=1,
        num_tokens=8,
        num_tokens_after_padding=8,
        num_draft_tokens=7,
        has_structured_output_reqs=False,
        has_prefill=False,
        pcp=None,
        idx_mapping_np=np.array([0]),
        cu_num_logits_np=np.array([0, 8]),
        positions=torch.arange(8),
        cu_num_logits=torch.tensor([0, 8]),
        idx_mapping=torch.tensor([0]),
        expanded_idx_mapping=torch.zeros(8),
        expanded_local_pos=torch.arange(8),
        seq_lens_cpu_upper_bound=args[3],
        seq_lens=args[3],
    )
    for obj, name, bad in [
        (v, "watermark_key", 2),
        (v, "fly_window_size", 1),
        (v, "enable_adaptive_verification", True),
        (v, "num_speculative_steps", 8),
        (b, "num_reqs_after_padding", 2),
        (b, "num_tokens_after_padding", 16),
        (b, "has_prefill", True),
        (b, "pcp", object()),
        (b, "num_draft_tokens", 6),
        (b, "has_structured_output_reqs", True),
        (b, "idx_mapping_np", np.array([1])),
        (b, "cu_num_logits_np", np.array([0, 7])),
        (b, "positions", torch.arange(16)[::2]),
        (cache, "row_mapping", object()),
        (sampler, "return_sampling_mask", True),
        (sampler, "trace_replay_state", object()),
        (sampler, "compute_nans", True),
        (sampler, "logits_processors", [None] * 4),
        (states, "num_logprobs", [0]),
    ]:
        with patch.object(obj, name, bad):
            assert vi.sample(v, logits, b, cache, samples) is None
    v._verify.assert_not_called()
    rejected = 8 - count
    with patch.object(
        vi, "get_num_sampled_and_rejected", return_value=(count, rejected)
    ) as finalize:
        result = vi.sample(v, logits, b, cache, samples)
        finalize.assert_called_once_with(
            count, b.seq_lens, b.cu_num_logits, b.idx_mapping, prefix
        )
    assert result.sampled_token_ids is sampled
    assert result.num_sampled is count and result.num_rejected is rejected
    call = v._verify.call_args.args
    assert call[2] is samples and call[-1] is samples
    assert call[3] is b.positions and call[4] is b.cu_num_logits


@pytest.mark.skipif(
    not torch.version.hip or not torch.cuda.is_available(), reason="requires ROCm"
)
@torch.inference_mode()
def test_verify_ids_replay():
    from vllm.models.kimi_k3.amd.specialized_decode.levers import verify_ids as vi
    from vllm.v1.worker.gpu.input_batch import combine_sampled_and_draft_tokens
    from vllm.v1.worker.gpu.spec_decode.rejection_sampler import gather_draft_sampled

    args = _inputs("cuda")
    ids, last, drafts, lens, prefix, indices, *_ = args
    cu = torch.tensor([0, 8], dtype=torch.int32, device="cuda")
    slot = torch.zeros(1, dtype=torch.int64, device="cuda")
    expanded = torch.zeros(8, dtype=torch.int32, device="cuda")
    local = torch.arange(8, dtype=torch.int32, device="cuda")
    launch = vi.prepare(_runner(), *args)
    launch()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        launch()
    for displacement in (-10, -8, -7, -1, 0, 1, 9, 3811):
        base = 471509 + displacement
        lens.fill_(base + 8)
        positions = local.long() + base
        ids.random_(0, 163840)
        last.random_(0, 163840)
        drafts[0, 0] = base % 163840
        expected = ids.clone()
        stock_indices = combine_sampled_and_draft_tokens(
            expected, slot, last, cu, lens, prefix, drafts, cu, 8, 1
        )
        sampled, pos = gather_draft_sampled(
            expected, positions, stock_indices, expanded, local, prefix
        )
        graph.replay()
        assert torch.equal(ids, expected)
        assert torch.equal(indices, stock_indices)
        assert torch.equal(indices._sd_verify_ids, sampled)
        assert torch.equal(positions, pos)


def _staging(runner, stream, src, dst):
    bt = NS(input_block_tables=[None, dst])
    runner.speculator = NS(draft_kv_cache_group_ids=[1])
    runner.block_tables = bt
    runner._sd_prep = NS(
        active=True,
        rejoin=True,
        serial=True,
        on_main=True,
        pending=None,
        staged=False,
        bt=bt,
        gt=1,
        draft=[1],
        rows=1,
        staging=[src],
        forward=stream,
    )
    return runner._sd_prep


def test_verify_table_guards(monkeypatch):
    from vllm.models.kimi_k3.amd.specialized_decode import levers
    from vllm.models.kimi_k3.amd.specialized_decode.levers import verify_ids as vi

    def row(addr):
        return NS(
            shape=(1, 820),
            ndim=2,
            dtype=torch.int32,
            device=torch.device("cpu"),
            is_cuda=True,
            data_ptr=lambda: addr,
            numel=lambda: 820,
            is_contiguous=lambda: True,
        )

    runner, stream = _runner(), object()
    monkeypatch.setattr(vi, "triton", NS(cdiv=lambda a, b: -(-a // b)))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: stream)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(levers, "preparation_on", lambda name: name == levers.DRAFTMETA)
    src, dst = row(4096), row(8192)
    p = _staging(runner, stream, src, dst)
    launch = vi.prepare(runner, *_inputs("cpu"))
    assert launch is not None
    # Staging happens after the closure was formed. Only FULL rejoin
    # consumes the staging row before the target.
    p.staged = True
    monkeypatch.delenv("K31_VERIFY_TABLE", raising=False)
    with (
        patch.object(vi, "_combine_verify_ids") as plain,
        patch.object(vi, "_combine_verify_ids_commit") as commit,
    ):
        launch()
        plain[(1,)].assert_called_once()
        assert p.staged
        monkeypatch.setenv("K31_VERIFY_TABLE", "1")
        for obj, name, value in [
            (p, "active", False),
            (p, "pending", launch),
            (p, "serial", False),
            (p, "on_main", False),
            (p, "rejoin", False),
            (p, "forward", object()),
            (p, "rows", 2),
            (p, "draft", [1, 2]),
            (p, "staging", [dst]),
            (p, "gt", 0),
            (runner, "block_tables", object()),
            (runner.speculator, "draft_kv_cache_group_ids", []),
            (levers, "preparation_on", lambda name: False),
            (src, "is_contiguous", lambda: False),
            (src, "shape", (1, 256)),
            (src, "data_ptr", lambda: 8188),
            (dst, "dtype", torch.int64),
            (torch.cuda, "is_current_stream_capturing", lambda: True),
        ]:
            with patch.object(obj, name, value):
                plain[(1,)].reset_mock()
                launch()
                plain[(1,)].assert_called_once()
                assert p.staged
        commit.__getitem__.assert_not_called()
        call = commit[(5,)]
        call.side_effect = RuntimeError("launch failed")
        with pytest.raises(RuntimeError, match="launch failed"):
            launch()
        assert p.staged
        call.side_effect = None
        launch()
        assert call.call_count == 2 and not p.staged
        assert call.call_args.args[-3:] == (src, dst, 820)
        launch()
        assert call.call_count == 2


@pytest.mark.skipif(
    not torch.version.hip or not torch.cuda.is_available(), reason="requires ROCm"
)
@torch.inference_mode()
def test_verify_table_after_prep(monkeypatch):
    from vllm.models.kimi_k3.amd.specialized_decode import levers
    from vllm.models.kimi_k3.amd.specialized_decode.levers import verify_ids as vi

    monkeypatch.setenv("K31_VERIFY_TABLE", "1")
    monkeypatch.setattr(levers, "preparation_on", lambda name: name == levers.DRAFTMETA)
    main, prep = torch.cuda.current_stream(), torch.cuda.Stream()
    runner = _runner()
    src = torch.empty((1, 820), dtype=torch.int32, device="cuda")
    dst = torch.empty_like(src)
    p = _staging(runner, main, src, dst)
    args = _inputs("cuda")
    ids, last, drafts, lens, prefix, indices, *_ = args
    launch = vi.prepare(runner, *args)
    for step in range(6):
        ids.random_(0, 163840)
        drafts.random_(0, 163840)
        lens.fill_(471509 + step * 2)
        expected = ids.clone()
        ref_i = torch.empty_like(indices)
        ref_s = torch.empty_like(indices._sd_verify_ids)
        vi._combine_verify_ids[(1,)](
            expected, last, drafts, lens, prefix, ref_i, ref_s, num_warps=1
        )
        dst.fill_(-1)
        prep.wait_stream(main)
        with torch.cuda.stream(prep):
            src.random_(0, 8192)
        p.staged = True
        main.wait_stream(prep)
        launch()
        assert not p.staged and torch.equal(src, dst)
        assert torch.equal(ids, expected)
        assert torch.equal(indices, ref_i)
        assert torch.equal(indices._sd_verify_ids, ref_s)


def test_verify_count_guards(monkeypatch):
    from vllm.models.kimi_k3.amd.specialized_decode.levers import verify_ids as vi

    sampler = _fake(
        vi.Sampler,
        trace_replay_state=None,
        req_states=NS(prefill_len=NS(gpu=torch.tensor([512], dtype=torch.int32))),
        sampling_states=NS(temperature=NS(gpu=torch.ones(1))),
        use_fp64_gumbel=False,
    )
    verify = _fake(
        vi.RejectionSampler,
        num_speculative_steps=7,
        enable_adaptive_verification=False,
        watermark_key=None,
        fly_window_size=0,
        use_block_verification=False,
        sampler=sampler,
    )
    batch = NS(
        seq_lens=torch.tensor([520], dtype=torch.int32),
        cu_num_logits=torch.tensor([0, 8], dtype=torch.int32),
        expanded_idx_mapping=torch.zeros(8, dtype=torch.int64),
    )
    logits = NS(shape=(8, 163840), is_cuda=True, device=torch.device("cuda:0"))
    cache = NS(values=NS(shape=(1, 7, 163840)))

    def plan():
        return vi._count_metadata(verify, logits, batch, cache)

    monkeypatch.delenv("K31_VERIFY_COUNTS", raising=False)
    assert plan() is None
    monkeypatch.setenv("K31_VERIFY_COUNTS", "1")
    monkeypatch.setenv("K31_VERIFY_WARMUP", "1")
    assert plan() is None
    verify._sd_counts_warm = (163840, False, logits.device)
    counts = plan()
    assert (
        counts[0] is batch.seq_lens and counts[1] is sampler.req_states.prefill_len.gpu
    )
    assert counts[2].shape == (1,) and counts[2].dtype == torch.int32
    for obj, field, value in (
        (verify, "num_speculative_steps", 6),
        (verify, "enable_adaptive_verification", True),
        (verify, "watermark_key", 9),
        (verify, "fly_window_size", 1),
        (verify, "use_block_verification", True),
        (sampler, "trace_replay_state", object()),
        (sampler, "use_fp64_gumbel", True),
        (cache.values, "shape", (1, 7, 8192)),
        (logits, "is_cuda", False),
        (batch, "seq_lens", batch.seq_lens.long()),
        (batch, "cu_num_logits", torch.zeros(3, dtype=torch.int32)[1:]),
        (batch, "expanded_idx_mapping", batch.expanded_idx_mapping.int()),
    ):
        with patch.object(obj, field, value):
            assert plan() is None, field
    monkeypatch.setenv("K31_VERIFY_WARMUP", "0")
    del verify._sd_counts_warm
    assert plan() is not None


@pytest.mark.skipif(
    not torch.version.hip or not torch.cuda.is_available(), reason="requires ROCm"
)
@torch.inference_mode()
def test_verify_count_insertion():
    from vllm.v1.worker.gpu.input_batch import get_num_sampled_and_rejected
    from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import (
        _insert_resampled_kernel,
    )

    indices = torch.arange(160, device="cuda").view(1, -1)
    maxima = indices.float()
    maxima[0, 0] = float("nan")
    maxima[0, 158] = 159
    starts = torch.tensor([0, 8], device="cuda", dtype=torch.int32)
    slot = torch.zeros(1, device="cuda", dtype=torch.int64)
    expanded = slot.repeat(8)
    temp = torch.ones(1, device="cuda")
    prefix = starts.new_tensor([512])
    lens = starts.new_empty(1)
    for n in range(8):
        for greedy in (False, True):
            temp.fill_(0.0 if greedy else 1.0)
            for delta in (-1, 0, 8):
                lens.fill_(512 + delta)
                expected = None
                for fused in (False, True):
                    sampled = indices.new_full((1, 8), -1)
                    count = starts.new_tensor([n])
                    rejected = starts.new_full((1,), -1)
                    extra = (lens, prefix, rejected) if fused else ()
                    _insert_resampled_kernel[(1,)](
                        sampled,
                        8,
                        count,
                        indices,
                        160,
                        maxima,
                        160,
                        160,
                        starts,
                        expanded,
                        temp,
                        256,
                        *extra,
                    )
                    if not fused:
                        count, rejected = get_num_sampled_and_rejected(
                            count, lens, starts, slot, prefix
                        )
                        expected = (sampled, count, rejected)
                    else:
                        assert expected is not None
                        for x, y in zip((sampled, count, rejected), expected):
                            assert torch.equal(x, y)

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
    from vllm.v1.worker.gpu.input_batch import combine_sampled_and_draft_tokens
    from vllm.v1.worker.gpu.spec_decode.rejection_sampler import gather_draft_sampled

    from vllm.models.kimi_k3.amd.specialized_decode.levers import verify_ids as vi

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

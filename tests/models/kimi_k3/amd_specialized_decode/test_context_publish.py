# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only checks for the optional TP8 side-context publication."""

from contextlib import nullcontext
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from vllm.models.kimi_k3.amd.ops import ll_allreduce as ll
from vllm.models.kimi_k3.amd.specialized_decode.levers import (
    context_fc,
    sidectx,
)
from vllm.models.kimi_k3.amd.specialized_decode.levers import (
    context_publish as cp,
)


@pytest.mark.parametrize(
    "opt,jit,remote",
    [(False, True, True), (True, False, True), (True, True, False), (True, True, True)],
)
def test_selective_tile_warmup(opt, jit, remote, monkeypatch):
    # A failed local JIT must veto allocation before ranks exchange handles.
    for name in (
        "K31_SHARED_PREP_STREAM",
        "K31_CONTEXT_FC",
        "K31_DFLASH_PAD",
        "K31_VERIFY_QUERY",
        "K31_DRAFT_REJOIN",
        "K31_TARGET_HEAD_INLINE",
        "K31_TARGET_OUTPUTS",
    ):
        monkeypatch.setenv(name, "1")
    monkeypatch.setenv("K31_CONTEXT_PUBLISH", str(int(opt)))
    monkeypatch.delenv("VLLM_K31_SIDECTX_VERIFY", raising=False)
    monkeypatch.setattr(cp.torch.version, "hip", "test")
    ag = _wire()
    ag.ep = torch.ones(128, dtype=torch.int64)
    factory = Mock()
    monkeypatch.setattr(ll, "LLAllGather", factory)
    warm = Mock(side_effect=None if jit else RuntimeError("jit"))
    monkeypatch.setattr(cp, "_call", warm)
    received = []

    def vote(buf, op, group):
        assert buf.device.type == "cpu" and op == cp.dist.ReduceOp.MIN
        received.append((group, buf.item()))
        if not remote:
            buf.zero_()

    monkeypatch.setattr(cp.dist, "all_reduce", vote)
    group = object()
    cp.configure(ag, "cpu", group)
    assert received == [(group, int(opt and jit))]
    assert warm.call_count == int(opt)
    if jit and opt and remote:
        factory.assert_called_once_with("cpu", group, ag.rank, 8)
        assert ag.context_tiles is factory.return_value
    else:
        factory.assert_not_called()
        assert ag.context_tiles is None


def _wire():
    ag = object.__new__(ll.LLAllGather)
    ag.tp, ag.rank, ag.region = 8, 5, 131072
    ag.peers = NS(addresses=object())
    ag.ep, ag.mbox = object(), object()
    ag.context_tiles = None
    return ag


def test_rank_local_fallback(monkeypatch):
    """A fallback still belongs to the same peer tile, CTA and epoch."""
    calls = []

    class Recorder:
        def __getitem__(self, grid):
            return lambda *args, **kw: calls.append((grid, args, kw))

    monkeypatch.setattr(ll, "_ll_ag_kernel", Recorder())
    monkeypatch.setattr(cp, "_gather_ctx", Recorder())
    ag = _wire()
    ag.context_tiles = wire = _wire()
    x = torch.empty(8, 896, dtype=torch.bfloat16)
    h = torch.empty(8, 7168, dtype=x.dtype)
    cp._call(wire, x, h, (object(), torch.empty(1, 8), object(), object(), 128))
    assert calls[0][1][1].data_ptr() == h.data_ptr()
    assert ag.gather_last(x).shape == h.shape
    assert ag.gather_last(x[:7]).shape == h[:7].shape
    for (grid, args, kw), n, owner, ch in zip(
        calls, (57, 56, 4), (wire, wire, ag), (64, 64, 1024)
    ):
        assert grid == (n,)
        assert args[2:5] == (owner.mbox, owner.peers.addresses, owner.ep)
        assert kw["CH"] == ch and kw["REGION"] == owner.region
        assert kw["num_warps"] == (1 if ch == 64 else 8)


def _case():
    tables = NS(
        cp_rank=0,
        cp_size=1,
        block_sizes=[128],
        input_block_tables=[torch.empty(1, 64, dtype=torch.int32)],
    )
    side = NS(
        ag=NS(context_tiles=object()),
        ctx_pos=torch.empty(8, dtype=torch.int64),
        ctx_slots=torch.empty(1, 8, dtype=torch.int64),
        stream=object(),
        done=Mock(),
    )
    spec = NS(
        max_num_reqs=1,
        dp_size=1,
        dcp_size=1,
        pcp_manager=None,
        num_query_per_req=7,
        num_speculative_steps=7,
        sample_from_anchor=True,
        draft_kv_cache_group_ids=[0],
        block_tables=tables,
        _sd_side=side,
        hidden_states=torch.empty(8, 7168, dtype=torch.bfloat16),
    )
    batch = NS(
        num_reqs=1,
        num_reqs_after_padding=1,
        num_tokens=8,
        num_tokens_after_padding=8,
        num_draft_tokens=7,
        has_prefill=False,
        has_structured_output_reqs=False,
        idx_mapping_np=np.array([0]),
        positions=torch.arange(8),
        query_start_loc=torch.tensor([0, 8], dtype=torch.int32),
        _sd_head_token=object(),
        num_scheduled_tokens=[8],
    )
    state = NS(num_spec_tokens_to_schedule=7, input_batch=batch, aux_hidden_states=[])
    return NS(block_tables=tables, speculator=spec, execute_model_state=state)


def test_revalidate(monkeypatch):
    r = _case()
    spec = r.speculator
    st = r.execute_model_state
    ib = st.input_batch
    side = spec._sd_side
    x = Mock(
        wraps=torch.empty(8, 896, dtype=torch.bfloat16),
        is_cuda=True,
        device=ib.positions.device,
        dtype=torch.bfloat16,
        shape=(8, 896),
    )
    launch = Mock()
    monkeypatch.setattr(cp, "_call", launch)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    def run():
        return cp._publish(r, st, side, x, key=(64, 128))

    assert run() is True
    launch.assert_called_once()
    for obj, attr, bad in (
        (ib, "num_tokens_after_padding", 16),
        (ib, "num_draft_tokens", 6),
        (ib, "has_prefill", True),
        (ib, "has_structured_output_reqs", True),
        (ib, "idx_mapping_np", np.array([1])),
        (ib, "positions", side.ctx_pos),
        (spec, "dp_size", 2),
        (spec, "pcp_manager", object()),
        (spec, "sample_from_anchor", False),
        (spec, "draft_kv_cache_group_ids", [0, 1]),
        (r.block_tables, "cp_size", 2),
        (r.block_tables, "block_sizes", [64]),
        (r.block_tables, "input_block_tables", [torch.empty(1, 64, dtype=torch.int64)]),
        (r, "block_tables", object()),
        (spec, "_sd_side", object()),
        (st, "num_spec_tokens_to_schedule", 6),
    ):
        with monkeypatch.context() as p:
            p.setattr(obj, attr, bad)
            assert run() is False
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert run() is False
    launch.assert_called_once()


@pytest.mark.parametrize("mode", ["tile64", None, "dedicated", "error"])
def test_side_handoff(mode, monkeypatch):
    from vllm.v1.worker.gpu.spec_decode.dflash import speculator as ds

    r = _case()
    spec = r.speculator
    side = spec._sd_side
    stream = side.stream if mode == "dedicated" else object()
    r._sd_prep = NS(stream=stream)
    r.req_states = NS(next_prefill_tokens=None, last_sampled_tokens=None)
    r.sampler = NS(sampling_states=NS(temperature=NS(gpu=None), seeds=NS(gpu=None)))
    side.publisher = Mock(return_value=mode == "tile64")
    for name in (
        "ib",
        "qslots",
        "s_idx",
        "s_pos",
        "s_map",
        "temp",
        "seeds",
        "ones",
        "zeros",
    ):
        setattr(side, name, None)
    spec._num_graph_context_tokens = lambda n: 8
    spec.parallel_drafting_token_id = spec.max_num_tokens = spec.max_model_len = 128
    spec.block_tables.cp_interleave = 1
    spec._layer_group_idx = None
    spec.attn_groups = [[]]
    spec.model = Mock()
    spec.hidden_states.zero_()
    prep = Mock()
    consume = Mock(return_value=torch.ones_like(spec.hidden_states))
    monkeypatch.setattr(ds, "prepare_dflash_inputs", prep)
    monkeypatch.setattr(sidectx, "_wait_for_target", Mock())
    monkeypatch.setattr(sidectx, "_context_stream", lambda *args: stream)
    monkeypatch.setattr(torch.cuda, "current_stream", object)
    monkeypatch.setattr(torch.cuda, "stream", nullcontext)
    monkeypatch.setattr(context_fc, "local", Mock(return_value=object()))
    monkeypatch.setattr(context_fc, "consume", consume)
    if mode == "error":
        side.publisher.side_effect = RuntimeError("launch")
        with pytest.raises(RuntimeError, match="launch"):
            sidectx.launch(r)
        consume.assert_not_called()
        prep.assert_not_called()
        side.done.record.assert_not_called()
        assert not side.ready
        return
    sidectx.launch(r)
    if mode == "dedicated":
        side.publisher.assert_not_called()
        mode = None
    else:
        side.publisher.assert_called_once()
    assert consume.call_count == int(mode is None)
    assert prep.call_count == int(mode is None)
    assert torch.all(spec.hidden_states == int(mode is None))
    spec.model.precompute_and_store_context_kv.assert_called_once()
    side.done.record.assert_called_once_with(stream)
    assert side.ready and side.ready_stream is stream

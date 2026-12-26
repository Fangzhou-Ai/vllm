# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only ordering tests for the shared C1 release."""

from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

from vllm.models.kimi_k3.amd.specialized_decode.levers import (
    dflash_pad,
    sidectx,
    sideprep,
)
from vllm.v1.worker.gpu import async_utils
from vllm.v1.worker.gpu.spec_decode.dspark import speculator as dspark


def _setup(monkeypatch):
    main, prep, copy = (Mock(priority=p, device="hip") for p in (0, -1, -1))
    cuda = NS(
        current_stream=lambda: main,
        set_stream=Mock(),
        is_current_stream_capturing=lambda: False,
        Event=lambda **kw: Mock(**kw),
    )
    torch = NS(cuda=cuda, version=NS(hip=True))
    for module in (sideprep, sidectx, dflash_pad, async_utils):
        monkeypatch.setattr(module, "torch", torch)
    for module in (sideprep, sidectx):
        monkeypatch.setattr(module, "lever_on", lambda _: True)
    monkeypatch.setattr(sidectx, "_VERIFY", False)
    monkeypatch.setattr(dflash_pad, "is_active", lambda: True)
    monkeypatch.setenv("K31_DFLASH_PAD", "1")
    monkeypatch.setattr(dspark, "DSparkSpeculator", NS)
    batch = NS(
        req_ids=["x"],
        num_reqs=1,
        num_tokens=8,
        positions=object(),
        query_start_loc=object(),
        idx_mapping=object(),
    )
    p = NS(
        forward=main,
        stream=prep,
        ready=Mock(),
        bt=object(),
        kept=NS(input_batch=batch, num_spec_tokens_to_schedule=7),
        rejoin=True,
        on_main=True,
        have_ready=False,
        active=False,
    )
    side = NS(ready=True, ready_stream=prep, done=object())
    spec = NS(
        _num_rejected=None,
        _sd_side=side,
        supports_mm_inputs=False,
        acceptance_estimator=None,
        draft_logits=NS(row_mapping=None),
        draft_kv_cache_group_ids=[2],
        block_tables=p.bt,
        max_num_reqs=1,
        num_query_per_req=7,
        num_speculative_steps=7,
        sample_from_anchor=True,
        _num_graph_context_tokens=lambda n: 8,
    )
    runner = NS(
        _sd_prep=p,
        main_stream=main,
        output_copy_stream=copy,
        speculator=spec,
        model_state=NS(_align_mode=True, recoverssm=None),
        max_num_reqs=1,
        parallel_config=NS(tensor_parallel_size=8),
        dp_size=1,
        dcp_size=1,
        pp_handler=None,
        pcp_manager=None,
        adaptive_verification=None,
        batch_sharder=None,
        check_ep_fault=False,
        aux_output_connector=None,
    )
    monkeypatch.setattr(sideprep, "_RUNNER", runner)
    return runner, p, spec, batch


def test_query_event_guards(monkeypatch):
    r, p, s, b = _setup(monkeypatch)
    assert sideprep.can_share_query_event(r, b)
    for obj, name, value in (
        (p, "active", True),
        (p, "on_main", False),
        (p.kept, "input_batch", object()),
        (r, "check_ep_fault", True),
        (r.model_state, "_align_mode", False),
        (r.model_state, "recoverssm", object()),
        (r, "aux_output_connector", object()),
        (s._sd_side, "ready_stream", object()),
        (s, "_num_rejected", object()),
        (s.draft_logits, "row_mapping", object()),
        (r, "output_copy_stream", p.stream),
        (r.parallel_config, "tensor_parallel_size", 4),
        (sideprep.torch.cuda, "is_current_stream_capturing", lambda: True),
    ):
        with monkeypatch.context() as m:
            m.setattr(obj, name, value)
            assert not sideprep.can_share_query_event(r, b), name


@pytest.mark.parametrize("defer", [True, False])
def test_query_event_output(monkeypatch, defer):
    r, p, _s, _b = _setup(monkeypatch)
    model = NS(prompt_logprobs_dict={}, prompt_token_id_logprobs_dict={})
    rejected = NS()
    ids = NS(tolist=lambda: [[8, 7, 6]])
    count = NS(tolist=lambda: [2])
    sample = NS(
        sampled_token_ids=ids,
        num_sampled=count,
        num_rejected=rejected,
        logprobs_tensors=None,
        num_nans=None,
        sampling_mask_tensors=None,
        _copy_after_draft_prep=defer,
    )
    transfers = []

    def copy(x):
        transfers.append(x)
        return x

    monkeypatch.setattr(async_utils, "async_copy_to_np", copy)
    out = async_utils.AsyncOutput(
        model, sample, count, p.forward, r.output_copy_stream, False, None
    )
    assert out.sampler_output is sample and out.num_sampled_tokens is count
    if defer:
        with pytest.raises(RuntimeError, match="never submitted"):
            out.get_output()
        assert not transfers
    else:
        assert transfers == [ids, count]
    out.on_draft_prepared()
    out.on_draft_prepared()
    assert transfers == [ids, count]
    if defer:
        event = rejected._draft_output_recorded
        assert event is not out.copy_event
        event.record.assert_called_once_with(p.forward)
        r.output_copy_stream.wait_event.assert_called_once_with(event)
    else:
        r.output_copy_stream.wait_stream.assert_called_once_with(p.forward)
        assert not hasattr(rejected, "_draft_output_recorded")
    out.copy_event.record.assert_called_once_with(r.output_copy_stream)
    assert out.get_output().sampled_token_ids == [[8, 7]]
    out.copy_event.synchronize.assert_called_once()


@pytest.mark.parametrize(
    "route", ["reuse", "unprepared", "stream", "different_batch", "exception"]
)
def test_query_event_handoff(monkeypatch, route):
    r, p, s, b = _setup(monkeypatch)
    event = object()
    rejected = NS(_draft_output_recorded=event)
    ib = NS(
        input_ids=object(),
        positions=object(),
        is_padding=object(),
        query_start_loc=object(),
        seq_lens=object(),
    )
    args = (
        ib,
        *[object() for _ in range(8)],
        b,
        object(),
        rejected,
        *[object() for _ in range(5)],
        128,
        0,
        1,
        1,
        123,
        7,
        7,
        1,
        2048,
        8192,
        True,
        1,
    )
    expected = args[:11] + args[12:]
    rejected._sd_query_done = (expected, dflash_pad._query_buffers(ib, b), p.forward)
    prep = dflash_pad.wrap_prepare(lambda *a, **k: None)
    if route == "unprepared":
        prep(*args, unexpected=True)
    else:
        prep(*args)
    assert not hasattr(rejected, "_draft_output_recorded")
    if route == "stream":
        s._sd_side.ready_stream = object()
    if route == "different_batch":
        p.kept.input_batch = object()
    replay = sideprep._wrap_prepare_graph_replay(
        sidectx._wrap_prepare_graph_replay(
            lambda *a, **k: pytest.fail("unexpected eager replay")
        )
    )
    replay(s, b, 1, None, None, rejected, False)
    p.forward.wait_event.assert_called_once_with(s._sd_side.done)
    assert not hasattr(rejected, "_sd_prep_release")
    assert p.have_ready
    if route in ("reuse", "exception"):
        p.ready.record.assert_not_called()
        assert p.output_release == (event, p.stream, p.forward)
    else:
        p.ready.record.assert_called_once_with(p.forward)
        assert p.output_release is None
    if route == "exception":
        fail = sideprep._wrap_query_step(Mock(side_effect=RuntimeError("draft failed")))
        with pytest.raises(RuntimeError, match="draft failed"):
            fail(r)
        assert not p.have_ready and p.output_release is None
    if route == "reuse":
        # A request transition must drop this event before another prep.
        monkeypatch.setattr(sideprep, "_pure_decode", lambda *a: False)
        sideprep._wrap_execute_model(lambda *a: None)(r, None)
        assert not p.have_ready and p.output_release is None
        p.stream.wait_event.assert_not_called()

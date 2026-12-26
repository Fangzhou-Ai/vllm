# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The shared context stream must follow the same replay back to main."""

from contextlib import contextmanager
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import pytest
import torch


def test_shared_context_order(monkeypatch):
    from vllm.models.kimi_k3.amd.specialized_decode.levers import sidectx
    from vllm.v1.worker.gpu.spec_decode.dflash import speculator

    events = []
    main = object()
    prep = Mock()
    current = main

    @contextmanager
    def stream(s):
        nonlocal current
        previous, current = current, s
        try:
            yield
        finally:
            current = previous

    def record(name):
        return lambda *a, **k: events.append((name, current))

    side = Mock(stream=object(), ctx_pos=torch.zeros(8), ctx_slots=torch.zeros(1, 8))
    side.done.record.side_effect = record("done")
    src = torch.zeros(8, 1)
    spec = Mock(
        _sd_side=side,
        num_speculative_steps=7,
        num_query_per_req=7,
        max_num_reqs=1,
        dp_size=1,
        draft_kv_cache_group_ids=[0],
        block_tables=Mock(input_block_tables=[None], block_sizes=[1280]),
        attn_groups={0: []},
        _aux_staging=src.clone(),
        hidden_states=src.clone(),
        _layer_group_idx=None,
        _num_rejected=None,
    )
    spec._num_graph_context_tokens.return_value = 8
    spec.model.precompute_and_store_context_kv.side_effect = record("store")
    batch = NS(num_tokens=8, num_reqs=1, num_scheduled_tokens=[8])
    state = NS(
        input_batch=batch, aux_hidden_states=[src], num_spec_tokens_to_schedule=7
    )
    p = NS(
        stream=prep, kept=state, forward=main, active=False, rejoin=True, on_main=True
    )
    r = Mock(_sd_prep=p, speculator=spec, execute_model_state=state)

    monkeypatch.setattr(torch.cuda, "current_stream", lambda: current)
    monkeypatch.setattr(torch.cuda, "stream", stream)
    monkeypatch.setattr(sidectx, "_fc", lambda s, x: x)
    monkeypatch.setattr(speculator, "prepare_dflash_inputs", record("inputs"))
    monkeypatch.setenv("K31_SHARED_PREP_STREAM", "1")
    sidectx.launch(r)
    prep.wait_stream.assert_called_once_with(main)
    side.done.record.assert_called_once_with(prep)
    assert events == [("inputs", prep), ("store", prep), ("done", prep)]
    assert current is main and side.ready
    for obj, key, value in [
        (r, "_sd_prep", None),
        (p, "rejoin", False),
        (p, "active", True),
        (p, "on_main", False),
        (p, "kept", object()),
        (p, "stream", main),
        (p, "forward", object()),
        (state, "num_spec_tokens_to_schedule", 0),
        (spec, "dp_size", 2),
        (spec, "max_num_reqs", 2),
    ]:
        with patch.object(obj, key, value):
            assert sidectx._context_stream(r, side, main) is side.stream
    monkeypatch.delenv("K31_SHARED_PREP_STREAM")
    assert sidectx._context_stream(r, side, main) is side.stream


@pytest.fixture
def health_case(monkeypatch):
    from vllm.models.kimi_k3.amd.specialized_decode.levers import sidectx
    from vllm.models.kimi_k3.amd.specialized_decode.levers.runner import IDENTITY
    from vllm.models.kimi_k3.amd.specialized_decode.runtime import guards

    main = NS(device=torch.device("cpu"))
    side = Mock(device=main.device)
    state = NS(capturing=False, current=main, events=[], votes=[], remote=False)

    class Event:
        ready = False

        def record(self):
            assert state.current is main and not state.capturing
            state.events.append(self)

        def query(self):
            return self.ready

    def vote(votes, group):
        assert group == "tp"
        if state.remote:
            votes[7] = 1
        state.votes.append(votes.tolist())

    ops = NS(
        cuda=NS(
            current_stream=lambda: state.current,
            is_current_stream_capturing=lambda: state.capturing,
            Event=Event,
        ),
        distributed=NS(all_reduce=vote),
        int32=torch.int32,
        zeros=lambda n, dtype, **kw: torch.zeros(n, dtype=dtype),
    )
    monkeypatch.setattr(guards, "torch", ops)
    monkeypatch.setattr(sidectx, "torch", ops)
    monkeypatch.setenv("K31_HEALTH_EVENT", "1")
    monitor = guards.FailStop(torch.zeros(1, dtype=torch.int32), 0, 8, "tp")
    head = NS(
        model=object(),
        linear=NS(specialized_decode=NS(failstop=monitor)),
        desc="full",
        token=object(),
        context=object(),
        target_graph=object(),
    )
    manager = NS(_sd_target_head=head, graphs={head.desc: head.target_graph})
    runner = NS(
        _sd_prep=NS(stream=side),
        model=head.model,
        model_state=NS(language_model=head.linear),
        max_num_reqs=1,
        batch_sharder=None,
        speculative_config=NS(use_dspark=lambda: True),
        cudagraph_manager=manager,
    )
    ib = NS(
        num_tokens=8,
        num_tokens_after_padding=8,
        num_draft_tokens=7,
        num_reqs=1,
        num_reqs_after_padding=1,
        has_prefill=False,
        has_structured_output_reqs=False,
        _sd_head_token=head.token,
    )
    setattr(ib, IDENTITY, True)
    state.wait = lambda: sidectx._wait_for_target(runner, ib, main, side)
    return state, monitor, runner, ib, main, side


def test_health_fence_lifetime(health_case):
    state, monitor, runner, _, main, side = health_case
    monitor.before_step()
    state.wait()
    first = monitor.copied
    assert first is not None and state.events == [first]
    side.wait_event.assert_called_once_with(first)
    # A pending host copy cannot authorize the next forward's context.
    monitor.after_step()
    monitor.before_step()
    state.wait()
    side.wait_stream.assert_called_once_with(main)
    first.ready = True
    monitor.after_step()
    assert len(state.events) == 2 and monitor.copied is not first
    # A skipped sampling call leaves the copy alive but cannot suppress
    # the next forward's sample, even if it completed immediately.
    monitor.copied.ready = True
    monitor.before_step()
    state.wait()
    skipped = monitor.copied
    skipped.ready = True
    state.wait()
    assert len(state.events) == 3 and side.wait_stream.call_count == 2
    monitor.before_step()
    state.wait()
    assert monitor.copied is not skipped
    monitor.copied.ready = True
    monitor.after_step()
    assert len(state.events) == 4 and monitor.steps == 3
    assert not state.votes


@pytest.mark.parametrize("fault_rank", [0, 7])
def test_health_vote_unchanged(health_case, fault_rank):
    state, monitor, _, _, _, _ = health_case
    state.remote = fault_rank == 7
    for i in range(monitor.CHECK_EVERY):
        monitor.before_step()
        # Pending and already complete copies may alternate independently
        # across ranks. Every rank must vote on the same step.
        if monitor.copied is not None:
            monitor.copied.ready = i % 3 != 1
        monitor.failed[0] = int(i == 0 and fault_rank == 0)
        state.wait()
        assert not state.votes
        if i + 1 < monitor.CHECK_EVERY:
            monitor.after_step()
        else:
            with pytest.raises(RuntimeError, match=rf"ranks \[{fault_rank}\]"):
                monitor.after_step()
    assert len(state.votes) == 1 and state.votes[0][fault_rank] == 1


def test_health_fence_fallback(health_case, monkeypatch):
    state, monitor, runner, ib, main, side = health_case
    manager = runner.cudagraph_manager
    head = manager._sd_target_head
    for obj, key, value in (
        (ib, "_sd_head_token", object()),
        (ib, "has_prefill", True),
        (ib, "has_structured_output_reqs", True),
        (ib, "num_draft_tokens", 6),
        (ib, "num_tokens_after_padding", 16),
        (runner, "model", object()),
        (runner.model_state, "language_model", object()),
        (manager, "graphs", {}),
        (head, "context", None),
        (head.linear, "specialized_decode", None),
        (runner, "_sd_prep", None),
        (runner, "batch_sharder", object()),
        (monitor, "world", 4),
        (state, "current", side),
        (state, "capturing", True),
    ):
        with patch.object(obj, key, value):
            state.wait()
            side.wait_stream.assert_called_once_with(main)
            side.reset_mock()
    monkeypatch.delenv("K31_HEALTH_EVENT")
    state.wait()
    side.wait_stream.assert_called_once_with(main)
    assert not state.events and not state.votes
    state.capturing = True
    monitor.after_step()
    assert monitor.steps == 0 and monitor.copied is None

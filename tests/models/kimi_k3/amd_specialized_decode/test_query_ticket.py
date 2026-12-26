# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GPU-free checks of the two-sided C1 context handoff."""

from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

from tests.models.kimi_k3.amd_specialized_decode.test_query_event import _setup
from vllm.models.kimi_k3.amd.specialized_decode.levers import (
    query_ticket as qt,
)
from vllm.models.kimi_k3.amd.specialized_decode.levers import sidectx


def _case(monkeypatch):
    r, p, s, b = _setup(monkeypatch)
    for key in ("K31_QUERY_TICKET", "K31_QUERY_EVENT", "K31_DRAFT_FP8_CTX"):
        monkeypatch.setenv(key, "1")
    side = s._sd_side
    side.stream, side.done = object(), Mock()
    side.ready = False
    b._sd_head_token = object()
    b.has_prefill = b.has_structured_output_reqs = False
    b.num_draft_tokens = 7
    t = sidectx.torch
    t.int32, t.bfloat16 = "i32", "bf16"
    t.cuda.get_device_properties = lambda device: NS(gcnArchName="gfx950:xnack-")
    t.zeros = Mock(return_value=Mock(device=p.forward.device))
    monkeypatch.setattr(qt, "torch", t)
    return r, p, s, side, b, t


def _pending(monkeypatch):
    r, p, s, side, b, torch = _case(monkeypatch)
    t = qt.offer(r, side, b, p.forward, p.stream)
    assert t.generation == 1
    torch.zeros.assert_called_once_with((8, 64), dtype="i32", device=p.forward.device)
    t.box.words.record_stream.assert_called_once_with(p.stream)
    p.stream.wait_stream.assert_called_once_with(p.forward)
    pos = NS(_sd_ctx_offer=t)
    kv = NS(shape=(8, 5, 2, 2, 64), dtype="bf16", device=p.forward.device)
    assert qt.producer(pos, kv, []) is None
    torch.cuda.current_stream = lambda: p.stream
    assert qt.producer(pos, kv, None) is None
    assert qt.producer(NS(), kv, []) is None
    assert qt.producer(pos, kv, []) is t
    kv.shape = (7, 5, 2, 2, 64)
    assert qt.producer(pos, kv, []) is None
    torch.cuda.current_stream = lambda: p.forward
    side.ready = True
    side.pending = t
    assert qt.claim(r, b, 138, 65) is None
    t.released = True
    assert qt.claim(r, b, 72, 65) is None
    assert qt.claim(r, object(), 138, 65) is None
    assert qt.claim(r, b, 138, 65) is t
    assert qt.claim(r, b, 138, 65) is None
    return r, p, s, side, b, torch, t


def test_offer(monkeypatch):
    r, p, s, side, b, torch = _case(monkeypatch)

    def offer():
        return qt.offer(r, side, b, p.forward, p.stream)

    for key in ("K31_QUERY_TICKET", "K31_QUERY_EVENT", "K31_DRAFT_FP8_CTX"):
        monkeypatch.delenv(key)
        assert offer() is None
        monkeypatch.setenv(key, "1")
    for o, name, bad in (
        (b, "has_prefill", True),
        (b, "has_structured_output_reqs", True),
        (b, "num_draft_tokens", 6),
        (b, "_sd_head_token", None),
        (p, "rejoin", False),
        (p, "active", True),
        (r.parallel_config, "tensor_parallel_size", 4),
        (torch.cuda, "is_current_stream_capturing", lambda: True),
        (torch.cuda, "get_device_properties", lambda device: NS(gcnArchName="gfx942")),
    ):
        with monkeypatch.context() as m:
            m.setattr(o, name, bad)
            assert offer() is None, name
    torch.zeros.assert_not_called()
    t = offer()
    assert offer().generation == 2
    assert t.generation == 1
    t.box.generation = 0x7FFFFFFF
    assert offer() is None
    torch.zeros.assert_called_once()


@pytest.mark.parametrize(
    "path",
    ("reuse", "early", "late", "rejected", "batch", "capture", "stream", "aborted"),
)
def test_replay(monkeypatch, path):
    r, p, s, side, b, torch, t = _pending(monkeypatch)
    event = object()
    rejected = NS(_sd_ctx_acquired=t, _sd_query_release=event)
    if path == "early":
        side.pending = None
        side.done.record(p.stream)
    if path == "late":
        del rejected._sd_query_release
    if path == "rejected":
        rejected._sd_ctx_acquired = object()
    if path == "batch":
        t.batch = object()
    if path == "capture":
        torch.cuda.is_current_stream_capturing = lambda: True
    if path == "stream":
        side.ready_stream = object()
    if path == "aborted":
        sidectx._wrap_execute_model(lambda *a, **kw: None)(r, dummy_run=True)
    else:
        replay = sidectx._wrap_prepare_graph_replay(
            lambda *a, **k: pytest.fail("unexpected stock replay")
        )
        replay(s, b, 1, None, None, rejected, False)
    if path == "reuse":
        assert rejected._sd_prep_release == (event, p.stream)
        assert not hasattr(rejected, "_sd_ctx_acquired")
        side.done.record.assert_not_called()
        p.forward.wait_event.assert_not_called()
    else:
        side.done.record.assert_called_once_with(p.stream)
        p.forward.wait_event.assert_called_once_with(side.done)
    assert not side.ready and side.pending is None
    assert qt.claim(r, b, 138, 65) is None

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check local DSpark FC capture, replay identity and cleanup on CPU."""

from contextlib import contextmanager
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import torch

from vllm.models.kimi_k3.amd.specialized_decode.levers import (
    context_fc,
    runner,
    target_head,
)


def test_context_projection():
    events = []
    hidden = torch.empty(8, 7168, dtype=torch.bfloat16)
    aux = [hidden.clone() for _ in range(5)]
    local = torch.empty(8, 896, dtype=torch.bfloat16)
    logits = torch.empty(8, 163840, dtype=torch.bfloat16)
    weight = torch.empty(1, dtype=torch.bfloat16)
    graph, desc = object(), object()
    manager = NS(hidden_states=hidden, graphs={desc: graph})

    def project(module, x):
        assert x.shape == (8, 35840) and module is fc
        events.append("local")
        return local

    def head(x):
        assert x is hidden
        events.append("head")
        return logits

    fc = NS(quant_method=NS(apply=project), weight=weight)
    manager._sd_context_fc = fc
    linear = NS(_project_target_logits=head)
    hooks = []

    @contextmanager
    def add_hook(fn):
        hooks.append(fn)
        try:
            yield
        finally:
            hooks.pop()

    model = NS(register_forward_hook=add_hook)
    with target_head._append(manager, model, linear, desc):
        for active in (False, True):
            with patch.object(
                torch.cuda, "is_current_stream_capturing", return_value=active
            ):
                hooks[0](model, (), (hidden, aux))
    assert not hooks and events == ["local", "head"] * 2
    captured = manager._sd_target_head
    assert captured.logits is logits and captured.context.local is local
    ib = NS(_sd_head_token=captured.token)
    state = NS(input_batch=ib, aux_hidden_states=aux)
    inner = NS(fc=fc)
    spec = NS(model=NS(model=inner))
    r = NS(model=model, speculator=spec, cudagraph_manager=manager)
    side = NS(ag=NS(gather_last=Mock(return_value=hidden)))

    def consume():
        return context_fc.consume(r, state, side)

    assert consume() is hidden
    for obj, key, value in [
        (ib, "_sd_head_token", object()),
        (manager, "graphs", {desc: object()}),
        (r, "model", object()),
        (inner, "fc", object()),
        (fc, "weight", weight.clone()),
        (state, "aux_hidden_states", list(reversed(aux))),
        (state, "aux_hidden_states", aux[:-1]),
        (state, "aux_hidden_states", [aux[0].clone(), *aux[1:]]),
    ]:
        with patch.object(obj, key, value):
            assert consume() is None
    assert context_fc.project(fc, (hidden, aux[:-1])) is None
    assert context_fc.project(fc, (hidden, [hidden[:7], *aux[1:]])) is None
    runner._wrap_release_graphs(lambda m: m.graphs.clear())(manager)
    assert consume() is None and manager._sd_target_head is None
    side.ag.gather_last.assert_called_once_with(local)


def test_capture_scope(monkeypatch):
    manager = NS(_sd_context_fc=None)
    r = NS(cudagraph_manager=manager, speculator=object())
    marker = object()
    monkeypatch.setattr(runner, "is_active", lambda: True)
    monkeypatch.setattr(context_fc, "projection", lambda s: marker)
    monkeypatch.setenv("K31_CONTEXT_FC", "1")

    @runner._wrap_capture_model
    def capture(self, *, profile_only=False, error=False):
        if error:
            raise RuntimeError("capture failed")
        return self.cudagraph_manager._sd_context_fc

    assert capture(r) is marker and manager._sd_context_fc is None
    assert capture(r, profile_only=True) is None
    try:
        capture(r, error=True)
    except RuntimeError as exc:
        assert str(exc) == "capture failed"
    else:
        raise AssertionError("capture exception was swallowed")
    assert manager._sd_context_fc is None
    monkeypatch.delenv("K31_CONTEXT_FC")
    assert capture(r) is None

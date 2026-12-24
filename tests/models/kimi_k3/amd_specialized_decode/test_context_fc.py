# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check DSpark FC capture, replay identity and auxiliary packing."""

from contextlib import contextmanager
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import pytest
import torch

from vllm.models.kimi_k3.amd.specialized_decode.levers import (
    context_cat,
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


def test_context_cat_layout():
    """Reject noncanonical layouts and even partially overlapping snapshots."""

    def make(*shape):
        return torch.empty(*shape, dtype=torch.bfloat16)

    prefix, delta, out = (make(8, 7168) for _ in range(3))
    norm, qk = make(7168), make(7168)
    bank = make(8, 8, 7168)
    pool = make(6, 8, 7168)
    aux = list(pool[:5].unbind())

    def valid(rows):
        return context_cat._layout(prefix, delta, bank, norm, qk, out, rows)

    assert valid(aux)
    overlap = pool.view(-1)[8 : 8 + 8 * 7168].view_as(prefix)
    for first in (
        delta,
        prefix,
        out,
        overlap,
        aux[-1],
        aux[0].float(),
        bank[:, 0],
        prefix[:7],
    ):
        assert not valid([first, *aux[1:]])
    assert not valid(aux[:-1])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="C1 graph replay")
@torch.inference_mode()
def test_context_cat_replay(monkeypatch):
    """Preserve prefix and hidden bits and all five FC inputs through replay."""
    from vllm.models.kimi_k3.amd.ops.attn_res import attn_res

    monkeypatch.setenv("VLLM_K3_ATTN_RES_REGTILE", "1")
    monkeypatch.setenv("K31_CONTEXT_CAT", "1")
    rng = torch.Generator(device="cuda").manual_seed(138)

    def rand(*shape):
        return torch.randn(*shape, dtype=torch.bfloat16, device="cuda", generator=rng)

    init = rand(8, 7168)
    prefix = init.clone()
    delta, out = rand(8, 7168), torch.empty_like(prefix)
    bank = rand(8, 8, 7168)
    norm, qk = rand(7168), rand(7168) * 0.02
    aux = [rand(8, 7168) for _ in range(5)]
    model = torch.nn.Identity()
    fc = torch.nn.Linear(35840, 896, bias=False, dtype=torch.bfloat16, device="cuda")

    def launch():
        return context_cat.finish(prefix, delta, bank, norm, qk, out, aux, 8, 1e-5)

    assert launch() is None
    # Initialize the linear backend before capture.
    fc(torch.cat(aux, dim=-1))
    with context_cat.capture(fc, model, model):
        got = launch()
        assert got is out
        assert context_cat.take(fc, out, aux[::-1]) is None
        assert context_cat.take(fc, out, aux) is None
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            got = launch()
            assert got is out
            packed = context_cat.take(fc, out, aux)
            assert packed is not None
            actual = fc(packed)
    assert launch() is None
    for _ in range(5):
        init.normal_(generator=rng)
        prefix.copy_(init)
        bank.normal_(generator=rng)
        for x in aux:
            x.normal_(generator=rng)
        expected = attn_res(init, delta, bank, norm, qk, None, 8, -1, 1e-5, 0.0)
        assert isinstance(expected, torch.Tensor)
        joined = torch.cat(aux, dim=-1)
        want = fc(joined)
        graph.replay()
        for left, right in (
            (prefix, init),
            (out, expected),
            (packed, joined),
            (actual, want),
        ):
            assert torch.equal(left.view(torch.int16), right.view(torch.int16))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="C1 graph replay")
@torch.inference_mode()
def test_context_middle_snapshot_replay():
    """Pack four finished snapshots plus the ordinary rounded fifth add."""
    from vllm.models.kimi_k3.amd.specialized_decode.levers import context_middle

    rng = torch.Generator(device="cuda").manual_seed(852)
    inputs = torch.randn(6, 8, 7168, device="cuda", dtype=torch.bfloat16, generator=rng)
    aux = list(inputs[:4].unbind())
    prefix, delta = inputs[4], inputs[5]
    fifth = torch.empty_like(prefix)
    packed = torch.empty((8, 35840), device="cuda", dtype=inputs.dtype)

    def pack():
        context_middle._snapshot_pack[(80,)](
            *aux, prefix, delta, fifth, packed, num_warps=8, num_stages=2
        )

    pack()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        pack()
    for _ in range(5):
        inputs.normal_(generator=rng)
        unchanged = inputs.clone()
        want = prefix + delta
        fifth.fill_(float("nan"))
        packed.fill_(float("nan"))
        graph.replay()
        for x, y in (
            (inputs, unchanged),
            (fifth, want),
            (packed, torch.cat([*aux, want], dim=-1)),
        ):
            assert torch.equal(x.view(torch.int16), y.view(torch.int16))

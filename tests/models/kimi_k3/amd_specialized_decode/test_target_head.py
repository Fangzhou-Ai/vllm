# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Target private graph selection and replay ordering."""

from types import SimpleNamespace

import pytest
import torch

from vllm.models.kimi_k3.amd.specialized_decode.levers import runner, target_head


def test_target_head_order():
    calls = []
    model, desc, logits = object(), object(), object()
    linear = SimpleNamespace(
        after_specialized_decode_step=lambda: calls.append("after_step")
    )
    x = torch.empty((9, 7168), dtype=torch.bfloat16)
    head = target_head.TargetHead(model, linear, desc, x[:8], logits, object())
    assert head.run(model, x[:8]) is logits
    assert calls == ["after_step"]
    for inp in (x[1:], x, x[:8].float(), x[:8].clone()):
        with pytest.raises(RuntimeError, match="persistent input"):
            head.run(model, inp)
    with pytest.raises(RuntimeError, match="persistent input"):
        head.run(object(), x[:8])
    assert calls == ["after_step"]


def test_target_head_selection():
    desc = object()
    head = SimpleNamespace(desc=desc, token=object(), target_graph=object())
    manager = SimpleNamespace(_sd_target_head=head, graphs={desc: head.target_graph})
    batch = SimpleNamespace(
        num_tokens=8, num_reqs=1, num_draft_tokens=7, logits_indices=torch.arange(8)
    )
    batch._sd_head_token = target_head.select(manager, batch, desc)
    assert batch._sd_head_token is head.token
    assert target_head.for_batch(manager, batch) is head
    assert target_head.select(None, batch, desc) is None
    assert target_head.select(manager, batch, object()) is None
    for name, value in (
        ("num_tokens", 7),
        ("num_reqs", 2),
        ("num_draft_tokens", 6),
        ("logits_indices", torch.arange(7)),
    ):
        bad = SimpleNamespace(**{**vars(batch), name: value})
        assert target_head.select(manager, bad, desc) is None
    manager.graphs[desc] = object()
    assert target_head.select(manager, batch, desc) is None
    assert target_head.for_batch(manager, batch) is None
    manager.graphs[desc] = head.target_graph

    @runner._wrap_release_graphs
    def release(self):
        assert self._sd_target_head is None
        self.graphs.clear()

    release(manager)
    assert target_head.for_batch(manager, batch) is None
    manager.graphs[desc] = head.target_graph
    manager._sd_target_head = SimpleNamespace(
        desc=desc, token=object(), target_graph=head.target_graph
    )
    assert target_head.for_batch(manager, batch) is None
    batch._sd_head_token = target_head.select(manager, batch, desc)
    assert target_head.for_batch(manager, batch) is manager._sd_target_head


@pytest.mark.parametrize(
    "case",
    ["full", "eager", "piecewise", "grammar", "changed", "released", "nonidentity"],
)
def test_target_head_runner(monkeypatch, case):
    import numpy as np
    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.worker.gpu import structured_outputs
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

    calls = []
    full = BatchExecutionDescriptor(
        cg_mode=CUDAGraphMode.FULL,
        num_tokens=8,
        num_reqs=1,
        uniform_token_count=8,
    )
    desc = full
    if case in ("eager", "piecewise"):
        mode = CUDAGraphMode.NONE if case == "eager" else CUDAGraphMode.PIECEWISE
        desc = BatchExecutionDescriptor(cg_mode=mode, num_tokens=8, num_reqs=1)
    hidden = torch.empty(8, 7168, dtype=torch.bfloat16)
    eager = torch.zeros(8, 16)
    captured = torch.ones_like(eager)

    def project(x):
        calls.append("stock")
        return eager

    model = SimpleNamespace(compute_logits=project)
    linear = SimpleNamespace(
        after_specialized_decode_step=lambda: calls.append("after_step")
    )
    head = target_head.TargetHead(model, linear, full, hidden, captured, object())
    manager = SimpleNamespace(_sd_target_head=head, graphs={full: head.target_graph})

    def reject(logits, *args):
        assert logits is (captured if case == "full" else eager)
        calls.append("reject")
        return SimpleNamespace(num_sampled=3, num_rejected=5)

    batch = SimpleNamespace(
        num_tokens=8,
        num_reqs=1,
        num_draft_tokens=7,
        num_draft_tokens_per_req=np.array([7]),
        cu_num_logits_np=np.array([0, 8]),
        query_start_loc_np=np.array([0, 9 if case == "nonidentity" else 8]),
        logits_indices=torch.arange(8),
    )
    owner = SimpleNamespace(
        model=model,
        cudagraph_manager=manager,
        adaptive_verification=None,
        pcp_manager=None,
        batch_sharder=None,
        rejection_sampler=reject,
        speculator=SimpleNamespace(draft_logits=None),
    )
    monkeypatch.setattr(runner, "preparation_on", lambda *a: True)
    prepare = runner._wrap_prepare_inputs(lambda *args: batch)
    sample = runner._wrap_sample(lambda *args: calls.append("stock_sample"))
    assert prepare(owner, None, None, desc, 0) is batch
    grammar = None
    if case == "changed":
        manager.graphs[full] = object()
    elif case == "released":
        runner._wrap_release_graphs(lambda obj: obj.graphs.clear())(manager)
    elif case == "grammar":
        grammar = SimpleNamespace(
            structured_output_request_ids=[],
            grammar_bitmask=None,
            num_acceptable_drafts=7,
        )
        owner.structured_outputs_worker = SimpleNamespace(
            apply_grammar_bitmask=lambda *a: calls.append("grammar")
        )
        monkeypatch.setattr(
            structured_outputs, "grammar_invalid_drafts", lambda *a: None
        )
    out = sample(owner, hidden, batch, grammar)
    if case == "nonidentity":
        assert calls == ["stock_sample"]
        return
    assert out[1:] == (3, 5)
    if case == "full":
        assert calls == ["after_step", "reject"]
    elif case == "grammar":
        assert calls == ["stock", "grammar", "reject"]
    else:
        assert calls == ["stock", "reject"]


def test_target_head_hook(monkeypatch):
    model = torch.nn.Identity()
    hidden = torch.ones((8, 7168), dtype=torch.bfloat16)
    logits = torch.empty((8, 163840), dtype=torch.bfloat16)
    calls = []

    def project(x):
        assert x is hidden
        calls.append(1)
        return logits

    linear = SimpleNamespace(_project_target_logits=project)
    desc = object()
    manager = SimpleNamespace(graphs={desc: object()}, hidden_states=hidden)
    data = (hidden, [hidden])
    capture = False
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capture)
    with target_head._append(manager, model, linear, desc):
        assert model(data) is data
        capture = True
        assert model(data) is data
    assert manager._sd_target_head.logits is logits
    assert model(data) is data
    assert len(calls) == 2
    with (
        pytest.raises(RuntimeError, match="capture failed"),
        target_head._append(manager, model, linear, desc),
    ):
        raise RuntimeError("capture failed")
    assert model(data) is data
    assert len(calls) == 2

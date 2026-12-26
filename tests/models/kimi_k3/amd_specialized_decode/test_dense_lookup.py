# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm.models.kimi_k3.amd.specialized_decode.runtime import dense_lookup, embedding
from vllm.models.kimi_k3.amd.specialized_decode.runtime.decode import Step
from vllm.models.kimi_k3.amd.specialized_decode.runtime.layers import WholeLayer
from vllm.models.kimi_k3.amd.specialized_decode.runtime.runs import DenseEntry


def test_lookup_owned_by_step(monkeypatch):
    key = object()
    first = WholeLayer(
        SimpleNamespace(layer_idx=0), SimpleNamespace(first_layer=0, epoch=1), 8
    )
    emb, norm, weight = [torch.ones(1) for _ in range(3)]
    first.layer.input_layernorm = SimpleNamespace(weight=norm)
    first.dense_tail = (None, {})
    first.paired_dense = (None, None, SimpleNamespace(data=weight))
    head = SimpleNamespace(dense_exit=key, takes_dense=Mock(return_value=True))
    first.dense_head = head
    sources = tuple(map(dense_lookup._identity, (emb, norm, weight)))
    first.dense_lookup = dense_lookup.DenseLookup(torch.ones(1), sources, key)
    model = SimpleNamespace(layers=[first.layer], start_layer=0, embed_tokens=object())
    step = Step(8, {}, {0: first})
    ids = torch.arange(8, dtype=torch.int32)
    pair = (object(), object())
    fused = Mock(return_value=pair)
    monkeypatch.setenv("K31_EMBED_EPOCH", "1")
    monkeypatch.setattr(dense_lookup, "embed_panel", fused)
    monkeypatch.setattr(dense_lookup, "target_table", Mock(return_value=emb))
    monkeypatch.setattr(embedding, "try_embed", Mock(return_value="ordinary"))

    hidden, local = step.embed(model, ids)
    assert local.epoch_started and local.dense_panel is pair and hidden is pair[0]
    assert not step.epoch_started and step.dense_panel is None
    head.takes_dense.return_value = False
    assert step.embed(model, ids)[0] == "ordinary"
    head.takes_dense.return_value = True
    head.dense_exit = object()
    assert step.embed(model, ids)[0] == "ordinary"
    head.dense_exit = key
    first.layer.input_layernorm.weight = norm.clone()
    assert step.embed(model, ids)[0] == "ordinary"
    first.layer.input_layernorm.weight = norm
    norm.add_(1)
    hidden, other = step.embed(model, ids)
    assert hidden == "ordinary" and other.epoch_started and other.dense_panel is None
    fused.assert_called_once()


@pytest.mark.parametrize(
    "ready,ok,vote",
    [
        (False, True, True),
        (True, False, False),
        (True, True, False),
        (True, True, True),
    ],
)
def test_collective_admission(monkeypatch, ready, ok, vote):
    first = SimpleNamespace(
        dense_head=object(), paired_dense=object(), dense_lookup=None
    )
    votes = Mock(side_effect=[ready, vote])
    lookup = object()
    prepare = Mock(return_value=lookup, side_effect=None if ok else MemoryError())
    monkeypatch.setattr(dense_lookup, "tp_agree", votes)
    monkeypatch.setattr(dense_lookup, "_prepare", prepare)
    dense_lookup.configure_lookup(first, object(), None)
    assert votes.call_count == 1 + ready and prepare.call_count == ready
    assert first.dense_lookup is (lookup if ready and ok and vote else None)


def test_materialized_pair_uses_weight(monkeypatch):
    from vllm.models.kimi_k3.amd.specialized_decode.mono import dense_pair

    weight, out, panel = object(), object(), object()
    entry = DenseEntry(None, dict(w_in=weight, tail_out=out), panel)
    launch = Mock()
    monkeypatch.setattr(dense_pair, "launch", launch)
    assert entry.materialize() is out
    launch.assert_called_once_with(w_in=weight, tail_out=out)


@pytest.mark.skipif(
    not torch.cuda.is_available() or not torch.version.hip, reason="ROCm"
)
def test_panel_replay():
    table = torch.randn((17, 7168), dtype=torch.bfloat16, device="cuda")
    projection = torch.randn((17, 6288), dtype=torch.bfloat16, device="cuda")
    ids = torch.arange(8, dtype=torch.int32, device="cuda")
    epoch = torch.zeros((1,), dtype=torch.int32, device="cuda")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        embedding.embed_panel(ids, table, epoch, projection)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            hidden, panel = embedding.embed_panel(ids, table, epoch, projection)
        epoch.zero_()
        for i, token in enumerate((0, 16, 7), 1):
            ids.fill_(token)
            hidden.fill_(float("nan"))
            panel.fill_(float("nan"))
            graph.replay()
            assert torch.equal(hidden, table.index_select(0, ids))
            assert torch.equal(panel, projection.index_select(0, ids))
            assert epoch.item() == i
    stream.synchronize()

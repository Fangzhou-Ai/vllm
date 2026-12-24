# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm.models.kimi_k3.amd.specialized_decode.runtime import embedding
from vllm.models.kimi_k3.amd.specialized_decode.runtime.decode import Step
from vllm.models.kimi_k3.amd.specialized_decode.runtime.layers import WholeLayer


def test_target_epoch_ownership(monkeypatch):
    layer = object()
    runner = SimpleNamespace(first_layer=0)
    head = WholeLayer(SimpleNamespace(layer_idx=0), runner, 8)
    head.dense_tail = (layer, {})
    model = SimpleNamespace(
        layers=[head.layer],
        start_layer=0,
        embed_tokens=object(),
        embed_input_ids=Mock(return_value="normal"),
    )
    step = Step(8, {}, {0: head})
    ids = torch.arange(8, dtype=torch.int32)
    helper = Mock(return_value="fused")
    monkeypatch.setattr(embedding, "try_embed", helper)
    monkeypatch.delenv("K31_EMBED_EPOCH", raising=False)
    assert step.embed(model, ids) == ("normal", step)
    monkeypatch.setenv("K31_EMBED_EPOCH", "1")
    for alt in (step._replace(width=16), step._replace(kernels={})):
        assert alt.embed(model, ids) == ("normal", alt)
    helper.assert_not_called()
    result, local = step.embed(model, ids)
    assert result == "fused" and local.epoch_started and not step.epoch_started
    assert local.embed(model, ids) == ("normal", local)
    helper.assert_called_once_with(ids, model.embed_tokens, runner)
    helper.return_value = None
    assert step.embed(model, ids) == ("normal", step)


@pytest.mark.skipif(
    not torch.cuda.is_available() or not torch.version.hip, reason="ROCm"
)
def test_embed_begin_replay():
    table = torch.randn((256, 7168), device="cuda", dtype=torch.bfloat16)
    ids = torch.arange(8, device="cuda", dtype=torch.int32)
    epoch = torch.zeros((1,), device="cuda", dtype=torch.int32)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        embedding.embed_begin(ids, table, epoch)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            out = embedding.embed_begin(ids, table, epoch)
        epoch.fill_(2**31 - 2)
        for i in range(4):
            ids.mul_(7).add_(i).remainder_(256)
            graph.replay()
            assert torch.equal(out, torch.nn.functional.embedding(ids, table))
            assert epoch.item() == (2**31 - 1 + i + 2**31) % (2**32) - 2**31
    stream.synchronize()

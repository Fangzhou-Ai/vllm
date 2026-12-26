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


def test_clear_early_lse_after_skipped_epoch():
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.runner import MonoRunner

    buf = torch.full((3328 + 2,), -1, dtype=torch.int32)
    runner = SimpleNamespace(
        epoch=torch.zeros(1, dtype=torch.int32),
        early_lse_words=buf[1:-1],
        akr_k1=None,
        akr_k2=None,
    )
    for first in (39, 87):
        # This entry missed an entire generation wrap. The old tag is
        # indistinguishable from the new one before the forward starts.
        runner.epoch.fill_((1 << 22) - 1)
        buf[1:-1].fill_(129 + first)
        MonoRunner.step_begin(runner)
        assert runner.epoch.item() == 1 << 22
        assert buf[0] == buf[-1] == -1
        assert not buf[1:-1].count_nonzero()


@pytest.mark.skipif(
    not torch.cuda.is_available() or not torch.version.hip, reason="ROCm"
)
@pytest.mark.parametrize("panel", [False, True])
def test_embedding_clears_early_lse(panel):
    table = torch.randn((16, 7168), device="cuda", dtype=torch.bfloat16)
    projection = table[:, :6288].contiguous()
    ids = torch.arange(8, device="cuda", dtype=torch.int32)
    epoch = torch.zeros((1,), device="cuda", dtype=torch.int32)
    buf = torch.full((3328 + 128,), -1, dtype=torch.int32, device="cuda")
    tail = buf[64:-64]

    def call():
        if panel:
            return embedding.embed_panel(ids, table, epoch, projection, tail)[0]
        return embedding.embed_begin(ids, table, epoch, tail)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        call()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            out = call()
        for slot in (39, 87):
            tail.fill_(129 + slot)
            epoch.fill_((1 << 22) - 1)
            graph.replay()
            assert torch.equal(out, table[:8]) and epoch.item() == 1 << 22
            assert not tail.count_nonzero()
            assert (buf[:64] == -1).all() and (buf[-64:] == -1).all()
    stream.synchronize()

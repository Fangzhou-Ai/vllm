# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Admission and handoff for TP8 rank-local DSA rows."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch


def test_k2_pull_admission():
    from vllm.models.kimi_k3.amd.specialized_decode.mono.attention import dsa_attn
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.dsa import DsaM1Layer
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.pull import supports

    runner = SimpleNamespace(world=8, dcp=1, num_spec=7)
    layer = DsaM1Layer.__new__(DsaM1Layer)
    layer.key = dsa_attn.DsaAttnBuild(standalone=False, fold=True, ibatch=3)
    layer.width = layer.q = 8
    layer.pre = layer.idx = True
    layer.front = None
    layer.chunks = [(0, 8, 3)]
    buf = torch.empty((8, 2048), dtype=torch.int32)
    impl = SimpleNamespace(topk_indices_buffer=buf)
    layer.wrapper = SimpleNamespace(
        skip_topk=False,
        indexer=SimpleNamespace(topk_indices_buffer=buf),
        mla_attn=SimpleNamespace(impl=impl),
    )
    assert supports(layer, runner)
    for field, value in [("world", 4), ("dcp", 8), ("num_spec", 3)]:
        changed = SimpleNamespace(**(vars(runner) | {field: value}))
        assert not supports(layer, changed)
    layer.wrapper.skip_topk = True
    assert not supports(layer, runner)
    layer.wrapper.skip_topk = False
    default = layer.key
    for changes in (
        dict(standalone=True),
        dict(fold=False),
        dict(has_invalid=True),
        dict(part_fp32=True),
        dict(splits=32, chunk=64),
        dict(ibatch=1),
    ):
        layer.key = replace(default, **changes)
        assert not supports(layer, runner)


def test_k2_pull_binds_exactly_one_row(monkeypatch):
    from vllm.models.kimi_k3.amd.specialized_decode.runtime import pull

    stream = SimpleNamespace(cuda_stream=11)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: stream)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    state = SimpleNamespace(
        rank=4,
        local=123,
        words=torch.zeros(17, dtype=torch.int32),
        workspace=torch.empty(98560, dtype=torch.uint8),
        publish=Mock(return_value=0),
        fused=False,
    )
    group = SimpleNamespace(world_size=8, rank_in_group=4)
    scores = torch.empty(1, 1049600, dtype=torch.float32)
    ends = torch.tensor([17], dtype=torch.int32)
    dest = torch.empty(8, 2048, dtype=torch.int32)
    args = (group, scores, ends, dest, 1048576)
    assert not pull.try_publish(*args)
    with pull.capture(state, dest) as call:
        assert not pull.try_publish(group, scores, ends, dest, 1048575)
        assert not pull.try_publish(group, scores[:, :65536], ends, dest, 1048576)
        assert not pull.try_publish(group, scores, ends, dest.clone(), 1048576)
        assert not call.published
        assert pull.try_publish(*args) and call.published
        with pytest.raises(RuntimeError):
            pull.try_publish(*args)
    assert not pull.try_publish(*args)
    state.publish.assert_called_once_with(
        scores.data_ptr(),
        ends.data_ptr(),
        state.local,
        state.words.data_ptr() + 64,
        state.workspace.data_ptr(),
        stream.cuda_stream,
    )
    # An inline decision must leave the original tensors alive for the
    # descriptor. If the join falls through, publish exactly once instead.
    state.fused = True
    state.workspace = torch.zeros(295168, dtype=torch.uint8)
    for inline in (True, False):
        state.publish.reset_mock()
        with pull.capture(state, dest) as call:
            call.defer = True
            assert pull.try_publish(*args) and not call.published
            assert call.pending is not None and call.pending[0] is scores
            with pytest.raises(RuntimeError):
                pull.try_publish(*args)
        feed = {"pull_metadata": state.words}
        stream.cuda_stream += 1
        with pytest.raises(RuntimeError, match="changed before K2"):
            call.finish(feed, inline)
        stream.cuda_stream -= 1
        call.finish(feed, inline)
        assert call.pending is None and call.published != inline
        if inline:
            x, end, scratch, addr = feed["inline_pair4"]
            assert x is scores and end is ends and scratch is state.workspace
            assert addr == state.local and not state.publish.called
        else:
            assert "inline_pair4" not in feed and state.publish.call_count == 1
        with pytest.raises(RuntimeError, match="changed before K2"):
            call.finish(feed, inline)

    state.publish.return_value = 1
    with pytest.raises(RuntimeError, match="HIP error"), pull.capture(state, dest):
        pull.try_publish(*args)
    assert not pull.try_publish(*args)


def test_fused_pair4_abi(monkeypatch):
    from vllm.models.kimi_k3.amd.specialized_decode.runtime import pull

    lib = SimpleNamespace()
    monkeypatch.setattr(pull.selector, "_library", lambda: lib)
    assert not pull._fused_available()
    size = Mock(return_value=295168)
    lib.k31_pair4_fused_workspace_size = size
    assert not pull._fused_available()
    lib.k31_pair4_fused_publish = Mock()
    assert pull._fused_available()
    size.return_value = 98560
    assert not pull._fused_available()

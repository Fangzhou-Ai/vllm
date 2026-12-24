# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Changing-input GPU graph regression for the Kimi 32-slice top-p mask."""

import pytest
import torch


@torch.inference_mode()
def test_top_p_wave(monkeypatch: pytest.MonkeyPatch) -> None:
    if not torch.version.hip or not torch.cuda.is_available():
        pytest.skip("Requires a 256-CU MI355X")
    dev = torch.device("cuda", torch.accelerator.current_device_index())
    props = torch.cuda.get_device_properties(dev)
    if (
        props.gcnArchName.split(":")[0] != "gfx950"
        or props.multi_processor_count != 256
    ):
        pytest.skip("Requires a 256-CU MI355X")

    masks = pytest.importorskip("amd_kernels.sampling.top_p_mask_common")
    from vllm.v1.sample.ops import topk_topp_triton as triton_ops

    from vllm.models.kimi_k3.amd import akr_sampling

    vocab = 163840
    stock = masks.top_p_mask
    calls = []

    def observed(x, p):
        calls.append(1)
        return stock(x, p)

    monkeypatch.setattr(masks, "top_p_mask", observed)
    monkeypatch.setenv("K31_FUSED_TOPP", "1")
    monkeypatch.setenv("K31_TOPP_WAVE", "1")
    monkeypatch.setattr(triton_ops, "split_top_p_override", None)
    assert akr_sampling.install_top_p(vocab)
    mask = triton_ops.split_top_p_override
    assert mask is not None
    x = torch.empty(8, vocab + 64, device=dev)
    p = torch.full((8,), 0.95, device=dev)
    x.zero_()
    assert not mask(x[:, :vocab], p, 0.0)
    assert mask(x[:, :vocab], p, -float("inf"))
    if calls:
        pytest.skip("Requires the pinned amd-kernels version from the K3.1 image")
    gen = torch.Generator(device=dev).manual_seed(321)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        assert mask(x[:, :vocab], p, -float("inf"))
    for i in range(32):
        x.normal_(std=4.0, generator=gen)
        if i % 4 == 0:
            x.round_()
        if i % 4 == 1:
            x[:, ::3] = -float("inf")
            x[-1].zero_()
        if i % 4 == 2:
            x.copy_(x.bfloat16())
        p.uniform_(0.02, 1.0, generator=gen)
        p[i % 8] = 1.0
        expected = x.clone()
        stock(expected[:, :vocab], p)
        graph.replay()
        assert torch.equal(x.view(torch.int32), expected.view(torch.int32)), i

    # An unaligned row keeps the installed mask.
    assert mask(x[:, 1 : vocab + 1], p, -float("inf"))
    assert calls == [1]
    monkeypatch.setattr(akr_sampling, "_WAVE_SOURCE_SHA256", "")
    assert akr_sampling._prepare_wave(dev) is None

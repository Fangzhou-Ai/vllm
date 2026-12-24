# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Correctness of Kimi's optional single-row TP8 selector."""

import pytest
import torch

from vllm.models.kimi_k3.amd import compact_topk


def test_declines_cpu_and_missing_library(monkeypatch, tmp_path):
    row = torch.empty(1, 16, device="cpu")
    assert not compact_topk.try_select(row, row, row)
    monkeypatch.setattr(compact_topk, "_LIBRARY", tmp_path / "missing.so")
    # Bypass the process cache so a negative test cannot mask a valid build.
    assert compact_topk._library.__wrapped__() is None


@pytest.mark.parametrize("pitch", [1048576, 1049600])
def test_compact_topk_replay(pitch):
    if not torch.version.hip or not torch.cuda.is_available():
        pytest.skip("ROCm required")
    device = torch.device("cuda", torch.accelerator.current_device_index())
    if not compact_topk._gfx950(device):
        pytest.skip("gfx950 required")
    if not compact_topk._LIBRARY.is_file():
        pytest.skip("Run amd/compact_topk/build.py to test this optional kernel")

    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        scores = torch.empty(1, pitch, dtype=torch.float32, device=device)
        ends = torch.zeros(8, dtype=torch.int32, device=device)[5:6]
        out = torch.empty(1, 2048, dtype=torch.int32, device=device)
        assert not compact_topk.try_select(scores[:, :-1], ends, out)
        assert not compact_topk.try_select(scores, ends, out[:, :-1])
        assert compact_topk.try_select(scores, ends, out)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            assert compact_topk.try_select(scores, ends, out)

        gen = torch.Generator(device=device).manual_seed(17)
        lengths = (0, 1, 2047, 2048, 2049, 8191, 8192, 300663, 524288, 1048576, 65537)
        # Exercise each of the four saturated edge bins as well.
        edge_cases = {65536: -1e9, 65538: 1e9, 65539: -1e-9, 65540: 1e-9}
        for n in (*lengths, *edge_cases):
            scores.normal_(generator=gen)
            if n in edge_cases:
                scores[0, :n].abs_().add_(1.0).mul_(edge_cases[n])
            if n == 524288:
                # Each of the 512 strata is 1,024 scores wide. Put a single
                # large value in each sampled run. Only 512 pass the pilot,
                # so an exact result requires rescanning the full prefix.
                scores[0, 504:n:1024] = 100.0
            if n == 1048576:
                scores[0, :n].zero_()  # Overflow forces exact fallback.
            scores[0, n:].fill_(float("inf"))
            ends.fill_(n)
            out.fill_(-99)
            graph.replay()
            k = min(n, 2048)
            ids = out[0, :k].long()
            assert ((ids >= 0) & (ids < n)).all().item()
            assert ids.unique().numel() == k
            assert (out[0, k:] == -1).all().item()
            # At a tied cutoff, valid winners can have different indices.
            expected = scores[0, :n].topk(k).values
            actual = scores[0, ids].sort(descending=True).values
            assert torch.equal(actual, expected)

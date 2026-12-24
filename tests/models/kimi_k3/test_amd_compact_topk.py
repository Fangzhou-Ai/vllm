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


@pytest.mark.parametrize("pitch", [1048576, 1049600])
@pytest.mark.parametrize("fused", [False, True])
def test_pair4_publication_replay(pitch, fused):
    """Check the first use, short rows, tie boundaries and reusable pilot slots."""
    import ctypes

    if not torch.version.hip or not torch.cuda.is_available():
        pytest.skip("ROCm required")
    device = torch.device("cuda", torch.accelerator.current_device_index())
    if not compact_topk._gfx950(device):
        pytest.skip("gfx950 required")
    lib = compact_topk._library()
    if lib is None:
        pytest.skip("Run amd/compact_topk/build.py to test this optional kernel")
    assert lib is not None
    size = compact_topk._WORKSPACE_BYTES
    publish = lib.k31_pair4_publish
    if fused:
        publish = lib.k31_pair4_fused_publish
        lib.k31_pair4_fused_workspace_size.restype = ctypes.c_size_t
        size = lib.k31_pair4_fused_workspace_size()
        assert size == compact_topk._WORKSPACE_BYTES + 2 * 12288 * 8
    publish.argtypes = [ctypes.c_void_p] * 6
    publish.restype = ctypes.c_int

    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        scores = torch.empty(1, pitch, dtype=torch.float32, device=device)
        ends = torch.zeros(1, dtype=torch.int32, device=device)
        rows = torch.zeros(2, 2048, dtype=torch.int32, device=device)
        seq = torch.full((1,), 2045, dtype=torch.int32, device=device)
        scratch = torch.zeros(size, dtype=torch.uint8, device=device)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            status = publish(
                scores.data_ptr(),
                ends.data_ptr(),
                rows.data_ptr(),
                seq.data_ptr(),
                scratch.data_ptr(),
                stream.cuda_stream,
            )
            assert status == 0

        gen = torch.Generator(device=device).manual_seed(53)
        cases = (
            (300663, 0),
            (0, 0),
            (2047, 0),
            (2048, 0),
            (8191, 0),
            (8192, 1),
            (8192, 128),
            (8192, 129),
            (16384, 8193),
            (16384, 12288),
            (16384, 12289),
            (524288, 0),
            (524289, 0),
            (1048576, 0),
            (471509, 0),
        )
        for step, (n, tied) in enumerate(cases):
            scores.normal_(generator=gen)
            if n == 16384:
                # Restore an oversized list, then exceed its capacity.
                scores.zero_()
                scores[0, :tied] = 5
                scores[0, :2047] = 15
            elif tied:
                # The pivot contains 'tied' copies of the same full key.
                scores.zero_()
                scores[0, :2047] = 3
                scores[0, 2047 : 2047 + tied] = 2
            elif n == 524288:
                scores[0, 508:n:1024] = 100  # both pilots undershoot
            elif n == 524289:
                # The half pilot samples rank 37 and must rescan. The
                # 8192-score pilot uses rank 70 and admits the background.
                scores[0, 508 : 48 * 1024 : 1024] = 100
            elif n == 1048576:
                scores.zero_()  # overflow
            scores[0, n:].fill_(float("inf"))
            ends.fill_(n)
            tag = (2045 + step) % 2046 + 1
            other = rows[1 - (tag & 1)].clone()
            graph.replay()
            assert seq.item() == tag
            assert torch.equal(other, rows[1 - (tag & 1)])
            words = rows[tag & 1]
            assert (((words >> 21) & 2047) == tag).all().item()
            idx = (words << 11) >> 11
            k = min(n, 2048)
            ids = idx[:k].long()
            assert (idx[k:] == -1).all().item()
            assert ((ids >= 0) & (ids < n)).all().item()
            assert ids.unique().numel() == k
            values = scores[0, ids].sort(descending=True).values
            assert torch.equal(values, scores[0, :n].topk(k).values)
            assert not scratch[8:16].any().item()
            if fused:
                bank = tag & 1
                assert not scratch[20:28].any().item()  # arrivals
                assert not scratch[128 + bank * 64 : 192 + bank * 64].any().item()
                start = compact_topk._WORKSPACE_BYTES + bank * 12288 * 8
                assert not scratch[start : start + 12288 * 8].any().item()
            else:
                assert not scratch[128:192].any().item()

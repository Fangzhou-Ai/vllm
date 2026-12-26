# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU checks for the signature passed to Triton's context ticket release."""

import pytest
import torch

from vllm.models.kimi_k3.amd.ops import ctx_kv_store as store


class _Recorder:
    """Record the exact arguments at the external Triton dispatch boundary."""

    def __init__(self):
        self.events = []

    def warmup(self, *args, grid, **kwargs):
        self.events.append(("compile", grid, args, kwargs))

    def __getitem__(self, grid):
        def run(*args, **kwargs):
            self.events.append(("launch", grid, args, kwargs))

        return run


@pytest.mark.parametrize("storage", [torch.uint8, torch.float8_e4m3fn])
def test_release_compile_matches_launch(monkeypatch, storage):
    kernel = _Recorder()
    monkeypatch.setattr(store, "_ctx_kv_store_kernel_release", kernel)
    words = torch.zeros(8, 64, dtype=torch.int32)
    kv = torch.empty(8, 5, 2, 2, 64, dtype=torch.bfloat16)
    pos = torch.empty(8, dtype=torch.int64)
    slots = torch.empty_like(pos)
    norms = torch.empty(5, 64, dtype=kv.dtype)
    rope = torch.empty(512, 64, dtype=kv.dtype)
    caches = [torch.empty(2, 2, 128, 128, dtype=storage) for _ in range(5)]
    # Real scalar views can have distinct alignment specializations.
    scales = torch.ones(5, 2, dtype=torch.float32)
    extra = dict(scales=[tuple(row) for row in scales], release=(words, 17))
    args = (kv, pos, norms, rope, 1e-6, True, caches, [slots] * 5)
    store.store_context_kv(*args, **extra, warmup=True)
    assert len(kernel.events) == 1
    phase, grid, compiled, constants = kernel.events[0]
    assert phase == "compile" and grid == (8,)
    assert compiled[0] is words and compiled[1] == 17
    assert compiled[2] is kv and compiled[3] == 1280
    assert compiled[4] is pos and compiled[5] is norms and compiled[6] is rope
    assert all(t.dtype == torch.float8_e4m3fn for t in compiled[9:17])
    assert all(t is slots for t in compiled[17:25])
    assert constants == dict(L=5, NKV=2, HD=64, NEOX=True, num_warps=1)
    assert not words.any()

    store.store_context_kv(*args, **extra)
    assert len(kernel.events) == 2
    phase, actual_grid, actual, options = kernel.events[-1]
    assert phase == "launch" and actual_grid == grid and options == constants
    for a, b in zip(compiled, actual, strict=True):
        if isinstance(a, torch.Tensor):
            assert (a.data_ptr(), a.dtype, a.stride()) == (
                b.data_ptr(),
                b.dtype,
                b.stride(),
            )
        else:
            assert a == b
    with pytest.raises(ValueError, match="Invalid C1 context handoff"):
        store.store_context_kv(
            *args, scales=extra["scales"], release=(words, 0), warmup=True
        )
    assert len(kernel.events) == 2

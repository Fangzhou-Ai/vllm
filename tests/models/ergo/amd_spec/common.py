# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Helpers of the Ergo `amd_kernels` spec/sampling route tests (gfx950)."""

import os
import statistics

import torch


def init_dist(rank: int = 0, world: int = 1, port: int = 29611):
    from vllm.distributed import (
        init_distributed_environment,
        initialize_model_parallel,
    )

    torch.cuda.set_device(rank)
    init_distributed_environment(
        world_size=world,
        rank=rank,
        local_rank=rank,
        distributed_init_method=f"tcp://127.0.0.1:{port}",
        backend="nccl",
    )
    initialize_model_parallel(tensor_model_parallel_size=world)


def vllm_config(**kw):
    from vllm.config import VllmConfig

    return VllmConfig(**kw)


def cmp(a: torch.Tensor, b: torch.Tensor) -> dict:
    a, b = a.cpu().double().flatten(), b.cpu().double().flatten()
    fin = torch.isfinite(a) & torch.isfinite(b)
    a, b = a[fin], b[fin]
    rel = ((a - b).norm() / b.norm().clamp_min(1e-30)).item()
    cos = torch.nn.functional.cosine_similarity(a, b, dim=0).item()
    return {
        "cos": cos,
        "rel_l2": rel,
        "max_abs": (a - b).abs().max().item() if a.numel() else 0.0,
        "bit_equal": (a == b).double().mean().item() if a.numel() else 1.0,
    }


def time_graph(fn, iters: int = 50, warm: int = 5, inner: int = 1) -> float:
    """Median us per call of `fn` replayed from a CUDA graph."""
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(warm):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(inner):
            fn()
    for _ in range(3):
        g.replay()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
        e0.record()
        g.replay()
        e1.record()
        e1.synchronize()
        times.append(e0.elapsed_time(e1) * 1e3 / inner)
    return statistics.median(times)


def time_eager(fn, iters: int = 50, warm: int = 5) -> float:
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
        e0.record()
        fn()
        e1.record()
        e1.synchronize()
        times.append(e0.elapsed_time(e1) * 1e3)
    return statistics.median(times)


def log(path: str, line: str) -> None:
    print(line, flush=True)
    if path:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "a") as f:
            f.write(line + "\n")

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The release DSpark draft's ``draft_post`` launch (o_proj + all-reduce +
residual add + RMSNorm + SwiGLU MLP + all-reduce + residual add + the next
RMSNorm) on MI355X against the ops vLLM runs, random weights at the draft's TP8
shapes (intermediate 14336 / 8): compile-only on one GPU, then eight GPUs: every
width up to MAX_S, the ranks agreeing bitwise, and a CUDA graph of a five-layer
chain replayed bit-identically."""

import importlib.util
import sys
import time
from dataclasses import replace

import pytest
import ray
import torch
import torch.distributed as dist
import torch.nn.functional as F
from vllm.platforms import current_platform

from tests.utils import (
    init_test_distributed_environment,
    multi_gpu_test,
    multi_process_parallel,
)

bf = torch.bfloat16
COS_MIN = 0.9999
INTER = 14336 // 8
EPS = 1e-5


def _on_gfx950() -> bool:
    if not current_platform.is_rocm():
        return False
    from vllm.platforms.rocm import on_gfx950

    return on_gfx950()


needs_gfx950 = pytest.mark.skipif(
    not _on_gfx950(), reason="the draft monokernels need gfx950 (MI355X)"
)
needs_ll_allreduce = pytest.mark.skipif(
    importlib.util.find_spec("vllm.models.kimi_k3.amd.ops.ll_allreduce") is None,
    reason="the persistent Markov launch needs ops/ll_allreduce.py",
)


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.float().reshape(-1), b.float().reshape(-1)
    return F.cosine_similarity(a, b, dim=0).item()


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.float(), b.float()
    return ((a - b).norm() / b.norm()).item()


def _randn(g, *shape, scale=1.0):
    return (torch.randn(*shape, generator=g, device=g.device) * scale).to(bf)


def _weights(rank: int, device, seed: int = 0):
    from vllm.models.kimi_k3.amd.specialized_decode.draft import kernel as dk

    g = torch.Generator(device=device).manual_seed(1000 * seed + rank)
    # the norms are replicated: the same on every rank
    gn = torch.Generator(device=device).manual_seed(1000 * seed + 99)
    return {
        "w_o": _randn(g, dk.HIDDEN, dk.OK, scale=(dk.OK * dk.TP) ** -0.5),
        "w_pn": (1.0 + 0.1 * torch.randn(dk.HIDDEN, generator=gn, device=device)).to(
            bf
        ),
        "w_gu": _randn(g, 2 * INTER, dk.HIDDEN, scale=dk.HIDDEN**-0.5),
        "w_d": _randn(g, dk.HIDDEN, INTER, scale=(INTER * dk.TP) ** -0.5),
        "w_nn": (1.0 + 0.1 * torch.randn(dk.HIDDEN, generator=gn, device=device)).to(
            bf
        ),
    }


def _inputs(rank: int, device, s: int, seed: int = 0):
    from vllm.models.kimi_k3.amd.specialized_decode.draft import kernel as dk

    g = torch.Generator(device=device).manual_seed(7 + seed)
    gr = torch.Generator(device=device).manual_seed(100 + 1000 * seed + rank)
    # the residual is the same on every rank; the attention rows are a rank's
    return _randn(gr, s, dk.OK), _randn(g, s, dk.HIDDEN)


def _all_reduce_fp32(t: torch.Tensor) -> torch.Tensor:
    """The ranks' bf16 partials summed in fp32, as vLLM's custom all-reduce."""
    t = t.float()
    dist.all_reduce(t)
    return t.to(bf)


def _rms(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    r = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return (xf * r * w.float()).to(bf)


def _reference(attn, res_in, w):
    """The stock draft layer tail: o_proj -> all-reduce -> fused add +
    post_attention_layernorm -> gate_up -> SiluAndMul -> down -> all-reduce ->
    fused add + the next norm."""
    o = _all_reduce_fp32(F.linear(attn, w["w_o"]))
    res1 = (o.float() + res_in.float()).to(bf)
    x = _rms(res1, w["w_pn"], EPS)
    gu = F.linear(x, w["w_gu"])
    act = (F.silu(gu[:, :INTER].float()).to(bf).float() * gu[:, INTER:].float()).to(bf)
    d = _all_reduce_fp32(F.linear(act, w["w_d"]))
    res2 = (d.float() + res1.float()).to(bf)
    return res2, _rms(res2, w["w_nn"], EPS)


BS = 64  # the draft cache's block size


def _key(
    s: int,
    post: bool = True,
    pre: bool = False,
    timeline: bool = False,
    embed: bool = False,
):
    from vllm.models.kimi_k3.amd.specialized_decode.draft import kernel as dk

    return dk.DraftPostBuild(
        tokens=s,
        inter=INTER,
        eps=EPS,
        out_eps=EPS,
        post=post,
        pre=pre,
        qk_eps=EPS,
        embed=embed,
        timeline=timeline,
    )


def _cos_sin(device, npos: int = 4096):
    """VLLM's neox RotaryEmbedding cache (theta 1e4, rotary dim 64) as the
    stock op reads it: [cos | sin] in bf16."""
    inv = 1.0 / (1e4 ** (torch.arange(0, 64, 2, device=device).float() / 64))
    f = torch.outer(torch.arange(npos, device=device).float(), inv)
    return torch.cat((f.cos(), f.sin()), dim=-1).to(bf)


def _pre_inputs(rank: int, device, s: int, seed: int = 0):
    from vllm.models.kimi_k3.amd.specialized_decode.draft import kernel as dk

    g = torch.Generator(device=device).manual_seed(500 + 1000 * seed + rank)
    gn = torch.Generator(device=device).manual_seed(600 + seed)
    nblk = 16
    slots = torch.randperm(nblk * BS, generator=gn, device=device)[:s]
    if s > 2:
        slots[1] = -1  # a pad row: no cache write
    return {
        "w_qkv": _randn(g, dk.QKV_ROWS, dk.HIDDEN, scale=dk.HIDDEN**-0.5),
        "w_qn": (1.0 + 0.1 * torch.randn(64, generator=gn, device=device)).to(bf),
        "w_kn": (1.0 + 0.1 * torch.randn(64, generator=gn, device=device)).to(bf),
        "cos_sin": _cos_sin(device),
        "positions": torch.randint(
            0, 4096, (s,), generator=gn, device=device, dtype=torch.int64
        ),
        "slots": slots.to(torch.int64),
        "kv": torch.zeros(
            nblk, dk.KV_HEADS, BS, 2 * dk.HEAD_DIM, dtype=bf, device=device
        ),
        "q_out": torch.full(
            (s, dk.Q_HEADS, dk.HEAD_DIM), float("nan"), dtype=bf, device=device
        ),
    }


def _pre_reference(src, w_nn, p) -> tuple[torch.Tensor, torch.Tensor]:
    """The stock next-layer head: input_layernorm -> qkv_proj -> q / k RMSNorm
    (vLLM's rms_norm rounding) -> neox RoPE on bf16 -> the cache write."""
    s = src.shape[0]
    qkv = F.linear(_rms(src, w_nn, EPS), p["w_qkv"])
    q = qkv[:, :768].reshape(s, 12, 64)
    k = qkv[:, 768:896].reshape(s, 2, 64)
    v = qkv[:, 896:].reshape(s, 2, 64)

    def head_norm(t, w):
        tf = t.float()
        r = torch.rsqrt(tf.pow(2).mean(-1, keepdim=True) + EPS)
        return ((tf * r).to(bf).float() * w.float()).to(bf)

    cs = p["cos_sin"][p["positions"]]
    c = cs[:, None, :32].float()
    sn = cs[:, None, 32:].float()

    def rope(t):
        x1, x2 = t[..., :32].float(), t[..., 32:].float()
        o1 = ((x1 * c).to(bf).float() - (x2 * sn).to(bf).float()).to(bf)
        o2 = ((x2 * c).to(bf).float() + (x1 * sn).to(bf).float()).to(bf)
        return torch.cat((o1, o2), dim=-1)

    q = rope(head_norm(q, p["w_qn"]))
    k = rope(head_norm(k, p["w_kn"]))
    kv = torch.zeros_like(p["kv"])
    for t in range(s):
        slot = int(p["slots"][t])
        if slot >= 0:
            kv[slot // BS, :, slot % BS, :64] = k[t]
            kv[slot // BS, :, slot % BS, 64:] = v[t]
    return q, kv


def _check_pre(p, q_ref, kv_ref, what):
    assert _cos(p["q_out"], q_ref) > COS_MIN, (what, _cos(p["q_out"], q_ref))
    assert _rel_l2(p["q_out"], q_ref) < 2e-2, what
    assert _cos(p["kv"], kv_ref) > COS_MIN, (what, _cos(p["kv"], kv_ref))
    assert torch.equal(p["kv"] == 0, kv_ref == 0), (what, "cache slots written")


def _fp8_cache(cache, slots, k_scale, v_scale):
    """Quantize the same BF16 K and V rows with vLLM's cache writer."""
    from vllm.v1.attention.ops.triton_reshape_and_cache_flash import (
        triton_reshape_and_cache_flash,
    )

    result = torch.zeros_like(cache, dtype=torch.uint8)
    k, v = cache.transpose(1, 2).chunk(2, -1)
    kc, vc = result.view(torch.float8_e4m3fn).transpose(1, 2).chunk(2, -1)
    rows = slots.clamp_min(0)
    triton_reshape_and_cache_flash(
        k[rows // BS, rows % BS].contiguous(),
        v[rows // BS, rows % BS].contiguous(),
        kc,
        vc,
        slots,
        "fp8",
        k_scale,
        v_scale,
    )
    return result


@needs_gfx950
@torch.inference_mode()
def test_draft_fp8_context_matches_cache_writer() -> None:
    """Each layer uses its own scales and leaves the padded slots untouched."""
    from vllm.models.kimi_k3.amd.ops import ctx_kv_store

    g = torch.Generator(device="cuda").manual_seed(247)
    pos = torch.arange(17, device=g.device)
    args = (
        _randn(g, 17, 5, 2, 2, 64),
        pos,
        _randn(g, 5, 64),
        _cos_sin(g.device, 17),
        EPS,
        True,
    )
    caches = [
        torch.zeros(2, BS, 2, 128, device=g.device, dtype=bf).transpose(1, 2)
        for _ in range(5)
    ]
    packed = [torch.zeros_like(c, dtype=torch.uint8) for c in caches]
    slots = [(pos * 7 + i) % (2 * BS) for i in range(5)]
    for i, ids in enumerate(slots):
        ids[i] = -1
    scales = [
        (torch.tensor(2.0**i, device=g.device), torch.tensor(2.0**-i, device=g.device))
        for i in range(5)
    ]
    ctx_kv_store.store_context_kv(*args, caches, slots)
    ctx_kv_store.store_context_kv(*args, packed, slots, scales=scales)
    for i, cache in enumerate(caches):
        assert torch.equal(packed[i], _fp8_cache(cache, slots[i], *scales[i])), i


@needs_gfx950
def test_draft_post_compiles_without_launching() -> None:
    import os

    from vllm.models.kimi_k3.amd.specialized_decode.draft import kernel as dk

    old = os.environ.get("COMPILE_ONLY")
    os.environ["COMPILE_ONLY"] = "1"
    try:
        for s in range(1, dk.MAX_S + 1):
            for post, pre, emb in (
                (True, False, False),
                (False, True, False),
                (True, True, False),
                (False, True, True),
            ):
                launch = dk.build(_key(s, post, pre, embed=emb))
                launch(*[0] * len(dk.ABI.names), stream=torch.cuda.current_stream())
    finally:
        if old is None:
            del os.environ["COMPILE_ONLY"]
        else:
            os.environ["COMPILE_ONLY"] = old


def _init_worker(monkeypatch, tp_size, pp_size, rank, distributed_init_port):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    device = torch.device(f"cuda:{rank}")
    torch.accelerator.set_device_index(device)
    init_test_distributed_environment(tp_size, pp_size, rank, distributed_init_port)
    return device


def _launch(runner, w, attn, res_in, res_out, out, slot):
    from vllm.models.kimi_k3.amd.specialized_decode.draft import kernel as dk

    dk.draft_post_launch(
        _key(attn.shape[0]),
        attn=attn,
        res_in=res_in,
        res_out=res_out,
        out=out,
        slot=slot,
        **w,
        **runner.args(),
    )


@ray.remote(num_gpus=1, max_calls=1)
def _post_worker(
    monkeypatch: pytest.MonkeyPatch,
    tp_size: int,
    pp_size: int,
    rank: int,
    distributed_init_port: str,
) -> None:
    device = _init_worker(monkeypatch, tp_size, pp_size, rank, distributed_init_port)

    from vllm.models.kimi_k3.amd.specialized_decode.draft.runtime import DraftRunner

    runner = DraftRunner(device, INTER)
    w = _weights(rank, device)
    for s in (7, 8, 14, 16, 1, 3, 6, 9):
        for slot in (0, 1):
            attn, res_in = _inputs(rank, device, s, seed=slot)
            res_out = torch.full_like(res_in, float("nan"))
            out = torch.full_like(res_in, float("nan"))
            runner.step_begin()
            _launch(runner, w, attn, res_in, res_out, out, slot)
            torch.accelerator.synchronize()
            ref_res, ref_out = _reference(attn, res_in, w)
            assert _rel_l2(res_out, ref_res) < 1e-2, (s, slot)
            cos = _cos(out, ref_out)
            assert cos > COS_MIN, (s, slot, cos)
            assert _rel_l2(out, ref_out) < 2e-2, (s, slot)
            for got in (res_out, out):
                outs = [torch.empty_like(got) for _ in range(tp_size)]
                dist.all_gather(outs, got)
                assert all(torch.equal(outs[0], o) for o in outs), "ranks disagree"

    # the next layer's head in the launch: the draft's first launch (the
    # embeddings), then a layer's tail + the next head
    from vllm.models.kimi_k3.amd.specialized_decode.draft import kernel as dk

    for s in (7, 8, 14, 16, 3):
        attn, res_in = _inputs(rank, device, s)
        p = _pre_inputs(rank, device, s)
        runner.step_begin()
        dk.draft_post_launch(
            _key(s, post=False, pre=True),
            res_in=res_in,
            w_nn=w["w_nn"],
            pre=p,
            slot=0,
            **runner.args(),
        )
        torch.accelerator.synchronize()
        _check_pre(p, *_pre_reference(res_in, w["w_nn"], p), ("first", s))

        p = _pre_inputs(rank, device, s, seed=1)
        res_out = torch.full_like(res_in, float("nan"))
        runner.step_begin()
        dk.draft_post_launch(
            _key(s, pre=True),
            attn=attn,
            res_in=res_in,
            res_out=res_out,
            pre=p,
            slot=1,
            **w,
            **runner.args(),
        )
        torch.accelerator.synchronize()
        ref_res, _ = _reference(attn, res_in, w)
        assert _rel_l2(res_out, ref_res) < 1e-2, ("post+pre", s)
        _check_pre(p, *_pre_reference(res_out, w["w_nn"], p), ("post+pre", s))

        if s == NSPEC:
            # Repeat the fused tail + head with per-tensor E4M3 writes.
            ks = torch.tensor(0.125, device=device)
            vs = torch.tensor(3.0, device=device)
            packed = dict(
                p,
                kv=torch.zeros_like(p["kv"], dtype=torch.uint8),
                q_out=torch.empty_like(p["q_out"]),
                k_scale=ks,
                v_scale=vs,
            )
            runner.step_begin()
            dk.draft_post_launch(
                replace(_key(s, pre=True), kv_fp8=True),
                attn=attn,
                res_in=res_in,
                res_out=res_out,
                pre=packed,
                slot=1,
                **w,
                **runner.args(),
            )
            assert torch.equal(packed["q_out"], p["q_out"])
            ref_kv = _fp8_cache(p["kv"], p["slots"], ks, vs)
            assert torch.equal(packed["kv"], ref_kv)

        # the first launch gathering the embeddings (a replicated table): the
        # rows copied bitwise, the head bit-equal to the launch given the rows
        g = torch.Generator(device=device).manual_seed(77)
        table = _randn(g, 4096, dk.HIDDEN)
        ids = torch.randint(
            0, 4096, (s,), generator=g, device=device, dtype=torch.int32
        )
        rows = torch.full((s, dk.HIDDEN), float("nan"), dtype=bf, device=device)
        pe = _pre_inputs(rank, device, s, seed=2)
        pr = _pre_inputs(rank, device, s, seed=2)
        for p_, emb in ((pe, True), (pr, False)):
            runner.step_begin()
            dk.draft_post_launch(
                _key(s, post=False, pre=True, embed=emb),
                res_in=table if emb else table[ids.long()].contiguous(),
                ids=ids if emb else None,
                res_out=rows if emb else None,
                w_nn=w["w_nn"],
                pre=p_,
                slot=0,
                **runner.args(),
            )
            torch.accelerator.synchronize()
        assert torch.equal(rows, table[ids.long()]), ("embed rows", s)
        assert torch.equal(pe["q_out"], pr["q_out"]), ("embed q", s)
        assert torch.equal(pe["kv"], pr["kv"]), ("embed kv", s)
    assert not runner.health.any() and not runner.flags.any()

    # five layers chained in one graph (the epoch bump captured with it), as a
    # draft forward runs them, replayed: every replay gives the first's bits
    s = 7
    ws = [_weights(rank, device, seed=i) for i in range(5)]
    attn, res_in = _inputs(rank, device, s)
    res = [torch.empty_like(res_in) for _ in range(2)]
    outs = [torch.empty_like(res_in) for _ in range(2)]
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        runner.step_begin()
        r = res_in
        for i in range(5):
            _launch(runner, ws[i], attn, r, res[i % 2], outs[i % 2], i)
            r = res[i % 2]
    graph.replay()
    torch.accelerator.synchronize()
    want = outs[0].clone(), res[0].clone()
    # the eager chain gives the same bits
    r = res_in
    runner.step_begin()
    for i in range(5):
        _launch(runner, ws[i], attn, r, res[i % 2], outs[i % 2], i)
        r = res[i % 2]
    torch.accelerator.synchronize()
    assert torch.equal(outs[0], want[0]) and torch.equal(res[0], want[1])
    for _ in range(200):
        graph.replay()
    torch.accelerator.synchronize()
    assert torch.equal(outs[0], want[0]) and torch.equal(res[0], want[1])
    assert not runner.health.any() and not runner.flags.any()


@needs_gfx950
@multi_gpu_test(num_gpus=8)
def test_draft_post_tp8_matches_vllm_ops_and_replays(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    multi_process_parallel(monkeypatch, 8, 1, _post_worker)


@ray.remote(num_gpus=1, max_calls=1)
@torch.inference_mode()
def _stack_worker(monkeypatch, tp_size, pp_size, rank, distributed_init_port):
    _stack_case(monkeypatch, tp_size, pp_size, rank, distributed_init_port, False)


@ray.remote(num_gpus=1, max_calls=1)
@torch.inference_mode()
def _stack_epoch_worker(monkeypatch, tp_size, pp_size, rank, distributed_init_port):
    _stack_case(monkeypatch, tp_size, pp_size, rank, distributed_init_port, True)


@ray.remote(num_gpus=1, max_calls=1)
@torch.inference_mode()
def _stack_qkv_worker(monkeypatch, tp_size, pp_size, rank, distributed_init_port):
    _stack_case(
        monkeypatch,
        tp_size,
        pp_size,
        rank,
        distributed_init_port,
        True,
        tagged_qkv=True,
    )


@ray.remote(num_gpus=1, max_calls=1)
@torch.inference_mode()
def _stack_mx_worker(monkeypatch, tp_size, pp_size, rank, distributed_init_port):
    _stack_case(
        monkeypatch,
        tp_size,
        pp_size,
        rank,
        distributed_init_port,
        True,
        tagged_qkv=True,
        mx_ffn=True,
    )


def _stack_case(
    monkeypatch,
    tp_size,
    pp_size,
    rank,
    distributed_init_port,
    advance,
    *,
    tagged_qkv=False,
    mx_ffn=False,
):
    from vllm.models.kimi_k3.amd.specialized_decode.draft.stack import (
        BLOCKS,
        EPOCH_BYTES_OFFSET,
        STACK_STRIDE,
        TAG_SLOTS,
        scratch_layout,
    )

    device = _init_worker(monkeypatch, tp_size, pp_size, rank, distributed_init_port)

    from vllm.models.kimi_k3.amd.ops import flydsl_swa_gqa as swa
    from vllm.models.kimi_k3.amd.specialized_decode.draft import kernel as dk
    from vllm.models.kimi_k3.amd.specialized_decode.draft.runtime import DraftRunner
    from vllm.models.kimi_k3.amd.specialized_decode.draft.stack import DraftStack
    from vllm.models.kimi_k3.amd.specialized_decode.mono.abi import PEER_HEAD

    s, layers, blocks = 7, 5, 4096 // BS
    runner = DraftRunner(device, INTER)
    weights = [_weights(rank, device, i + 1) for i in range(layers)]
    head = [_pre_inputs(rank, device, s, i + 1) for i in range(layers)]
    _, embedding = _inputs(rank, device, s)
    first_norm = torch.ones(dk.HIDDEN, dtype=bf, device=device)
    pages = torch.Generator(device=device).manual_seed(1776)
    shard = torch.Generator(device=device).manual_seed(765 + rank)
    bt = torch.empty(1, blocks, device=device, dtype=torch.int32)
    sl = torch.empty(1, device=device, dtype=torch.int32)
    qsl = torch.tensor([0, s], device=device, dtype=torch.int32)
    pos = torch.arange(s, device=device)
    slots = torch.empty_like(pos)
    # Layers interleaved per physical page, distinct scales for K and V.
    shape = (blocks, layers, BS, dk.KV_HEADS, 2 * dk.HEAD_DIM)
    seed = (
        torch.randn(shape, generator=shard, device=device)
        .mul_(2)
        .to(torch.float8_e4m3fn)
    )
    cache, ref_cache = seed.clone(), seed.clone()
    ref_head = []
    for i, h in enumerate(head):
        h.update(
            slots=slots,
            positions=pos,
            kv=cache[:, i].transpose(1, 2),
            k_scale=torch.tensor((i + 1) / 8, device=device),
            v_scale=torch.tensor((i + 2) / 7, device=device),
        )
        ref_head.append(
            dict(
                h,
                kv=ref_cache[:, i].transpose(1, 2),
                q_out=torch.empty_like(h["q_out"]),
            )
        )
    metadata = [(bt, sl, qsl)] * layers
    first = replace(_key(s, post=False, pre=True), kv_fp8=True)
    middle = replace(_key(s, pre=True), kv_fp8=True)
    last = _key(s)
    stack = DraftStack(
        runner,
        middle,
        [dict(w, w_qkv=h["w_qkv"]) for w, h in zip(weights, head)],
        gather=True,
        advance=advance,
        tagged_qkv=tagged_qkv,
    )
    stack.compile()
    if mx_ffn:
        from vllm.models.kimi_k3.amd.specialized_decode.draft.mx_ffn import prepare

        stack = prepare(stack)
        # Quantize the unpacked reference in the original row order.
        # Keep all BF16 operations and the ordinary reference launch.
        for layer in weights:
            for name in ("w_gu", "w_d"):
                src = layer[name]
                x = src.float().view(-1, 32)
                peak = x.abs().amax(dim=1, keepdim=True)
                exp = torch.where(peak == 0, 0.0, torch.ceil(torch.log2(peak / 448.0)))
                scale = exp.exp2()
                q = (x / scale).to(torch.float8_e4m3fn)
                layer[name] = (q.float() * scale).bfloat16().view_as(src)

    private = stack.workspace[
        EPOCH_BYTES_OFFSET : EPOCH_BYTES_OFFSET + 4 * BLOCKS
    ].view(torch.int32)
    first_step = (1 << 22) - 4
    if advance:
        private.fill_(first_step)
    # Keep JIT time outside every inter-rank device wait.
    with monkeypatch.context() as mp:
        mp.setenv("COMPILE_ONLY", "1")
        for key in (first, middle, last):
            dk.build(key)(*[0] * len(dk.ABI.names), stream=torch.cuda.current_stream())
    swa.flydsl_swa_gqa_warmup(device, dk.KV_HEADS, 2048, seed.dtype, rows=(s,))
    ao = [torch.empty_like(h["q_out"]) for h in head]
    res = [torch.empty_like(embedding) for _ in head]
    out = torch.empty_like(embedding)

    def reference():
        runner.step_begin()
        dk.draft_post_launch(
            first,
            res_in=embedding,
            w_nn=first_norm,
            pre=ref_head[0],
            slot=0,
            **runner.args(),
        )
        for i, h in enumerate(ref_head):
            swa.flydsl_swa_gqa_fwd(
                h["q_out"],
                h["kv"],
                bt,
                sl,
                qsl,
                s,
                ao[i],
                0.125,
                2048,
                h["k_scale"],
                h["v_scale"],
            )
            final = i + 1 == layers
            dk.draft_post_launch(
                last if final else middle,
                attn=ao[i].view(s, -1),
                res_in=res[i - 1] if i else embedding,
                res_out=res[i],
                out=out if final else None,
                pre=None if final else ref_head[i + 1],
                slot=i + 1,
                **weights[i],
                **runner.args(),
            )

    def forward():
        if not advance:
            runner.step_begin()
        return stack.forward(embedding, first_norm, head, metadata)

    def check_runner():
        torch.accelerator.synchronize()
        assert not runner.health.any() and not runner.flags.any()
        assert (runner.peers.bytes[PEER_HEAD : runner.markov_off] == 255).all()
        dist.barrier()

    # Capture once after the first eager pass. Change metadata and shuffle
    # physical pages in place. 65 and 2051 put the seven fresh rows across
    # a page boundary. The last replay drops back from 33 splits to one.
    graph = torch.cuda.CUDAGraph()
    lookup_graph = torch.cuda.CUDAGraph()
    ids = torch.full((s,), 10, dtype=torch.int32, device=device)
    table = _randn(pages, 11, embedding.size(1))
    gathered = torch.empty_like(embedding)

    def lookup():
        if not advance:
            runner.step_begin()
        return stack.forward(gathered, first_norm, head, metadata, lookup=(table, ids))

    for case, length in enumerate((3555, 7, 65, 2048, 2051, 2055, 4096, 19)):
        bt[0].copy_(torch.randperm(blocks, generator=pages, device=device))
        sl.fill_(length)
        # Anchor plus repeated mask rows. Change IDs in place on replay.
        ids[0] = case
        ids[1] = 10 if case % 2 else 0
        embedding.copy_(torch.nn.functional.embedding(ids.long(), table))
        pos.copy_(torch.arange(length - s, length, device=device))
        slots.copy_(bt[0, pos // BS].long() * BS + pos % BS)
        for kv in (cache, ref_cache):
            kv.view(torch.uint8).copy_(seed.view(torch.uint8))
        for i, h in enumerate(head):
            h["q_out"].fill_(float("nan"))
            stack.ao[i].fill_(float("nan"))
            stack.res[i].fill_(float("nan"))
        stack.out.fill_(float("nan"))
        dist.barrier()
        reference()
        check_runner()
        before = runner.epoch.item()
        if case == 0:
            got = forward()
        else:
            if case == 1:
                with torch.cuda.graph(graph):
                    got = forward()
            graph.replay()
        check_runner()
        assert got.isfinite().all()
        assert torch.equal(got, out), (rank, length, "output")
        for i, h in enumerate(head):
            assert torch.equal(h["q_out"], ref_head[i]["q_out"]), (rank, length, i, "Q")
            assert torch.equal(stack.ao[i].view_as(ao[i]), ao[i]), (
                rank,
                length,
                i,
                "SWA",
            )
            assert torch.equal(stack.res[i], res[i]), (rank, length, i, "residual")
        assert torch.equal(cache.view(torch.uint8), ref_cache.view(torch.uint8)), (
            rank,
            length,
            "KV bytes",
        )

        # Repeat from the same KV state, this time gathering in slot zero.
        cache.view(torch.uint8).copy_(seed.view(torch.uint8))
        gathered.fill_(float("nan"))
        stack.out.fill_(float("nan"))
        if case == 0:
            got = lookup()
        else:
            if case == 1:
                with torch.cuda.graph(lookup_graph):
                    got = lookup()
            lookup_graph.replay()
        check_runner()
        assert runner.epoch.item() == before + 2
        if advance:
            assert torch.all(private == first_step + 2 * (case + 1))
        if tagged_qkv:
            offset, size = scratch_layout(middle, tagged_qkv=True)["qkvp"]
            epoch = (first_step + 2 * (case + 1)) % (1 << 22)
            for slot in range(layers):
                start = slot * STACK_STRIDE + offset
                tags = stack.workspace[start : start + size].view(torch.int32)[1::2]
                assert torch.all(tags == epoch * TAG_SLOTS + slot + 1)
        assert torch.equal(gathered, embedding), (rank, length, "embedding")
        assert torch.equal(got, out), (rank, length, "lookup output")
        assert torch.equal(cache.view(torch.uint8), ref_cache.view(torch.uint8))
        for i, h in enumerate(head):
            assert torch.equal(h["q_out"], ref_head[i]["q_out"])
            assert torch.equal(stack.ao[i].view_as(ao[i]), ao[i])
            assert torch.equal(stack.res[i], res[i])


def test_draft_stack_qkv_layout() -> None:
    """The permutation preserves each K split and keeps K/V off the reducers."""
    from vllm.models.kimi_k3.amd.specialized_decode.draft import stack

    key = replace(_key(7, pre=True), kv_fp8=True)
    with pytest.raises(ValueError, match="epoch"):
        stack.build_stack(key, tagged_qkv=True)
    plain = stack.scratch_layout(key)
    tagged = stack.scratch_layout(key, tagged_qkv=True)
    offset, size = tagged["qkvp"]
    assert offset % 256 == 0 and size == stack.BLOCKS * key.tokens * stack.ROWS * 8
    act_offset, act_size = plain["act"]
    assert act_offset % 256 == 0 and act_size == key.tokens * key.inter * 2
    assert tagged["act"] == (act_offset, 2 * act_size)
    assert offset == act_offset + 2 * act_size
    assert plain["qkvp"] == (act_offset + act_size, size // 2)
    end = 0
    for start, length in sorted(tagged.values()):
        assert start >= end
        end = start + length
    assert end == stack.scratch_bytes(key, tagged_qkv=True)
    assert end <= stack.EPOCH_BYTES_OFFSET

    tasks = [bid ^ stack.QKV_XOR for bid in range(stack.BLOCKS)]
    assert sorted(tasks) == list(range(stack.BLOCKS))
    for bid, task in enumerate(tasks):
        assert bid % stack.KSPLIT == task % stack.KSPLIT
        if task * stack.ROWS // stack.KSPLIT >= stack.Q_HEADS * stack.HEAD_DIM:
            assert bid < stack.NW
    assert 0 <= stack.QKV_FINISH <= stack.NW - stack.NHEAD


def test_draft_stack_activation_pairs(monkeypatch: pytest.MonkeyPatch) -> None:
    """The down projection consumes every published pair in plain row order."""
    from vllm.models.kimi_k3.amd.specialized_decode.draft import stack

    monkeypatch.setattr(stack.fx, "min", min)
    pairs = 7 * INTER // 2
    reads: list[int] = []
    for tid in range(stack.THREADS):
        c = {"act": "act", "S": 7, "tid": tid}
        starts = stack._act_starts(c, INTER)
        assert len(starts) == 4
        for i, start in enumerate(starts):
            vector = tid + i * stack.THREADS
            assert start == 4 * min(vector, pairs // 4 - 1)
            if vector < pairs // 4:
                reads.extend(range(start, start + 4))
    assert sorted(reads) == list(range(pairs))
    assert stack.ACT_CLEARS <= stack.THREADS
    cleared = [
        4 * (r * stack.ACT_CLEARS + tid) + j
        for r in range(stack.NR)
        for tid in range(stack.ACT_CLEARS)
        for j in range(4)
    ]
    assert cleared == list(range(pairs))
    key = replace(_key(7, pre=True), kv_fp8=True)
    offset, size = stack.scratch_layout(key, tagged_qkv=True)["act"]
    assert offset % 256 == 0 and size == pairs * 8


def test_draft_stack_attention_pairs(monkeypatch: pytest.MonkeyPatch) -> None:
    """Both words of every merged BF16 packet cover exactly one O input."""
    from vllm.models.kimi_k3.amd.specialized_decode.draft import stack

    key = replace(_key(7, pre=True), kv_fp8=True)
    plain = stack.scratch_layout(key)
    tagged = stack.scratch_layout(key, tagged_qkv=True)
    assert "y" not in plain
    assert (
        tagged["po"][1]
        == stack.KV_HEADS * stack.SW_NP * stack.SW_NS * stack.HEAD_DIM * 4
    )
    headers = stack.KV_HEADS * stack.SW_NP * stack.SW_NS
    assert tagged["pml"][1] == 16 * headers
    assert plain["pml"][1] == 8 * headers
    pairs = key.tokens * stack.OK // 2
    assert tagged["y"][1] == pairs * 8
    assert tagged["y"][0] % 256 == 0
    monkeypatch.setattr(stack.fx, "min", min)
    reads: list[int] = []
    for tid in range(stack.THREADS):
        c = {"S": key.tokens, "tid": tid}
        specs = stack._attention_specs(c, {"y": "y"})
        assert len(specs) == 4
        for i, (address, start, count) in enumerate(specs):
            vec = tid + (i // 2) * stack.THREADS
            assert address == "y" and count == 2 and start % 2 == 0
            assert start == min(vec, pairs // 4 - 1) * 4 + 2 * (i % 2)
            if vec < pairs // 4:
                reads.extend((start, start + 1))
    assert sorted(reads) == list(range(pairs))


def test_draft_stack_o_tiles() -> None:
    """Each O tile must retain row_sum coordinates and mailbox pitch."""
    from vllm.models.kimi_k3.amd.specialized_decode.draft import stack

    words = set()
    for bid in range(stack.NW):
        for wave in range(2):
            for lane in range(7 * 8):
                tile, token, row = stack.o_tile_pair(bid, wave, lane)
                assert (tile, token, row) == (
                    bid + wave * 224,
                    wave * 8 + lane // 8,
                    2 * (lane % 8),
                )
                # For the second tile, row_sum reads the masked high half.
                for k in range(8):
                    idx = k * 64 + 16 * (row // 4) + token
                    assert 0 <= idx < stack.THREADS
                    assert idx - 8 * wave == k * 64 + 16 * (row // 4) + lane // 8
                words.add(stack.ar_word(5, tile, lane))
    assert words == {
        (5 * 448 + t) * 64 + lane for t in range(448) for lane in range(56)
    }


def test_draft_stack_norm_packets() -> None:
    """Each live lane must use its prefetched columns and cover each row once."""
    from vllm.models.kimi_k3.amd.specialized_decode.draft import stack

    gu: list[int] = []
    qkv: list[tuple[int, int]] = []
    for tid in range(stack.THREADS):
        lo, hi, live = stack.gu_lane(tid)
        if live:
            # The prefetch clamps only the inactive eighth wave.
            assert lo == min(tid, 447) * 8 and hi == lo + 3584
            gu.extend((lo, hi))

        col, first, live = stack.qkv_lane(tid)
        if live:
            assert col == min(tid % 256, 223) * 8
            assert (first == 0) == (tid < 224)
            qkv.extend((row, col) for row in range(first, 7, 2))

    assert sorted(gu) == list(range(0, stack.HIDDEN, 8))
    assert sorted(qkv) == [
        (row, col) for row in range(7) for col in range(0, stack.QK_K, 8)
    ]


def test_draft_embedding_admission(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    from vllm.models.kimi_k3.amd.specialized_decode.draft.runtime import (
        EMBED_ENV,
        embed_table,
    )

    monkeypatch.setenv(EMBED_ENV, "1")
    table = torch.empty(11, 7168, dtype=torch.bfloat16)
    emb = SimpleNamespace(_sd_full_weight=table, forward=lambda ids: None)
    model = SimpleNamespace(embed_tokens=emb, has_separate_mask_embedding=False)
    assert embed_table(model) is table
    model.has_separate_mask_embedding = True
    assert embed_table(model) is None
    model.has_separate_mask_embedding = False
    for bad in (table[::2], table.float(), table[:, :-1], None):
        emb._sd_full_weight = bad
        assert embed_table(model) is None
    emb._sd_full_weight = table
    monkeypatch.setenv(EMBED_ENV, "0")
    assert embed_table(model) is None


@needs_gfx950
@multi_gpu_test(num_gpus=8)
def test_draft_stack_tp8_fp8_swa_replay(monkeypatch: pytest.MonkeyPatch) -> None:
    """The five-layer stack matches stock heads, SWA and tails exactly."""
    multi_process_parallel(monkeypatch, 8, 1, _stack_worker)


@needs_gfx950
@multi_gpu_test(num_gpus=8)
def test_draft_stack_tp8_fused_step(monkeypatch: pytest.MonkeyPatch) -> None:
    """Alternate lookup, plain and standalone launches across a tag wrap."""
    multi_process_parallel(monkeypatch, 8, 1, _stack_epoch_worker)


@needs_gfx950
@multi_gpu_test(num_gpus=8)
def test_draft_stack_tp8_tagged_qkv(monkeypatch: pytest.MonkeyPatch) -> None:
    """Check plain and lookup signatures and every split tag through epoch wrap."""
    multi_process_parallel(monkeypatch, 8, 1, _stack_qkv_worker)


@needs_gfx950
@multi_gpu_test(num_gpus=8)
def test_draft_stack_tp8_mx_ffn(monkeypatch: pytest.MonkeyPatch) -> None:
    """Compare packed FFN to a precision-matched BF16 reference across tag wrap."""
    multi_process_parallel(monkeypatch, 8, 1, _stack_mx_worker)


# ---------------------------------------------------------------- Markov
VOCAB = 163840
NSPEC = 7


@needs_gfx950
@torch.inference_mode()
def test_fused_top_p_matches_split_mask(monkeypatch) -> None:
    """A draft-length verify batch with tied logits and one unmasked row."""
    from vllm.v1.sample.ops import topk_topp_triton as topp

    from vllm.models.kimi_k3.amd import akr_sampling

    monkeypatch.setenv("K31_FUSED_TOPP", "1")
    g = torch.Generator(device="cuda").manual_seed(213)
    logits = _randn(g, NSPEC + 1, VOCAB, scale=4.0).float()
    p = torch.full((NSPEC + 1,), 0.95, device=g.device)
    p[-1] = 1.0
    saved = topp.split_top_p_override
    try:
        topp.split_top_p_override = None
        ref = topp.apply_top_k_top_p_triton(logits.clone(), None, p)
        installed = akr_sampling.install_top_p(VOCAB)
        try:
            from amd_kernels.sampling import top_p_mask_common as masks
        except ImportError:
            assert not installed
        else:
            supported = (
                hasattr(masks, "warmup_top_p_mask")
                and hasattr(masks, "top_p_mask_unsupported_reason")
                and masks.available()
                and (VOCAB,) in masks.top_p_mask_shapes()
            )
            assert installed == supported
        got = topp.apply_top_k_top_p_triton(logits, None, p)
        assert torch.equal(got.view(torch.int32), ref.view(torch.int32))
    finally:
        topp.split_top_p_override = saved


def _markov_spec(device, greedy: bool, seed: int = 0):
    """The DSpark speculator's state the Markov launches read, one request
    (random Markov weights at the release draft's shapes, the same on every
    rank: replicated)."""
    from types import SimpleNamespace

    g = torch.Generator(device=device).manual_seed(4242 + seed)
    w1 = _randn(g, VOCAB, 512, scale=0.05)
    w2 = _randn(g, VOCAB, 512, scale=0.05)
    head = SimpleNamespace(
        markov_w1=SimpleNamespace(weight=w1), markov_w2=SimpleNamespace(weight=w2)
    )
    ids = torch.randint(0, VOCAB, (16,), generator=g, device=device, dtype=torch.int32)
    return SimpleNamespace(
        num_speculative_steps=NSPEC,
        model=SimpleNamespace(model=SimpleNamespace(markov_head=head)),
        input_buffers=SimpleNamespace(input_ids=ids),
        _anchor_idx=torch.zeros(1, dtype=torch.int64, device=device),
        draft_tokens=torch.full((1, NSPEC), -1, dtype=torch.int64, device=device),
        sample_idx_mapping=torch.zeros(NSPEC, dtype=torch.int64, device=device),
        sample_pos=torch.arange(1000, 1000 + NSPEC, dtype=torch.int64, device=device),
        temperature=torch.ones(1, dtype=torch.float32, device=device),
        seeds=torch.full((1,), 1234 + seed, dtype=torch.int64, device=device),
        draft_logits=None
        if greedy
        else SimpleNamespace(
            values=torch.full((1, NSPEC, VOCAB), float("nan"), dtype=bf, device=device),
            row_mapping=None,
        ),
    )


def _fresh(spec):
    """``spec`` with its own output buffers (tokens, draft logits cache)."""
    from types import SimpleNamespace

    out = SimpleNamespace(**vars(spec))
    out.draft_tokens = torch.full_like(spec.draft_tokens, -1)
    if spec.draft_logits is not None:
        out.draft_logits = SimpleNamespace(
            values=torch.full_like(spec.draft_logits.values, float("nan")),
            row_mapping=None,
        )
    return out


def _markov_check(monkeypatch, tp_size, pp_size, rank, distributed_init_port, bench):
    device = _init_worker(monkeypatch, tp_size, pp_size, rank, distributed_init_port)

    from vllm.distributed import tensor_model_parallel_all_gather

    from vllm.models.kimi_k3.amd.ops import markov_sample
    from vllm.models.kimi_k3.amd.specialized_decode.draft import markov
    from vllm.models.kimi_k3.amd.specialized_decode.draft.runtime import DraftRunner

    def gather(x):
        return tensor_model_parallel_all_gather(x, -1)

    runner = DraftRunner(device, INTER)
    nv = VOCAB // tp_size
    st = markov.MarkovState(
        device, NSPEC, nv, *runner.markov_mbox(markov.region_bytes(NSPEC, VOCAB))
    )

    def case(greedy, seed):
        spec = _markov_spec(device, greedy, seed)
        g = torch.Generator(device=device).manual_seed(99 + seed)
        # the gathered base logits (the same on every rank), this rank's shard
        base = _randn(g, NSPEC, VOCAB, scale=3.0)
        local = base[:, rank * nv : (rank + 1) * nv].contiguous()
        ref = _fresh(spec)
        assert markov_sample.run(
            ref, 1, base.view(1, NSPEC, VOCAB), (rank, tp_size, gather)
        )
        return spec, local, ref

    def same(got, ref):
        if not torch.equal(got.draft_tokens, ref.draft_tokens):
            return False
        return ref.draft_logits is None or torch.equal(
            got.draft_logits.values, ref.draft_logits.values
        )

    for greedy in (False, True):
        for seed in range(3):
            spec, local, ref = case(greedy, seed)
            sharded = _fresh(spec)
            assert markov_sample.run(
                sharded, 1, local.unsqueeze(0), (rank, tp_size, gather), local_base=True
            )
            assert same(sharded, ref), (greedy, seed, "local base logits")
            packed = _fresh(spec)
            assert markov_sample.run(
                packed,
                1,
                local.unsqueeze(0),
                (rank, tp_size, gather),
                local_base=True,
                pack_last=True,
            )
            assert same(packed, ref), (greedy, seed, "combined logits and keys")
            got = _fresh(spec)
            runner.step_begin()
            markov.run(got, st, local, runner.epoch, rank)
            torch.accelerator.synchronize()
            assert (got.draft_tokens >= 0).all(), (greedy, seed, got.draft_tokens)
            assert torch.equal(got.draft_tokens, ref.draft_tokens), (
                greedy, seed, got.draft_tokens, ref.draft_tokens,
            )  # fmt: skip
            assert same(got, ref), (greedy, seed, "draft logits differ")
            toks = [torch.empty_like(got.draft_tokens) for _ in range(tp_size)]
            dist.all_gather(toks, got.draft_tokens)
            assert all(torch.equal(toks[0], t) for t in toks), "ranks disagree"

    # one graph each (the epoch bump with it), replayed: every replay the same
    # tokens and draft logits
    for greedy in (False, True):
        spec, local, ref = case(greedy, 7)
        got = _fresh(spec)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            runner.step_begin()
            markov.run(got, st, local, runner.epoch, rank)
        bad = 0
        for _ in range(200):
            got.draft_tokens.fill_(-1)
            if got.draft_logits is not None:
                got.draft_logits.values.fill_(float("nan"))
            graph.replay()
            bad += not same(got, ref)
        assert bad == 0, f"greedy {greedy}: {bad} of 200 replays differ"
        if not bench:
            continue
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        dist.barrier()
        e0.record()
        for _ in range(100):
            graph.replay()
        e1.record()
        torch.accelerator.synchronize()
        if rank == 0:
            us = e0.elapsed_time(e1) * 1000 / 100
            kind = "greedy" if greedy else "probabilistic + cache"
            print(f"BENCH markov persistent ({kind}, 7 steps) us={us:.1f}", flush=True)
    if bench:
        # Ray forwards a worker's prints asynchronously: stay until they are out
        time.sleep(5)


@ray.remote(num_gpus=1, max_calls=1)
def _markov_worker(monkeypatch, tp_size, pp_size, rank, distributed_init_port):
    _markov_check(monkeypatch, tp_size, pp_size, rank, distributed_init_port, False)


@ray.remote(num_gpus=1, max_calls=1)
def _markov_bench_worker(monkeypatch, tp_size, pp_size, rank, distributed_init_port):
    _markov_check(monkeypatch, tp_size, pp_size, rank, distributed_init_port, True)


@needs_gfx950
@needs_ll_allreduce
@multi_gpu_test(num_gpus=8)
def test_markov_tp8_tokens_equal_the_stock_lever(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The persistent Markov launch samples the stock lever's (MARKOV +
    MARKOVTP) tokens and draft logits bitwise, probabilistic and greedy, the
    ranks agree, and a captured graph replays them."""
    multi_process_parallel(monkeypatch, 8, 1, _markov_worker)


@needs_gfx950
@needs_ll_allreduce
@multi_gpu_test(num_gpus=8)
@pytest.mark.skipif(
    __import__("os").environ.get("DMONO_BENCH") != "1", reason="DMONO_BENCH=1 only"
)
def test_markov_tp8_bench(monkeypatch: pytest.MonkeyPatch) -> None:
    multi_process_parallel(monkeypatch, 8, 1, _markov_bench_worker)


def test_setup_markov_without_the_markov_module(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Where ``draft/markov.py`` cannot be imported, ``setup_markov`` keeps the
    stock lever's sampling, the Markov launch off or on."""
    from vllm.models.kimi_k3.amd.specialized_decode import draft
    from vllm.models.kimi_k3.amd.specialized_decode.draft import runtime

    monkeypatch.setitem(sys.modules, f"{draft.__name__}.markov", None)
    monkeypatch.delattr(draft, "markov", raising=False)
    monkeypatch.setenv(runtime.MARKOV_ENV, "0")
    assert runtime.DraftMono.setup_markov(None, None) == f"{runtime.MARKOV_ENV} not 1"
    monkeypatch.setenv(runtime.MARKOV_ENV, "1")
    why = runtime.DraftMono.setup_markov(None, None)
    assert why is not None and why.startswith("no persistent Markov launch here")


@ray.remote(num_gpus=1, max_calls=1)
def _bench_worker(
    monkeypatch: pytest.MonkeyPatch,
    tp_size: int,
    pp_size: int,
    rank: int,
    distributed_init_port: str,
) -> None:
    """Us a layer: a graph of the epoch bump + five chained launches (their
    weights 5 x 88 MB, past the LLC), the mean of 100 replays."""
    device = _init_worker(monkeypatch, tp_size, pp_size, rank, distributed_init_port)

    from vllm.models.kimi_k3.amd.specialized_decode.draft.runtime import DraftRunner

    runner = DraftRunner(device, INTER)
    ws = [_weights(rank, device, seed=i) for i in range(5)]
    for s in (7, 8, 14, 16, 1):
        attn, res_in = _inputs(rank, device, s)
        res = [torch.empty_like(res_in) for _ in range(2)]
        outs = [torch.empty_like(res_in) for _ in range(2)]
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            runner.step_begin()
            r = res_in
            for i in range(5):
                _launch(runner, ws[i], attn, r, res[i % 2], outs[i % 2], i)
                r = res[i % 2]
        for _ in range(20):
            graph.replay()
        torch.accelerator.synchronize()
        dist.barrier()
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        for _ in range(100):
            graph.replay()
        e1.record()
        torch.accelerator.synchronize()
        us = e0.elapsed_time(e1) * 1000 / 100 / 5
        if rank == 0:
            print(f"BENCH draft_post s={s} us_per_layer={us:.1f}", flush=True)
        if s not in (7, 14):
            continue
        # a forward's launches with the heads in them: the first (layer 0's
        # head), four tails + the next head, the last tail (no attention)
        from vllm.models.kimi_k3.amd.specialized_decode.draft import kernel as dk

        ps = [_pre_inputs(rank, device, s, seed=i) for i in range(5)]
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            runner.step_begin()
            dk.draft_post_launch(
                _key(s, post=False, pre=True),
                res_in=res_in,
                w_nn=ws[0]["w_nn"],
                pre=ps[0],
                slot=0,
                **runner.args(),
            )
            r = res_in
            for i in range(5):
                last = i == 4
                dk.draft_post_launch(
                    _key(s, pre=not last),
                    attn=attn,
                    res_in=r,
                    res_out=res[i % 2],
                    out=outs[i % 2] if last else None,
                    pre=None if last else ps[i + 1],
                    slot=i + 1,
                    **ws[i],
                    **runner.args(),
                )
                r = res[i % 2]
        for _ in range(20):
            graph.replay()
        torch.accelerator.synchronize()
        dist.barrier()
        e0.record()
        for _ in range(100):
            graph.replay()
        e1.record()
        torch.accelerator.synchronize()
        us = e0.elapsed_time(e1) * 1000 / 100
        if rank == 0:
            print(
                f"BENCH heads chain s={s} us_per_forward={us:.1f} "
                f"(6 launches, {us / 5:.1f} a layer)",
                flush=True,
            )
        # the timeline builds in the same graph of five launches (each its
        # stamps): each point's CTAs from the launch's earliest CTA start,
        # after 20 warm replays
        from vllm.models.kimi_k3.amd.specialized_decode.draft import kernel as dk

        tls = [
            torch.zeros(dk.BLOCKS * dk.TL_POINTS, dtype=torch.int64, device=device)
            for _ in range(5)
        ]
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            runner.step_begin()
            r = res_in
            for i in range(5):
                dk.draft_post_launch(
                    _key(s, timeline=True),
                    attn=attn,
                    res_in=r,
                    res_out=res[i % 2],
                    out=outs[i % 2],
                    slot=i,
                    tl=tls[i],
                    **ws[i],
                    **runner.args(),
                )
                r = res[i % 2]
        for _ in range(20):
            graph.replay()
        torch.accelerator.synchronize()
        if rank == 0:
            prev_end = None
            for i in (1, 2, 3):
                st = tls[i].view(dk.BLOCKS, dk.TL_POINTS).cpu()
                t0 = st[:, 0][st[:, 0] > 0].min()
                row = []
                for k in range(dk.TL_POINTS):
                    v = st[:, k][st[:, k] > 0]
                    if v.numel():
                        d = (v - t0).float() / 100
                        row.append(f"{k}:{d.median():.1f}/{d.max():.1f}")
                end = st.max()
                gap = (t0 - prev_end).item() / 100 if prev_end is not None else 0.0
                prev_end = end
                print(
                    f"BENCH graph timeline layer {i} gap {gap:.1f} us, "
                    "point:median/max " + " ".join(row),
                    flush=True,
                )
    assert not runner.health.any() and not runner.flags.any()
    time.sleep(5)


@needs_gfx950
@multi_gpu_test(num_gpus=8)
@pytest.mark.skipif(
    __import__("os").environ.get("DMONO_BENCH") != "1", reason="DMONO_BENCH=1 only"
)
def test_draft_post_tp8_bench(monkeypatch: pytest.MonkeyPatch) -> None:
    multi_process_parallel(monkeypatch, 8, 1, _bench_worker)


def test_markov_cache_read_layout() -> None:
    from vllm.models.kimi_k3.amd.specialized_decode.draft import cache_read
    from vllm.v1.worker.gpu.spec_decode.draft_logits import DraftLogitsCache

    rows = DraftLogitsCache(1, NSPEC, VOCAB, dtype=bf, fill=0.0, device="cpu")
    cache = rows.values
    mapping = torch.zeros(1, dtype=torch.int32, device="cpu")
    valid = cache_read.supports_cache
    assert valid(cache, rows.row_mapping) and valid(cache, mapping)
    assert not valid(cache, mapping.to(device="meta"))
    assert not valid(cache.half(), None)
    assert not valid(cache[:, :-1], None)
    assert not valid(cache[:, :, :-1], None)
    assert not valid(cache.expand(2, -1, -1), None)
    assert not valid(cache, mapping.long())
    assert not valid(cache, mapping.expand(2))
    misaligned = cache.new_empty(cache.numel() + 1)[1:].view_as(cache)
    assert misaligned.is_contiguous() and not valid(misaligned, None)
    padded = cache.new_empty((1, NSPEC, VOCAB + 1))[:, :, :-1]
    assert not valid(padded, None)
    assert not valid(cache.as_strided(cache.size(), (1, VOCAB, 1)), None)
    assert cache_read.WORDS * 8 == 589824
    assert cache_read.FAN_WORDS == cache_read.WORDS + (NSPEC - 1) * 8 * 160


def test_markov_cache_read_levels() -> None:
    from vllm.models.kimi_k3.amd.specialized_decode.draft import cache_read, runtime

    words = runtime._markov_exchange_words
    for level, size in enumerate((64, 1536, 73728, 81408)):
        count = words(chain=level >= 1, cache_read=level >= 2, fan=level == 3)
        assert count == size and count * 8 <= runtime.MARKOV_BYTES
    with pytest.raises(ValueError, match="Invalid Markov"):
        words(chain=True, cache_read=False, fan=True)
    with pytest.raises(ValueError, match="Invalid Markov"):
        words(chain=False, cache_read=True, fan=True)
    # Each direct-vote row has 80 reader segments of 16 producers.
    offset = cache_read.WORDS
    for step in range(NSPEC - 1):
        for reader in range(80):
            rank, stripe = divmod(reader, 10)
            first = cache_read.WORDS + 1280 * step + 160 * rank + 16 * stripe
            assert first == offset
            offset += 16
    assert offset == cache_read.FAN_WORDS


def test_markov_final_vote_layout() -> None:
    """The last vote consumes disjoint producer and reader words before logits."""
    from vllm.models.kimi_k3.amd.specialized_decode.draft import cache_read

    scores = {rank * 240 + producer for rank in range(8) for producer in range(160)}
    acks = {rank * 240 + 160 + k for rank in range(8) for k in range(80)}
    assert not scores & acks
    assert scores | acks == set(range(cache_read.FINAL_WORDS))
    assert cache_read.FINAL_WORDS <= 2048
    # Each reader must observe the last keys of its own logit segment.
    paced = [(k // 10) * 240 + (k % 10) * 16 + i for k in range(80) for i in range(16)]
    assert paced == sorted(scores)

    # The smallest valid payload beats an ACK. Stale high bits must win
    # over any current score and force another poll, even at tag wrap.
    assert 0x3FFFF - (VOCAB - 1) > 0
    for epoch in (0, 1, 0x3FFE):
        expected = epoch << 50
        valid = expected | ((1 << 50) - 1)
        for stale in (0x3FFF, (epoch - 1) % 0x3FFF):
            best = max(valid ^ expected, (stale << 50) ^ expected)
            assert best >> 50


def test_markov_cache_read_weights() -> None:
    from vllm.models.kimi_k3.amd.specialized_decode.draft.cache_read import (
        supports_weight,
    )

    # Only metadata is inspected. Avoid allocating the 160 MiB matrix.
    device = torch.device("meta")
    w = torch.empty((VOCAB, 512), device=device, dtype=bf)
    assert supports_weight(w, device)
    assert not supports_weight(None, device)
    assert not supports_weight(w, torch.device("cpu"))
    assert not supports_weight(w.float(), device)
    assert not supports_weight(w[: VOCAB // 8], device)
    assert not supports_weight(w[:, :256].contiguous(), device)
    assert not supports_weight(w.T.contiguous().T, device)


def _compact_exchange_checks(
    runner,
    comm,
    markov_sample,
    device,
    rank,
    cpu_group,
    repeats=64,
    skew_ms=5,
    *,
    chain=False,
    cache_read=False,
    fan=False,
):
    """Alternate two graphs sharing only the runner's exchange state."""
    exchange = runner.make_key_exchange(chain=chain, cache_read=cache_read, fan=fan)
    inbox, peers, owner, epoch = exchange
    size = 73728 if cache_read else 6 * 256 if chain else 64
    if fan:
        size += 6 * 8 * 160
    assert inbox.shape == (size,) and peers.shape == (8,)
    assert not (inbox.view(torch.int64) != -1).any()
    assert not (owner != -1).any() and epoch.item() == 0
    assert int(peers[rank].item()) == inbox.data_ptr()
    guard = runner.markov_mbox((size + 64) * 8)[0][size:].view(torch.int64)
    assert not (guard != -1).any()
    tag = 0x3FFA
    epoch.fill_(tag)  # Cross the 14-bit wrap on the fifth invocation.

    def gather(x):
        raw = x.view(-1, x.shape[-1]).view(torch.int32)
        assert comm.should_custom_ag(raw)
        result = comm.custom_all_gather(raw, dim=1)
        assert result is not None
        return result.view(x.dtype).view(*x.shape[:-1], -1)

    def sample(spec, local, direct):
        assert markov_sample.run(
            spec,
            1,
            local,
            (rank, 8, gather),
            local_base=True,
            pack_last=direct,
            exchange=exchange if direct else None,
        )

    def check_state(expected):
        assert epoch.item() == expected
        if chain:
            words = inbox[: 6 * 256].view(torch.int64).reshape(6, 256)
            if cache_read:
                raw = inbox.view(torch.int64)
                tag = (expected - 1) % 0x3FFF
                assert ((raw[2048:73728] >> 32) == tag).all()
                assert (owner == -1).all()
                if fan:
                    final = raw[:1920].reshape(8, 240)
                    assert (((final >> 50) & 0x3FFF) == tag).all()
                    assert (final[:, 160:] & ((1 << 50) - 1) == 0).all()
                    assert (raw[1920:2048] == -1).all() and (guard == -1).all()
                    packets = raw[73728:].reshape(6, 8, 160)
                    assert (((packets >> 50) & 0x3FFF) == tag).all()
                    producers = torch.arange(8 * 160, device=device).reshape(8, 160)
                    for scores in (packets, final[:, :160]):
                        tokens = 0x3FFFF - (scores & 0x3FFFF)
                        assert (tokens // 128 == producers).all()
                    return
                final = raw[6 * 256 : 7 * 256]
                assert ((final[:248] >> 50) & 0x3FFF == tag).all()
                assert (final[160:240] & ((1 << 50) - 1) == 0).all()
                assert (raw[6 * 256 + 248 : 2048] == -1).all()
            used = (expected - 1) % 0x3FFF
            assert (((words[:, :168] >> 50) & 0x3FFF) == used).all()
            assert (words[:, 168:] == -1).all() and (guard == -1).all()
            return
        assert (owner[1:7] == expected).all()
        assert owner[0].item() == owner[7].item() == -1
        words = inbox.view(torch.int64).reshape(8, 8)
        assert (((words[1:7] >> 50) & 0x3FFF) == expected).all()
        assert (words[0] == -1).all() and (words[7] == -1).all()
        assert (guard == -1).all()

    def check_result(got, ref):
        assert torch.equal(got.draft_tokens, ref.draft_tokens)
        if ref.draft_logits is not None:
            assert torch.equal(
                got.draft_logits.values.view(torch.int16),
                ref.draft_logits.values.view(torch.int16),
            )

    pairs = []
    rng = torch.Generator(device=device).manual_seed(2232 + rank)
    for index, greedy in enumerate((False, not chain)):
        spec = _markov_spec(device, greedy, seed=142 + index)
        ref, got = _fresh(spec), _fresh(spec)
        if cache_read and index:
            mapping = torch.zeros(1, dtype=torch.int32, device=device)
            ref.draft_logits.row_mapping = got.draft_logits.row_mapping = mapping
        local = _randn(rng, 1, NSPEC, VOCAB // 8)
        sample(ref, local, False)
        # No eager direct invocation. Compile the variant during capture,
        # as the graph-only lever does, without running a peer wait.
        graph = torch.cuda.CUDAGraph()
        with comm.capture(), torch.cuda.graph(graph):
            sample(got, local, True)
        assert epoch.item() == tag
        pairs.append((ref, got, local, graph))

    for iteration in range(repeats):
        which = (0, 1, 1, 0)[iteration % 4]
        ref, got, local, graph = pairs[which]
        local.normal_(generator=rng)
        ref.input_buffers.input_ids[0] = (iteration * 11329) % VOCAB
        ref.seeds.fill_(33426 + iteration)
        ref.sample_pos.add_(1)
        ref.temperature.fill_(0.65 if iteration % 3 else 1.0)
        got.draft_tokens.fill_(-1)
        if got.draft_logits is not None:
            got.draft_logits.values.fill_(float("nan"))
        if fan and iteration % 4 == 1:
            # A gap defeats the fast consecutive-position check.
            ref.sample_pos[3].add_(5)
        sample(ref, local, False)
        torch.accelerator.synchronize()
        dist.barrier(group=cpu_group)
        if iteration < 16 and rank == iteration % 8:
            time.sleep(skew_ms / 1000)
        graph.replay()
        tag = (tag + 1) % 0x3FFF
        check_state(tag)
        check_result(got, ref)
        if iteration:
            other_ref, other_got, _, _ = pairs[1 - which]
            check_result(other_got, other_ref)

    # Exercise the final collective's reuse guarantee with back-to-back
    # launches and no host-side barrier between different graphs.
    for _ in range(repeats):
        for _, _, _, graph in pairs:
            graph.replay()
            tag = (tag + 1) % 0x3FFF
    check_state(tag)
    for ref, got, _, _ in pairs:
        check_result(got, ref)
    dist.barrier(group=cpu_group)


@ray.remote(num_gpus=1, max_calls=1)
def _compact_exchange_worker(
    monkeypatch, tp_size, pp_size, rank, distributed_init_port
):
    device = _init_worker(monkeypatch, tp_size, pp_size, rank, distributed_init_port)
    from vllm.distributed import get_tp_group
    from vllm.distributed.device_communicators.aiter_custom_all_reduce import (
        AiterCustomAllreduce,
    )

    from vllm.models.kimi_k3.amd.ops import markov_sample
    from vllm.models.kimi_k3.amd.specialized_decode.draft.runtime import DraftRunner

    cpu_group = get_tp_group().cpu_group
    runner = DraftRunner(device, INTER)
    comm = AiterCustomAllreduce(cpu_group, device)
    try:
        _compact_exchange_checks(runner, comm, markov_sample, device, rank, cpu_group)
        torch.accelerator.synchronize()
        dist.barrier(group=cpu_group)
        runner.markov_mbox(6 * 256 * 8)[0].view(torch.int64).fill_(-1)
        torch.accelerator.synchronize()
        dist.barrier(group=cpu_group)
        _compact_exchange_checks(
            runner, comm, markov_sample, device, rank, cpu_group, chain=True
        )
        torch.accelerator.synchronize()
        dist.barrier(group=cpu_group)
        runner.markov_mbox(589824)[0].view(torch.int64).fill_(-1)
        torch.accelerator.synchronize()
        dist.barrier(group=cpu_group)
        _compact_exchange_checks(
            runner,
            comm,
            markov_sample,
            device,
            rank,
            cpu_group,
            chain=True,
            cache_read=True,
        )
        torch.accelerator.synchronize()
        dist.barrier(group=cpu_group)
        runner.markov_mbox(651264)[0].view(torch.int64).fill_(-1)
        torch.accelerator.synchronize()
        dist.barrier(group=cpu_group)
        _compact_exchange_checks(
            runner,
            comm,
            markov_sample,
            device,
            rank,
            cpu_group,
            chain=True,
            cache_read=True,
            fan=True,
        )
    finally:
        comm.close()
        runner.peers.close()


@needs_gfx950
@multi_gpu_test(num_gpus=8)
def test_compact_markov_exchange_tp8(monkeypatch: pytest.MonkeyPatch) -> None:
    """Two graphs swap execution order and wrap the shared tag under rank skew."""
    multi_process_parallel(monkeypatch, 8, 1, _compact_exchange_worker)

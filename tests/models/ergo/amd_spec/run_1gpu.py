# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Layer tests + microbenchmarks of Ergo routes ergo_lm_head, ergo_draft_attention
and ergo_draft_context_store on one gfx950 GPU at TP8 shard shapes (route on vs
the stock path, eager and CUDA-graph replay).

python run_1gpu.py [lm_head|attention|store|all] [log]
"""

import sys

import torch

from tests.models.ergo.amd_spec.common import (
    cmp,
    init_dist,
    log,
    time_graph,
    vllm_config,
)

LOG = sys.argv[2] if len(sys.argv) > 2 else ""
WHAT = sys.argv[1] if len(sys.argv) > 1 else "all"
DECODE_M = (28, 72, 144, 288)
PREFILL_M = (2048, 16384)
BF = torch.bfloat16


def test_lm_head():
    """ParallelLMHead [32768, 8192] (one TP8 rank's shard) + LogitsProcessor:
    shuffled quant method vs the stock one on the same weights."""
    from vllm.model_executor.layers.logits_processor import LogitsProcessor
    from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
    from vllm.models.ergo.amd import akr_spec

    torch.manual_seed(0)
    stock = ParallelLMHead(32768, 8192, params_dtype=BF).cuda()
    stock.weight.data.normal_(0, 0.02)
    route = ParallelLMHead(32768, 8192, params_dtype=BF).cuda()
    route.weight.data.copy_(stock.weight.data)
    akr_spec.install_lm_head_method(route)
    assert isinstance(route.quant_method, akr_spec.ErgoShuffledLmHeadMethod)
    route.quant_method.process_weights_after_loading(route)
    assert route.akr_shuffled
    assert not torch.equal(route.weight, stock.weight)  # permuted in place
    lp = LogitsProcessor(32768)
    for m in DECODE_M + PREFILL_M:
        x = (torch.randn(m, 8192, device="cuda") * 0.5).to(BF)
        ref = (x.float() @ stock.weight.float().t())
        a, b = lp(stock, x), lp(route, x)
        r_stock, r_route = cmp(a, ref), cmp(b, ref)
        r_pair = cmp(b, a)
        ok = r_route["cos"] > 0.99999 and r_route["rel_l2"] <= max(
            1e-3, 1.05 * r_stock["rel_l2"]
        )
        # graph replay with new inputs equals eager
        xs = x.clone()
        out = {}

        def run():
            out["y"] = lp(route, xs)

        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        run()
        with torch.cuda.graph(g):
            run()
        x2 = (torch.randn(m, 8192, device="cuda") * 0.5).to(BF)
        xs.copy_(x2)
        g.replay()
        torch.cuda.synchronize()
        graph_eq = torch.equal(out["y"], lp(route, x2))
        ok &= graph_eq
        # two weight copies so every call reads HBM (2 x 537 MB > MALL)
        t_s = time_graph(lambda: lp(stock, x), inner=1)
        t_r = time_graph(lambda: lp(route, x), inner=1)
        log(
            LOG,
            f"lm_head M={m}: route vs fp32 {r_route} | stock vs fp32 rel_l2 "
            f"{r_stock['rel_l2']:.2e} | route vs stock cos {r_pair['cos']:.7f} | "
            f"graph==eager {graph_eq} | stock {t_s:.1f} us route {t_r:.1f} us "
            f"x{t_s / t_r:.2f} | {'PASS' if ok else 'FAIL'}",
        )
        assert ok


def _attn_setup(num_reqs, ql, ctx, block=64, causal=True):
    """A real DFlashQwen3Attention (8 q / 1 kv head of 128, SWA 32768: one TP8
    rank of Ergo-dspark), its TRITON_ATTN cache and decode metadata."""
    from vllm.config import set_current_vllm_config
    from vllm.config.attention import AttentionConfig
    from vllm.model_executor.models.qwen3_dflash import DFlashQwen3Attention
    from vllm.v1.attention.backends.registry import AttentionBackendEnum
    from vllm.v1.attention.backends.triton_attn import (
        NUM_PAR_SOFTMAX_SEGMENTS,
        TritonAttentionMetadata,
    )

    cfg = vllm_config(
        attention_config=AttentionConfig(backend=AttentionBackendEnum.TRITON_ATTN)
    )
    name = f"model.layers.64.self_attn.{num_reqs}_{ql}_{ctx}"
    with set_current_vllm_config(cfg):
        mod = DFlashQwen3Attention(
            hidden_size=8192,
            num_heads=8,
            num_kv_heads=1,
            rope_parameters={"rope_theta": 1e6, "rope_type": "default"},
            max_position=1 << 20,
            head_dim=128,
            rms_norm_eps=1e-12,
            sliding_window=32768,
            causal=causal,
            prefix=name,
        ).cuda().to(BF)
    for p in mod.parameters():
        p.data.normal_(0, 0.02)
    mod.q_norm.weight.data.fill_(1.0)
    mod.k_norm.weight.data.fill_(1.0)
    blocks_per = (ctx + block - 1) // block
    nblocks = num_reqs * blocks_per + 1
    cache = (torch.randn(nblocks, 1, block, 256, device="cuda") * 0.5).to(BF)
    mod.attn.kv_cache = cache
    perm = torch.randperm(nblocks - 1, device="cuda")[: num_reqs * blocks_per] + 1
    bt = perm.view(num_reqs, blocks_per).int()
    seq = torch.full((num_reqs,), ctx, dtype=torch.int32, device="cuda")
    qsl = torch.arange(0, num_reqs * ql + 1, ql, dtype=torch.int32, device="cuda")
    tok = num_reqs * ql
    md = TritonAttentionMetadata(
        num_actual_tokens=tok,
        max_query_len=ql,
        query_start_loc=qsl,
        max_seq_len=ctx,
        seq_lens=seq,
        block_table=bt,
        seq_threshold_3D=128,
        num_par_softmax_segments=NUM_PAR_SOFTMAX_SEGMENTS,
        softmax_segm_output=torch.empty(
            tok, 8, NUM_PAR_SOFTMAX_SEGMENTS, 128, device="cuda"
        ),
        softmax_segm_max=torch.empty(tok, 8, NUM_PAR_SOFTMAX_SEGMENTS, device="cuda"),
        softmax_segm_expsum=torch.empty(
            tok, 8, NUM_PAR_SOFTMAX_SEGMENTS, device="cuda"
        ),
        causal=causal,
    )
    # the query block's slots: the last ql positions of each request
    pos = (seq.long().unsqueeze(1) - ql + torch.arange(ql, device="cuda")).flatten()
    rows = torch.arange(num_reqs, device="cuda").repeat_interleave(ql)
    slots = bt.long()[rows, pos // block] * block + pos % block
    return cfg, mod, name, md, pos, slots


def test_attention():
    from vllm.config import set_current_vllm_config
    from vllm.forward_context import set_forward_context
    from vllm.models.ergo.amd import akr_spec

    for m, k in ((28, 6), (72, 8), (144, 8), (288, 8)):
        n, ql = m // (k + 1), k
        cfg, mod, name, md, pos, slots = _attn_setup(n, ql, 40000)
        hidden = (torch.randn(n * ql, 8192, device="cuda") * 0.5).to(BF)
        handle = akr_spec.DraftAttention(mod, ql, 64)
        reason = akr_spec.draft_attention_reason(mod, ql)
        assert reason is None, reason
        q_rows = torch.empty(n * ql, 8, 128, dtype=BF, device="cuda")
        served = akr_spec._draft_attention_call_reason(
            handle, q_rows, md, mod.attn.kv_cache
        )
        assert served is None, served  # the route serves, no stock fallback
        with set_current_vllm_config(cfg), set_forward_context(
            {name + ".attn": md}, cfg, slot_mapping={name + ".attn": slots}
        ):
            mod.akr_draft_attention = mod.attn.akr_draft_attention = None
            cache0 = mod.attn.kv_cache.clone()
            ref = mod(pos, hidden)
            cache_ref = mod.attn.kv_cache.clone()
            mod.attn.kv_cache.copy_(cache0)
            mod.akr_draft_attention = mod.attn.akr_draft_attention = handle
            out = mod(pos, hidden)
            cache_eq = torch.equal(mod.attn.kv_cache, cache_ref)
            r = cmp(out, ref)
            # graph capture / replay with new hidden states
            hs = hidden.clone()
            res = {}

            def run():
                res["y"] = mod(pos, hs)

            run()
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                run()
            h2 = (torch.randn_like(hidden.float()) * 0.5).to(BF)
            hs.copy_(h2)
            g.replay()
            torch.cuda.synchronize()
            graph_eq = torch.equal(res["y"], mod(pos, h2))
            mod.akr_draft_attention = mod.attn.akr_draft_attention = None
            t_s = time_graph(lambda: mod(pos, hidden))
            mod.akr_draft_attention = mod.attn.akr_draft_attention = handle
            t_r = time_graph(lambda: mod(pos, hidden))
        ok = r["cos"] > 0.9999 and r["rel_l2"] < 5e-3 and cache_eq and graph_eq
        log(
            LOG,
            f"draft_attention M={m} (n={n} ql={ql} ctx=40000): route vs stock {r} | "
            f"cache equal {cache_eq} | graph==eager {graph_eq} | layer stock "
            f"{t_s:.1f} us route {t_r:.1f} us x{t_s / t_r:.2f} | "
            f"{'PASS' if ok else 'FAIL'}",
        )
        assert ok


def test_store():
    """DFlashQwen3Model.precompute_and_store_context_kv with 5 real TRITON_ATTN
    draft layers: the context-store route vs the stock chain, cache bytes."""
    from vllm.config import set_current_vllm_config
    from vllm.model_executor.models.qwen3_dflash import DFlashQwen3Model
    from vllm.models.ergo.amd import akr_spec

    rows_all = (28, 72, 144, 288) + PREFILL_M
    nblocks = (max(rows_all) // 64 + 2) * 2
    layers, cfg = [], None
    for i in range(5):
        cfg, mod, name, md, _, _ = _attn_setup(1, 6, 64, block=64)
        mod.attn.kv_cache = torch.zeros(nblocks, 1, 64, 256, dtype=BF, device="cuda")
        layers.append(mod)
    inner = DFlashQwen3Model.__new__(DFlashQwen3Model)
    torch.nn.Module.__init__(inner)

    class _L(torch.nn.Module):
        def __init__(self, a):
            super().__init__()
            self.self_attn = a

    inner.layers = torch.nn.ModuleList(_L(a) for a in layers)
    with set_current_vllm_config(cfg):
        for a in layers:
            a.qkv_proj.weight.data.normal_(0, 0.02)
            a.k_norm.weight.data.normal_(1.0, 0.1)
        inner.hidden_norm = torch.nn.Module()
        from vllm.model_executor.layers.layernorm import RMSNorm

        inner.hidden_norm = RMSNorm(8192, eps=1e-12).cuda().to(BF)
        inner.hidden_norm.weight.data.normal_(1.0, 0.1)
        inner.use_aux_hidden_state = False
        inner._context_kv_proj = None
        inner._build_fused_kv_buffers()
    reason = akr_spec.context_store_reason(inner)
    assert reason is None, reason
    store = akr_spec.ContextStore(inner)
    inner.akr_context_store = store
    akr_spec.warm_up_context_store(inner, torch.device("cuda"))
    for m in rows_all:
        x = (torch.randn(m, 8192, device="cuda")).to(BF)
        pos = torch.randint(0, 1 << 19, (m,), device="cuda")
        slots = torch.randperm(nblocks * 64, device="cuda")[:m]
        slots[::7] = -1
        caches = [a.attn.kv_cache for a in layers]
        for c in caches:
            c.zero_()
        inner.akr_context_store = None
        inner.precompute_and_store_context_kv(x, pos, slots)
        ref = [c.clone() for c in caches]
        for c in caches:
            c.zero_()
        inner.akr_context_store = store
        served = store.num_served
        inner.precompute_and_store_context_kv(x, pos, slots)
        assert store.num_served == served + 1  # the route served, no fallback
        bit = sum((c == r).sum().item() for c, r in zip(caches, ref)) / sum(
            c.numel() for c in caches
        )
        maxd = max((c.float() - r.float()).abs().max().item() for c, r in zip(caches, ref))
        # graph replay (decode sizes are captured in the draft graph)
        graph_eq = True
        if m <= 288:
            xs, ps = x.clone(), pos.clone()
            run = lambda: inner.precompute_and_store_context_kv(xs, ps, slots)  # noqa
            run()
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                run()
            x2 = torch.randn_like(x.float()).to(BF)
            xs.copy_(x2)
            for c in caches:
                c.zero_()
            g.replay()
            torch.cuda.synchronize()
            got = [c.clone() for c in caches]
            for c in caches:
                c.zero_()
            inner.akr_context_store = None
            inner.precompute_and_store_context_kv(x2, ps, slots)
            graph_eq = all(torch.equal(a, b) for a, b in zip(got, caches))
            inner.akr_context_store = store
        inner.akr_context_store = None
        t_s = time_graph(lambda: inner.precompute_and_store_context_kv(x, pos, slots))
        inner.akr_context_store = store
        t_r = time_graph(lambda: inner.precompute_and_store_context_kv(x, pos, slots))
        ok = bit == 1.0 and graph_eq
        log(
            LOG,
            f"context_store M={m}: cache bit-equal {bit:.6f} max|d| {maxd} | "
            f"graph==stock {graph_eq} | layer (fused K/V GEMM + store) stock "
            f"{t_s:.1f} us route {t_r:.1f} us x{t_s / t_r:.2f} | "
            f"{'PASS' if ok else 'FAIL'}",
        )
        assert ok


if __name__ == "__main__":
    from vllm.config import set_current_vllm_config

    with set_current_vllm_config(vllm_config()):
        init_dist()
        if WHAT in ("lm_head", "all"):
            test_lm_head()
        if WHAT in ("attention", "all"):
            test_attention()
        if WHAT in ("store", "all"):
            test_store()
    log(LOG, "DONE")

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""8-GPU layer tests + microbenchmarks of Ergo routes ergo_verify_sampler,
ergo_draft_markov_sharded and ergo_draft_markov (TP8, real ParallelLMHead /
LogitsProcessor / DSparkMarkovHead, vLLM's rejection_sample and DSpark Markov
loop as the stock path).

python run_8gpu.py [verify|draft|all] [log]
"""

import os
import sys
import types

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

WHAT = sys.argv[1] if len(sys.argv) > 1 else "all"
LOG = sys.argv[2] if len(sys.argv) > 2 else ""
BF = torch.bfloat16
V, VS, H, R = 262144, 32768, 8192, 40
SHAPES = ((4, 6), (8, 8), (16, 8), (32, 8))  # requests x k: M = 28, 72, 144, 288


def gen(seed):
    return torch.Generator(device="cuda").manual_seed(seed)


def _cpu_group():
    from vllm.distributed import get_tp_group

    return get_tp_group().cpu_group


def barrier():
    dist.barrier(group=_cpu_group())


def maxr(t: float) -> float:
    x = torch.tensor([t])
    dist.all_reduce(x, op=dist.ReduceOp.MAX, group=_cpu_group())
    return x.item()


def heads(rank):
    from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
    from vllm.models.ergo.amd import akr_spec

    stock = ParallelLMHead(V, H, params_dtype=BF).cuda()
    stock.weight.data.copy_(
        (torch.randn(VS, H, device="cuda", generator=gen(100 + rank)) * 0.03).to(BF)
    )
    route = ParallelLMHead(V, H, params_dtype=BF).cuda()
    route.weight.data.copy_(stock.weight.data)
    akr_spec.install_lm_head_method(route)
    route.quant_method.process_weights_after_loading(route)
    assert route.akr_shuffled
    return stock, route


def make_batch(n, k, seed):
    """A decode batch of n requests with k drafts each (k + 1 logits rows)."""
    g = np.random.default_rng(seed)
    m = n * (k + 1)
    slots = g.permutation(R)[:n]
    base = g.integers(1000, 200000, size=n)
    pos = np.concatenate([b + np.arange(k + 1) for b in base])
    b = types.SimpleNamespace(
        num_reqs=n,
        num_draft_tokens=n * k,
        has_structured_output_reqs=False,
        dcp_local_seq_lens=None,
        idx_mapping_np=slots.astype(np.int32),
        cu_num_logits_np=np.arange(0, m + 1, k + 1, dtype=np.int32),
    )
    c = lambda a, dt: torch.tensor(a, dtype=dt, device="cuda")  # noqa: E731
    b.idx_mapping = c(slots, torch.int32)
    b.cu_num_logits = c(b.cu_num_logits_np, torch.int32)
    b.logits_indices = torch.arange(m, device="cuda")
    b.input_ids = c(g.integers(0, V, size=m), torch.int32)
    b.positions = c(pos, torch.int64)
    b.expanded_idx_mapping = c(np.repeat(slots, k + 1), torch.int32)
    b.expanded_local_pos = c(np.tile(np.arange(k + 1), n), torch.int32)
    b.seq_lens = c(base + k + 1, torch.int32)
    return b


def make_sampler(seed):
    g = np.random.default_rng(seed)
    t = np.where(g.random(R) < 0.5, 0.0, 1.0).astype(np.float32)
    s = types.SimpleNamespace()
    gpu = lambda a, dt: types.SimpleNamespace(  # noqa: E731
        gpu=torch.tensor(a, dtype=dt, device="cuda"), np=a
    )
    s.sampling_states = types.SimpleNamespace(
        temperature=gpu(t, torch.float32),
        draft_temperature=gpu(t, torch.float32),
        seeds=gpu(g.integers(0, 1 << 62, size=R), torch.int64),
    )
    s.req_states = types.SimpleNamespace(
        prefill_len=gpu(np.full(R, 10, dtype=np.int32), torch.int32)
    )
    s.needs_logits_processing = np.zeros(R, dtype=bool)
    s.get_logprobs_dims = lambda idx: None
    s.thinking_budget_state = types.SimpleNamespace(enabled=False)
    return s


def test_verify(rank):
    from amd_kernels.sampling.rejection_synthetic_sharded_v262144_ranks8 import (
        make_comm,
        rejection_sample_sharded,
        warmup_rejection_sample_sharded,
    )

    from tests.models.ergo.amd_spec.common import log, time_eager, time_graph
    from vllm.distributed import get_tp_group
    from vllm.model_executor.layers.logits_processor import LogitsProcessor
    from vllm.models.ergo.amd import akr_spec
    from vllm.v1.worker.gpu.input_batch import get_num_sampled_and_rejected
    from vllm.v1.worker.gpu.spec_decode.draft_logits import DraftLogitsCache
    from vllm.v1.worker.gpu.spec_decode.rejection_sampler import (
        gather_draft_sampled,
        unconditional_to_conditional_rates,
    )
    from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import (
        rejection_sample,
    )

    stock_head, route_head = heads(rank)
    lp = LogitsProcessor(V)
    tp = get_tp_group()
    verify = akr_spec.ErgoVerifySampler.__new__(akr_spec.ErgoVerifySampler)
    verify.model = types.SimpleNamespace(
        compute_logits_local=lambda h: lp(route_head, h, skip_gather=True)
    )
    verify.comm = make_comm(
        tp.rank_in_group, tp.cpu_group, torch.device("cuda", torch.cuda.current_device())
    )
    warmup_rejection_sample_sharded(verify.comm, True)
    warmup_rejection_sample_sharded(verify.comm, False)
    verify.masked, verify.served = False, None
    verify.num_served = verify.num_declined = 0
    golden = [1.85, 2.52, 3.06, 3.44, 3.73, 3.96, 4.07, 4.28]
    for n, k in SHAPES:
        m = n * (k + 1)
        acc = [(golden[i] - 1) / (k) for i in range(k)]  # any rates in (0, 1)
        acc = [min(0.95, 0.9 - 0.05 * i) for i in range(k)]
        rates = torch.tensor(
            unconditional_to_conditional_rates(
                [float(np.prod(acc[: i + 1])) for i in range(k)]
            ),
            dtype=torch.float32,
            device="cuda",
        )
        verify.rates = rates
        full = DraftLogitsCache(R, k, V, dtype=BF, fill=0.0, device="cuda")
        full.values.copy_(
            (torch.randn(R, k, V, device="cuda", generator=gen(7)) * 3).to(BF)
        )
        shard = DraftLogitsCache(R, k, VS, dtype=BF, fill=0.0, device="cuda")
        shard.values.copy_(full.values[:, :, rank * VS : (rank + 1) * VS])
        sampler = make_sampler(11 + n)
        verify.sampler = sampler
        st = sampler.sampling_states
        prefill = sampler.req_states.prefill_len.gpu
        mism = tot = 0
        for step in range(4):
            batch = make_batch(n, k, 1000 * n + step)
            x = (torch.randn(m, H, device="cuda", generator=gen(step)) * 2).to(BF)

            def stock():
                logits = lp(stock_head, x)
                ds, pos = gather_draft_sampled(
                    batch.input_ids, batch.positions, batch.logits_indices,
                    batch.expanded_idx_mapping, batch.expanded_local_pos, prefill,
                )  # fmt: skip
                s, ns = rejection_sample(
                    logits, full, ds, batch.cu_num_logits, pos, batch.idx_mapping,
                    batch.expanded_idx_mapping, batch.expanded_local_pos,
                    st.temperature.gpu, st.seeds.gpu, k, rates,
                    draft_temperature=st.draft_temperature.gpu,
                )  # fmt: skip
                return (s,) + get_num_sampled_and_rejected(
                    ns, batch.seq_lens, batch.cu_num_logits, batch.idx_mapping,
                    prefill,
                )  # fmt: skip

            ref = stock()
            for cache in (full, shard):
                akr_spec._SPECULATOR = types.SimpleNamespace(draft_logits=cache)
                assert verify.ineligible(batch, m) is None
                assert verify.serve(x, batch)
                got = verify.take(batch)
                # tokens past num_sampled are unspecified
                valid = torch.arange(k + 1, device="cuda") < ref[1].unsqueeze(1)
                same = ((got.sampled == ref[0]) | ~valid).all(1) & (
                    got.num_sampled == ref[1]
                )
                if rank == 0 and not same.all() and step == 0:
                    i = int((~same).nonzero()[0])
                    print("MISMATCH", got.sampled[i].tolist(), ref[0][i].tolist(),
                          int(got.num_sampled[i]), int(ref[1][i]), flush=True)
                mism += int((~same).sum())
                tot += n
                assert torch.equal(got.num_rejected, ref[2])
            # the stock fallback reads a sharded cache through the gather
            gathered = akr_spec.gather_sharded_draft_logits(shard, batch)
            rows = gathered.row_mapping[batch.idx_mapping.long()].long()
            assert torch.equal(
                gathered.values[rows], full.values[batch.idx_mapping.long()]
            )
        # graph capture / replay of the route's chain (eager in serving)
        akr_spec._SPECULATOR = types.SimpleNamespace(draft_logits=full)
        xs = x.clone()
        ds, pos = gather_draft_sampled(
            batch.input_ids, batch.positions, batch.logits_indices,
            batch.expanded_idx_mapping, batch.expanded_local_pos, prefill,
        )  # fmt: skip
        out = {}

        def chain():
            local = lp(route_head, xs, skip_gather=True)
            out["s"] = rejection_sample_sharded(
                verify.comm, local, full.values, ds.long(), pos, batch.cu_num_logits,
                batch.idx_mapping, st.temperature.gpu, st.draft_temperature.gpu,
                st.seeds.gpu, rates,
            )[0]  # fmt: skip

        chain()
        torch.cuda.synchronize()
        barrier()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            chain()
        x2 = (torch.randn(m, H, device="cuda", generator=gen(99)) * 2).to(BF)
        xs.copy_(x2)
        g.replay()
        torch.cuda.synchronize()
        graph_s = out["s"].clone()
        chain()
        graph_eq = torch.equal(graph_s, out["s"])
        barrier()
        t_s = maxr(time_eager(stock))
        barrier()
        t_r = maxr(time_eager(lambda: verify.serve(x, batch)))
        verify.served = None
        barrier()
        t_g = maxr(time_graph(chain))
        if rank == 0:
            log(
                LOG,
                f"verify M={m} (n={n} k={k}): token mismatches {mism}/{tot} request-"
                f"steps (full and sharded draft cache) | graph==eager {graph_eq} | "
                f"eager stock (GEMM+all_gather+rejection_sample) {t_s:.1f} us, route "
                f"(shard GEMM+sharded sampler) {t_r:.1f} us x{t_s / t_r:.2f}; route "
                f"chain graph-replayed {t_g:.1f} us | "
                f"{'PASS' if mism == 0 and graph_eq else 'FAIL'}",
            )
        assert graph_eq


def make_spec(model, n_max, k, cache, seed):
    """A DSparkSpeculator with the draft-step state `_sample_sequential` reads
    (no model runner around it)."""
    from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator

    g = np.random.default_rng(seed)
    s = DSparkSpeculator.__new__(DSparkSpeculator)
    s.num_speculative_steps = k
    s.num_query_per_req = k
    s.max_num_reqs = R
    s._draft_topk = None
    s.model = model
    s.sample_from_anchor = True
    s.use_confidence_head = False
    s._fuse_markov_bias = True
    s._d2t_scatter_index = None
    s.draft_watermarker = None
    s.acceptance_estimator = None
    s.use_fp64_gumbel = False
    s.shared_head_dtype = None
    s.akr_markov = s.akr_sharded_markov = None
    s._step_cols = torch.arange(k, dtype=torch.int32, device="cuda")
    s.draft_logits = cache
    s.temperature = torch.tensor(
        np.where(g.random(R) < 0.5, 0.0, 1.0), dtype=torch.float32, device="cuda"
    )
    s.seeds = torch.tensor(g.integers(0, 1 << 62, size=R), device="cuda")
    s.sample_indices = torch.arange(R * k, device="cuda")
    s.input_buffers = types.SimpleNamespace(
        input_ids=torch.tensor(g.integers(0, V, size=R * k), dtype=torch.int32,
                               device="cuda")
    )  # fmt: skip
    s._anchor_idx = torch.arange(R, device="cuda") * k
    slots = torch.tensor(g.permutation(R), device="cuda")
    s.sample_idx_mapping = slots.repeat_interleave(k)
    s.sample_pos = (
        torch.tensor(g.integers(1000, 100000, size=R), device="cuda").repeat_interleave(k)
        + torch.arange(k, device="cuda").repeat(R) + 1
    )
    s.draft_tokens = torch.zeros(R, k, dtype=torch.int64, device="cuda")
    s.vllm_config = types.SimpleNamespace(
        model_config=types.SimpleNamespace(head_dtype=BF)
    )
    return s


def draft_model(rank, head):
    from vllm.model_executor.layers.logits_processor import LogitsProcessor
    from vllm.model_executor.models.qwen3_dspark import (
        DSparkMarkovHead,
        Qwen3DSparkForCausalLM,
    )

    class Draft(torch.nn.Module):
        compute_draft_logits = Qwen3DSparkForCausalLM.compute_draft_logits
        compute_draft_logits_local = Qwen3DSparkForCausalLM.compute_draft_logits_local
        map_draft_to_target = Qwen3DSparkForCausalLM.map_draft_to_target
        markov_embed = Qwen3DSparkForCausalLM.markov_embed
        markov_bias = Qwen3DSparkForCausalLM.markov_bias

    d = Draft()
    d.lm_head = head
    d.logits_processor = LogitsProcessor(V)
    d.draft_id_to_target_id = None
    d.model = torch.nn.Module()
    d.model.markov_head = DSparkMarkovHead(V, V, 256, prefix="markov_head").cuda()
    mh = d.model.markov_head
    mh.markov_w1.weight.data = (
        torch.randn(V, 256, device="cuda", generator=gen(5)) * 0.3
    ).to(BF)
    mh.markov_w2.weight.data = (
        torch.randn(V, 256, device="cuda", generator=gen(6)) * 0.05
    ).to(BF)
    return d


def test_draft(rank):
    from tests.models.ergo.amd_spec.common import cmp, log, time_graph
    from vllm.distributed.parallel_state import graph_capture
    from vllm.models.ergo.amd import akr_spec
    from vllm.v1.worker.gpu.spec_decode.draft_logits import DraftLogitsCache

    _, route_head = heads(rank)
    model = draft_model(rank, route_head)
    for n, k in SHAPES:
        rep = lambda: DraftLogitsCache(R, k, V, dtype=BF, fill=0.0, device="cuda")  # noqa
        stock = make_spec(model, R, k, rep(), 3)
        sharded = make_spec(model, R, k, rep(), 3)
        akr_spec.draft_cache_sharded(sharded)
        sharded.akr_sharded_markov = akr_spec.ShardedMarkov(sharded, model)
        sharded.akr_sharded_markov.warm_up()
        repl = make_spec(model, R, k, rep(), 3)
        assert akr_spec.markov_static_reason(repl, model) is None
        repl.akr_markov = akr_spec.ReplicatedMarkov(repl, model)
        res = {}
        hid = (torch.randn(n * k, H, device="cuda", generator=gen(n)) * 2).to(BF)
        for name, s in (("stock", stock), ("sharded", sharded), ("replicated", repl)):
            s._sample_sequential(n, hid)
            torch.cuda.synchronize()
            res[name] = s.draft_tokens[:n].clone()
        slots = stock.sample_idx_mapping[: n * k].view(n, k)[:, 0]
        ref_cache = stock.draft_logits.values[slots]
        c_sh = cmp(
            sharded.draft_logits.values[slots],
            ref_cache[:, :, rank * VS : (rank + 1) * VS],
        )
        c_rep = cmp(repl.draft_logits.values[slots], ref_cache)
        mm_sh = int((res["sharded"] != res["stock"]).sum())
        mm_rep = int((res["replicated"] != res["stock"]).sum())
        # graph capture / replay with new hidden states, as in the FULL draft graph
        hs = hid.clone()
        graphs, outs = {}, {}
        for name, s in (("stock", stock), ("sharded", sharded), ("replicated", repl)):
            torch.cuda.synchronize()
            barrier()
            with graph_capture(torch.device("cuda", rank)) as ctx:
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, stream=ctx.stream):
                    s._sample_sequential(n, hs)
            graphs[name] = g
        hid2 = (torch.randn(n * k, H, device="cuda", generator=gen(n + 77)) * 2).to(BF)
        hs.copy_(hid2)
        for name, s in (("stock", stock), ("sharded", sharded), ("replicated", repl)):
            graphs[name].replay()
            torch.cuda.synchronize()
            outs[name] = s.draft_tokens[:n].clone()
            s._sample_sequential(n, hid2)
            torch.cuda.synchronize()
            assert torch.equal(outs[name], s.draft_tokens[:n]), name
        times = {}
        for name in graphs:
            barrier()
            times[name] = maxr(time_graph_replay(graphs[name]))
        if rank == 0:
            log(
                LOG,
                f"draft n={n} k={k} (M={n * (k + 1)}): sharded tokens != stock "
                f"{mm_sh}/{n * k}, cache {c_sh} | replicated tokens != stock "
                f"{mm_rep}/{n * k}, cache {c_rep} | graph==eager all True | graph "
                f"replay (draft lm_head + Markov loop) stock {times['stock']:.1f} us, "
                f"sharded {times['sharded']:.1f} us x"
                f"{times['stock'] / times['sharded']:.2f}, replicated "
                f"{times['replicated']:.1f} us x"
                f"{times['stock'] / times['replicated']:.2f}",
            )


def time_graph_replay(g, iters=50):
    import statistics

    for _ in range(3):
        g.replay()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
        e0.record()
        g.replay()
        e1.record()
        e1.synchronize()
        ts.append(e0.elapsed_time(e1) * 1e3)
    return statistics.median(ts)


def worker(rank):
    sys.path.insert(0, os.getcwd())
    from tests.models.ergo.amd_spec.common import init_dist, vllm_config
    from vllm.config import set_current_vllm_config

    with set_current_vllm_config(vllm_config()):
        init_dist(rank, 8, port=29733)
        if WHAT in ("verify", "all"):
            test_verify(rank)
        if WHAT in ("draft", "all"):
            test_draft(rank)
    barrier()
    if rank == 0:
        from tests.models.ergo.amd_spec.common import log

        log(LOG, "DONE")


if __name__ == "__main__":
    mp.spawn(worker, nprocs=8, join=True)

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""K3.1 layer-zero dense K2 for TP8, eight verifier rows."""

from dataclasses import dataclass
from functools import lru_cache

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import gpu, range_constexpr, rocdl
from flydsl.expr.typing import Int32, Int64, T

from vllm.models.kimi_k3.amd.specialized_decode.mono import layer
from vllm.models.kimi_k3.amd.specialized_decode.mono.attention import back, kda
from vllm.models.kimi_k3.amd.specialized_decode.mono.common.debug import region_ids
from vllm.models.kimi_k3.amd.specialized_decode.mono.common.mx import FP8, mfma_scaled
from vllm.models.kimi_k3.amd.specialized_decode.mono.common.ops import (
    CM_DEV,
    bf16_pair,
    bf16_round,
    lds_bytes,
    load_ptr64,
    row_sum,
    rsrc,
    traced,
)
from vllm.models.kimi_k3.amd.specialized_decode.mono.common.plan import (
    BLOCKS,
    LDS_BYTES,
    THREADS,
    KernelAbi,
    key_tuple,
)
from vllm.models.kimi_k3.amd.specialized_decode.mono.common.ranks import peer_bases
from vllm.models.kimi_k3.amd.specialized_decode.mono.common.sync import (
    Mailbox,
    preg,
    put_sent,
    sent_word,
    sreg,
)
from vllm.models.kimi_k3.amd.specialized_decode.mono.stages import gemv, moe
from vllm.v1.attention.ops.flydsl_kernels import _run_compiled

S, K, TP, D, N = 8, 7168, 8, 4224, 264
assert D == 33792 // TP and N == D // 16 and (BLOCKS, THREADS) == (256, 512)
_STREAM = fx.Stream(None)
ABI = KernelAbi(
    (
        "core",
        "w_o",
        "prefix",
        "blocks",
        "blk_sm",
        "blk_sr",
        "ares_nw",
        "ares_qk",
        "in_nw",
        "w_gu",
        "w_down",
        "out",
        "scratch",
        "peers",
        "rank",
        "epoch",
        "health",
        "alarm",
    )
)


@dataclass(frozen=True)
class DenseBuild:
    eps: float = 1e-5
    out_eps: float = 1e-5


def loads(c, w, g, k):
    return gemv.tiled_loads(c["lane"], c["wave"], w, g * 16, k)


def up_loads(c, g, start, stop):
    # Split K into complete eight-wave chunks. Keep the first 4/7 in
    # flight through the gate product and issue the rest when gate dies.
    return gemv.tiled_loads(
        c["lane"], c["wave"], c["w_gu"], (g + N) * 16, K, steps=range(start, stop)
    )


def product(c, k, ops):
    return gemv.mfmas(c["lane"], c["wave"], c["xl"], k + gemv.LDS_PAD, k, S, ops)


@traced
def gate_up(c, g, gates):
    # Hold the up loads across the gate MFMA chain.
    first = up_loads(c, g, 0, 4)
    tid, red, other = c["tid"], c["red"], c["red2"]
    fx.ptr_store(product(c, K, gates), red + tid * 4)
    rocdl.sched_barrier(0)
    ups = first + up_loads(c, g, 4, 7)
    fx.ptr_store(product(c, K, ups), other + tid * 4)
    _publish_gate_up(c, g)


def mx_loads(c, g):
    return moe.early_mx_loads(c, 2, g, 0, c["w_gu"], gu_rows=2 * D)


def mx_input(c):
    """Read the eight-token MX panel once, including CTAs with two tiles."""
    lane, wave = c["lane"], c["wave"]
    desc = rsrc(c["xbuf"])
    row = (lane // 16) * S + lane % S
    xs = []
    for i in range(7):
        chunk = wave + 8 * i
        code = fx.Int32(
            bo.buffer_load(
                desc,
                S * K // 4 + chunk * 32 + row,
                vec_width=1,
                dtype=T.i32,
                cache_modifier=CM_DEV,
            )
        )
        data = [
            moe.uf_vector(desc, chunk * 256 + row * 4 + 128 * h, CM_DEV)
            for h in range(2)
        ]
        xs.append((code, moe.mx_operands(data)))
    rocdl.sched_barrier(0)
    return xs


@traced
def mx_gate_up(c, g, x, gate, up):
    tid = c["tid"]
    ga = fx.Vector.filled(4, 0.0, fx.Float32)
    ua = fx.Vector.filled(4, 0.0, fx.Float32)
    for i in range_constexpr(7):
        sc, b = x[i]
        ga = mfma_scaled(
            moe.mx_operands(gate[1][i]), b, ga, gate[0][i // 4], sc, FP8, FP8, i % 4, 0
        )
        ua = mfma_scaled(
            moe.mx_operands(up[1][i]), b, ua, up[0][i // 4], sc, FP8, FP8, i % 4, 0
        )
    fx.ptr_store(ga, c["red"] + tid * 4)
    fx.ptr_store(ua, c["red2"] + tid * 4)
    _publish_gate_up(c, g)


@traced
def _publish_gate_up(c, g):
    tid, red, other = c["tid"], c["red"], c["red2"]
    gpu.barrier()
    if tid < S * 8:
        t, r = tid // 8, (tid % 8) * 2
        at = t * D + g * 16 + r
        x = [
            moe.situ_vllm(
                bf16_round(row_sum(red, r + j, t)),
                bf16_round(row_sum(other, r + j, t)),
            )
            for j in range(2)
        ]
        c["put_bf"](c["h"], at, x)
    gpu.barrier()


@traced
def down(c, g, ops):
    # One BF16 partial for each TP rank, summed in rank order by stage_reduce.
    tid, red = c["tid"], c["red"]
    fx.ptr_store(product(c, D, ops), red + tid * 4)
    gpu.barrier()
    if tid < S * 8:
        t, r = tid // 8, (tid % 8) * 2
        at = back.sent_ix(c["rank"], g * 16 + r, t, S, K)
        data = sent_word(bf16_pair(row_sum(red, r, t), row_sum(red, r + 1, t)))
        for p in range_constexpr(TP):
            put_sent(c["finals_peer"][p], at, data)
    gpu.barrier()


@lru_cache(None)
def build(key):
    lay = layer.scratch_layout(layer.K2Build(tokens=S, nblocks=1, reset=True))
    # Layer zero waits on XRDY and reads xbuf. Its SiTU output can
    # occupy the usual tagged X region under this layer's unique tag.
    h_off, h_bytes = layer.tag_layout()["xt"]
    assert h_bytes >= S * D * 4
    assert kda.vals_all(S, 2, S * 128 * 4)
    keyed = key_tuple(key, kda._SOURCES)
    name = "k31_dense_k2_s8"

    @fx.struct
    class LDS:
        xl: fx.Array[fx.Int32, S * (K + gemv.LDS_PAD) // 2, 16]
        red: fx.Array[fx.Float32, THREADS * 4, 16]
        other: fx.Array[fx.Float32, THREADS * 4, 16]
        vals: fx.Array[fx.Float32, S * 2 * 128, 16]
        delta: fx.Array[fx.Float32, S * 128, 16]

    assert lds_bytes(LDS) <= LDS_BYTES

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def dense(
        core: Int64,
        w_o: Int64,
        prefix: Int64,
        blocks: Int64,
        blk_sm: Int32,
        blk_sr: Int32,
        ares_nw: Int64,
        ares_qk: Int64,
        in_nw: Int64,
        w_gu: Int64,
        w_down: Int64,
        out: Int64,
        scratch: Int64,
        peers: Int64,
        rank: Int32,
        epoch: Int64,
        health: Int64,
        alarm: Int64,
    ):
        _ = keyed
        tid, bid = fx.thread_idx.x, fx.block_idx.x
        alloc = fx.SharedAllocator()
        lds = alloc.allocate(LDS).peek()
        # K1 has already advanced the epoch and written block zero.
        # K2 layer zero uses slot 128 and parity zero in the peer buffer.
        mb = Mailbox(
            kda.step_tag(epoch, 128) - 1, health, alarm, region_ids(layer.REGIONS)
        )
        bases = peer_bases(peers, TP)
        own = load_ptr64(peers, rank)
        c = {
            "S": S,
            "NS": 2,
            "NB": 1,
            "tid": tid,
            "bid": bid,
            "lane": tid % 64,
            "wave": tid // 64,
            "rank": rank,
            "delta": True,
            "reset": True,
            "vals_all": True,
            "eps": key.eps,
            "out_eps": key.out_eps,
            "put": mb.put,
            "put_bf": mb.put_bf,
            "put_words": mb.put_words,
            "poll": mb.poll,
            "mb": mb,
            "m1b": False,
            "waits": True,
            "sent_ar": True,
            "sent_final": True,
            "fin_one": True,
            "red": lds.red.ptr,
            "red2": lds.other.ptr,
            "xl": lds.xl.ptr,
            "vals": lds.vals.ptr,
            "delta_lds": lds.delta.ptr,
            "xbuf": scratch + fx.Int64(lay["xrow"][0]),
            "h": sreg(scratch, h_off, "h"),
            "w_gu": w_gu,
            "args": {
                "core": core,
                "w_o": w_o,
                "prefix": prefix,
                "blocks": blocks,
                "blk_sm": blk_sm,
                "blk_sr": blk_sr,
                "ares_nw": ares_nw,
                "ares_qk": ares_qk,
                "in_nw": in_nw,
                "out": out,
            },
        }
        for region in ("ars", "finals"):
            off = layer.sent_offset() + layer.sent_layout()[region][0]
            c[region + "_peer"] = [preg(b, off, region) for b in bases]
            c[region + "_own"] = preg(own, off, region)
        for region in ("part", "wgt", "msq", "xrdy"):
            c[region] = sreg(scratch, lay[region][0], region)

        layer.stage_oproj(c, (bid + BLOCKS - 56) % BLOCKS)
        if bid < 56:
            sld = back.slice_loads(c, bid)
            back.stage_reduce(c, bid)
            back.stage_slice_pre(c, bid, sld)
            kda.stage_gates(c, bid)
            kda.stage_mix(c, bid)
            back.rearm_ar(c, bid)

        # Start the first gate reads while 56 CTAs finish the AttnRes seam.
        gates = loads(c, w_gu, bid, K)
        kda.wait_x(c)
        gemv.rows_to_lds_first(tid, c["xbuf"], K, S, c["xl"], K + gemv.LDS_PAD, CM_DEV)
        gate_up(c, bid, gates)
        if bid >= 248:
            gate_up(c, bid + 8, loads(c, w_gu, bid + 8, K))

        # 192 CTAs do two down groups. The single-group CTAs 192..247
        # handle the final reduction so 248..255 can finish the extra SiTU.
        d0 = loads(c, w_down, bid, D)
        kda.poll_rows_to_lds(c, c["h"], D, S, c["xl"], D + gemv.LDS_PAD, D, 0, 0)
        if bid < 192:
            d1 = loads(c, w_down, bid + BLOCKS, D)
            down(c, bid, d0)
            down(c, bid + BLOCKS, d1)
        else:
            down(c, bid, d0)
        if (bid >= 192) & (bid < 248):
            moe.stage_reduce(c, bid - 192)

    @flyc.jit
    def launch(
        core: Int64,
        w_o: Int64,
        prefix: Int64,
        blocks: Int64,
        blk_sm: Int32,
        blk_sr: Int32,
        ares_nw: Int64,
        ares_qk: Int64,
        in_nw: Int64,
        w_gu: Int64,
        w_down: Int64,
        out: Int64,
        scratch: Int64,
        peers: Int64,
        rank: Int32,
        epoch: Int64,
        health: Int64,
        alarm: Int64,
        stream: fx.Stream = _STREAM,
    ):
        _ = keyed
        dense(
            core,
            w_o,
            prefix,
            blocks,
            blk_sm,
            blk_sr,
            ares_nw,
            ares_qk,
            in_nw,
            w_gu,
            w_down,
            out,
            scratch,
            peers,
            rank,
            epoch,
            health,
            alarm,
        ).launch(grid=(BLOCKS,), block=(THREADS,), stream=stream)

    ABI.check(dense, launch)
    return launch


def launch(key, runner, core, blocks, w, prefix, out):
    """Run after K1. w_gu and w_down must be runtime.tiled.pack layouts."""
    assert layer.SENT_READY and layer.TAG_READY
    assert (
        runner.world == 8
        and runner.dcp == 1
        and runner.scratch.numel() >= layer.tag_end()
    )
    assert core.shape == (8, 1536) and core.is_contiguous()
    assert blocks.shape[0] == S and blocks.shape[2] == K and blocks.stride(2) == 1
    assert (
        prefix.shape == out.shape == (S, K)
        and prefix.is_contiguous()
        and out.is_contiguous()
    )
    for name, shape in (("w_o", (K, 1536)), ("w_gu", (2 * D, K)), ("w_down", (K, D))):
        assert w[name].shape == shape and w[name].is_contiguous()
    for name in ("ares_nw", "ares_qk", "in_nw"):
        assert w[name].numel() == K and w[name].is_contiguous()
    assert all(
        t.dtype == torch.bfloat16 for t in [core, blocks, out, prefix, *w.values()]
    )
    _run_compiled(
        build(key),
        core.data_ptr(),
        w["w_o"].data_ptr(),
        prefix.data_ptr(),
        blocks.data_ptr(),
        blocks.stride(0),
        blocks.stride(1),
        w["ares_nw"].data_ptr(),
        w["ares_qk"].data_ptr(),
        w["in_nw"].data_ptr(),
        w["w_gu"].data_ptr(),
        w["w_down"].data_ptr(),
        out.data_ptr(),
        runner.scratch.data_ptr(),
        runner.peer_table.data_ptr(),
        runner.rank,
        runner.epoch.data_ptr(),
        runner.health.data_ptr(),
        runner.alarm,
        torch.cuda.current_stream(),
    )

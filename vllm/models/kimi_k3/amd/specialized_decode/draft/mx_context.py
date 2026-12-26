# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MXFP8 local FC for the five packed hidden snapshots in Kimi DSpark."""

from functools import lru_cache

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import gpu, rocdl
from flydsl.expr.typing import Int64, T

from vllm.models.kimi_k3.amd.specialized_decode.draft.mx_head import _dword, _i8
from vllm.models.kimi_k3.amd.specialized_decode.levers.mx_context import ACT, PARTS
from vllm.models.kimi_k3.amd.specialized_decode.mono.common.mx import (
    clamp_fp8,
    code_ceil,
    mfma_scaled,
    rcp_pow2,
)
from vllm.models.kimi_k3.amd.specialized_decode.mono.common.ops import (
    CM_NT,
    bf2_f32,
    bf16_pair,
    butterfly,
    fp8_pack4,
    row_sum,
    rsrc,
)

_STREAM = fx.Stream(None)


def put_input(blk, thr, x, dst):
    # A wave packs the same 32 channels for all eight input tokens.
    tok = thr // 8
    pos = tok * (35840 // 2) + blk * 16 + (thr % 8) * 2
    words = fx.Vector(bo.buffer_load(rsrc(x), pos, vec_width=2, dtype=T.i32))
    x = [f for i in range(2) for f in bf2_f32(words[i])]
    mx = fx.max(fx.max(abs(x[0]), abs(x[1])), fx.max(abs(x[2]), abs(x[3])))
    exp = fx.min(
        code_ceil(butterfly(mx, (4, 2, 1), fx.max) * fx.Float32(1.0 / 448.0)),
        fx.Int32(253),
    )
    recip = rcp_pow2(exp)
    data = fp8_pack4(*[clamp_fp8(v * recip) for v in x])
    bo.buffer_store(data, rsrc(dst), blk * 64 + thr)
    return exp


def product(src, w, s, tid, bid):
    # One workgroup projects 16 rows over 5,120 input channels.
    # Each of its eight waves handles five 128-channel K blocks.

    lane, wave = tid % 64, tid // 64
    x, weight, sc = rsrc(src), rsrc(w), rsrc(s)
    per = 35 // PARTS
    depth = 3
    part = bid // 56
    scales = [_dword(sc, (j * PARTS * 56 + bid) * 512 + tid, CM_NT) for j in range(2)]
    col = (lane // 16) * 8 + lane % 8
    xcode = [
        _dword(x, ACT + ((part * per + j) * 8 + wave) * 32 + col, 0) for j in range(per)
    ]
    d = lane // 16
    sub = (d // 2) * 64 + (lane % 8) * 8 + (d % 2) * 4

    def issued(j):
        at = (j * PARTS * 56 + bid) * 4096 + wave * 512 + lane * 4
        wy = _i8(weight, at, 256, CM_NT)
        rocdl.sched_barrier(0)
        ix = ((part * per + j) * 8 + wave) * 256 + sub
        hx = _i8(x, ix, 128, 0)
        return wy, hx

    ops = [issued(j) for j in range(depth)]
    acc = fx.Vector.filled(4, 0.0, fx.Float32)
    for j in range(per):
        if j + depth < per:
            ops.append(issued(j + depth))
        rocdl.sched_barrier(0)
        a, h = ops[j]
        acc = mfma_scaled(a, h, acc, scales[j // 4], xcode[j], sa_byte=j % 4)
        rocdl.sched_barrier(0)
    return acc


def store_parts(red, out, bid, tid):
    tok = tid // 8
    col = (tid % 8) * 2
    a = row_sum(red, col, tok)
    b = row_sum(red, col + 1, tok)
    dst = (bid // 56) * 7168 + tok * 896 + (bid % 56) * 16 + col
    v = fx.Vector.from_elements([a, b], fx.Float32)
    bo.buffer_store(v.bitcast(fx.Int32), rsrc(out), dst)


def reduce(src, dst, i, parts):
    p = rsrc(src)
    rows = [
        fx.Vector(
            bo.buffer_load(p, j * 7168 + 4 * i, vec_width=4, dtype=T.i32)
        ).bitcast(fx.Float32)
        for j in range(parts)
    ]
    acc = rows[0]
    for j in range(1, parts):
        acc = acc + rows[j]
    words = fx.Vector.from_elements(
        [bf16_pair(acc[j], acc[j + 1]) for j in (0, 2)], fx.Float32
    )
    bo.buffer_store(words.bitcast(fx.Int32), rsrc(dst), i * 2)


@lru_cache(None)
def kernels():
    @fx.struct
    class Lds:
        red: fx.Array[fx.Float32, 2048, 16]

    @flyc.kernel(name="k3_mx8_context_pack", known_block_size=[64, 1, 1])
    def pack(x: Int64, dst: Int64):
        t, b = fx.thread_idx.x, fx.block_idx.x
        code = put_input(b, t, x, dst)
        if t % 8 == 0:
            bo.buffer_store(code, rsrc(dst), ACT + b * 8 + t // 8)

    @flyc.kernel(name="k3_mx8_context_proj", known_block_size=[512, 1, 1])
    def project(x: Int64, w: Int64, s: Int64, dst: Int64):
        t, b = fx.thread_idx.x, fx.block_idx.x
        mem = fx.SharedAllocator()
        red = mem.allocate(Lds).peek().red.ptr
        acc = product(x, w, s, t, b)
        fx.ptr_store(acc, red + t * 4)
        gpu.barrier()
        if t < 64:
            store_parts(red, dst, b, t)

    @flyc.kernel(name="k3_mx8_context_sum", known_block_size=[64, 1, 1])
    def combine(src: Int64, dst: Int64):
        reduce(src, dst, fx.block_idx.x * 64 + fx.thread_idx.x, PARTS)

    @flyc.jit
    def pack_fc(x: Int64, dst: Int64, stream: fx.Stream = _STREAM):
        pack(x, dst).launch(grid=(1120,), block=(64,), stream=stream)

    @flyc.jit
    def project_fc(
        x: Int64, w: Int64, s: Int64, dst: Int64, stream: fx.Stream = _STREAM
    ):
        project(x, w, s, dst).launch(grid=(56 * PARTS,), block=(512,), stream=stream)

    @flyc.jit
    def combine_fc(src: Int64, dst: Int64, stream: fx.Stream = _STREAM):
        combine(src, dst).launch(grid=(28,), block=(64,), stream=stream)

    return pack_fc, project_fc, combine_fc

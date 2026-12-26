# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""TP8 local vocabulary projection on gfx950.

One CTA owns 80 output columns. Wave w projects 128-channel K
blocks w, w+8, ..., w+48. Two E4M3 activation terms share one
E8M0 exponent per 32 values. Sum waves in order and emit BF16.
"""

from functools import lru_cache

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import gpu, rocdl
from flydsl.expr.typing import Int64, T, as_ir_value

from vllm.models.kimi_k3.amd.specialized_decode.levers.mx_head import (
    ACT_WORDS,
    GROUPS,
    K,
    N,
    P,
)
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


def _pack4(words):
    x = [f for i in range(2) for f in bf2_f32(words[i])]
    high = fx.max(fx.max(abs(x[0]), abs(x[1])), fx.max(abs(x[2]), abs(x[3])))
    high = butterfly(high, (4, 2, 1), fx.max)
    code = fx.min(code_ceil(high * fx.Float32(1.0 / 448.0)), fx.Int32(253))
    inv = rcp_pow2(code)
    y = [clamp_fp8(v * inv) for v in x]
    hi = fp8_pack4(*y)
    low = []
    for q in (False, True):
        h = fx.Vector(rocdl.cvt_pk_f32_fp8(T.vec(2, T.f32), as_ir_value(hi), q))
        j = 2 * int(q)
        low += [y[j] - h[0], y[j + 1] - h[1]]
    return code, hi, fp8_pack4(*low)


@lru_cache(None)
def packer(s):
    assert s in (7, 8)

    @flyc.kernel(name=f"k3_mx8_head_x{s}_wide", known_block_size=[64, 1, 1])
    def encode(src: Int64, dst: Int64):
        thr = fx.thread_idx.x
        blk = fx.block_idx.x
        token = fx.min(thr // 8, s - 1)
        at = token * (K // 2) + blk * 16 + (thr % 8) * 2
        x = fx.Vector(bo.buffer_load(rsrc(src), at, vec_width=2, dtype=T.i32))
        code, hi, lo = _pack4(x)
        bo.buffer_store(hi, rsrc(dst), blk * 64 + thr)
        bo.buffer_store(lo, rsrc(dst), ACT_WORDS + blk * 64 + thr)
        if thr % 8 == 0:
            bo.buffer_store(code, rsrc(dst), 2 * ACT_WORDS + blk * 8 + thr // 8)

    @flyc.jit
    def launch(src: Int64, dst: Int64, stream: fx.Stream = _STREAM):
        encode(src, dst).launch(grid=(224,), block=(64,), stream=stream)

    return launch


def _i8(desc, pos, half, mod):
    a = [
        fx.Vector(
            bo.buffer_load(
                desc, pos + h * half, vec_width=4, dtype=T.i32, cache_modifier=mod
            )
        )
        for h in range(2)
    ]
    return fx.Vector.from_elements([u[i] for u in a for i in range(4)], fx.Int32)


def _dword(desc, pos, mod):
    return fx.Int32(
        bo.buffer_load(desc, pos, vec_width=1, dtype=T.i32, cache_modifier=mod)
    )


def _project(blk, tid, src, weights, scales):
    # Pure unrolled helper keeps all SSA state local to the builder.
    lane, wave = tid % 64, tid // 64
    w, d, x = rsrc(weights), rsrc(scales), rsrc(src)
    codes = [
        [
            _dword(d, ((q * GROUPS + g) * P + blk) * 512 + tid, CM_NT)
            for g in range(GROUPS)
        ]
        for q in range(2)
    ]
    row = (lane // 16) * 8 + lane % 8
    xs = [(j * 8 + wave) * 32 + row for j in range(7)]
    xc = [_dword(x, 2 * ACT_WORDS + off, 0) for off in xs]

    # In a scaled 16x16x128 E4M3 MFMA, lanes 16d..16d+15
    # supply the scale of 32-element group d. Their two 16-byte
    # fragments instead start at K=16*d and K=16*d+64, respectively.
    # The activation store remains [chunk, group, token, 8 dwords].
    d = lane // 16
    low = (d // 2) * 64 + (lane % 8) * 8 + (d % 2) * 4

    def ingress(j):
        pos = (j * 8 + wave) * 256 + low
        # Issue the ten non-temporal weight loads before the four
        # activation loads. These barriers constrain compiler scheduling
        # without draining the in-flight vectors.
        y = [
            _i8(
                w,
                ((j * GROUPS + g) * P + blk) * 4096 + wave * 512 + lane * 4,
                256,
                CM_NT,
            )
            for g in range(GROUPS)
        ]
        rocdl.sched_barrier(0)
        xh = _i8(x, pos, 128, 0)
        xl = _i8(x, ACT_WORDS + pos, 128, 0)
        rocdl.sched_barrier(0)
        return xh, xl, y

    pipe = [ingress(0)]
    acc = [fx.Vector.filled(4, 0.0, fx.Float32) for g in range(GROUPS)]
    for j in range(7):
        if j + 1 < 7:
            pipe.append(ingress(j + 1))
        xh, xl, wv = pipe[j]
        for g in range(GROUPS):
            code = codes[j // 4][g]
            acc[g] = mfma_scaled(wv[g], xh, acc[g], code, xc[j], sa_byte=j % 4)
            acc[g] = mfma_scaled(wv[g], xl, acc[g], code, xc[j], sa_byte=j % 4)
        rocdl.sched_barrier(0)
    return acc


def _publish(red, tid, acc):
    for j, v in enumerate(acc):
        fx.ptr_store(v, red + (j * 512 + tid) * 4)


@lru_cache(None)
def projection(s):
    assert s in (7, 8)

    @fx.struct
    class Lds:
        red: fx.Array[fx.Float32, GROUPS * 512 * 4, 16]

    @flyc.kernel(name=f"k3_mx8_head_s{s}_wide", known_block_size=[512, 1, 1])
    def project(src: Int64, weights: Int64, scales: Int64, dst: Int64):
        tid = fx.thread_idx.x
        blk = fx.block_idx.x
        allocator = fx.SharedAllocator()
        lds = allocator.allocate(Lds).peek()
        red = lds.red.ptr
        acc = _project(blk, tid, src, weights, scales)
        _publish(red, tid, acc)
        gpu.barrier()
        if tid < s * 40:
            col2 = tid % 40
            token = tid // 40
            base = red + (col2 // 8) * 2048
            col = (col2 % 8) * 2
            a = row_sum(base, col, token)
            b = row_sum(base, col + 1, token)
            bo.buffer_store(
                bf16_pair(a, b), rsrc(dst), token * (N // 2) + blk * 40 + col2
            )

    @flyc.jit
    def launch(
        src: Int64,
        weights: Int64,
        scales: Int64,
        dst: Int64,
        stream: fx.Stream = _STREAM,
    ):
        project(src, weights, scales, dst).launch(
            grid=(P,), block=(512,), stream=stream
        )

    return launch

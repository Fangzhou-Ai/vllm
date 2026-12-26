# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Push the eight-row MX target projection directly to all eight TP ranks.

A rank publishes READY only after consuming its preceding logits. Every
source sends a tile to a destination after acquiring READY and publishes
DONE after draining the data. A destination waits for all sources before
its next graph consumer. A timeout must stop the queue before any partial
logits reach sampling.
"""

from functools import lru_cache

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl._mlir.dialects import llvm
from flydsl.expr import gpu, range_constexpr, rocdl
from flydsl.expr.typing import Int64, T

from vllm.models.kimi_k3.amd.specialized_decode.draft.mx_head import (
    ACT_WORDS,
    GROUPS,
    K,
    _pack4,
    _project,
    _publish,
)
from vllm.models.kimi_k3.amd.specialized_decode.mono.common.ops import (
    CM_SYS,
    ballot,
    bf16_pair,
    load_ptr64,
    row_sum,
    rsrc,
    traced,
    uniform,
)
from vllm.models.kimi_k3.amd.specialized_decode.mono.common.sync import ld_health
from vllm.models.kimi_k3.amd.specialized_decode.runtime.head_fan import (
    DATA,
    DONE,
    MASK,
    READY,
    ROWS,
    TILE,
    TP,
    N,
    P,
)

_STREAM = fx.Stream(None)
SPINS = 1 << 20


def put(addr, word, val):
    bo.buffer_store(val, rsrc(addr), word, cache_modifier=CM_SYS)


def _release():
    # The live ISA audit must retain the drain between system-scope writes.
    rocdl.sched_barrier(0)
    rocdl.s_waitcnt(vmcnt=0)
    rocdl.sched_barrier(0)


@traced
def wait_dst(local, peer, goal):
    # Every wave transmits to a single peer. Elect the same loaded word for
    # all lanes, including when lanes observed different generations.
    seen = uniform(ld_health(local, READY + peer))
    n = fx.Int32(0)
    while (seen != goal) & (n < SPINS):
        rocdl.s_sleep(1)
        seen = uniform(ld_health(local, READY + peer))
        n = n + 1
    return seen == goal


def complete(local, offset, goal):
    return ballot(ld_health(local, offset) != goal) == 0


@traced
def wait_in(local, offset, goal):
    matched = complete(local, offset, goal)
    n = fx.Int32(0)
    while (matched == 0) & (n < SPINS):
        rocdl.s_sleep(1)
        matched = complete(local, offset, goal)
        n = n + 1
    return matched


@lru_cache(None)
def rearm():
    @flyc.kernel(name="k3_mx8_head_x8_ready", known_block_size=[64, 1, 1])
    def encode(src: Int64, dst: Int64, addrs: Int64, local: Int64, me: Int64):
        thr = fx.thread_idx.x
        blk = fx.block_idx.x
        rank = fx.Int32(me)
        if (blk == 0) & (thr == 0):
            tag = (ld_health(local, READY + rank) + 1) & MASK
            # Load all peer bases before any system-scope publication.
            # Interleaving one pointer at a time serialized eight trips.
            raw = [
                fx.Vector(bo.buffer_load(rsrc(addrs), 2 * j, vec_width=2, dtype=T.i32))
                for j in range(TP)
            ]
            rocdl.sched_barrier(0)
            for i in range_constexpr(TP):
                peer = (fx.Int64(uniform(raw[i][1])) << 32) | fx.Int64(
                    fx.Uint32(uniform(raw[i][0]))
                )
                put(peer, READY + rank, tag)
            _release()
        token = thr // 8
        at = token * (K // 2) + blk * 16 + (thr % 8) * 2
        x = fx.Vector(bo.buffer_load(rsrc(src), at, vec_width=2, dtype=T.i32))
        code, hi, lo = _pack4(x)
        bo.buffer_store(hi, rsrc(dst), blk * 64 + thr)
        bo.buffer_store(lo, rsrc(dst), ACT_WORDS + blk * 64 + thr)
        if thr % 8 == 0:
            bo.buffer_store(code, rsrc(dst), 2 * ACT_WORDS + blk * 8 + thr // 8)

    @flyc.jit
    def launch(
        src: Int64,
        dst: Int64,
        addrs: Int64,
        local: Int64,
        me: Int64,
        stream: fx.Stream = _STREAM,
    ):
        encode(src, dst, addrs, local, me).launch(
            grid=(224,), block=(64,), stream=stream
        )

    return launch


@lru_cache(None)
def fanout():
    @fx.struct
    class Lds:
        red: fx.Array[fx.Float32, GROUPS * 512 * 4, 16]
        send: fx.Array[fx.Int32, ROWS * TILE, 16]

    @flyc.kernel(name="k3_mx8_head_s8_fan4", known_block_size=[512, 1, 1])
    def project(
        src: Int64, weights: Int64, scales: Int64, addrs: Int64, local: Int64, me: Int64
    ):
        tid = fx.thread_idx.x
        blk = fx.block_idx.x
        lane = tid % 64
        wave = tid // 64
        rank = fx.Int32(me)
        goal = uniform(ld_health(local, READY + rank))
        peer = load_ptr64(addrs, wave)
        allocator = fx.SharedAllocator()
        lds = allocator.allocate(Lds).peek()
        red, send = lds.red.ptr, lds.send.ptr
        acc = _project(blk, tid, src, weights, scales)
        _publish(red, tid, acc)
        gpu.barrier()
        if tid < ROWS * TILE:
            col2 = tid % TILE
            token = tid // TILE
            base = red + (col2 // 8) * 2048
            col = (col2 % 8) * 2
            a = row_sum(base, col, token)
            b = row_sum(base, col + 1, token)
            fx.ptr_store(bf16_pair(a, b), send + tid)
        gpu.barrier()
        # Each wave sends the 320 words to one peer. The first 256 words
        # come in groups of four and never cross a 40-word token stripe.
        first = lane * 4
        last = 256 + lane
        vector = fx.Vector.from_elements(
            [fx.ptr_load(send + first + i) for i in range(4)], fx.Int32
        )
        tail = fx.ptr_load(send + last)
        start = DATA + rank * (N // 2) + blk * TILE
        pos4 = start + (first // TILE) * (TP * N // 2) + first % TILE
        pos1 = start + (last // TILE) * (TP * N // 2) + last % TILE
        if wait_dst(local, wave, goal):
            put(peer, pos4, vector)
            put(peer, pos1, tail)
            _release()
            if lane == 0:
                put(peer, DONE + rank * P + blk, goal)
                _release()
        else:
            llvm.intr_trap()
        # All collectors send before waiting. Ordinary CTAs do not depend on
        # the completion of any other projection CTA, even on their own GPU.
        if blk < 4:
            offset = DONE + wave * P + blk * 64 + lane
            if wait_in(local, offset, goal) == 0:
                llvm.intr_trap()

    @flyc.jit
    def launch(
        src: Int64,
        weights: Int64,
        scales: Int64,
        addrs: Int64,
        local: Int64,
        me: Int64,
        stream: fx.Stream = _STREAM,
    ):
        project(src, weights, scales, addrs, local, me).launch(
            grid=(P,), block=(512,), stream=stream
        )

    return launch

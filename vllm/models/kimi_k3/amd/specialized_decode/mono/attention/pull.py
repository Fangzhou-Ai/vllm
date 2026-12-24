# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Read tagged TP8 indices directly into the DSA stage of K2."""

import flydsl.expr as fx
from flydsl._mlir.dialects import llvm
from flydsl.expr import rocdl
from flydsl.expr.typing import T

from vllm.models.kimi_k3.amd.ops.flydsl_sparse_mla_gfx950 import _global_llvm_ptr
from vllm.models.kimi_k3.amd.specialized_decode.mono.common.ops import (
    lane_gather,
    ld_i32,
    load_ptr64,
    traced,
    uniform,
)


def _word(address):
    # Global AS, 32-bit aligned, relaxed atomic at default LLVM system scope.
    return fx.Int32(
        llvm.load(
            T.i32,
            _global_llvm_ptr(address),
            alignment=4,
            ordering=llvm.AtomicOrdering.monotonic,
        )
    )


@traced
def _poll(pair, tag):
    def load():
        return fx.Vector.from_elements([_word(pair), _word(pair + 256)], fx.Int32)

    def stale(v):
        return (((v[0] >> 21) & 2047) != tag) | (((v[1] >> 21) & 2047) != tag)

    words = load()
    retries = fx.Int32(0)
    while stale(words) & (retries < (1 << 23)):
        rocdl.s_sleep(1)
        words = load()
        retries = retries + 1
    if stale(words):
        llvm.intr_trap()
    return words


def read(metadata, row, start, w, lane, t):
    # 8 peer addresses followed by this rank's producer sequence word.
    # Each lane fetches two slots separated by 64. A wave thereby holds
    # every one of the 128 entries used by a K2 CTA. Its 32 QK positions
    # come from one of those two sets, via a pair of lane shuffles.
    base = load_ptr64(metadata, row)
    tag = uniform(ld_i32(metadata, fx.Int32(16)))
    col = (tag & 1) * 2048 + (start % 2048) + lane
    raw = _poll(base + fx.Int64(col) * 4, tag)
    d0 = (fx.Int32(raw[0]) << 11) >> 11
    d1 = (fx.Int32(raw[1]) << 11) >> 11
    chosen = (w < 2).select(d0, d1)
    q_start = (w % 2) * 32 + t
    return [lane_gather(chosen, q_start), lane_gather(chosen, q_start + 16), d0, d1]

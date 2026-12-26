# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""One TP8 launch for all five DSpark GQA decoder layers at seven rows.

The first iteration prepares layer zero's Q and KV. Each following
iteration consumes them in a 2048-key sliding window, executes the dense
tail and starts the next head. The last iteration ends with RMSNorm.
The two all-reduces per layer reuse the single-layer peer regions and
sentinel protocol, with one contiguous packet per 16-column task.
Separate tagged scratch regions permit CTAs to overlap adjacent layers.
All 256 workgroups must be resident, as for the target decoder.
"""

import hashlib
import os
from pathlib import Path

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import arith, const_expr, gpu, range_constexpr, rocdl
from flydsl.expr import math as fmath
from flydsl.expr.typing import Int32, Int64, T, as_ir_value

from vllm.models.kimi_k3.amd.ops.flydsl_swa_gqa_gfx950 import _fp8x16_to_bf16
from vllm.models.kimi_k3.amd.specialized_decode.draft import kernel as dk
from vllm.models.kimi_k3.amd.specialized_decode.draft.kernel import (
    HEAD0,
    HEAD_DIM,
    HIDDEN,
    KSPLIT,
    KV_HEADS,
    LDS_PAD,
    LOG2E,
    MAX_S,
    NHEAD,
    NR,
    NW,
    OK,
    PAIRS,
    Q_HEADS,
    QK_K,
    ROWS,
    TL_POINTS,
    TP,
    DraftPostBuild,
    check,
    finish_head,
    finish_head_rows,
    gu_split,
    gu_tasks,
    launch_parity,
    norm_parts,
    peer_half_bytes,
    peer_layout,
    row_loads,
    rows_store,
    store_act,
    store_part,
    wait_flags,
    wait_rstd,
)
from vllm.models.kimi_k3.amd.specialized_decode.draft.lookup import VOCAB
from vllm.models.kimi_k3.amd.specialized_decode.mono.abi import FAILED
from vllm.models.kimi_k3.amd.specialized_decode.mono.attention.kda import (
    TAG_SLOTS,
    step_tag,
)
from vllm.models.kimi_k3.amd.specialized_decode.mono.common.debug import (
    region_ids,
    stamp,
    stamp_begin,
)
from vllm.models.kimi_k3.amd.specialized_decode.mono.common.ops import (
    CM_DEV,
    CM_NT,
    CM_SYS,
    bf2_f32,
    bf16_pair,
    bf16_round,
    butterfly,
    hw_exp2,
    lane_gather,
    ld_i32,
    lds_bytes,
    load_ptr64,
    readlane,
    row_sum,
    rsrc,
    traced,
    uniform,
    xshfl,
)
from vllm.models.kimi_k3.amd.specialized_decode.mono.common.plan import (
    BLOCKS,
    LDS_BYTES,
    THREADS,
    WAVES,
    key_tuple,
    pair_layout,
    source_digest,
)
from vllm.models.kimi_k3.amd.specialized_decode.mono.common.ranks import peer_bases
from vllm.models.kimi_k3.amd.specialized_decode.mono.common.sync import (
    SENT,
    Mailbox,
    _noted,
    _spin,
    _tag_tree,
    preg,
    publish,
    sent_word,
    shift,
    sreg,
)
from vllm.models.kimi_k3.amd.specialized_decode.mono.run import lane_iota
from vllm.models.kimi_k3.amd.specialized_decode.mono.stages import gemv
from vllm.models.kimi_k3.amd.specialized_decode.runtime.tiled import pack
from vllm.v1.attention.ops.flydsl_kernels import _run_compiled
from vllm.v1.attention.ops.flydsl_kernels.mma_utils import mma

REGIONS = dk.REGIONS + ("srdy", "ardy")
_SOURCES = hashlib.sha256(
    Path(__file__).read_bytes()
    + dk._SOURCES.encode()
    + source_digest("run.py").encode()
).hexdigest()[:16]
_STREAM = fx.Stream(None)

# SWA decode for one seven-row request. Each of 66 CTAs owns a KV
# head / 64-key split. Three independent waves score 16 query columns
# each. Rows, tiles, FP8 expansion and MFMA order follow flydsl_swa_gqa.
SW_NS = 33
SW_NP = 48
SW_K = KV_HEADS * SW_NS
SW_N = Q_HEADS * 8
GU_EARLY_STEPS = 6
# The last 32 workgroups reduce the down projection. Keep the K/V
# producers and all sixteen finishers off those workgroups.
QKV_FINISH = 208
QKV_XOR = 128


def sw_vec(addr, off):
    return fx.Vector(
        bo.buffer_load(rsrc(addr), off, vec_width=4, dtype=T.i32, cache_modifier=CM_DEV)
    )


@traced
def sw_gather(c, a, sl, nq, t0, kvh):
    # One 1 KiB E4M3 tile per wave, waves 0..3 load K and 4..7 load V.
    # The K lanes are already in MFMA order. Widen once for all 3 Q tiles.
    lane, wave, tid = c["lane"], c["wave"], c["tid"]
    j = wave % 4
    is_k = wave < 4
    tb = fx.min(t0 + j, (sl - 1) >> 4) * 16
    bs = a["cache_bs"]
    lb = tb // bs
    slot = tb - lb * bs
    page = uniform(ld_i32(a["bt"], lb))
    base = a["cache"] + fx.Int64(fx.Uint32(page)) * fx.Int64(a["cache_s0"])
    base = base + fx.Int64(kvh * a["cache_s1"])
    tok = is_k.select(lane % 16, lane // 4)
    dim = is_k.select(lane // 16, (lane % 4) + 4)
    off = ((slot + tok) * a["cache_s2"] + dim * 16) // 4
    # Slots touched by this draft block may span two 64-key splits.
    # All CTA waves choose the same branch, including the clamped tail.
    if (t0 + 4) * 16 > sl - nq:
        if tid < 2:
            c["poll"]([(a["pending"], 12 + kvh + 2 * tid, 1)])
        gpu.barrier()
    raw = sw_vec(base, off)
    lo, hi = _fp8x16_to_bf16([raw[t] for t in range(4)])
    # K: two 64-lane b128 arrays. V: contiguous 32-byte records per lane
    # for read_tr16. Each wave owns exactly 2048 bytes.
    ptr = c["xl"] + wave * 512
    dst = ptr + is_k.select(lane * 4, lane * 8)
    fx.ptr_store(lo.bitcast(fx.Int32), dst)
    fx.ptr_store(hi.bitcast(fx.Int32), dst + is_k.select(fx.Int32(256), fx.Int32(4)))
    if tid < 6:
        c["poll"]([(a["pending"], kvh * 6 + tid, 1)])
    gpu.barrier()


@traced
def sw_tile(c, a, q0, nq, sl, t0, kvh, sp):
    lane, wave = c["lane"], c["wave"]
    col, g = lane % 16, lane // 16
    n = wave * 16 + col
    row = n // 6
    hh = n - row * 6
    row_c = (row < nq).select(row, 0)
    qo = ((q0 + row_c) * OK + (kvh * 6 + hh) * 64 + g * 16) // 2
    qa = sw_vec(a["query"], qo).bitcast(fx.BFloat16)
    qb = sw_vec(a["query"], qo + 4).bitcast(fx.BFloat16)
    sc = fx.Float32(0.125 * LOG2E) * ld_i32(a["ks"], 0).bitcast(fx.Float32)
    pos = sl - nq + row
    vt, vp = lane // 4, lane % 4
    v_bytes = fx.recast_iter(fx.Uint8, c["xl"] + 2048)
    ks = []
    for i in range_constexpr(4):
        ptr = c["xl"] + i * 512 + lane * 4
        typ = fx.Vector.make_type(4, fx.Int32)
        ka = fx.Vector(fx.ptr_load(ptr, result_type=typ)).bitcast(fx.BFloat16)
        kb = fx.Vector(fx.ptr_load(ptr + 256, result_type=typ)).bitcast(fx.BFloat16)
        ks.append((ka, kb))
    qk = fx.make_mma_atom(fx.rocdl.MFMA(16, 16, 32, fx.BFloat16))
    pv = fx.make_mma_atom(fx.rocdl.MFMA(16, 16, 16, fx.BFloat16))
    zero = fx.Vector.filled(4, 0.0, fx.Float32)
    neg = fx.Float32(float("-inf"))
    mx = neg
    scores = []
    for i in range_constexpr(4):
        ka, kb = ks[i]
        score = mma(qk, mma(qk, zero, ka, qa), kb, qb) * sc
        vals = []
        for j in range_constexpr(4):
            tok = (t0 + i) * 16 + g * 4 + j
            vals.append(((tok <= pos) & (tok > pos - 2048)).select(score[j], neg))
        v = fx.Vector.from_elements(vals, fx.Float32)
        mx = fx.max(mx, v.reduce(fx.ReductionOp.MAX))
        scores.append(v)
    mx = fx.max(mx, mx.shuffle_xor(16, 64))
    mx = fx.max(mx, mx.shuffle_xor(32, 64))
    safe = (mx > neg).select(mx, fx.Float32(0.0))
    acc = [zero for _ in range(4)]
    lsum = fx.Float32(0.0)
    for i in range_constexpr(4):
        v_ops = []
        for h in range_constexpr(4):
            p = fx.to_llvm_ptr(v_bytes + (vt * 128 + vp * 8 + i * 2048 + h * 32))
            raw = rocdl.ds_read_tr16_b64(T.vec(4, T.i16), p).result
            v_ops.append(fx.Vector(raw).bitcast(fx.BFloat16))
        probs = [
            (scores[i][j] - safe).exp2(fastmath=arith.FastMathFlags.fast)
            for j in range(4)
        ]
        fp = fx.Vector.from_elements(probs, fx.Float32)
        lsum = lsum + fp.reduce(fx.ReductionOp.ADD)
        prob = fp.to(fx.BFloat16)
        for h in range_constexpr(4):
            acc[h] = mma(pv, acc[h], v_ops[h], prob)
    pair = kvh * SW_NP + n
    for h in range_constexpr(4):
        idx = (pair * SW_NS + sp) * 64 + h * 16 + g * 4
        bo.buffer_store(acc[h], rsrc(a["po"]), idx, cache_modifier=CM_DEV)
    lsum = lsum + lsum.shuffle_xor(16, 64)
    lsum = lsum + lsum.shuffle_xor(32, 64)
    if const_expr(c["tagged_qkv"]):
        # Wave w exclusively owns n = 16*w .. 16*w + 15, across four
        # groups g. The wave's plain 64-coordinate PO stores must be visible
        # before g=0 publishes either of the two FP32 header words.
        rocdl.sched_barrier(0)
        rocdl.s_waitcnt(vmcnt=0)
        rocdl.sched_barrier(0)
        if g == 0:
            c["mb"].put_words(
                a["pml"],
                (pair * SW_NS + sp) * 2,
                [mx.bitcast(fx.Int32), lsum.bitcast(fx.Int32)],
            )
    else:
        if g == 0:
            ml = fx.Vector.from_elements([mx, lsum], fx.Float32)
            bo.buffer_store(
                ml, rsrc(a["pml"]), (pair * SW_NS + sp) * 2, cache_modifier=CM_DEV
            )


def _tag_y(c, a, off, y):
    # One lane sends four original dwords. Every even pair address is
    # 16-byte aligned. No consumer reads attn itself on this path.
    c["mb"].put_words(a["y"], off, [y[0], y[1]])
    c["mb"].put_words(a["y"], off + 2, [y[2], y[3]])


def _attention_specs(c, sa):
    # Same two vectors per lane and the same tail clamp as row_loads.
    # Batch reads preserve the aligned per-payload epoch contract.
    words = c["S"] * OK // 8
    return [
        (sa["y"], 4 * fx.min(c["tid"] + THREADS * i, words - 1) + 2 * j, 2)
        for i in range(2)
        for j in range(2)
    ]


def _attention_loads(c, sa):
    pairs = c["poll"](_attention_specs(c, sa))
    return [
        fx.Vector.from_elements(pairs[2 * i] + pairs[2 * i + 1], fx.Int32)
        for i in range(2)
    ]


def sw_fma(a, b, c):
    return fx.Float32(fmath.fma(a, b, c))


@traced
def sw_combine(c, a, attn, q0, nq, nact, task):
    # Wave w holds all 64 coordinates for head w, eight per lane, and all
    # eight split residues. One CTA performs all six heads of a KV group.
    tid, lane, wave = c["tid"], c["lane"], c["wave"]
    row, kvh = task // 2, task % 2
    if const_expr(c["tagged_qkv"]):
        # Six active waves and two safe duplicate readers. Each receives
        # max AND normalizer for its own 33-or-fewer live splits. The header
        # release covers only that wave's PO stripe. Preserve the CTA barrier
        # before any plain PO reads. Inactive splits refresh their header too.
        header_idx = (kvh * SW_NP + row * 6 + fx.min(wave, 5)) * SW_NS
        header_scale = ld_i32(a["vs"], 0).bitcast(fx.Float32)
        elem = header_idx + fx.min(lane, fx.max(nact - 1, 0))
        header_ml = fx.Vector.from_elements(
            c["poll"]([(a["pml"], elem * 2, 2)])[0], fx.Int32
        ).bitcast(fx.Float32)
    else:
        if tid < nact:
            c["poll"]([(a["srdy"], kvh * SW_NS + tid, 1)])
    gpu.barrier()
    if (row < nq) & (nact > 0) & (wave < 6):
        if const_expr(c["tagged_qkv"]):
            idx, ml = header_idx, header_ml
        else:
            idx = (kvh * SW_NP + row * 6 + wave) * SW_NS
            ml = fx.Vector(
                bo.buffer_load(
                    rsrc(a["pml"]),
                    (idx + fx.min(lane, nact - 1)) * 2,
                    vec_width=2,
                    dtype=T.f32,
                    cache_modifier=CM_DEV,
                )
            )
        residue = lane // 8
        coord = (lane % 8) * 8
        po = []
        for j in range_constexpr(5):
            off = (idx + fx.min(residue + 8 * j, nact - 1)) * 64 + coord
            rowops = []
            for b in range_constexpr(2):
                rowops.append(
                    fx.Vector(
                        bo.buffer_load(
                            rsrc(a["po"]),
                            off + b * 4,
                            vec_width=4,
                            dtype=T.f32,
                            cache_modifier=CM_DEV,
                        )
                    )
                )
            po.append(rowops)
        if const_expr(c["tagged_qkv"]):
            vsc = header_scale
        else:
            vsc = ld_i32(a["vs"], 0).bitcast(fx.Float32)
        neg = fx.Float32(float("-inf"))
        m = (lane < nact).select(ml[0], neg)
        denom = (lane < nact).select(ml[1], fx.Float32(0.0))
        mx = butterfly(m, (8, 4, 2, 1, 16, 32), fx.max)
        w = hw_exp2(m - (mx > neg).select(mx, fx.Float32(0.0)))
        z = sw_fma(denom, w, xshfl(denom * w, 8))
        den = readlane(butterfly(z, (4, 2, 1, 16, 32)), 63)
        scale = (den > 0.0).select(fx.Float32(1.0) / den, fx.Float32(0.0)) * vsc
        ww = [
            lane_gather(w.bitcast(fx.Int32), residue + 8 * j).bitcast(fx.Float32)
            for j in range(5)
        ]
        vals = []
        for b in range_constexpr(2):
            for h in range_constexpr(4):
                lo = sw_fma(ww[0], po[0][b][h], ww[1] * po[1][b][h])
                hi = sw_fma(ww[2], po[2][b][h], ww[3] * po[3][b][h])
                v = (lo + hi) + ww[4] * po[4][b][h]
                # Fold residues in Triton's order (xor 2,1,4).
                vals.append(butterfly(v, (16, 8, 32)) * scale)
        if lane < 8:
            y = (
                fx.Vector.from_elements(vals, fx.Float32)
                .to(fx.BFloat16)
                .bitcast(fx.Int32)
            )
            off = ((q0 + row) * OK + (kvh * 6 + wave) * 64 + coord) // 2
            bo.buffer_store(y, rsrc(attn), off, cache_modifier=CM_DEV)
            if const_expr(c["tagged_qkv"]):
                _tag_y(c, a, off, y)
    if const_expr(c["tagged_qkv"]):
        # A padded row of the normal attention buffer retains its old value.
        # Copy it unchanged as a tagged word. Rotate the seven row numbers so
        # every physical row has exactly one writer, even when q0 is nonzero.
        if ((row >= nq) | (nact == 0)) & (wave < 6) & (lane < 8):
            pad = (q0 + row) % 7
            old = (pad * OK + (kvh * 6 + wave) * 64 + lane * 8) // 2
            _tag_y(c, a, old, sw_vec(attn, old))
    else:
        publish(c["put"], a["ardy"], task, fx.Int32(1), tid == 0)


@traced
def swa_front(c, key, attn, a):
    """Launch-local split and combine producers. Workers wait before o_proj."""
    bid = c["bid"]
    if const_expr(c["tagged_qkv"]):
        # Use the first 14 reduction CTAs during the SWA merge. This keeps
        # the O workers free to issue their gate weights while Y arrives.
        bid = (bid < SW_K).select(
            bid, (bid >= NW).select(bid - (NW - SW_K), fx.Int32(BLOCKS))
        )
    if bid < SW_K + key.tokens * KV_HEADS:
        q0 = uniform(ld_i32(a["qsl"], 0))
        nq = uniform(ld_i32(a["qsl"], 1)) - q0
        sl = uniform(ld_i32(a["sl"], 0))
        lo = fx.max(sl - nq - 2047, 0) >> 4
        count = fx.max((((sl - 1) >> 4) - lo + 4) >> 2, 0)
        nact = ((nq > 0) & (sl > 0)).select(count, 0)
        if bid < SW_K:
            kvh, sp = bid // SW_NS, bid % SW_NS
            if sp < nact:
                sw_gather(c, a, sl, nq, lo + sp * 4, kvh)
                if c["wave"] < 3:
                    sw_tile(c, a, q0, nq, sl, lo + sp * 4, kvh, sp)
                if const_expr(c["tagged_qkv"]):
                    # Later rows_store aliases the split waves' KV tile in xl.
                    # No wave may reuse xl until all three have retired.
                    gpu.barrier()
                else:
                    publish(c["put"], a["srdy"], bid, fx.Int32(1), c["tid"] == 0)
            elif const_expr(c["tagged_qkv"]):
                if c["tid"] < SW_NP:
                    # Every possible header is rewritten in every slot. A short
                    # window between two long replays must invalidate old tags.
                    empty = (kvh * SW_NP + c["tid"]) * SW_NS + sp
                    c["mb"].put_words(a["pml"], empty * 2, [fx.Int32(0), fx.Int32(0)])
            elif c["tid"] == 0:
                # Refresh idle splits too. Otherwise a tag from a previous
                # long window could match again after 2**22 short steps.
                c["put"](a["srdy"], bid, fx.Int32(0))
        else:
            sw_combine(c, a, attn, q0, nq, nact, bid - SW_K)


def scratch_layout(key: DraftPostBuild, *, tagged_qkv: bool = False) -> dict:
    """The private epoch covers ACT, QKV, SWA headers and attention pairs."""
    s = key.tokens
    lay = pair_layout(
        (
            ("msq1", NR * s),
            ("msq2", NR * s),
            ("gurdy", gu_tasks(key.inter)),
            ("qkvrdy", BLOCKS),
            ("srdy", SW_K),
            ("ardy", SW_N),
        ),
        align=256,
    )
    end = max(o + n for o, n in lay.values())
    for name, nbytes in (
        ("res", s * HIDDEN * 2),
        # Each BF16 pair is written once per slot, including after epoch wrap.
        ("act", s * key.inter * (4 if tagged_qkv else 2)),
        # [task][row][token] FP32 or [task][token][row] FP32 + epoch.
        ("qkvp", BLOCKS * ROWS * s * (8 if tagged_qkv else 4)),
        ("po", KV_HEADS * SW_NP * SW_NS * HEAD_DIM * 4),
        ("pml", KV_HEADS * SW_NP * SW_NS * (16 if tagged_qkv else 8)),
    ):
        end = -(-end // 256) * 256
        lay[name] = (end, nbytes)
        end += nbytes
    if tagged_qkv:
        lay["y"] = (-(-end // 256) * 256, s * OK * 4)
    return lay


def scratch_bytes(key: DraftPostBuild, *, tagged_qkv: bool = False) -> int:
    lay = scratch_layout(key, tagged_qkv=tagged_qkv)
    return max(o + n for o, n in lay.values())


# Every live (16,128) tile contains 2048 E4M3 values and 64 E8M0 codes.
# A row's four codes at adjacent addresses serve its four 32-column MFMAs.
def _mx_native(lane, wave, w, nbytes, row0, k, live, *, start=0, stop=None):
    per, n = gemv.chunks(k)
    length = nbytes // 2
    total = length + length // 32
    rw = rsrc(w, total)
    # Mask both bases. In particular an inactive payload load must not
    # read the first header when row0 is the first inactive reducer row.
    head = live.select(row0 * (k // 4) + lane * 4, fx.Int32(total // 4))
    codes = live.select(length // 4 + row0 * n + lane % ROWS, fx.Int32(total // 4))
    out = []
    for i in range(start, per if stop is None else stop):
        ch = fx.min(wave + WAVES * i, n - 1)
        p = head + ch * 512
        words = [
            fx.Vector(
                bo.buffer_load(
                    rw, p + 256 * half, vec_width=4, dtype=T.i32, cache_modifier=CM_NT
                )
            )
            for half in range(2)
        ]
        code = fx.Int32(
            bo.buffer_load(
                rw, codes + ch * ROWS, vec_width=1, dtype=T.i32, cache_modifier=CM_NT
            )
        )
        out.append((words, code))
    return out


class _MXTile:
    """Decode the eight values for q only when gemv.mfmas consumes them."""

    def __init__(self, packet):
        self.words, self.codes = packet

    def __getitem__(self, q):
        exponent = (self.codes >> (q * 8)) & fx.Int32(255)
        scale = (exponent << 23).bitcast(fx.Float32)
        vec = self.words[q // 2]
        result = []
        for i in range(2):
            word = vec[2 * (q % 2) + i]
            for high in (False, True):
                pair = rocdl.cvt_scalef32_pk_bf16_fp8(
                    T.bf16x2, as_ir_value(fx.Int32(word)), as_ir_value(scale), high
                )
                result.append(fx.Vector(pair).bitcast(fx.Int32)[0])
        return fx.Vector.from_elements(result, fx.Int32)


def _mx_mfmas(lane, wave, xl, xrow, k, s, ops):
    tiles = [_MXTile(packet) for packet in ops]
    return gemv.mfmas(lane, wave, xl, xrow, k, s, tiles)


def native(lane, wave, w, nbytes, row0, k, live, *, start=0, stop=None):
    """Read MFMA tiles for steps [start, stop). Reducers issue out-of-bounds loads."""
    per, n = gemv.chunks(k)
    r_w = rsrc(w, nbytes)
    head = live.select(row0 * (k // 2) + lane * 4, fx.Int32(nbytes // 4))
    out = []
    for i in range(start, per if stop is None else stop):
        ch = fx.min(wave + WAVES * i, n - 1)
        base = head + ch * 1024
        out.append(
            [
                fx.Vector(
                    bo.buffer_load(
                        r_w,
                        base + 256 * q,
                        vec_width=4,
                        dtype=T.i32,
                        cache_modifier=CM_NT,
                    )
                )
                for q in range(4)
            ]
        )
    return out


# A sender has exactly 56 live lanes, one word per lane. A 64-word
# pitch keeps a 224-byte send in two aligned cache lines. Padding remains
# sentinel. This consumes the footprint of eight of the sixteen reserved rows.
AR_PITCH = 64
AR_TASKS = HIDDEN // ROWS
AR_GROUP = AR_TASKS // NR
AR_WIDTH = 2


def ar_word(src, task, pair):
    return (src * AR_TASKS + task) * AR_PITCH + pair


def ar_item(tid):
    # Each half wave takes one task, with 7 tokens of 8 pairs each.
    # Skip row 7 in each task and the last two task slots in the CTA.
    item = tid * AR_WIDTH
    task = item // AR_PITCH
    row = item // 8 % 8
    live = (task < AR_GROUP) & (row < 7)
    return task, row, item % 8, live


def ar_load(mb, a, starts, live):
    """Poll every source word together with the standard fail-stop timeout."""
    base = _noted(a, "poll")

    def load_all():
        words = []
        for i in starts:
            v = fx.Vector(
                bo.buffer_load(
                    rsrc(base),
                    fx.Int32(i),
                    vec_width=AR_WIDTH,
                    dtype=T.i32,
                    cache_modifier=CM_SYS,
                )
            )
            words.extend([v[j] for j in range(AR_WIDTH)])
        return fx.Vector.from_elements(words, fx.Int32)

    def pending(v):
        bad = v[0] == fx.Int32(SENT)
        for i in range(1, len(starts) * AR_WIDTH):
            bad = bad | (v[i] == fx.Int32(SENT))
        return bad & live

    rid = mb.region_ids.get(a.region, -1)
    return _spin(load_all, pending, mb.health, mb.alarm, rid, fx.Int32(starts[0]), SENT)


# The tagged stack always uses this protocol, for both plain and gathered
# signatures. The private workspace is not shared with another stack.
ACT_PAIRS = 7 * 1792 // 2
ACT_CLEARS = ACT_PAIRS // (4 * NR)
assert ACT_PAIRS == 6272 and ACT_CLEARS == 49 and 4 * ACT_CLEARS * NR == ACT_PAIRS


@traced
def _clear_act(c, r):
    # All 32 reducers enter this branch before reducing AR1. The existing
    # row_squares vmcnt(0) + CTA barrier precedes every MSQ1 publication.
    # No producer or consumer can proceed without every contributing MSQ1.
    tid = c["tid"]
    if tid < ACT_CLEARS:
        i = (r * ACT_CLEARS + tid) * 4
        bo.buffer_store(
            fx.Vector.filled(4, SENT, fx.Int32),
            rsrc(c["act"].value),
            i,
            cache_modifier=CM_DEV,
        )


def _act_starts(c, k):
    assert k == 1792 and c["S"] == 7 and THREADS == 512
    return [4 * fx.min(c["tid"] + THREADS * i, ACT_PAIRS // 4 - 1) for i in range(4)]


def _act_loads(c, k):
    addr = c["act"]
    mb = c["mb"]
    buf = rsrc(_noted(addr, "poll"))
    starts = _act_starts(c, k)

    def load_all():
        words = []
        for i in starts:
            v = fx.Vector(
                bo.buffer_load(
                    buf,
                    i,
                    vec_width=4,
                    dtype=T.i32,
                    cache_modifier=CM_DEV,
                )
            )
            words.extend([v[j] for j in range(4)])
        return fx.Vector.from_elements(words, fx.Int32)

    def pending(v):
        # No atomicity across dwords is assumed. A nonempty cell cannot
        # change until all consumers finish and the next graph launches.
        return _tag_tree([v[j] for j in range(16)], "v_max3_u32") == fx.Int32(SENT)

    rid = mb.region_ids[addr.region]
    words = _spin(load_all, pending, mb.health, mb.alarm, rid, starts[0], SENT)
    return [
        fx.Vector.from_elements([words[4 * i + j] for j in range(4)], fx.Int32)
        for i in range(4)
    ]


@traced
def ar_reduce(c, r, own, res_in, res_cm, res_dst, msq):
    """Consume two adjacent BF16 pairs per live lane, then publish the MSQ."""
    tid = c["tid"]
    task, row, pair, live = ar_item(tid)
    # Inactive lanes read reserved untouched padding. In particular no
    # inactive lane may re-arm a neighbor's live word.
    safe_task = fx.min(task, AR_GROUP - 1)
    t = fx.min(row, 6)
    at = (r * AR_GROUP + safe_task) * AR_PITCH
    offset = at + live.select(row * 8 + pair, fx.Int32(56))
    starts = [src * AR_TASKS * AR_PITCH + offset for src in range(TP)]
    local = safe_task * 8 + pair
    col = r * dk.COLS + local * 2
    loc = (t * HIDDEN + col) // 2
    residual = fx.Vector(
        bo.buffer_load(
            rsrc(res_in), loc, vec_width=AR_WIDTH, dtype=T.i32, cache_modifier=res_cm
        )
    )
    words = ar_load(c["mb"], own, starts, live)
    if live:
        empty = fx.Vector.filled(AR_WIDTH, SENT, fx.Int32)
        for src in range_constexpr(TP):
            bo.buffer_store(empty, rsrc(own.value), starts[src], cache_modifier=CM_SYS)

    # Preserve rank order, both BF16 rounds, FMA order and the original
    # column position of every contribution to the sum of squares.
    out, packed = [], []
    for j in range_constexpr(AR_WIDTH):
        lo, hi = bf2_f32(words[j])
        for src in range_constexpr(1, TP):
            a0, a1 = bf2_f32(words[src * AR_WIDTH + j])
            lo = lo + a0
            hi = hi + a1
        r0, r1 = bf2_f32(residual[j])
        n0 = bf16_round(bf16_round(lo) + r0)
        n1 = bf16_round(bf16_round(hi) + r1)
        if live:
            fx.ptr_store(n0 * n0 + n1 * n1, c["sq"] + (t * PAIRS + local + j))
        packed.append(bf16_pair(n0, n1).bitcast(fx.Int32))
        out.append((live, t, col + 2 * j, n0, n1))
    if live:
        bo.buffer_store(
            fx.Vector.from_elements(packed, fx.Int32),
            rsrc(res_dst),
            loc,
            cache_modifier=CM_DEV,
        )
    dk.row_squares(c, r, msq)
    return out


@traced
def push_pair(c, acc, task, peers):
    """Send a single BF16 pair per lane, with the usual sentinel encoding."""
    s, tid, red = c["S"], c["tid"], c["red"]
    fx.ptr_store(acc, red + tid * 4)
    gpu.barrier()
    if tid < s * 8:
        tt = tid // 8
        r0 = 2 * (tid % 8)
        v0 = bf16_round(row_sum(red, r0, tt))
        v1 = bf16_round(row_sum(red, r0 + 1, tt))
        word = sent_word(bf16_pair(v0, v1))
        at = ar_word(c["rank"], task, tid)
        for p in range_constexpr(TP):
            bo.buffer_store(word, rsrc(peers[p].value), at, cache_modifier=CM_SYS)
    gpu.barrier()


def o_tile_pair(task, wave, lane):
    """The first two waves send matching pairs on the two O tiles."""
    return task + NW * wave, lane // 8 + wave * 8, 2 * (lane % 8)


@traced
def push_o_tiles(c, acc, second, task, peers):
    """Use vacant token columns 8..14 for the second output tile.

    The two owner waves reduce 56 pairs each, preserving the row_sum
    accumulation order and mailbox locations for both tiles.
    """
    s, tid, lane, wave, red = c["S"], c["tid"], c["lane"], c["wave"], c["red"]
    if lane % 16 < s:
        fx.ptr_store(acc, red + tid * 4)
        fx.ptr_store(second, red + (tid + 8) * 4)
    gpu.barrier()
    if tid < 128:  # noqa: SIM102 - uniform wave branch before the lane mask
        if lane < s * 8:
            tile, tt, r0 = o_tile_pair(task, wave, lane)
            v0 = bf16_round(row_sum(red, r0, tt))
            v1 = bf16_round(row_sum(red, r0 + 1, tt))
            word = sent_word(bf16_pair(v0, v1))
            at = ar_word(c["rank"], tile, lane)
            for p in range_constexpr(TP):
                bo.buffer_store(word, rsrc(peers[p].value), at, cache_modifier=CM_SYS)
    gpu.barrier()


_STACK_BUILDS: dict = {}
STACK_STRIDE = 2 * 1024 * 1024
# Use only the unused end of the initial workspace, below the final
# 2048 bytes reserved for the inter-layer QKV handoff.
EPOCH_BYTES_OFFSET = STACK_STRIDE - 4096
STACK_COLS = (
    "attn",
    "res_in",
    "w_o",
    "w_pn",
    "w_gu",
    "w_d",
    "w_nn",
    "res_out",
    "out",
    "w_qkv",
    "w_qn",
    "w_kn",
    "cos_sin",
    "positions",
    "slots",
    "kv",
    "kv_s0",
    "kv_s1",
    "kv_s2",
    "kv_bs",
    "k_scale",
    "v_scale",
    "q_out",
    "query",
    "cache",
    "cache_s0",
    "cache_s1",
    "cache_s2",
    "cache_bs",
    "ks",
    "vs",
    "bt",
    "sl",
    "qsl",
    "zero",
)
STACK_WORDS = 6 * len(STACK_COLS)
COLUMN = {name: i for i, name in enumerate(STACK_COLS)}


def stack_word(tab, idx):
    lo = uniform(fx.ptr_load(tab + 2 * idx))
    hi = uniform(fx.ptr_load(tab + 2 * idx + 1))
    return (fx.Int64(hi) << 32) | fx.Int64(fx.Uint32(lo))


def gu_lane(tid):
    """The two gate/up packet offsets in BF16 columns, then the live predicate."""
    k = tid * 8
    return k, k + 3584, tid < 448


def qkv_lane(tid):
    """QKV packet offset in its K slice, first token and live predicate."""
    return (tid % 256) * 8, tid // 256, tid % 256 < 224


def norm_word(w, col):
    """Eight contiguous BF16 norm weights. Keep the raw packet until use."""
    return fx.Vector(bo.buffer_load(rsrc(w), col // 2, vec_width=4, dtype=T.i32))


def norm_rows(c, src, cm, k0, kn, k, weight, start, count, stride):
    """Rows in registers use one norm packet and keep the original LDS pitch."""
    wv = dk._f8(weight)
    for i in range(count):
        t = start + i * stride
        v = fx.Vector(
            bo.buffer_load(
                rsrc(src),
                (t * HIDDEN + k0 + k) // 2,
                vec_width=4,
                dtype=T.i32,
                cache_modifier=cm,
            )
        )
        rs = fx.ptr_load(c["rstd"] + t)
        xv = dk._f8(v)
        x = dk._w4([xv[j] * rs * wv[j] for j in range(8)])
        fx.ptr_store(x, c["xl"] + (t * (kn + LDS_PAD) + k) // 2)


@traced
def gu_rows(c, src, w0, w1):
    """Seven whole waves each own two 8-column vectors at every row."""
    k0, k1, live = gu_lane(c["tid"])
    if live:
        norm_rows(c, src, CM_DEV, 0, HIDDEN, k0, w0, 0, 7, 1)
        norm_rows(c, src, CM_DEV, 0, HIDDEN, k1, w1, 0, 7, 1)
    gpu.barrier()


@traced
def qkv_rows(c, src, w0, k0, cm):
    """Two 224-lane groups own alternating rows of this K slice."""
    tid = c["tid"]
    k, first, live = qkv_lane(tid)
    if live:
        norm_rows(c, src, cm, k0, QK_K, k, w0, first, 3, 2)
        if tid < 224:
            norm_rows(c, src, cm, k0, QK_K, k, w0, 6, 1, 1)
    gpu.barrier()


@traced
def send_qkv(c, acc, task):
    """Every lane writes its current slot, including padded tokens."""
    tid, red = c["tid"], c["red"]
    fx.ptr_store(acc, red + (c["wave"] * 64 + c["lane"]) * 4)
    gpu.barrier()
    if tid < c["S"] * ROWS:
        value = row_sum(red, tid % ROWS, tid // ROWS)
        c["put"](c["qkvp"], task * c["S"] * ROWS + tid, value)


@traced
def stage_native(c, key, a):
    """The next layer's head on every CTA: qkv task (row group task / 4, K
    slice bid % 4; its weights in flight over the MSQ2 wait), the slice's
    normed rows (``a["src"]`` x rstd x the next input_layernorm) in LDS, the
    f32 partial -> QKVP; then the finisher CTAs' heads."""
    s, lane, wave, bid = c["S"], c["lane"], c["wave"], c["bid"]
    q = bid % KSPLIT
    task = bid ^ fx.Int32(QKV_XOR) if c["tagged_qkv"] else bid
    ops = gemv.tiled_loads(lane, wave, a["w_qkv"], task * ROWS, QK_K)
    # Prefetch only immutable weights before MSQ. Inactive lanes read
    # the last complete packet and never access activations or write LDS.
    j = fx.min(c["tid"] % 256, 223) * 8
    nn = norm_word(a["w_nn"], q * QK_K + j)
    rocdl.sched_barrier(0)
    wait_rstd(c, c["msq2"], key.out_eps)
    stamp(c["tl_on"], c["tls"], c["tid"], 10)
    qkv_rows(c, a["src"], nn, q * QK_K, a["src_cm"])
    acc = gemv.mfmas(lane, wave, c["xl"], QK_K + LDS_PAD, QK_K, s, ops)
    if const_expr(c["tagged_qkv"]):
        send_qkv(c, acc, task)
    else:
        store_part(c, acc, bid)
    stamp(c["tl_on"], c["tls"], c["tid"], 11)
    if const_expr(c["tagged_qkv"]):
        if (bid >= QKV_FINISH) & (bid < QKV_FINISH + NHEAD):
            finish_head_rows(c, key, a, bid - QKV_FINISH, wave)
    elif bid >= HEAD0:
        finish_head(c, key, a, bid - HEAD0)
    stamp(c["tl_on"], c["tls"], c["tid"], 12)


@traced
def cache_entry(env, key, tid, lay):
    # SWA and O workers other than the finishers can proceed immediately.
    # Each AR1 reducer alone reads its own 224 columns of the embedding.
    table = env["table"]
    bid = env["bid"]
    ids = stack_word(table, COLUMN["attn"])
    # Plain and gathered graphs share the six slots and the private step.
    # Refresh dormant tags now so a plain call after 2**22-1 intervening
    # lookups can never consume its own old MSQs or QKV partials. No current
    # consumer reads either region. The next graph is ordered by the stream.
    if (bid >= 144) & (bid < 208):  # noqa: SIM102 - CTA guard
        if tid < 448:
            target = env["workspace"] + fx.Int64(lay["qkvp"][0])
            ix = (bid - 144) * 448 + tid
            bo.buffer_store(
                fx.Int32(0), rsrc(target), 2 * ix + 1, cache_modifier=CM_DEV
            )
    if bid == 143:  # noqa: SIM102 - CTA guard
        if tid < 224:
            dest = env["workspace"] + fx.Int64(lay["msq2"][0])
            bo.buffer_store(fx.Int32(0), rsrc(dest), 2 * tid + 1, cache_modifier=CM_DEV)
    if bid >= NW:
        src = stack_word(table, COLUMN["res_in"])
        dst = stack_word(table, COLUMN["res_out"])
        if tid < 7 * 28:
            t = tid // 28
            col = (bid - NW) * 224 + (tid % 28) * 8
            token = ld_i32(ids, t)
            row = ((token >= 0) & (token < VOCAB)).select(token, 0)
            data = fx.Vector(
                bo.buffer_load(
                    rsrc(src), (row * HIDDEN + col) // 2, vec_width=4, dtype=T.i32
                )
            )
            bo.buffer_store(
                data, rsrc(dst), (t * HIDDEN + col) // 2, cache_modifier=CM_DEV
            )
        rocdl.s_waitcnt(vmcnt=0)
    if (bid >= QKV_FINISH) & (bid < QKV_FINISH + NHEAD):
        wave, lane = tid // 64, tid % 64
        token = ld_i32(ids, fx.min(wave, 6))
        valid = (token >= 0) & (token < VOCAB)
        # Bound both embedding and projected reads even on malformed inputs.
        # One head reports invalid IDs using the regular fail-stop protocol.
        if (bid == QKV_FINISH) & (lane == 0) & (wave < 7) & ~valid:
            bo.buffer_store(fx.Int32(1), rsrc(env["alarm"]), 0, cache_modifier=CM_SYS)
            rocdl.s_waitcnt(vmcnt=0)
            bo.buffer_store(
                fx.Int32(1), rsrc(env["health"]), FAILED, cache_modifier=CM_SYS
            )
        row = valid.select(token, 0)
        off = (row * NHEAD + bid - QKV_FINISH) * HEAD_DIM + lane
        val = dk.ld_bf(stack_word(table, COLUMN["out"]), off)
        # The original epilogue consumes either n (Q/K) or v (V), never both.
        h = bid - QKV_FINISH
        dk.write_head_rows(
            key,
            {
                "in_stack": True,
                "cos_sin": stack_word(table, COLUMN["cos_sin"]),
                "positions": stack_word(table, COLUMN["positions"]),
                "slots": stack_word(table, COLUMN["slots"]),
                "kv": stack_word(table, COLUMN["kv"]),
                "kv_s0": uniform(fx.ptr_load(table + 2 * COLUMN["kv_s0"])),
                "kv_s1": uniform(fx.ptr_load(table + 2 * COLUMN["kv_s1"])),
                "kv_s2": uniform(fx.ptr_load(table + 2 * COLUMN["kv_s2"])),
                "kv_bs": uniform(fx.ptr_load(table + 2 * COLUMN["kv_bs"])),
                "k_scale": stack_word(table, COLUMN["k_scale"]),
                "v_scale": stack_word(table, COLUMN["v_scale"]),
                "q_out": stack_word(table, COLUMN["q_out"]),
            },
            h,
            fx.min(wave, 6),
            wave < 7,
            lane,
            h < Q_HEADS,
            h >= Q_HEADS + KV_HEADS,
            val,
            val,
        )
        tag = (env["step"] % (1 << 22)) * TAG_SLOTS
        notify = Mailbox(tag + 1, env["health"], env["alarm"], region_ids(REGIONS))
        signal = sreg(env["workspace"], 2 * STACK_STRIDE - 2048, "qkvrdy")
        publish(notify.put, signal, bid - QKV_FINISH, fx.Int32(1), tid == 0)
    gpu.barrier()


def build_stack(
    key: DraftPostBuild,
    gather: bool = False,
    advance: bool = False,
    *,
    tagged_qkv: bool = False,
    first: str = "stock",
    mx_ffn: bool = False,
):
    prime = first == "prime"
    lookup = first == "lookup"
    if first != "stock" and not (
        (prime or lookup) and gather and tagged_qkv and advance
    ):
        raise ValueError("Draft lookup requires the tagged gathered stack")
    if tagged_qkv and not advance:
        raise ValueError("Tagged QKV requires the private stack epoch")
    if mx_ffn and (not tagged_qkv or prime):
        raise ValueError("MXFP8 FFN requires the tagged seven-row draft stack")
    cache_key = (key, gather, advance, tagged_qkv, first, mx_ffn)
    if cache_key in _STACK_BUILDS:
        return _STACK_BUILDS[cache_key]
    check(key)
    assert key.kv_fp8 and key.pre and key.post and not key.embed
    assert not gu_split(key.tokens)
    assert not key.timeline and key.tokens == 7 and key.inter == 1792
    assert WAVES == 8 and 2 * NW == AR_TASKS
    assert THREADS == 512 and HIDDEN == 7168 and QK_K == 1792
    assert TP == 8 and ROWS == 16 and AR_TASKS == NR * AR_GROUP == 448
    assert PAIRS == AR_GROUP * 8 and AR_GROUP * AR_PITCH <= THREADS * AR_WIDTH
    assert dk.ar_half_pairs() >= TP * AR_TASKS * AR_PITCH
    size = scratch_bytes(key, tagged_qkv=tagged_qkv)
    assert size <= STACK_STRIDE - 2048
    if tagged_qkv:
        assert (SW_K, SW_NS, SW_NP, KV_HEADS, NR, OK) == (66, 33, 48, 2, 32, 768)
        assert NW + key.tokens * KV_HEADS <= BLOCKS
        assert (BLOCKS, KSPLIT, NHEAD, HEAD_DIM, NW) == (256, 4, 16, 64, 224)
        assert QKV_FINISH + NHEAD <= NW and QKV_XOR == BLOCKS // 2
    if advance:
        assert size <= EPOCH_BYTES_OFFSET
        assert dk.LAUNCH_SLOTS % 2 == 0 and BLOCKS * 4 <= 2048
    s, inter = key.tokens, key.inter
    lay = scratch_layout(key, tagged_qkv=tagged_qkv)
    if tagged_qkv:
        # Keep the slot ABI. Only the first half holds active words.
        assert lay["act"][0] % 256 == 0 and lay["act"][1] == ACT_PAIRS * 8
    if lookup:
        assert lay["msq2"][1] == 224 * 8 and lay["qkvp"][1] == 448 * 64 * 8
        assert SW_K <= 143 and (QKV_FINISH, NW, AR_WIDTH, NR) == (208, 224, 2, 32)
    play = peer_layout()
    half = peer_half_bytes()
    xk = HIDDEN
    xwords = max(
        s * (xk + LDS_PAD) // 2,
        s * (inter + LDS_PAD) // 2,
        s * (OK + LDS_PAD) // 2,
        s * (QK_K + LDS_PAD) // 2,
    )

    @fx.struct
    class Lds:
        red: fx.Array[fx.Float32, WAVES * 64 * 4, 16]
        sq: fx.Array[fx.Float32, MAX_S * PAIRS, 16]
        rstd: fx.Array[fx.Float32, 16, 16]
        tls: fx.Array[fx.Int64, TL_POINTS, 16]
        xl: fx.Array[fx.Int32, xwords, 16]
        tab: fx.Array[fx.Int32, 2 * STACK_WORDS, 16]

    assert lds_bytes(Lds) <= LDS_BYTES, lds_bytes(Lds)

    keyed = key_tuple(key, _SOURCES) + (("gather", gather),)
    name = "k3_dspark_stack_s7_fp8_pair_o"
    if advance:
        name += "_epoch"
        keyed += (("epoch", True),)
    name += "_embed" if gather else ""
    if tagged_qkv:
        name += "_qkv_act"
        keyed += (("tagged_qkv", True),)
    if mx_ffn:
        name += "_mxffn"
        keyed += (("mx_ffn", True),)
    if first != "stock":
        name += "_" + first
        keyed += (("first", first),)

    ffn_load = _mx_native if mx_ffn else native
    ffn_mfmas = _mx_mfmas if mx_ffn else gemv.mfmas
    ffn_loads = 3 if mx_ffn else 4

    @traced
    def iteration(env, slot):
        table = env["table"]
        idx = slot * len(STACK_COLS)
        # Load a known zero to rematerialize the lane indices in the loop.
        # Holding their derived values across the backedge spills VGPRs.
        z64 = stack_word(table, idx + len(STACK_COLS) - 1)
        z = fx.Int32(z64)
        tid = (env["w64"] + lane_iota(z)) & (THREADS - 1)
        bid = (env["bid"] + z) & (BLOCKS - 1)
        lane, wave = tid % 64, tid // 64
        peers, rank = env["peers"] + z64, env["rank"] + z
        health, alarm = (
            env["health"] + z64,
            env["alarm"] + z64,
        )
        scratch = env["workspace"] + z64 + fx.Int64(slot) * STACK_STRIDE
        if const_expr(advance):
            tag = (env["step"] % (1 << 22)) * TAG_SLOTS + slot
            par = slot % 2
        else:
            epoch = env["epoch"] + z64
            tag = step_tag(epoch, slot) - 1
            par = launch_parity(epoch, slot)
        mb = Mailbox(tag, health, alarm, region_ids(REGIONS))
        bases = peer_bases(peers, TP)
        own = load_ptr64(peers, rank)
        peer = {}
        for region in ("ar1", "ar2"):
            off = play[region][0]
            peer[region] = [
                shift(preg(b, off, region), fx.Int64(par) * half) for b in bases
            ]
            peer[region + "_own"] = shift(preg(own, off, region), fx.Int64(par) * half)
        c = {
            "S": s,
            "tid": tid,
            "bid": bid,
            "lane": lane,
            "wave": wave,
            "rank": rank,
            "mb": mb,
            "put": mb.put,
            "poll": mb.poll,
            "red": env["red"],
            "sq": env["sq"],
            "rstd": env["rstd"],
            "xl": env["xl"],
            "act": sreg(scratch, lay["act"][0], "gurdy")
            if tagged_qkv
            else scratch + fx.Int64(lay["act"][0]),
            "tagged_qkv": tagged_qkv,
            "qkvp": sreg(scratch, lay["qkvp"][0], "qkvrdy")
            if tagged_qkv
            else scratch + fx.Int64(lay["qkvp"][0]),
            "msq2": sreg(scratch, lay["msq2"][0], "msq2"),
            "qkvrdy": sreg(scratch, lay["qkvrdy"][0], "qkvrdy"),
            "gurdy": sreg(scratch, lay["gurdy"][0], "gurdy"),
        }
        res = scratch + fx.Int64(lay["res"][0])
        msq1 = sreg(scratch, lay["msq1"][0], "msq1")
        msq2 = c["msq2"]
        is_red = bid >= NW
        is_w = bid < NW
        rb = bid - NW  # a reducer's index
        on, tls = key.timeline, env["tls"]
        c["tl_on"], c["tls"] = on, tls
        stamp_begin(on, tls, tid, TL_POINTS)

        if slot > 0:
            # Issue O projection reads ahead of attention.
            # Issue the first gate/up loads after local attention work so
            # they do not compete with the initial O reads.
            o_n = HIDDEN * OK * 2
            g_n = 2 * inter * HIDDEN * 2
            d_n = HIDDEN * inter * 2
            rocdl.sched_barrier(0)
            oops = native(
                lane,
                wave,
                stack_word(table, idx + COLUMN["w_o"]),
                o_n,
                bid * ROWS,
                OK,
                is_w,
            )
            oops1 = native(
                lane,
                wave,
                stack_word(table, idx + COLUMN["w_o"]),
                o_n,
                (bid + NW) * ROWS,
                OK,
                is_w,
            )
            rocdl.sched_barrier(0)
            # All 16 head producers of the previous stage publish the current
            # row's mailbox tag, after draining both Q and KV writes.
            if bid >= NW:
                wait_flags(c, sreg(scratch, STACK_STRIDE - 2048, "qkvrdy"), NHEAD)
            sa = {
                "query": stack_word(table, idx + COLUMN["query"]),
                "cache": stack_word(table, idx + COLUMN["cache"]),
                "cache_s0": uniform(
                    fx.ptr_load(table + 2 * (idx + COLUMN["cache_s0"]))
                ),
                "cache_s1": uniform(
                    fx.ptr_load(table + 2 * (idx + COLUMN["cache_s1"]))
                ),
                "cache_s2": uniform(
                    fx.ptr_load(table + 2 * (idx + COLUMN["cache_s2"]))
                ),
                "cache_bs": uniform(
                    fx.ptr_load(table + 2 * (idx + COLUMN["cache_bs"]))
                ),
                "ks": stack_word(table, idx + COLUMN["ks"]),
                "vs": stack_word(table, idx + COLUMN["vs"]),
                "bt": stack_word(table, idx + COLUMN["bt"]),
                "sl": stack_word(table, idx + COLUMN["sl"]),
                "qsl": stack_word(table, idx + COLUMN["qsl"]),
                "pending": sreg(scratch, STACK_STRIDE - 2048, "qkvrdy"),
                "srdy": sreg(scratch, lay["srdy"][0], "srdy"),
                "ardy": sreg(scratch, lay["ardy"][0], "ardy"),
                "po": scratch + fx.Int64(lay["po"][0]),
                "pml": sreg(scratch, lay["pml"][0], "srdy")
                if tagged_qkv
                else scratch + fx.Int64(lay["pml"][0]),
                "y": sreg(scratch, lay["y"][0], "ardy") if tagged_qkv else None,
            }
            swa_front(c, key, stack_word(table, idx + COLUMN["attn"]), sa)
            # Most workers do no local SWA. Use their wait for the
            # combined attention rows to start loading gate/up weights.
            # Preserve the chunk order consumed by the gate/up MFMAs.
            rocdl.sched_barrier(0)
            gu_early = ffn_load(
                lane,
                wave,
                stack_word(table, idx + COLUMN["w_gu"]),
                g_n,
                bid * ROWS,
                HIDDEN,
                is_w,
                stop=GU_EARLY_STEPS,
            )
            rocdl.sched_barrier(0)
            if is_w:
                if const_expr(tagged_qkv):
                    rows_store(c, _attention_loads(c, sa), OK)
                else:
                    wait_flags(c, sa["ardy"], s * KV_HEADS)
                    rows_store(
                        c,
                        row_loads(
                            c, stack_word(table, idx + COLUMN["attn"]), OK, CM_DEV
                        ),
                        OK,
                    )
                acc_o = gemv.mfmas(lane, wave, c["xl"], OK + LDS_PAD, OK, s, oops)
                acc_o1 = gemv.mfmas(lane, wave, c["xl"], OK + LDS_PAD, OK, s, oops1)
                push_o_tiles(c, acc_o, acc_o1, bid, peer["ar1"])
            stamp(on, tls, tid, 1)

            # ---- reducers: AR1 + residual -> RES, MSQ1
            if is_red:
                if const_expr(tagged_qkv):
                    _clear_act(c, rb)
                ar_reduce(
                    c,
                    rb,
                    peer["ar1_own"],
                    stack_word(table, idx + COLUMN["res_in"]),
                    CM_DEV,
                    res,
                    msq1,
                )
            stamp(on, tls, tid, 2)

            # ---- workers: the gate_up weights in flight over the MSQ1 wait,
            # then the normed rows, gate_up -> ACT and down projection.
            if is_w:
                gops = gu_early + ffn_load(
                    lane,
                    wave,
                    stack_word(table, idx + COLUMN["w_gu"]),
                    g_n,
                    bid * ROWS,
                    HIDDEN,
                    is_w,
                    start=GU_EARLY_STEPS,
                )
                pn = stack_word(table, idx + COLUMN["w_pn"])
                # As in stage_native, clamp both prefetches independently
                # of the live predicate. Residual loads follow wait_rstd.
                j = fx.min(tid, 447) * 8
                pn0 = norm_word(pn, j)
                pn1 = norm_word(pn, j + 3584)
                rocdl.sched_barrier(0)
                wait_rstd(c, msq1, key.eps)
                stamp(on, tls, tid, 3)
                gu_rows(c, res, pn0, pn1)
                rocdl.sched_barrier(0)
                # Start down reads after normalization. Limiting live
                # values leaves room for concurrent side-stream copies.
                # The other half issues after the ACT store. Only the plain
                # ACT path needs a vmcnt allowance for these later reads.
                down_first, down_second = (
                    ffn_load(
                        lane,
                        wave,
                        stack_word(table, idx + COLUMN["w_d"]),
                        d_n,
                        bid * ROWS,
                        inter,
                        is_w,
                        stop=1,
                    ),
                    ffn_load(
                        lane,
                        wave,
                        stack_word(table, idx + COLUMN["w_d"]),
                        d_n,
                        (bid + NW) * ROWS,
                        inter,
                        is_w,
                        stop=1,
                    ),
                )
                rocdl.sched_barrier(0)
                acc_g = ffn_mfmas(
                    lane, wave, c["xl"], HIDDEN + LDS_PAD, HIDDEN, s, gops
                )
                dops, dops1 = store_act(
                    c,
                    acc_g,
                    bid,
                    inter,
                    lambda: (
                        down_first
                        + ffn_load(
                            lane,
                            wave,
                            stack_word(table, idx + COLUMN["w_d"]),
                            d_n,
                            bid * ROWS,
                            inter,
                            is_w,
                            start=1,
                        ),
                        down_second
                        + ffn_load(
                            lane,
                            wave,
                            stack_word(table, idx + COLUMN["w_d"]),
                            d_n,
                            (bid + NW) * ROWS,
                            inter,
                            is_w,
                            start=1,
                        ),
                    ),
                    2 * ffn_loads * (gemv.chunks(inter)[0] - 1),
                )
                stamp(on, tls, tid, 5)

                # ---- down: every task's ACT, then both down tasks
                if const_expr(tagged_qkv):
                    # Each poll checks the tag on the value it consumes.
                    # rows_store still synchronizes the LDS tile before use.
                    actl = _act_loads(c, inter)
                else:
                    wait_flags(c, c["gurdy"], gu_tasks(inter))
                    actl = row_loads(c, c["act"], inter, CM_DEV)
                stamp(on, tls, tid, 6)
                rows_store(c, actl, inter)
                stamp(on, tls, tid, 7)
                acc_d = ffn_mfmas(lane, wave, c["xl"], inter + LDS_PAD, inter, s, dops)
                push_pair(c, acc_d, bid, peer["ar2"])
                acc_d1 = ffn_mfmas(
                    lane, wave, c["xl"], inter + LDS_PAD, inter, s, dops1
                )
                push_pair(c, acc_d1, bid + NW, peer["ar2"])
                stamp(on, tls, tid, 8)

            # Add the residual and publish the second mean square.
            if is_red:
                items = ar_reduce(
                    c,
                    rb,
                    peer["ar2_own"],
                    res,
                    CM_DEV,
                    stack_word(table, idx + COLUMN["res_out"]),
                    msq2,
                )
                stamp(on, tls, tid, 9)
                if slot == 5:
                    wait_rstd(c, msq2, key.out_eps)
                    stamp(on, tls, tid, 10)
                    for live, t, col, m0, m1 in items:
                        w = fx.Int32(
                            bo.buffer_load(
                                rsrc(stack_word(table, idx + COLUMN["w_nn"])),
                                col // 2,
                                vec_width=1,
                                dtype=T.i32,
                            )
                        )
                        w0, w1 = bf2_f32(w)
                        rs = fx.ptr_load(c["rstd"] + t)
                        if live:
                            bo.buffer_store(
                                bf16_pair(m0 * rs * w0, m1 * rs * w1),
                                rsrc(stack_word(table, idx + COLUMN["out"])),
                                (t * HIDDEN + col) // 2,
                            )
        else:
            # Compute the embeddings' sums of squares in the first iteration.
            if is_red:
                src = stack_word(table, idx + COLUMN["res_in"])
                if const_expr(gather):
                    # Slot zero has no attention output. Its attn word holds
                    # the int32 token IDs. Publish res_out before the MSQ tag,
                    # as in the original embedding-aware first head.
                    ids = stack_word(table, idx + COLUMN["attn"])
                    rows = stack_word(table, idx + COLUMN["res_out"])
                    norm_parts(c, rb, src, msq2, ids, rows)
                else:
                    norm_parts(c, rb, src, msq2)

        if slot < 5:
            stage_native(
                c,
                key,
                {
                    "in_stack": True,
                    "prime": prime,
                    "ids": stack_word(table, idx + COLUMN["attn"])
                    if prime
                    else fx.Int64(0),
                    "src": stack_word(table, idx + COLUMN["res_out"]),
                    "src_cm": CM_DEV,
                    "w_nn": stack_word(table, idx + COLUMN["w_nn"]),
                    "w_qkv": stack_word(table, idx + COLUMN["w_qkv"]),
                    "w_qn": stack_word(table, idx + COLUMN["w_qn"]),
                    "w_kn": stack_word(table, idx + COLUMN["w_kn"]),
                    "cos_sin": stack_word(table, idx + COLUMN["cos_sin"]),
                    "positions": stack_word(table, idx + COLUMN["positions"]),
                    "slots": stack_word(table, idx + COLUMN["slots"]),
                    "kv": stack_word(table, idx + COLUMN["kv"]),
                    "kv_s0": uniform(fx.ptr_load(table + 2 * (idx + COLUMN["kv_s0"]))),
                    "kv_s1": uniform(fx.ptr_load(table + 2 * (idx + COLUMN["kv_s1"]))),
                    "kv_s2": uniform(fx.ptr_load(table + 2 * (idx + COLUMN["kv_s2"]))),
                    "kv_bs": uniform(fx.ptr_load(table + 2 * (idx + COLUMN["kv_bs"]))),
                    "k_scale": stack_word(table, idx + COLUMN["k_scale"]),
                    "v_scale": stack_word(table, idx + COLUMN["v_scale"]),
                    "q_out": stack_word(table, idx + COLUMN["q_out"]),
                },
            )

            # Publish only after Q/K/V stores have drained, as for the
            # ordinary stack. The next slot still waits on the same 16 tags.
            start = QKV_FINISH if tagged_qkv else HEAD0
            ready = bid >= start
            if const_expr(tagged_qkv):
                ready = ready & (bid < start + NHEAD)
            if ready:
                notify = Mailbox(tag + 1, health, alarm, region_ids(REGIONS))
                signal = sreg(scratch, 2 * STACK_STRIDE - 2048, "qkvrdy")
                publish(notify.put, signal, bid - start, fx.Int32(1), tid == 0)
        gpu.barrier()

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def stack_kernel(
        table: Int64,
        workspace: Int64,
        peers: Int64,
        rank: Int32,
        epoch: Int64,
        health: Int64,
        alarm: Int64,
        layers: Int32,
    ):
        _ = keyed
        tid = fx.thread_idx.x
        alloc = fx.SharedAllocator()
        lds = alloc.allocate(Lds).peek()
        tab = lds.tab.ptr
        if const_expr(advance):
            # Own one private step counter per workgroup. Slot zero
            # forms the first QKV and never uses O projection weights,
            # so its w_o entry can broadcast the step at the table barrier.
            # The Markov sampler reads the public scalar after this launch.
            if tid == 0:
                step = (
                    ld_i32(workspace + fx.Int64(EPOCH_BYTES_OFFSET), fx.block_idx.x) + 1
                )
                fx.ptr_store(step, tab + 2 * COLUMN["w_o"])
            if (tid == 1) & (fx.block_idx.x == 0):
                bo.buffer_store(ld_i32(epoch, 0) + 1, rsrc(epoch), 0)
            if (tid < STACK_WORDS) & (tid != COLUMN["w_o"]):
                x = fx.Vector(
                    bo.buffer_load(rsrc(table), 2 * tid, vec_width=2, dtype=T.i32)
                )
                fx.ptr_store(x[0], tab + 2 * tid)
                fx.ptr_store(x[1], tab + 2 * tid + 1)
        else:
            if tid < STACK_WORDS:
                x = fx.Vector(
                    bo.buffer_load(rsrc(table), 2 * tid, vec_width=2, dtype=T.i32)
                )
                fx.ptr_store(x[0], tab + 2 * tid)
                fx.ptr_store(x[1], tab + 2 * tid + 1)
        gpu.barrier()
        env = {
            "w64": uniform(tid),
            "bid": fx.block_idx.x,
            "workspace": workspace,
            "table": tab,
            "peers": peers,
            "rank": rank,
            "epoch": epoch,
            "health": health,
            "alarm": alarm,
            "red": lds.red.ptr,
            "sq": lds.sq.ptr,
            "rstd": lds.rstd.ptr,
            "xl": lds.xl.ptr,
            "tls": lds.tls.ptr,
        }
        if const_expr(advance):
            env["step"] = uniform(fx.ptr_load(tab + 2 * COLUMN["w_o"]))
        if const_expr(prime):
            iteration(env, fx.Int32(0))
        else:
            if const_expr(lookup):
                cache_entry(env, key, tid, lay)
            slot = fx.Int32(1 if lookup else 0)
            while slot <= layers:
                iteration(env, slot)
                slot = slot + 1
        if const_expr(advance):  # noqa: SIM102 - compile-time guard
            if tid == 0:
                bo.buffer_store(
                    fx.ptr_load(tab + 2 * COLUMN["w_o"]),
                    rsrc(workspace + fx.Int64(EPOCH_BYTES_OFFSET)),
                    fx.block_idx.x,
                )

    @flyc.jit
    def launch_stack(
        table: Int64,
        workspace: Int64,
        peers: Int64,
        rank: Int32,
        epoch: Int64,
        health: Int64,
        alarm: Int64,
        layers: Int32,
        stream: fx.Stream = _STREAM,
    ):
        _ = keyed
        stack_kernel(
            table, workspace, peers, rank, epoch, health, alarm, layers
        ).launch(grid=(BLOCKS,), block=(THREADS,), stream=stream)

    _STACK_BUILDS[cache_key] = launch_stack
    return launch_stack


class DraftStack:
    """Static packed weights and private scratch for one serial TP8 runner."""

    def __init__(
        self,
        runner,
        key: DraftPostBuild,
        weights,
        *,
        gather=False,
        advance=False,
        tagged_qkv=False,
    ):
        assert len(weights) == 5
        self.key = key
        self.runner = runner
        self.advance = advance
        # Both signatures alternate on a single workspace and epoch.
        self.tagged_qkv = tagged_qkv
        self.first_lookup = None
        self.fn = build_stack(key, advance=advance, tagged_qkv=tagged_qkv)
        self.embed_fn = (
            build_stack(key, gather=True, advance=advance, tagged_qkv=tagged_qkv)
            if gather
            else None
        )
        self.weights = []
        self.qkv = []
        for w in weights:
            gu = w["w_gu"]
            # Each gate/up worker owns eight rows of each projection.
            interleaved = gu.view(2, -1, 8, HIDDEN).transpose(0, 1).reshape_as(gu)
            self.weights.append(
                dict(
                    w_o=pack(w["w_o"]),
                    w_pn=w["w_pn"],
                    w_gu=pack(interleaved),
                    w_d=pack(w["w_d"]),
                    w_nn=w["w_nn"],
                )
            )
            self.qkv.append(pack(w["w_qkv"]))
        device = runner.epoch.device
        self.workspace = torch.zeros(6 * STACK_STRIDE, dtype=torch.uint8, device=device)
        shape = (key.tokens, HIDDEN)
        self.out = torch.empty(shape, device=device, dtype=torch.bfloat16)
        self.res = [torch.empty_like(self.out) for _ in weights]
        self.ao = [
            torch.empty(
                key.tokens, Q_HEADS, HEAD_DIM, device=device, dtype=torch.bfloat16
            )
            for _ in weights
        ]
        self.queries = [torch.empty_like(a) for a in self.ao]
        self.tables: dict = {}
        self.captured_hosts: list[torch.Tensor] = []

    def compile(self):
        """Warm the single kernel signature before any rank enters the launch."""
        old = os.environ.get("COMPILE_ONLY")
        os.environ["COMPILE_ONLY"] = "1"
        try:
            self.fn(*[0] * 8, stream=torch.cuda.current_stream())
            if self.embed_fn is not None:
                self.embed_fn(*[0] * 8, stream=torch.cuda.current_stream())
            if self.first_lookup is not None:
                self.first_lookup.fn(*[0] * 8, stream=torch.cuda.current_stream())
        finally:
            if old is None:
                del os.environ["COMPILE_ONLY"]
            else:
                os.environ["COMPILE_ONLY"] = old

    def _table(
        self, embedding, w_first, head, metadata, lookup=None, *, projected=None
    ):
        # Slot 0 forms the first head. Slots 1..5 consume the preceding head
        # and form the next one, ending with the final norm in slot 5.
        rows = []
        for slot in range(6):
            row: dict = dict.fromkeys(STACK_COLS, 0)
            if slot == 0:
                row.update(res_in=embedding, res_out=embedding, w_nn=w_first)
                if lookup is not None:
                    weight, ids = lookup
                    row.update(res_in=weight, attn=ids)
                    if projected is not None:
                        row["out"] = projected
            else:
                i = slot - 1
                h = head[i]
                kv = h["kv"]
                bt, sl, qsl = metadata[i]
                row.update(
                    attn=self.ao[i],
                    res_in=embedding if i == 0 else self.res[i - 1],
                    res_out=self.res[i],
                    out=self.out,
                    query=h["q_out"],
                    cache=kv,
                    cache_bs=kv.shape[2],
                    ks=h["k_scale"],
                    vs=h["v_scale"],
                    bt=bt,
                    sl=sl,
                    qsl=qsl,
                    **self.weights[i],
                )
                for j in range(3):
                    row[f"cache_s{j}"] = kv.stride(j)
            if slot < 5:
                row.update(head[slot])
                row["w_qkv"] = self.qkv[slot]
                kv = row["kv"]
                row["kv_bs"] = kv.shape[2]
                for j in range(3):
                    row[f"kv_s{j}"] = kv.stride(j)
            rows.append(
                tuple(
                    v if isinstance(v, int) else v.data_ptr()
                    for v in (row[k] for k in STACK_COLS)
                )
            )
        stamp = tuple(rows)
        if stamp in self.tables:
            return self.tables[stamp]
        # Never overwrite a table referenced by an earlier graph. When
        # capture sees new addresses, retain its pinned source for replay.
        device = self.workspace.device
        if torch.cuda.is_current_stream_capturing():
            host = torch.tensor(rows, device="cpu", dtype=torch.long, pin_memory=True)
            self.captured_hosts.append(host)
            return host.to(device, non_blocking=True)
        table = torch.tensor(rows, device=device, dtype=torch.long)
        if len(self.tables) < 4:
            self.tables[stamp] = table
        return table

    def forward(self, embedding, w_first, head, metadata, *, lookup=None):
        fn = self.fn if lookup is None else self.embed_fn
        assert fn is not None
        bank = self.first_lookup
        projected = None
        if (
            bank is not None
            and lookup is not None
            and bank.matches(lookup[0], w_first, head[0], self.qkv[0])
        ):
            fn = bank.fn
            projected = bank.values
        table = self._table(
            embedding, w_first, head, metadata, lookup, projected=projected
        )
        r = self.runner
        _run_compiled(
            fn,
            table.data_ptr(),
            self.workspace.data_ptr(),
            r.peer_table.data_ptr(),
            r.rank,
            r.epoch.data_ptr(),
            r.health.data_ptr(),
            r.alarm,
            5,
            torch.cuda.current_stream(),
        )
        return self.out

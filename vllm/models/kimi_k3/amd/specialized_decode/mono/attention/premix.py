# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compute static AttnRes at DSA entry or after the first K1 block write.

For each token let A be the FP32 sum of immutable blocks weighted by
exp(logit - static_max), and D the sum of those weights. The prefix P
only becomes available after the TP reduction. With a and b the two
exponentials relative to the joint maximum, the mixed row is

    Y = (a A + b P) / (a D + b).

Fold the denominator into the RMS epsilon. Compute the squared norm
of the numerator from ||A||², <A,P>, ||P||² in the same poll that
collects the prefix logit. This removes the second cross-CTA reduction
unless cancellation makes the squared norm unreliable. The prefix
update and BF16 output retain their original ownership and formats.
"""

import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T

from vllm.models.kimi_k3.amd.specialized_decode.mono.attention.kda import (
    GSL,
    HIDDEN,
    MSQ0,
    ahead_all,
    ahead_index,
    ahead_logit,
    ahead_pair,
    ahead_read,
    ar8_col,
    ar8_dt,
    ar8_raw,
    ar8_sq,
    ar8_val,
    bf4_words,
    bf16r,
    f4,
    f32_of,
    native_ix,
    raw4,
    store_mx_x,
    sum_polled,
)
from vllm.models.kimi_k3.amd.specialized_decode.mono.common.ops import (
    CM_DEV,
    ballot,
    butterfly,
    hw_exp2,
    hw_rsq,
    lane_gather,
    ordered_sum,
    rsrc,
    traced,
    uniform,
)
from vllm.models.kimi_k3.amd.specialized_decode.mono.common.sync import (
    SENT,
    _spin,
    _tag_tree,
    publish,
    sent_word,
)

# A private FP32 tile followed by 56 x 8 pairs of tagged FP32 moments.
ROW_BYTES = 8 * HIDDEN * 4
STRIDE = 1 << 18
# A 24 KiB tile after the moments holds one copy of each routed activation.
INTER_OFFSET = STRIDE - 128 * 48 * 4
# Seven basis panels share this layout. At seams 2..6 a writing join can
# use the gap after the tagged moments for eight tagged logits per token.
LOGIT_OFFSET = ROW_BYTES + 56 * 8 * 2 * 8
assert LOGIT_OFFSET % 256 == 0 and LOGIT_OFFSET + 8 * 8 * 8 <= INTER_OFFSET
assert INTER_OFFSET % 256 == 0
# The eight premix slots already hold tagged data, compact INTER or UP.
# Reserve separate untagged storage for the seven internal seams.
MOMENT_BYTES = 56 * 8 * 4 * 4
assert MOMENT_BYTES == 7168 and GSL == 7


def _store_moments(panel, offset, values):
    # 0xffffffff is reserved for "pending". Only that negative NaN maps
    # to another negative NaN. Signed zeros and all finite words are exact.
    words = [sent_word(v.bitcast(fx.Int32)) for v in values]
    bo.buffer_store(
        fx.Vector.from_elements(words, fx.Int32),
        rsrc(panel),
        offset,
        cache_modifier=CM_DEV,
    )


def _poll_moments(c, panel):
    """Wave 5 waits for all four FP32 words of each slice in this lane."""
    lane, mb = c["lane"], c["mb"]
    desc = rsrc(panel)

    def load_all():
        words = []
        for k in range(GSL):
            v = fx.Vector(
                bo.buffer_load(
                    desc,
                    4 * ahead_read(k, lane),
                    vec_width=4,
                    dtype=T.i32,
                    cache_modifier=CM_DEV,
                )
            )
            words.extend([v[i] for i in range(4)])
        h = fx.Vector(
            bo.buffer_load(
                rsrc(c["ahead"].value),
                4 * (lane % 8),
                vec_width=4,
                dtype=T.i32,
                cache_modifier=CM_DEV,
            )
        )
        words.extend([h[i] for i in range(4)])
        return fx.Vector.from_elements(words, fx.Int32)

    def pending(v):
        # Each aligned word changes exactly once after the clear. Check
        # every word independently of the order in which it becomes visible.
        mx = _tag_tree([v[i] for i in range(28)], "v_max3_u32")
        return (mx == fx.Int32(SENT)) | (v[29] != mb.tag) | (v[31] != mb.tag)

    v = _spin(
        load_all,
        pending,
        mb.health,
        mb.alarm,
        mb.region_ids.get("part", -1),
        4 * lane,
        SENT,
    )
    # Preserve the tagged poll's [SS, DT], [peak, denominator], [AZ, ZZ] order.
    out = [[v[4 * k], v[4 * k + 1]] for k in range(GSL)]
    out.append([v[28], v[30]])
    out.extend([[v[4 * k + 2], v[4 * k + 3]] for k in range(GSL)])
    return out


@traced
def prepare(
    a,
    red,
    ahead,
    put_words,
    t,
    lane,
    wave,
    nb,
    baseptr,
    compact_inter=False,
    moments=None,
    seam=None,
    appended=False,
):
    if const_expr(moments is not None):  # noqa: SIM102 - compile-time guard
        # Eight token CTAs clear disjoint stripes. The store drain and
        # barrier below precede the tagged ahead publication. All dynamic
        # CTAs acquire all eight tags in loads() and cross the subsequent
        # reduction barrier before publishing or polling any moment.
        if (wave == 7) & (lane < 56):
            bo.buffer_store(
                fx.Vector.filled(4, SENT, fx.Int32),
                rsrc(moments),
                seam * (MOMENT_BYTES // 4) + t * 224 + lane * 4,
                cache_modifier=CM_DEV,
            )
    if const_expr(compact_inter):  # noqa: SIM102 - compile-time guard
        # One distinct tile per seam, rearmed by the eight static token CTAs.
        # The drain below precedes all eight tagged ahead messages. Dynamic
        # K2 workers acquire all eight before publishing the router input.
        if wave == 7:
            for j in range_constexpr(3):
                bo.buffer_store(
                    fx.Vector.filled(4, -1, fx.Int32),
                    rsrc(baseptr),
                    INTER_OFFSET // 4 + ((t * 3 + j) * 64 + lane) * 4,
                    cache_modifier=CM_DEV,
                )
    # Static logits with existing source order. Keep the raw operands live.
    cols = [ar8_col(wave, lane, it) for it in range(2)]
    vals = [[fx.Vector.filled(4, 0, fx.Int32) for it in range(2)] for src in range(nb)]
    if wave < 7:
        norm = [ar8_raw(a["ares_nw"], col) for col in cols]
        query = [ar8_raw(a["ares_qk"], col) for col in cols]
        vals = [
            [
                ar8_raw(
                    a["blocks"],
                    t * a["blk_sm"] + src * a["blk_sr"] + col,
                    CM_DEV if appended and src == nb - 1 else 0,
                )
                for col in cols
            ]
            for src in range(nb)
        ]
        for src in range_constexpr(nb):
            for it in range_constexpr(2):
                v = [ar8_val(vals[src][it], k) for k in range(8)]
                ss = ar8_sq(v)
                dt = ar8_dt(v, norm[it], query[it])
                if lane % 16 == 0:
                    at = ((cols[it] // 128) * nb + src) * 2
                    fx.ptr_store(ss, red + at)
                    fx.ptr_store(dt, red + at + 1)
    gpu.barrier()
    if wave == 7:
        base = (lane // 8 * 7 * nb + fx.min(lane % 8, nb - 1)) * 2
        s0 = fx.ptr_load(red + base)
        d0 = fx.ptr_load(red + base + 1)
        for k in range_constexpr(1, 7):
            s0 = s0 + fx.ptr_load(red + base + k * nb * 2)
            d0 = d0 + fx.ptr_load(red + base + k * nb * 2 + 1)
        z = ahead_logit(ahead_all(s0, lane), ahead_all(d0, lane), 1.0e-5)
        _store_weights(z, lane, red, nb)
    _publish_basis(red, ahead, put_words, t, lane, wave, nb, baseptr, cols, vals)


@traced
def prepare_append(a, red, ahead, seed, poll, put_words, t, lane, wave, nb, baseptr):
    """Consume immutable logits once. Form the complete basis in original order."""
    cols = [ar8_col(wave, lane, it) for it in range(2)]
    vals = [[fx.Vector.filled(4, 0, fx.Int32) for it in range(2)] for src in range(nb)]
    old = fx.Float32(0.0)
    if wave < 7:
        norm = [ar8_raw(a["ares_nw"], col) for col in cols]
        query = [ar8_raw(a["ares_qk"], col) for col in cols]
        # Prioritize the sole new block on the serial logit path.
        appended = [
            ar8_raw(a["blocks"], t * a["blk_sm"] + (nb - 1) * a["blk_sr"] + col, CM_DEV)
            for col in cols
        ]
        vals = [
            [
                ar8_raw(a["blocks"], t * a["blk_sm"] + src * a["blk_sr"] + col)
                for col in cols
            ]
            for src in range(nb - 1)
        ] + [appended]
        for it in range_constexpr(2):
            v = [ar8_val(appended[it], k) for k in range(8)]
            ss = ar8_sq(v)
            dt = ar8_dt(v, norm[it], query[it])
            if lane % 16 == 0:
                at = (cols[it] // 128) * 2
                fx.ptr_store(ss, red + at)
                fx.ptr_store(dt, red + at + 1)
    if wave == 7:
        # Duplicate the last old source for excess lanes so every poll
        # has a producer, including when there is only one old block.
        old = f32_of(poll([(seed, t * 8 + fx.min(lane % 8, nb - 2), 1)])[0][0])
    gpu.barrier()
    if wave == 7:
        base = lane // 8 * 7 * 2
        s0 = fx.ptr_load(red + base)
        d0 = fx.ptr_load(red + base + 1)
        for k in range_constexpr(1, 7):
            s0 = s0 + fx.ptr_load(red + base + k * 2)
            d0 = d0 + fx.ptr_load(red + base + k * 2 + 1)
        z1 = ahead_logit(ahead_all(s0, lane), ahead_all(d0, lane), 1.0e-5)
        # Lanes 0..7 see exactly the production values including the masked
        # duplicates of the last source. The upper groups never publish.
        z = (lane % 8 < nb - 1).select(old, z1)
        if lane < nb - 1:
            # One reader wave per token. The final preparation drain covers
            # these stores before publishing either word of the ready header.
            bo.buffer_store(
                fx.Vector.filled(2, 0, fx.Int32),
                rsrc(baseptr),
                LOGIT_OFFSET // 4 + (t * 8 + lane) * 2,
                cache_modifier=CM_DEV,
            )
        _store_weights(z, lane, red, nb)
    _publish_basis(red, ahead, put_words, t, lane, wave, nb, baseptr, cols, vals)


@traced
def _store_weights(z, lane, red, nb):
    peak = butterfly(z, (4, 2, 1), fx.max)
    e = (lane % 8 < nb).select(hw_exp2(z - peak), fx.Float32(0.0))
    den = butterfly(e, (4, 2, 1))
    if lane < nb:
        fx.ptr_store(e, red + 1536 + lane)
    if lane == 0:
        fx.ptr_store(peak, red + 1544)
        fx.ptr_store(den, red + 1545)


@traced
def _publish_basis(red, ahead, put_words, t, lane, wave, nb, baseptr, cols, vals):
    gpu.barrier()
    if wave < 7:
        weights = [fx.ptr_load(red + 1536 + j) for j in range(nb)]
        for it in range_constexpr(2):
            for q in range_constexpr(2):
                vec = [fx.Float32(0.0) for _ in range(4)]
                for src in range_constexpr(nb):
                    vec = [
                        vec[k] + weights[src] * ar8_val(vals[src][it], 4 * q + k)
                        for k in range(4)
                    ]
                bo.buffer_store(
                    fx.Vector.from_elements(vec, fx.Float32),
                    rsrc(baseptr),
                    t * HIDDEN + cols[it] + 4 * q,
                    cache_modifier=CM_DEV,
                )
    # Drain every writer before wave 7 publishes the two tagged words.
    rocdl.s_waitcnt(vmcnt=0)
    gpu.barrier()
    if (wave == 7) & (lane == 0):
        peak = fx.ptr_load(red + 1544)
        den = fx.ptr_load(red + 1545)
        put_words(ahead, t * 2, [peak.bitcast(fx.Int32), den.bitcast(fx.Int32)])
    gpu.barrier()


@traced
def loads(c, task):
    tid, a = c["tid"], c["args"]
    out = fx.Vector.filled(12, 0, fx.Int32)
    if tid < 256:
        t, cc = tid // 32, (tid % 32) * 4
        col = task * 128 + cc
        # Both words follow the producer drain, every reader checks them.
        c["poll"]([(c["ahead"], 2 * t, 2)])
        mix = fx.Vector(
            bo.buffer_load(
                rsrc(c["basis"]),
                t * HIDDEN + col,
                vec_width=4,
                dtype=T.i32,
                cache_modifier=CM_DEV,
            )
        )
        data = [
            raw4(a["prefix"], t * HIDDEN + col),
            raw4(a["ares_nw"], col),
            raw4(a["ares_qk"], col),
            raw4(a["in_nw"], col),
        ]
        out = fx.Vector.from_elements(
            [mix[j] for j in range(4)] + [v[j] for v in data for j in range(2)],
            fx.Int32,
        )
    return out


def _square(v):
    return v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3]


def _mixed_norm(a, b, ss, cross, sq):
    diag = a * a * sq + b * b * ss
    mid = fx.Float32(2.0) * a * b * cross
    total = diag + mid
    valid = (total > fx.Float32(0.25) * (diag + abs(mid))) & (
        total < fx.Float32(3.0e38)
    )
    # Lanes 0..7 own the eight tokens. All slices reduce in the same
    # order, so either all 56 slices redo MSQ or none do.
    return total, (ballot(valid) & fx.Int64(255)) == fx.Int64(255)


def _combine_moments(c, red, lane):
    at = lane % 8
    a, b, den, ss, cross, sq = [
        fx.ptr_load(red + j * 8 + at) for j in (0, 1, 2, 4, 5, 6)
    ]
    total, ok = _mixed_norm(a, b, ss, cross, sq)
    r = hw_rsq(total * fx.Float32(1.0 / HIDDEN) + fx.Float32(c["out_eps"]) * den * den)
    return r, ok


@traced
def finish(c, task, ld, split_blocks=0):
    tid, lane, wave, a, red = c["tid"], c["lane"], c["wave"], c["args"], c["red"]
    t, cc = tid // 32, (tid % 32) * 4
    col = task * 128 + cc
    snap = c.get("snapshot")
    rs = c.get("reset_rt")
    block_store = bool(
        c.get("ar_write", 0) and "bw" in c and not c.get("skip_block", False)
    )
    mx_in = c.get("mx_in", False)
    mx_gate = c.get("mx_gate", 0)
    panel = c.get("moments")
    split = 0 if panel is not None else split_blocks
    tag_x, native, xp = (
        c.get("tag_x", False),
        c.get("native_x", False),
        c.get("xpad", 1),
    )
    vv = fx.Vector.filled(4, 0.0, fx.Float32)
    z = [f32_of(ld[j]) for j in range(4)]
    if tid < 256:
        pre, w, q = [f4(ahead_pair(ld, j)) for j in range(2, 5)]
        delta = [fx.ptr_load(c["delta_lds"] + t * 128 + cc + j) for j in range(4)]
        v = [bf16r(pre[j] + delta[j]) for j in range(4)]
        if const_expr(rs is not None):
            # The K2 after the append starts a fresh prefix from its BF16 delta.
            v = [(rs != 0).select(delta[j], v[j]) for j in range(4)]
        packed = bf4_words(v)
        vv = fx.Vector.from_elements(v, fx.Float32)
        bo.buffer_store(packed, rsrc(a["prefix"]), (t * HIDDEN + col) // 2)
        if const_expr(block_store):  # noqa: SIM102
            if c["bw"] != 0:
                bo.buffer_store(
                    packed,
                    rsrc(a["blocks"]),
                    (t * a["blk_sm"] + (c["NB"] - 1) * a["blk_sr"] + col) // 2,
                    cache_modifier=CM_DEV,
                )
        if const_expr(snap is not None):  # noqa: SIM102 - compile-time guard
            if snap:
                bo.buffer_store(packed, rsrc(a["delta"]), (t * HIDDEN + col) // 2)
        ss = _square(v)
        dt = (
            v[0] * (w[0] * q[0])
            + v[1] * (w[1] * q[1])
            + v[2] * (w[2] * q[2])
            + v[3] * (w[3] * q[3])
        )
        ss = ordered_sum(c, ss, (16, 8, 4, 2, 1))
        dt = ordered_sum(c, dt, (16, 8, 4, 2, 1))
        at = ahead_index(task, t) * 2
        if const_expr(panel is None):  # noqa: SIM102 - compile-time guard
            if cc == 0:
                c["put_words"](
                    c["part"], at, [ss.bitcast(fx.Int32), dt.bitcast(fx.Int32)]
                )
        az = z[0] * v[0] + z[1] * v[1] + z[2] * v[2] + z[3] * v[3]
        az = ordered_sum(c, az, (16, 8, 4, 2, 1))
        zz = ordered_sum(c, _square(z), (16, 8, 4, 2, 1))
        if cc == 0:
            if const_expr(panel is not None):
                _store_moments(panel, at * 2, [ss, dt, az, zz])
            else:
                c["put_words"](
                    c["cross"], at, [az.bitcast(fx.Int32), zz.bitcast(fx.Int32)]
                )
    # With split polls, wave 4 gathers cross moments while wave 5
    # computes the prefix logit. Keep the same seven-term folds.
    if wave == 5:
        if const_expr(panel is not None):
            got = _poll_moments(c, panel)
        else:
            spec = [(c["part"], 2 * ahead_read(k, lane), 2) for k in range(GSL)]
            spec = spec + [(c["ahead"], (lane % 8) * 2, 2)]
            if const_expr(not split):
                spec = spec + [
                    (c["cross"], 2 * ahead_read(k, lane), 2) for k in range(GSL)
                ]
            got = c["poll"](spec, batch=8)
        ss = sum_polled(got[:7])
        dt = f32_of(got[0][1])
        for k in range_constexpr(1, 7):
            dt = dt + f32_of(got[k][1])
        ss = ahead_all(ss, lane)
        logit = ahead_logit(ss, ahead_all(dt, lane), c["eps"])
        peak, den = f32_of(got[7][0]), f32_of(got[7][1])
        m = fx.max(peak, logit)
        x1 = hw_exp2(peak - m)
        x2 = hw_exp2(logit - m)
        denom = x1 * den + x2
        if const_expr(split):
            if lane < 8:
                fx.ptr_store(x1, red + lane)
                fx.ptr_store(x2, red + 8 + lane)
                fx.ptr_store(denom, red + 16 + lane)
                fx.ptr_store(ss, red + 32 + lane)
        else:
            cross = ahead_all(sum_polled(got[8:]), lane)
            sq = f32_of(got[8][1])
            for k in range_constexpr(1, 7):
                sq = sq + f32_of(got[8 + k][1])
            sq = ahead_all(sq, lane)
            total, all_ok = _mixed_norm(x1, x2, ss, cross, sq)
            if lane == 0:
                fx.ptr_store(all_ok.select(fx.Float32(0.0), fx.Float32(1.0)), red + 64)
            r = hw_rsq(
                total * fx.Float32(1.0 / HIDDEN)
                + fx.Float32(c["out_eps"]) * denom * denom
            )
            if lane < 8:
                fx.ptr_store(x1, red + lane)
                fx.ptr_store(x2, red + 8 + lane)
                fx.ptr_store(denom, red + 16 + lane)
                fx.ptr_store(r, red + 24 + lane)
    if const_expr(split):
        if wave == 4:
            xspec = [(c["cross"], 2 * ahead_read(k, lane), 2) for k in range(GSL)]
            res = c["poll"](xspec, batch=8)
            az = ahead_all(sum_polled(res), lane)
            zz = f32_of(res[0][1])
            for h in range_constexpr(1, 7):
                zz = zz + f32_of(res[h][1])
            zz = ahead_all(zz, lane)
            if lane < 8:
                fx.ptr_store(az, red + 40 + lane)
                fx.ptr_store(zz, red + 48 + lane)
        gpu.barrier()
        token = tid // 32 % 8
        if const_expr(split == 4):
            if wave == 6:
                nr, ok = _combine_moments(c, red, lane)
                if lane == 0:
                    fx.ptr_store(ok.select(fx.Float32(0.0), fx.Float32(1.0)), red + 64)
                if lane < 8:
                    fx.ptr_store(nr, red + 24 + lane)
            gpu.barrier()
            r0 = fx.ptr_load(red + 24 + token)
            fallback = uniform(fx.ptr_load(red + 64).bitcast(fx.Int32)) != 0
        else:
            nr, ok = _combine_moments(c, red, lane)
            fallback = ok == False  # noqa: E712 - device comparison
            r0 = f32_of(lane_gather(nr.bitcast(fx.Int32), token))
        a0 = fx.ptr_load(red + token)
        b0 = fx.ptr_load(red + 8 + token)
        d = fx.ptr_load(red + 16 + token)
    else:
        gpu.barrier()
        token = tid // 32 % 8
        a0 = fx.ptr_load(red + token)
        b0 = fx.ptr_load(red + 8 + token)
        d = fx.ptr_load(red + 16 + token)
        r0 = fx.ptr_load(red + 24 + token)
        fallback = uniform(fx.ptr_load(red + 64).bitcast(fx.Int32)) != 0
    y = [z[j] * a0 + vv[j] * b0 for j in range(4)]
    if fallback:
        y = [y[j] / d for j in range(4)]
        if tid < 256:
            mss = ordered_sum(c, _square(y), (16, 8, 4, 2, 1))
            if cc == 0:
                c["put"](c["msq"], ahead_index(task, t), mss)
        if wave == 6:
            parts = c["poll"]([(c["msq"], ahead_read(k, lane), 1) for k in range(GSL)])
            fx.ptr_store(sum_polled(parts), red + MSQ0 + lane)
        gpu.barrier()
        tot = fx.ptr_load(red + MSQ0 + token)
        for g in range_constexpr(1, 8):
            tot = tot + fx.ptr_load(red + MSQ0 + g * 8 + token)
        r0 = hw_rsq(tot * fx.Float32(1.0 / HIDDEN) + fx.Float32(c["out_eps"]))
    if tid < 256:
        wn = f4(ahead_pair(ld, 5))
        y = [y[j] * r0 * wn[j] for j in range(4)]
        if const_expr(mx_in):
            store_mx_x(c["xbuf"], task, t, cc, y)
        else:
            xw = bf4_words(y)
            at = native_ix(task, t, cc) // 2 if native else (t * HIDDEN + col) // 2
            if const_expr(tag_x):
                c["put_words"](c["xt"], at, [xw[0], xw[1]])
            if const_expr(mx_gate):
                # Router reads the tagged BF16 pairs above. XRDY covers
                # both the E4M3 row and its 32-column exponent codes.
                assert tag_x and xp == 8
                store_mx_x(c["xbuf"], task, t, cc, y)
            else:
                bo.buffer_store(xw, rsrc(c["xbuf"]), at, cache_modifier=CM_DEV)
    publish(c["put"], c["xrdy"], task * xp, fx.Int32(1), tid == 0)
    gpu.barrier()

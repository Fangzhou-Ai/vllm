# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The KDA run kernel: a run of consecutive Kimi-K3 KDA layers in ONE persistent
launch -- K1 then K2 of layer i, K1 then K2 of layer i + 1, ... -- with the layer
loop inside the kernel, driven by a descriptor table (a row a layer: weight
addresses, state addresses, the layer's mailbox slot). The run length is a
runtime value (``nlayers``); the standalone K1 (``attention.kda``) and K2
(``layer``) are not touched and their stages are the ones this kernel runs.

Per layer, per CTA (the roles are the standalone kernels'):

    K1   attn CTAs 0 .. 55: [hand-off in] -> slice -> gate -> mix -> x
         gemv CTAs 56 ..:   in_proj
         KDA tasks:         conv, gates, recurrence, gated norm -> core
    K2   every CTA:         o_proj (the core rows from the KDA tasks), then the
                            standalone K2's stages up to ``up``

The hand-offs (what a launch boundary was):

- K2(i) -> K1(i + 1), the residual (K2's ``out``, K1's ``delta``): the final
  all-reduce of layer i runs on the attn CTAs, slice j on CTA j -- the CTA that
  runs K1(i + 1)'s AttnRes slice j. It keeps the reduced columns in LDS
  (``hand``) and the slice reads them there: no store to ``out``, no flag, no
  poll, and the slice's own loads (blocks, prefix, norm / qk weights of layer
  i + 1) are in flight under the all-reduce poll (``back.slice_loads``).
  The run's first layer reads its delta from memory, the last layer's reduce
  writes ``out`` as the standalone K2 does (CTAs ``moe.RED0`` ..).
- K1(i) -> K2(i), the core rows (96 KDA tasks -> every o_proj CTA): tagged
  pairs (no store drain) behind a flag a task that is put without a drain; an
  o_proj CTA, its weights in flight, spins on the flags and then polls the
  tagged rows. The staggered path assembles them in registers.

The descriptor table (and the peer bases) is copied into LDS at the launch's
start (``tab`` 1) and a layer's body reads its row there (``RowArgs``): a
pointer is read where it is used and is no kernel argument held in a register
for the whole launch. Fields a hot loop uses are read once in front of it
(``RowArgs.pin``; ``pre``). ``tab`` 0 reads the row with scalar loads from
memory instead.

Row copies into LDS are written loads-first (``gemv.rows_to_lds_first``; ``xb``,
``xbn`` loads a batch): in this function the "load, then store under the
thread's range test" form compiles to one memory round trip a chunk.
"""

import hashlib
from dataclasses import dataclass, field, replace

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from aiter.ops.flydsl.kernels import buffer_ops as bo
from aiter.ops.flydsl.kernels.dpp_utils import update_dpp_i32
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import Int32, Int64, T, as_ir_value

from vllm.models.kimi_k3.amd.specialized_decode.draft import mx_context
from vllm.models.kimi_k3.amd.specialized_decode.levers import mx_context as fc_layout
from vllm.models.kimi_k3.amd.specialized_decode.mono import dense
from vllm.models.kimi_k3.amd.specialized_decode.mono import layer as k2
from vllm.models.kimi_k3.amd.specialized_decode.mono.attention import back as k2a
from vllm.models.kimi_k3.amd.specialized_decode.mono.attention import (
    dsa_pre,
    kda,
    premix,
)
from vllm.models.kimi_k3.amd.specialized_decode.mono.attention.kda import (
    COLS,
    HIDDEN,
    NA,
    NH,
    NVCH,
    PROJ,
    QC,
    VCH,
    ld_bf4,
)
from vllm.models.kimi_k3.amd.specialized_decode.mono.common.debug import (
    region_ids,
    stamp,
)
from vllm.models.kimi_k3.amd.specialized_decode.mono.common.mx import FP8, mfma_scaled
from vllm.models.kimi_k3.amd.specialized_decode.mono.common.ops import (
    CM_DEV,
    CM_NT,
    bf16_pair,
    bf16_round,
    hw_rsq,
    lane_gather,
    ld_i32,
    lds_bytes,
    memrealtime,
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
    KernelAbi,
    first_task,
    key_tuple,
    pair_layout,
)
from vllm.models.kimi_k3.amd.specialized_decode.mono.common.sync import (
    Mailbox,
    preg,
    rearm_sent,
    shift,
    sreg,
)
from vllm.models.kimi_k3.amd.specialized_decode.mono.stages import gemv as gemv
from vllm.models.kimi_k3.amd.specialized_decode.mono.stages import moe as k2b
from vllm.models.kimi_k3.amd.specialized_decode.runtime.bf16_pack import COLUMN_OFFSET
from vllm.v1.attention.ops.flydsl_kernels import _run_compiled

TP_ = k2b.TP
# a run's first layer may be a block-write layer (``RunBuild.bw``)
BLOCK_WRITE = True
MAX_LAYERS = 8  # rows of a descriptor table (and of a timeline build's record)
# timeline points a layer: K1's (kda.TL_POINTS) at 0, K2's (layer.TL_POINTS) at
# TL_K2, the run's own at TL_RUN: 0 the hand-off's delta in LDS, 1 the core
# flags polled (an o_proj CTA), 2 the core rows in LDS, 3 this CTA's K2 work
# done (the layer's end), 4 K1's slice loads issued, 5 the gemv CTA's weights
# issued, 6 (``tail``) the CTA's shared-down tasks done, 7 a gemv CTA's K1
# work entered
TL_K2 = 16
TL_RUN = TL_K2 + k2.TL_POINTS
TL_POINTS = TL_RUN + 10
assert TL_K2 >= kda.TL_POINTS

# ---------------------------------------------------------------- the descriptor
# A row: 8 B a field, pointers and int32 words alike. ``m_*``: the MLP seam's
# (K2's) AttnRes weights; ``slot``: the layer's mailbox slot (K1's; K2's is
# 128 + slot, as the standalone launches' ``layer``).
ROW_PTRS = (
    "prefix",
    "delta",
    "blocks",
    "ares_nw",
    "ares_qk",
    "in_nw",
    "w_in",
    "w_fb",
    "conv_w",
    "conv_st",
    "a_log",
    "dt_bias",
    "on_w",
    "rstate",
    "st_idx",
    "num_acc",
    "core",
    "w_o",
    "m_ares_nw",
    "m_ares_qk",
    "m_in_nw",
    "w_gate",
    "bias",
    "w_ld",
    "w_sgu",
    "w_sd",
    "w13",
    "w13s",
    "w2",
    "w2s",
    "ln_w",
    "w_up",
    "out",
)
# ``zero``: always 0, and unknown to the compiler: what a CTA's layer-invariant
# values (thread / block index, buffer bases) are offset by inside the layer
# loop. Without it the compiler hoists every index and address of every stage
# out of the loop (some 1500 values: 660 VGPR and 889 SGPR spill slots, the
# VGPR ones in memory); with it a layer's body is the standalone kernels' code.
ROW_INTS = (
    "blk_sm",
    "blk_sr",
    "cs_seq",
    "cs_dim",
    "cs_tok",
    "rs_seq",
    "st_stride",
    "slot",
    "zero",
    # 1 (``RunBuild.ent`` builds; the run's first row only): the row has no K1,
    # its K2 body is the launch's entry body (DESIGN.md 7c). Its core rows are
    # in CT under K2's tag when the launch starts, its K1 regions are not read
    "skip_k1",
    # 1: a block-write layer (a ``RunBuild.bw`` build's first row only)
    "bw",
)
ROW_FIELDS = ROW_PTRS + ROW_INTS
ROW_WORDS = 48  # int64 words a row
ROW_BYTES = ROW_WORDS * 8
assert len(ROW_FIELDS) <= ROW_WORDS
_AT = {name: i * 8 for i, name in enumerate(ROW_FIELDS)}
_K2_NAMES = {"ares_nw": "m_ares_nw", "ares_qk": "m_ares_qk", "in_nw": "m_in_nw"}

REGIONS: tuple[str, ...] = tuple(
    dict.fromkeys(kda.REGIONS + k2.REGIONS + ("ct", "cf", "hrdy"))
)


# K2 option bits of DESIGN.md 7a that this tree's ``layer.py`` does not name
# (the architect's branch does): a shared-down task ``up`` does not wait on
# puts no flag and drains no store
OPT_SD_NODRAIN = 524288


def lean_of(key) -> int:
    """``RunBuild.lean`` (resolved in ``__post_init__``: -1 follows the option
    word's ``layer.OPT_LEAN``, the bundle's form of the bit, ``layer.LEAN_ON``)."""
    return key.lean


def waits_of(key) -> int:
    """``RunBuild.waits`` (-1 follows the option word's ``layer.OPT_WAITS``)."""
    return key.waits


def dbt_of(key) -> int:
    """Tiles a down batch, ``RunBuild.dbt`` (-1 follows the option word's
    ``layer.OPT_LEAN``; 0: as ``layer.OPT_DOWN2`` says)."""
    return key.dbt


def wgt_stride(key) -> int:
    """Pairs a token of a padded WGT region: whole 64 B lines."""
    return -(-(key.nblocks + 2) // 8) * 8


K2_OPT_KNOWN = (1 << 17) - 1  # the bits ``layer.K2Build`` knows


def tload(addr, words=2):
    """A scalar load (SMEM) of 8 or 4 bytes at ``addr`` (a wave-uniform i64)
    from the constant address space: straight into SGPRs."""
    ptr = llvm.IntToPtrOp(ir.Type.parse("!llvm.ptr<4>"), as_ir_value(fx.Int64(addr)))
    if words == 2:
        return fx.Int64(
            llvm.LoadOp(ir.IntegerType.get_signless(64), ptr.result, alignment=8).result
        )
    return fx.Int32(
        llvm.LoadOp(ir.IntegerType.get_signless(32), ptr.result, alignment=4).result
    )


def lane_iota(z):
    """``z`` + the lane's index in its wave (v_mbcnt of an all-ones mask): the
    thread index is rebuilt where a layer starts, not held in a register (or
    a spill slot in memory) across the layers."""
    lo = llvm.call_intrinsic(
        T.i32,
        "llvm.amdgcn.mbcnt.lo",
        [as_ir_value(fx.Int32(-1)), as_ir_value(fx.Int32(z))],
        [],
        [],
    )
    return fx.Int32(
        llvm.call_intrinsic(
            T.i32, "llvm.amdgcn.mbcnt.hi", [as_ir_value(fx.Int32(-1)), lo], [], []
        )
    )


# The table's 8-byte entries: the rows, then every rank's peer buffer base.
PEER0 = MAX_LAYERS * ROW_WORDS
ENTRIES = PEER0 + TP_


def ent64(env, i):
    """Entry ``i`` (wave-uniform). ``RunBuild.tab``: from the launch's LDS copy
    (a CTA's scalar load of a table line in memory misses its caches behind a
    layer's weight streams: 1 - 2 us a first touch, on the path of whatever
    stage reads a pointer first), else a scalar load from memory."""
    t = env["ltab"]
    if t is None:
        return tload(env["table"] + fx.Int64(i) * fx.Int64(8))
    lo = uniform(fx.ptr_load(t + 2 * i))
    hi = uniform(fx.ptr_load(t + (2 * i + 1)))
    return (fx.Int64(hi) << 32) | fx.Int64(fx.Uint32(lo))


def ent32(env, i):
    """The low word of entry ``i`` (wave-uniform)."""
    t = env["ltab"]
    if t is None:
        return tload(env["table"] + fx.Int64(i) * fx.Int64(8), 1)
    return uniform(fx.ptr_load(t + 2 * i))


def peer64(env, p, z):
    """Rank ``p``'s peer buffer base (``z``: the layer's opaque zero)."""
    t = env["ltab"]
    if t is None:
        return tload(env["peers"] + fx.Int64(z) + fx.Int64(p) * fx.Int64(8))
    return ent64(env, PEER0 + p + z)


class RowArgs:
    """A layer's descriptor row as a stage's ``c["args"]``: a field is read
    where the stage reads it. ``r0``: the row's first entry, ``names``: a
    stage's name -> the row's."""

    def __init__(self, env, r0, names=None):
        self.env = env
        self.r0 = r0
        self.names = names or {}
        self.pinned = {}

    def __getitem__(self, name):
        name = self.names.get(name, name)
        if name in self.pinned:
            return self.pinned[name]
        i = self.r0 + _AT[name] // 8
        return ent32(self.env, i) if name in ROW_INTS else ent64(self.env, i)

    def pin(self, names):
        """The fields read here, once (where every later use is dominated):
        a field read inside a stage is an LDS read, a wait and a lane -> scalar
        move on that stage's path (the recurrence's state address a token:
        +0.67 us a KDA task)."""
        for name in names:
            name = self.names.get(name, name)
            if name not in self.pinned:
                self.pinned[name] = self[name]


# the fields the KDA tasks / K1's slices / K2's stages read (``RowArgs.pin``)
PIN_KDA = (
    "conv_w", "conv_st", "a_log", "dt_bias", "on_w", "rstate", "st_idx",
    "num_acc", "w_fb", "cs_seq", "cs_dim", "cs_tok", "rs_seq", "st_stride",
)  # fmt: skip
PIN_K1 = ("prefix", "delta", "blocks", "ares_nw", "ares_qk", "in_nw", "w_in",
          "blk_sm", "blk_sr")  # fmt: skip
PIN_K2 = (
    "prefix", "blocks", "ares_nw", "ares_qk", "in_nw", "blk_sm", "blk_sr",
    "w_o", "w_gate", "bias", "w_ld", "w_sgu", "w_sd", "w13", "w13s", "w2",
    "w2s", "ln_w", "w_up",
)  # fmt: skip


# the widest step whose K1 x copy is issued whole (``RunBuild.xbn``): 0 VGPR
# spills at every AttnRes source count up to here
XB_ALL = 10


@dataclass(frozen=True)
class RunBuild:
    tokens: int  # S
    qlen: int  # tokens a request
    nblocks: int  # AttnRes block sources of every layer of the run (both seams)
    state_len: int  # conv state entries
    # K1's
    eps: float = 1e-5
    out_eps: float = 1e-5
    onorm_eps: float = 1e-5
    lower_bound: float = -5.0
    stream_states: bool = False
    # -1: by width, with ``xbn`` (``__post_init__``)
    inproj: int = -1
    lines: bool = True
    tiled: bool = False
    kda0: int = 0
    # K2's
    m_eps: float = 1e-5
    m_out_eps: float = 1e-5
    ln_eps: float = 1e-5
    opt: int = k2.K2_OPT
    timeline: bool = False
    # in_proj's loads of layer i + 1 on a gemv CTA: 0 when its own K2 work of
    # layer i ends, 1 once layer i's LN rows are published (its ``up`` is all
    # the K2 tail still reads), 2 once every attn CTA holds its delta (the
    # HRDY flags)
    late: int = 0
    kfast: int = 0  # 1=compact gates, 2=wave-parallel convolution
    # C1 DMA only. Convolve Q/K/V on their paired projection workers.
    reorder: int = 0
    # Keep panels of a head near each other and reduce all eight KDA
    # output dots together. Only for the short, non-writing C1 schedule.
    group_heads: int = 0
    # The runtime sets this only after TP agreement on the packed inputs.
    packed_input: bool = False
    # Positive index-head multiplier appends a paired D1a and score row.
    exit_pre: float = 0.0
    # Offset in each peer buffer after the pull rows. Zero disables sharing.
    share_off: int = 0
    # K2's tail on chip (1): every shared-down task (448, 11 MB) runs on the
    # stream CTAs (56 ..) behind their early work, in the window the route is
    # made in (h at once: no ``OPT_H_LATE``), not behind the routed experts.
    # A stream CTA's K2 then ends with its down task: its in_proj stream of
    # the next layer (``late`` 0) starts there, under lnorm / up / the
    # hand-off / the next AttnRes, which fetch nothing but ``up``'s weights
    tail: int = 0
    # the core hand-off's wait on an o_proj CTA: 1 the KDA tasks' flags (a
    # thread a flag), then the tagged rows; 0 the tagged rows alone; 2 as 1
    # behind one thread's wait for one of the last tasks' flags
    cflag: int = 0
    # the core wait's cadence: 0 the mailbox's spin (a poll a ~30 ns), n > 0
    # a re-load every n x 64 clocks until the flag is up (then the mailbox's
    # poll: its fail-stop). CTAs that spin on a flag while the KDA tasks run
    # slow those tasks' own hand-offs
    nap: int = 0
    # the descriptor table and the peer bases: 1 copied into LDS when the
    # launch starts and read there, 0 scalar loads from memory at every use
    tab: int = 1
    # 1: the run's first layer is a block-write layer (its row's ``bw`` word).
    # ``nblocks`` is then the layers' behind it (its own + 1): its attention
    # seam mixes blocks 0 .. nblocks - 2 and the updated prefix and stores
    # that prefix as block nblocks - 1 (the standalone K1's ``write_idx``); its
    # MLP seam restarts the prefix at the attention's output, in place (the
    # standalone K2's ``reset``). The seams' item layout stays the run's
    # (nblocks + 1 sources): the row's last source is none
    bw: int = 0
    # checks only: every layer's core and out also stored (the standalone
    # launches' buffers), not only what a next launch reads
    dbg: bool = False
    # the row copies (K1's x, K2's shared gate / up x) written loads-first (1):
    # in this kernel the compiler otherwise makes them load / wait / store a
    # chunk, every wait behind the weight loads in flight
    xb: int = 1
    # K1's x copy: loads a batch (0: all 14 at 8 rows; a batch's 4 registers a
    # load are held next to the in_proj operands in flight). -1: by width,
    # with ``inproj``: up to ``XB_ALL`` rows the whole copy at once and one
    # in_proj chunk less in front of it (0, 2), wider 7 and the standalone
    # K1's 3 (there the whole copy at once spills VGPRs)
    xbn: int = -1
    # a layer's row fields read once where a body starts (``RowArgs.pin``): 1
    # the KDA tasks', 2 K1's slices' and K2's too; 0 where a stage reads them
    pre: int = 1
    # (probe) o_proj's weights issued after the core flags, not before
    ohold: int = 0
    # a gemv CTA's XRDY wait: 0 the mailbox's spin, n > 0 a re-load every
    # n x 64 clocks (``nap_wait``), then the mailbox's poll
    xnap: int = 0
    # o_proj's tasks: 0 the standalone placement (every CTA; a KDA CTA's
    # weights are issued when its KDA task ends and its core poll waits behind
    # them: 2.7 us on the last CTA), 1 on the CTAs behind the KDA tasks' only
    # (``omap_of``), their weights in flight from their gemv's end
    omap: int = 1
    # a thread's wave / lane index: 1 the wave a scalar (the wave's first
    # thread is wave-uniform), the lane ``lane_iota``; 0 both from the rebuilt
    # thread index (per-lane arithmetic where the standalone bodies' is scalar)
    wv: int = 0
    # a CTA's K2 work ends with its stores drained (1): what a wave still has
    # in flight where the next layer's K1 starts counts against that K1's
    # first loads (``vmcnt`` counts stores)
    kdr: int = 1
    # ug's LDS operand addresses: 1 one base a region + a constant a step, 2
    # the base also made inside the task (``moe.stage_ug``); 0 as written for
    # the standalone K2 (there the compiler gets to the same form by itself)
    # 3..16 retain the first ugp-2 latent tiles and scales per thread
    # across tasks at S <= 8. The default reads those operands from LDS.
    ugp: int = 1
    # a thread's indices rebuilt behind a fresh read of the row's opaque zero:
    # 1 where K2 starts, 2 also in front of and behind the routed experts' ug
    # loop. What a stage derives from the thread index is then not the value
    # an earlier stage derived (one register held from that stage to this
    # one's last use): the ug loop's register pressure is the standalone K2's,
    # and its MFMA chain's LDS reads go a step ahead again
    fw: int = 2
    # the gated norm's weight loaded in front of its poll (1), not behind it
    nwp: int = 1
    # the recurrence's state stores issued behind the task's core rows (1), not
    # in front of its ONRM put: a wave's stores retire in order
    std: int = 1
    # K2's shared gate / up x copy: 1 loads-first when ``xb`` is (as K1's x), 0
    # as the standalone K2 writes it (that copy hides behind the w_sgu stream:
    # loads-first costs the standalone K2 0.2 us, rootcause.md "Stream test")
    gx: int = 1
    # 1: a row's ``skip_k1`` word is read (one LDS read and a branch a layer)
    ent: int = 0
    # 1: a null first delta consumes the preceding DSA layer's FINAL.
    handoff: int = 0
    # K2's load steps (the architect's ``layer.OPT_LEAN``, m2a.md "Round 2"; the
    # same words into the same registers and LDS words). Bits: 1 the down
    # task's scale codes of steps 0 and 1 from one load, 2 INTER and its scale
    # codes polled two pairs a load, 4 no look-ahead batch after a wave's last
    # down batch, 8 no look-ahead task after a CTA's last ug task, 16 the long
    # wait for INTER on one pair a thread of one wave before the full poll.
    # -1 (default): what ``layer.LEAN_ON`` names when ``opt`` has
    # ``layer.OPT_LEAN``, else 0, so a run built from the served option word
    # follows the separate launches; a value is taken as it is
    lean: int = -1
    # tiles a wave a down batch (0: 2 with ``layer.OPT_DOWN2``, else 5; 3: the
    # architect's 3-tile form of bit 27). -1 (default): ``layer.LEAN_ON``'s
    # under ``opt``'s ``layer.OPT_LEAN``, else 0
    dbt: int = -1
    # one-pair flags and small rows that several CTAs store side by side while
    # many poll them, a 64 B line a writer (the architect's XRDY finding,
    # m2a.md "Flags of several CTAs in one 64 B line"). Bits: 1 K1's XRDY (a
    # slice's flag), 2 K2's XRDY, 4 K1's WGT (a token's source weights), 8
    # K2's WGT. The regions are the run's own (``k1s_layout``); the same words.
    # -1 (default): 15 when ``lean`` has its four load-step bits (the build
    # that is measured and checked at 2 .. 16 rows), else 0
    xpad: int = -1
    # loads issued ahead of the poll or barrier they sat behind (the prober's
    # ``layer.OPT_WAITS``, statement order only). Bits: 1 the K2 body's (the
    # mix's in-norm weight, the route bias before the parts' poll, up's SHP
    # word), 2 the K1 body's mix (its in-norm weight; not shown to pay).
    # -1 (default): 1 when ``opt`` has ``layer.OPT_WAITS``, else 0
    waits: int = -1
    # Runtime-only. The associated descriptor rows point to private tiles.
    k2tile: int = field(default=0, kw_only=True)
    # One DSA K2 row, one D1a row, and a third descriptor holding the FC pointers.
    final_join: bool = field(default=False, kw_only=True)
    terminal: bool = field(default=False, kw_only=True)
    local_fc: bool = field(default=False, kw_only=True)
    # Wave-local activations for shared C1 DSA exits with sd_pair.
    exit_regs: int = field(default=0, kw_only=True)
    # Pair shared-down jobs on an eligible pulled C1 join. The runtime
    # may add the packed inputs and join only after building the base key.
    sd_pair: int = field(default=0, kw_only=True)
    # Pack the W2 BF16 contributions in top-k-major order for C1 joins.
    w2_fold: int = field(default=0, kw_only=True)
    # Pair router ranking lanes only on admitted C1 AR-ahead joins.
    route_vote: int = field(default=0, kw_only=True)
    # Accelerate the high-word search for the router's candidate threshold.
    route_radix: int = field(default=0, kw_only=True)
    # Runtime-only. The entry computes all immutable AttnRes logits.
    ar_ahead: int = field(default=0, kw_only=True)
    # Coalesce the eight-row AttnRes reads on pulled, scored joins.
    ar_coalesce: int = field(default=0, kw_only=True)
    # Overlap the packed K1 tail with reads of the activation tile.
    k1_stream: int = field(default=0, kw_only=True)
    # Expand each packed K1 lane with two 16-bit shifts and byte selects.
    k1_perm: int = field(default=0, kw_only=True)
    # Per-lane unsigned extrema for long K1/K2 tagged mailbox polls.
    tag_tree: int = field(default=0, kw_only=True)
    # C1: pair the K1 projections and prefetch the last BF16 chunks
    # during the preceding layer's K2 routing window.
    dma_in: int = 0
    # 1 or 2 prepends a folded DSA K2 row with ordinary or pulled indices.
    # Only the runtime may enable it, after verifying the adjacent pair.
    join: int = 0
    # Store the adjacent DSpark snapshot in the first KDA prefix pass.
    snapshot: int = 0
    # Full bitcode digest, set only for an admitted K2 pull join.
    inline_top: str = ""
    # At C1, build the sorted expert union on one wave during LATQ4.
    route_wave: int = 0
    # At C1 use two adjacent token rows per 64-byte latent TP block.
    lat_pair: int = field(default=0, kw_only=True)
    # On eight-row joins issue W13 scales first. Mode 2 also caches expert IDs.
    ug_issue: int = field(default=0, kw_only=True)
    # Start W13 with the first token's exact picks on eligible C1 joins.
    ug_first_row: int = field(default=0, kw_only=True)
    # Poll the union and latent input before issuing first-token W13 reads.
    early_union: int = field(default=0, kw_only=True)
    # Private W13 descriptors, only assigned by configure_exits.
    ug_scale: int = field(default=0, kw_only=True)
    # Private W2 descriptors, only in combination with packed W13.
    w2_scale: int = field(default=0, kw_only=True)
    # Runtime-only. Let UP senders overlap the next FINAL receive.
    final_sync: int = field(default=0, kw_only=True)
    # Runtime-only. Reduce FINAL on the rank that owns the UP rows.
    owner_final: int = field(default=0, kw_only=True)
    # Private rank-local BF16 tiles for the four joined output projections.
    o_tile: int = field(default=0, kw_only=True)
    # TP-agreed paired router loads and compaction, only for C1 WC1.
    route_grid: int = field(default=0, kw_only=True)
    route_mantissa: int = field(default=0, kw_only=True)
    route_tilt: int = field(default=0, kw_only=True)
    # Only the runtime can enable a five-slot W2 issue group.
    w2_group: int = field(default=0, kw_only=True)
    # Byte offset into this rank's K1 scratch, chosen by the installer.
    premix_at: int = field(default=0, kw_only=True)
    # Runtime only. Publish split log normalizers before the PV drain.
    early_lse: int = field(default=0, kw_only=True)
    # Optional additional MXFP8 bank in the packed K1 descriptor.
    mx_input: int = field(default=0, kw_only=True)
    # Private tiled K2 descriptors with an MXFP8 suffix.
    mx_gate: int = field(default=0, kw_only=True)
    up_front: int = field(default=0, kw_only=True)
    # Private byte offset of the four UP/SD panels on block-writing joins.
    write_up_at: int = field(default=0, kw_only=True)
    # TP-agreed reuse of the first seven slots when the block bank grows.
    write_premix: int = field(default=0, kw_only=True)
    # Restrict the W13 epilogue to complete active 32-lane token groups.
    ug_epi: int = field(default=0, kw_only=True)
    # Keep up to five W2 experts in flight per wave on the same C1 join.
    w2_five: int = field(default=0, kw_only=True)
    # A rank-local column within each 128-wide tile. -1 keeps plain packing.
    pack_column: int = -1
    # With reordered eight-row KDA, fetch the output gate with Q/K/V and
    # share the eight tagged norm sums within each 16-lane row.
    gate_norm: int = 0
    # Prefix the packed 1–2 run and DSA 3 projection with dense layer zero.
    dense_first: bool = False
    # Lookup entry only. 1 packs KDA1/2 input, 2 also packs SGU and latent down.
    # Mode 3 adds layer-zero gate/up using the same MX operands and scales.
    dense_mx: int = field(default=0, kw_only=True)

    def __post_init__(self):
        if (
            type(self.dense_mx) is not int
            or self.dense_mx not in (0, 1, 2, 3)
            or (self.dense_mx and not use_dense_grid(self))
        ):
            raise ValueError("Dense MX requires the lookup grid")
        if self.pack_column != -1 and not (
            self.packed_input and 0 <= self.pack_column < 128
        ):
            raise ValueError("Invalid KDA pack_column")
        if self.tokens != 8 or self.qlen != 8 or self.state_len != 10:
            object.__setattr__(self, "dma_in", 0)
        if self.reorder not in (0, 1):
            raise ValueError("KDA reorder must be 0 or 1")
        if not self.dma_in or self.kfast != 3 or self.kda0:
            object.__setattr__(self, "reorder", 0)
        if self.gate_norm not in (0, 1):
            raise ValueError("KDA gate_norm must be 0 or 1")
        if not self.reorder:
            object.__setattr__(self, "gate_norm", 0)
        if self.group_heads not in (0, 1):
            raise ValueError("KDA group_heads must be 0 or 1")
        if (
            not self.reorder
            or not self.std
            or self.cflag
            or self.bw
            or self.nblocks > 6
        ):
            object.__setattr__(self, "group_heads", 0)
        if self.w2_fold not in (0, 1):
            raise ValueError("KDA w2_fold must be 0 or 1")
        if self.route_wave not in (0, 1):
            raise ValueError("KDA route_wave must be 0 or 1")
        if self.tokens != 8 or self.qlen != 8:
            object.__setattr__(self, "route_wave", 0)
        wide = self.tokens > XB_ALL
        if self.xbn < 0:
            object.__setattr__(self, "xbn", 7 if wide else 0)
        if self.inproj < 0:
            object.__setattr__(self, "inproj", 3 if wide else 2)
        lean_on = bool(self.opt & k2.OPT_LEAN)
        if self.lean < 0:
            on = k2.LEAN_ON[1] | (16 if k2.LEAN_ON[0] else 0)
            object.__setattr__(self, "lean", on if lean_on else 0)
        if self.dbt < 0:
            object.__setattr__(self, "dbt", k2.LEAN_ON[2] if lean_on else 0)
        if self.route_vote not in (0, 1):
            raise ValueError("KDA route_vote must be 0 or 1")
        if self.route_radix not in (0, 1):
            raise ValueError("KDA route_radix must be 0 or 1")
        if self.ar_coalesce not in (0, 1):
            raise ValueError("KDA ar_coalesce must be 0 or 1")
        if self.k1_stream not in (0, 1):
            raise ValueError("KDA k1_stream must be 0 or 1")
        if self.k1_perm not in (0, 1):
            raise ValueError("KDA k1_perm must be 0 or 1")
        if self.tag_tree not in (0, 1):
            raise ValueError("KDA tag_tree must be 0 or 1")
        if self.ar_ahead not in (0, 1):
            raise ValueError("KDA ar_ahead must be 0 or 1")
        if self.ug_issue not in (0, 1, 2):
            raise ValueError("KDA ug_issue must be 0, 1 or 2")
        if self.ug_first_row not in (0, 1):
            raise ValueError("KDA ug_first_row must be 0 or 1")
        if self.early_union not in (0, 1):
            raise ValueError("KDA early_union must be 0 or 1")
        if self.ug_scale not in (0, 1, 2):
            raise ValueError("KDA ug_scale must be 0, 1 or 2")
        if self.w2_scale not in (0, 1) or (self.w2_scale and not self.ug_scale):
            raise ValueError("KDA w2_scale requires 0 or 1 with packed W13")
        if self.final_sync not in (0, 1) or (self.final_sync and not self.w2_scale):
            raise ValueError("KDA final_sync requires 0 or 1 with packed W2")
        if type(self.owner_final) is not int or self.owner_final not in (0, 1):
            raise ValueError("KDA owner_final must be 0 or 1")
        if type(self.o_tile) is not int or self.o_tile not in (0, 1):
            raise ValueError("KDA o_tile must be 0 or 1")
        if type(self.early_lse) is not int or self.early_lse not in (0, 1):
            raise ValueError("KDA early_lse must be 0 or 1")
        if type(self.route_mantissa) is not int or self.route_mantissa not in (
            0,
            4,
            5,
            6,
        ):
            raise ValueError("KDA route_mantissa requires 0, 4, 5 or 6")
        if type(self.route_tilt) is not int or self.route_tilt not in (
            0,
            12,
            16,
            32,
            34,
            36,
        ):
            raise ValueError("KDA route_tilt requires 0, 12, 16, 32, 34 or 36")
        if self.route_tilt and self.route_mantissa:
            raise ValueError("KDA route_mantissa and route_tilt cannot be combined")
        if (self.route_mantissa or self.route_tilt) and not (
            self.route_grid == self.w2_group == self.mx_input == 1
            and self.join == 2
            and self.exit_pre > 0
            and self.tokens == self.qlen == 8
            and not self.dense_first
        ):
            raise ValueError(
                "KDA route_mantissa or route_tilt requires a C1 MX grid exit"
            )
        if self.route_grid not in (0, 1):
            raise ValueError("KDA route_grid requires 0 or 1 with packed W2")
        if self.w2_group not in (0, 1) or (
            self.w2_group and (self.ug_scale, self.w2_scale) != (1, 1)
        ):
            raise ValueError("KDA w2_group requires 0 or 1 with WC1")
        if type(self.mx_input) is not int or self.mx_input not in (0, 1):
            raise ValueError("KDA mx_input must be 0 or 1")
        if type(self.mx_gate) is not int or self.mx_gate not in (0, 1):
            raise ValueError("KDA mx_gate must be 0 or 1")
        if type(self.up_front) is not int or self.up_front not in (0, 1, 2):
            raise ValueError("KDA up_front must be 0, 1 or 2")
        if type(self.write_up_at) is not int or (
            self.write_up_at and (self.bw != 1 or self.premix_at or self.up_front != 2)
        ):
            raise ValueError("write_up_at requires a writing MX up join")
        if (
            type(self.write_premix) is not int
            or self.write_premix not in (0, 1)
            or (self.write_premix and not self.write_up_at)
        ):
            raise ValueError("write_premix requires 0 or 1 with a writing MX up join")
        if self.ug_epi not in (0, 1):
            raise ValueError("KDA ug_epi must be 0 or 1")
        if self.w2_five not in (0, 1):
            raise ValueError("KDA w2_five must be 0 or 1")
        if self.lat_pair not in (0, 1, 2):
            raise ValueError("KDA lat_pair must be 0, 1 or 2")
        if self.k2tile not in (0, 2):
            raise ValueError("KDA k2tile must be 0 or 2")
        if self.exit_regs not in (0, 1):
            raise ValueError("KDA exit_regs must be 0 or 1")
        if self.sd_pair not in (0, 1):
            raise ValueError("KDA sd_pair must be 0 or 1")
        if self.waits < 0:
            object.__setattr__(self, "waits", 1 if self.opt & k2.OPT_WAITS else 0)
        if self.xpad < 0:
            # with the lean load steps (the combination measured and checked at
            # 2 .. 16 rows: jobs es4, ln3, bx7a / b / c), else today's layout
            object.__setattr__(self, "xpad", 15 if self.lean & 15 == 15 else 0)
        if (
            self.route_grid
            and not self.w2_scale
            and (
                not self.dense_first
                or replace(self, route_grid=0, dense_mx=0) != _dense_experts()
            )
        ):
            raise ValueError("KDA route_grid requires packed W2 or the dense entry")


def _dense_entry() -> RunBuild:
    return RunBuild(
        tokens=8,
        qlen=8,
        nblocks=1,
        state_len=10,
        stream_states=True,
        opt=k2.K2_OPT | k2.K2_OPT_MORE | k2.K2_OPT_EXPERIMENTAL,
        kfast=3,
        ugp=6,
        handoff=1,
        dma_in=1,
        reorder=1,
        group_heads=1,
        packed_input=True,
        route_wave=1,
        gate_norm=1,
        dense_first=True,
        exit_pre=dsa_pre.IVN**-0.5 * dsa_pre.IKD**-0.5,
    )


def _dense_experts() -> RunBuild:
    # The dense entry uses the original expert scales and unrotated LATR.
    return replace(
        _dense_entry(),
        sd_pair=1,
        lat_pair=1,
        route_vote=1,
        route_radix=1,
        ug_issue=2,
        ug_first_row=1,
        early_union=1,
        tag_tree=1,
        ug_epi=1,
        w2_fold=1,
        w2_five=1,
    )


def dense_grid_key(key: RunBuild) -> RunBuild | None:
    """Only the checked dense layer and two KDA layers feeding DSA 3."""
    if not key.dense_first:
        return None
    experts = _dense_experts()
    # The first exit can inherit the regular joins' build requests.
    # Admit only that exact set or the standalone dense entry. Both
    # compile the same checked schedule with unrotated LATR.
    if key != _dense_entry() and key != replace(
        experts, lat_pair=2, exit_regs=1, ar_coalesce=1, k1_stream=1, k1_perm=1
    ):
        return None
    return replace(experts, route_grid=1)


def use_dense_grid(key: RunBuild) -> bool:
    # RunBuild validates every field of the unscaled grid schedule.
    return bool(key.dense_first and key.route_grid and not key.w2_scale)


ABI = KernelAbi(
    (
        "table",
        "nlayers",
        "scratch",
        "k1s",
        "peers",
        "rank",
        "epoch",
        "health",
        "alarm",
        "tl",
    )
)


def can_pack_input(key: RunBuild) -> bool:
    """Admit the same K1 projections regardless of KDA panel assignment."""
    if key.tiled or key.dbg or key.timeline:
        return False
    if key.group_heads:
        return True
    # RunBuild clears group_heads on block writes and at seven or eight
    # blocks. These runs still use the paired, reordered input projection.
    # Keep other schedules on their existing weight layout.
    return bool(
        key.reorder
        and key.std
        and not key.cflag
        and key.route_wave
        and not key.tail
        and (
            (key.bw == 1 and 2 <= key.nblocks <= 8)
            or (key.bw == 0 and key.nblocks in (7, 8))
        )
    )


def use_sd_pair(key: RunBuild) -> bool:
    """Enable only after the packed input and inline pull join are installed."""
    need = k2.OPT_SDOWN_FIRST | k2.OPT_FIN_ONE | k2.OPT_SENT_FINAL | OPT_SD_NODRAIN
    return use_dense_grid(key) or bool(
        key.sd_pair
        and key.join == 2
        and key.inline_top
        and key.gate_norm
        and key.packed_input
        and key.route_wave
        and key.kdr
        and not (key.tail or key.late or key.timeline or key.dbg)
        and waits_of(key) & 1
        and key.opt & need == need
        and k2.latr4_enabled(key.tokens, key.opt)
    )


def use_w2_fold(key: RunBuild) -> bool:
    """Both sides of the fold must use the eight-row packed down stream."""
    return use_dense_grid(key) or bool(
        key.w2_fold
        and key.ugp == 6
        and key.lat_pair == 2
        and k2.pack_down_enabled(key.tokens, key.opt)
        and use_lat_pair(key)
        and use_route_vote(key)
    )


def use_terminal_k2(key: RunBuild) -> bool:
    """Reuse the eight-row expert schedule on the single DSA 91 or 92 row."""
    if key.local_fc and not key.terminal:
        return False
    if key.final_join == key.terminal:
        return False
    if key.final_join:
        if not use_exit_regs(key) or key.share_off % 256:
            return False
    elif not can_terminal(key):
        return False

    # The installer copies the preceding join's options but uses the original
    # expert descriptors. Match the whole schedule on both ends of LATR. The
    # inline selector, shared allocation and exit scale are runtime inputs.
    return key == RunBuild(
        tokens=8,
        qlen=8,
        nblocks=8,
        state_len=10,
        stream_states=True,
        opt=k2.K2_OPT | k2.K2_OPT_MORE | k2.K2_OPT_EXPERIMENTAL,
        kfast=3,
        ugp=6,
        handoff=1,
        dma_in=1,
        join=2,
        reorder=1,
        route_wave=1,
        packed_input=True,
        gate_norm=1,
        sd_pair=1,
        inline_top=key.inline_top,
        final_join=key.final_join,
        terminal=key.terminal,
        local_fc=key.local_fc,
        exit_regs=int(key.final_join),
        share_off=key.share_off,
        exit_pre=key.exit_pre,
        lat_pair=2,
        route_vote=1,
        route_radix=1,
        ug_issue=2,
        ug_first_row=1,
        w2_fold=1,
        ar_coalesce=1,
        k1_stream=1,
        k1_perm=1,
        early_union=1,
        tag_tree=1,
        ug_epi=1,
        w2_five=1,
    )


def use_lat_pair(key: RunBuild) -> bool:
    """Both producers and consumers must use the four-word LATR path."""
    return (
        use_dense_grid(key)
        or use_terminal_k2(key)
        or bool(
            key.lat_pair
            and key.ar_ahead
            and key.lines
            and not key.tiled
            and can_ar_ahead(key, write=bool(key.bw))
        )
    )


def use_ar_coalesce(key: RunBuild) -> bool:
    """Keep the compact transpose local to the C1 K1 and K2 handoffs."""
    return bool(
        key.ar_coalesce
        and key.ar_ahead
        and key.ugp == 6
        and key.lat_pair == 2
        and use_lat_pair(key)
        and use_route_vote(key)
    )


# The entry's ARDY occupies the first 128 pairs until split attention
# completes. The first K1 depends on that attention. Its dynamic PART
# takes 56 slices x 8 tokens x 2 pairs. The remaining logit rows persist
# through the scored exit, even at NB1 where PART has just 1792 pairs.
AR_START = NA * 8 * 2 * 8
AR_STRIDE = 8 * 8 * 8
PREMIX_BYTES = 8 * premix.STRIDE
MOMENT_BYTES = 7 * premix.MOMENT_BYTES
# Both entries use the same K1 allocation. ARDY can arrive after PART
# has been reused. Reserve 128 completion pairs then 12 LSE pairs per
# split, outside even the NB8 moments, with one spare alignment unit.
EARLY_LSE_AT = 848640 + PREMIX_BYTES + MOMENT_BYTES + 256
EARLY_LSE_BYTES = 128 * (1 + 12) * 8


def can_ar_ahead(key: RunBuild, *, write: bool = False) -> bool:
    """A scored DSA, three KDA layers and the following DSA pre descriptor."""
    return bool(
        key.k2tile == 2
        and use_exit_regs(key)
        and key.tokens == key.qlen == 8
        and 1 <= key.nblocks <= 8
        and key.dma_in
        and key.reorder
        and key.handoff
        and key.tab
        and key.omap == 1
        and (key.bw == 0 or (write and key.bw == 1 and key.nblocks >= 2))
        and not (key.dense_first or key.final_join)
        and key.eps == key.m_eps == exit_build(key).eps == 1.0e-5
        and key.opt & k2.OPT_SENT
        and key.opt & k2.OPT_TAG_X
        and key.opt & k2.OPT_SENT_FINAL
        and key.opt & k2.OPT_FIN_ONE
    )


def use_route_vote(key: RunBuild) -> bool:
    """Keep the original router vote outside the validated K2 schedules."""
    return (
        use_dense_grid(key)
        or use_terminal_k2(key)
        or bool(
            key.route_vote
            and key.ar_ahead
            and key.opt & k2.OPT_ROUTE_BOUND
            and can_ar_ahead(key, write=bool(key.bw))
        )
    )


def use_ug_issue(key: RunBuild) -> bool:
    """Use the W13 pipeline only with the non-clamping eight-row task loop."""
    return use_dense_grid(key) or bool(
        key.ug_issue
        and key.ugp == 6
        and lean_of(key) & 8
        and key.lat_pair == 2
        and use_lat_pair(key)
        and use_route_vote(key)
    )


def use_ug_first_row(key: RunBuild) -> bool:
    """Only the packed, non-clamping eight-row W13 loop has this schedule."""
    return use_dense_grid(key) or bool(
        key.ug_first_row
        and key.ugp == 6
        and lean_of(key) & 8
        and key.lat_pair == 2
        and k2.pack_down_enabled(key.tokens, key.opt)
        and use_lat_pair(key)
        and use_route_vote(key)
    )


def use_k1_stream(key: RunBuild) -> bool:
    """Only the paired, packed projection of a scored C1 inline join."""
    return bool(
        key.k1_stream
        and can_pack_input(key)
        and use_ar_coalesce(key)
        and key.ug_issue == 2
        and use_ug_issue(key)
        and use_w2_fold(key)
    )


def use_k1_perm(key: RunBuild) -> bool:
    """Limit the permutation to non-writing streamed K1 joins."""
    # On block writes, keeping the selectors live adds 202 scalar
    # spills on gfx950 and slows down the entire joined kernel.
    return bool(key.k1_perm and not key.bw and use_k1_stream(key))


def use_early_union(key: RunBuild) -> bool:
    """Poll ahead only on the streamed, first-token W13 join."""
    return (
        use_dense_grid(key)
        or use_terminal_k2(key)
        or bool(key.early_union and use_k1_stream(key) and use_ug_first_row(key))
    )


def use_tag_tree(key: RunBuild) -> bool:
    """Only scored, packed C1 joins with the first-row W13 and W2 fold."""
    return (
        use_dense_grid(key)
        or use_terminal_k2(key)
        or bool(
            key.tag_tree
            and can_pack_input(key)
            and use_ar_coalesce(key)
            and key.ug_issue == 2
            and use_ug_first_row(key)
            and use_w2_fold(key)
        )
    )


def use_route_radix(key: RunBuild) -> bool:
    """Only the packed eight-row TP8 join uses the short prefix search."""
    return bool(
        key.route_radix
        and use_route_vote(key)
        and use_tag_tree(key)
        and use_early_union(key)
    )


def use_ug_epi(key: RunBuild) -> bool:
    """Restrict the live-token path to eight-row packed W13 joins."""
    return bool(
        key.ug_epi and not key.bw and use_tag_tree(key) and use_early_union(key)
    )


def use_ug_stream(key: RunBuild) -> bool:
    """Interleave successor loads on the packed eight-row expert path."""
    return bool(
        key.route_grid == key.w2_group == key.ug_scale == key.w2_scale == 1
        and use_ug_epi(key)
        and use_k1_perm(key)
        and (
            (key.nblocks in (1, 2, 6) and key.final_sync == 0)
            # Only the unshifted MX path uses the late tail at NB3 and NB5.
            or (key.nblocks in (3, 5) and use_compact_inter(key))
            or (key.nblocks in (4, 7, 8) and key.final_sync == 1)
        )
    )


def use_w2_five(key: RunBuild) -> bool:
    """Keep the original three slots for all other W2 streams."""
    return bool(key.w2_five and use_tag_tree(key) and use_early_union(key))


def can_pack_w13(key: RunBuild) -> bool:
    """Only the scored, streamed join with both W13 and W2 options set."""
    return bool(key.ar_ahead and key.ug_epi and use_w2_five(key))


def can_pack_w2(key: RunBuild) -> bool:
    """Only a streamed, scored W13 join can use the paired-lane reader."""
    return bool(key.ug_scale and can_pack_w13(key) and use_route_radix(key))


def can_overlap_final(key: RunBuild) -> bool:
    """Only non-writing WC1 joins with the same FINAL consumers at both exits."""
    return bool(
        key.ug_scale == key.w2_scale == 1
        and can_pack_w2(key)
        and use_k1_perm(key)
        and not key.bw
        # The shifted K1 tile at DSA 43 only changes unpacking. Keep
        # its admission tied to the tested joint schedule.
        and (
            key.pack_column == -1
            or (
                key.nblocks == 4
                and key.pack_column == 78
                and key.w2_group == key.route_grid == 1
            )
        )
        and key.snapshot == int(key.nblocks >= 7)
        and key.stream_states
        and key.kdr == key.tab == key.handoff == key.dma_in == 1
        and not (key.ent or key.cflag or key.xnap)
    )


def _grid_tilt(key: RunBuild) -> int:
    # The first five regular joins have one or two attention residual blocks.
    if key.route_tilt == 36 and key.nblocks < 3:
        return 34
    return key.route_tilt


def _grid_mode(key: RunBuild) -> int:
    """A single digit to stay within the device symbol length budget."""
    if key.route_tilt:
        return {12: 7, 16: 8, 32: 2, 34: 3, 36: 9}[key.route_tilt]
    return key.route_mantissa or 1


def can_route_grid(key: RunBuild) -> bool:
    """The overflow path needs all four router partials from every rank."""
    if use_dense_grid(key):
        return bool(
            can_start_exit(key)
            and key.opt & k2.OPT_RLOG_PARTS
            and key.tokens <= k2.SENT_ROWS
        )
    if key.nblocks in (1, 2) or key.bw or (key.nblocks == 5 and key.pack_column != -1):
        # The short joins have space in StageLds for a larger typed view.
        # A shifted K1 input column has no effect on the router layout.
        return bool(
            key.w2_group
            and can_pack_w2(key)
            and key.stream_states
            and key.kdr == key.tab == key.handoff == key.dma_in == 1
            # At DSA 71 the seven-block write can omit the auxiliary
            # snapshot. Its router storage and consumers are unchanged.
            and (
                key.snapshot == int(key.nblocks >= 7)
                or (key.nblocks == 7 and key.bw == 1 and not key.snapshot)
            )
            and not (key.final_sync or key.ent or key.cflag or key.xnap)
            and key.opt & k2.OPT_RLOG_PARTS
            and key.tokens == key.qlen == 8
            and key.tokens <= k2.SENT_ROWS
            and (key.bw == 1 or use_k1_perm(key))
        )
    return can_overlap_final(key) and k2.k2_rlogp(k2_key(key))


def use_moment_poll(key: RunBuild) -> bool:
    """Move the mixed-row moment poll from wave 0 to wave 6."""
    return bool(
        key.route_grid == key.w2_group == key.w2_scale == key.ug_scale == 1
        and key.opt & k2.OPT_BATCH
        and use_ar_coalesce(key)
        and use_ug_epi(key)
        and use_k1_perm(key)
        and can_route_grid(key)
        and key.nblocks in (2, 3, 4, 5, 6, 7, 8)
        and key.final_sync == int(key.nblocks in (4, 7, 8))
    )


def can_premix(key: RunBuild) -> bool:
    """The seven internal seams all read the same immutable block list."""
    return bool(
        key.join == 2
        and key.ar_ahead
        and not (key.bw or key.timeline or key.dbg)
        and key.route_grid == key.w2_group == key.w2_scale == key.ug_scale == 1
        and key.opt & k2.OPT_BATCH
        and use_ar_coalesce(key)
        and use_ug_epi(key)
        and use_k1_perm(key)
        and can_route_grid(key)
        and key.nblocks in (1, 2, 3, 4, 5, 6, 7, 8)
        and key.group_heads == int(key.nblocks <= 6)
        and key.final_sync == int(key.nblocks in (4, 7, 8))
    )


def can_mx_input(key: RunBuild) -> bool:
    """K1 reads native, untagged X from premix or a writing AttnRes join."""
    if not (key.packed_input and key.dma_in and key.reorder):
        return False
    if not key.bw:
        return bool(key.premix_at and can_premix(key))
    # Block writes keep the regular prefix, snapshot and block update.
    # Only the final normalized row uses the MX layout.
    return bool(
        key.join == 2
        and key.ar_ahead
        and not (key.premix_at or key.timeline or key.dbg)
        and key.route_grid == key.w2_group == key.w2_scale == key.ug_scale == 1
        and key.opt & k2.OPT_BATCH
        and use_ar_coalesce(key)
        and can_ar_ahead(key, write=True)
        and can_route_grid(key)
    )


# Block count -> (first DSA, allowed shifted K1 column). The ordinary
# descriptor is valid on all ranks. Only the eight-block write has a snapshot.
_MX_WRITE_GROUPS = {
    2: (11, -1),
    3: (23, -1),
    4: (35, 106),
    5: (47, -1),
    6: (59, -1),
    7: (71, 96),
    8: (83, 122),
}


def can_mx_gate(key: RunBuild, *, first: int | None = None) -> bool:
    """Check the layer at installation and the descriptor again at build time."""
    if key.bw:
        group = _MX_WRITE_GROUPS.get(key.nblocks)
        return bool(
            key.mx_input
            and can_mx_input(key)
            and group is not None
            and (first is None or first == group[0])
            and key.pack_column in (-1, group[1])
            and key.snapshot == int(key.nblocks == 8)
            and key.xpad == 15
            and key.gate_norm
            and key.pre == 1
            and key.state_len == 10
            and not key.kda0
        )
    return bool(
        key.mx_input
        and not key.bw
        and can_mx_input(key)
        and can_ar_ahead(key)
        and key.xpad == 15
        and key.gate_norm
    )


def use_prestate(key: RunBuild) -> bool:
    """The MXFP8 input path leaves LDS free during the K1 projection."""
    return bool(
        key.mx_gate
        and can_mx_gate(key)
        and key.tab
        and not (key.kda0 or key.dense_first)
        and key.pre == 1
        and key.state_len == 10
    )


def mx_schedule(key: RunBuild) -> int:
    """Block count for split premix polls and the accompanying layout."""
    if key.bw or not (use_prestate(key) and key.nblocks in (4, 8)):
        return 0
    if not (use_ug_stream(key) and use_early_union(key) and key.final_sync):
        return 0
    if key.ohold or key.cflag or key.tail or key.ent:
        return 0
    return key.nblocks


def premix_schedule(key: RunBuild) -> int:
    # This only splits the dynamic moment polls. Leave mx_schedule and the
    # projection layouts unchanged. The O tile is rank-local, so the shifted
    # DSA 55 rank and any fallback to ordinary O keep the original polls.
    if key.write_premix:
        return 4
    if (
        key.o_tile
        and key.nblocks in (5, 6)
        and key.premix_at == 848640
        and use_band_lnorm(key)
        and use_ug_stream(key)
    ):
        # NB5 shares a reciprocal from wave 6. NB6 computes it per wave.
        return 4 if key.nblocks == 5 else 8
    return mx_schedule(key)


def can_mx_up(key: RunBuild) -> bool:
    """The MX projection reuses the eighth, unused 256 KiB premix slot."""
    return bool(
        (
            key.up_front == 2
            or (key.up_front == 1 and key.pack_column == -1 and mx_schedule(key))
        )
        and use_prestate(key)
        and can_premix(key)
        and key.premix_at
        and not (key.bw or key.ohold)
        and (
            key.pack_column == -1
            or (key.nblocks, key.pack_column) in ((1, 74), (4, 78), (5, 117))
        )
        and _mx_up_tail(key)
    )


O_TILE_BLOCKS = (3, 4, 5, 6, 8)


def can_tile_o(key: RunBuild) -> bool:
    """Local O layout only on regular, unshifted, scored C1 groups."""
    return bool(
        key.nblocks in O_TILE_BLOCKS
        and key.tokens == key.qlen == 8
        and key.pack_column == -1
        and key.up_front == key.join == key.k2tile == 2
        and key.snapshot == int(key.nblocks >= 7)
        and key.owner_final == int(key.nblocks == 8)
        and key.omap == 1
        and not (key.ohold or key.xnap or key.terminal or key.cflag or key.ent)
        and key.inline_top
        and key.share_off
        and can_mx_up(key)
    )


def can_mx_write_up(key: RunBuild) -> bool:
    """Keep the append and full FINAL drain. UP uses the eighth slot."""
    return bool(
        key.bw == 1
        and key.up_front == 2
        and key.write_up_at
        and not (key.premix_at or key.ohold or key.group_heads or key.final_sync)
        and use_prestate(key)
        and _mx_up_tail(key)
    )


def _mx_up_tail(key: RunBuild) -> bool:
    return bool(
        key.exit_pre
        and not (key.final_join or key.dense_first or key.late or key.tail)
        and key.opt & k2.OPT_H_LATE
        and key.opt & k2.OPT_SENT_LATR
        and k2.latr4_enabled(key.tokens, key.opt)
        and key.opt & k2.OPT_SENT_FINAL
        and key.opt & k2.OPT_FIN_ONE
        and use_sd_pair(key)
        and use_lat_pair(key)
        and k2.k2_sent(k2_key(key))
    )


def use_compact_inter(key: RunBuild) -> bool:
    """One private activation tile per K2 seam, inside premix padding."""
    return bool(
        key.up_front == 2
        and not key.bw
        and key.nblocks in (2, 3, 4, 5, 8)
        and key.pack_column == -1
        and use_w2_five(key)
        and can_mx_up(key)
    )


def use_shared_w13_scales(key: RunBuild) -> bool:
    """Two waves fetch the next task's packed scales on the eight-block join."""
    return bool(
        key.nblocks == 8
        and use_compact_inter(key)
        and use_ug_stream(key)
        and key.ugp == 6
    )


def use_raw_moments(key: RunBuild) -> bool:
    """Single-wave finish for the unshifted, non-writing NB8 snapshot."""
    return bool(
        key.nblocks == 8
        and key.snapshot == 1
        and key.stream_states
        and use_shared_w13_scales(key)
        and mx_schedule(key) == 8
    )


def use_w2_swap(key: RunBuild) -> bool:
    """Only the eight-block join with the streamed down projection."""
    return bool(use_raw_moments(key) and key.opt & k2.OPT_DOWN_STREAM)


def can_owner_final(key: RunBuild) -> bool:
    """Only the regular NB8 MX join with W2 row swap and FINAL overlap."""
    return bool(key.nblocks == 8 and key.up_front == 2 and use_w2_swap(key))


def use_staggered_o(key: RunBuild) -> bool:
    """Eight live tokens and one-shot peer stores in DSA 27, 31 and 87."""
    eligible = (key.owner_final and can_owner_final(key)) or (
        key.nblocks == 3
        and not key.owner_final
        and use_late_w13_tail(key)
        and key.group_heads
        and not key.snapshot
    )
    return bool(
        eligible
        and key.omap
        and not key.xnap
        and key.opt & k2.OPT_SENT
        and not k2a.two_shot(key.tokens)
    )


def use_late_w13_tail(key: RunBuild) -> bool:
    """Issue the last two successor reads after the partial-sum barrier."""
    return bool(
        key.nblocks in (3, 4, 5)
        and use_compact_inter(key)
        and use_ug_stream(key)
        and key.ugp == 6
    )


def use_batched_mx_x(key: RunBuild) -> bool:
    """Issue each K2 activation panel before starting its matrix products."""
    return mx_schedule(key) == 4 and use_late_w13_tail(key)


def _pace_batched_w2(key: RunBuild) -> bool:
    """Only grouped W2 following the four-block batched activation loads."""
    return bool(
        use_batched_mx_x(key)
        and key.w2_group
        and key.opt & k2.OPT_DOWN_STREAM
        and key.opt & k2.OPT_H_LATE
    )


def use_w2_pacing(key: RunBuild) -> bool:
    """Delay short W13 workers at W2 entry on NB4 and the NB6 early-LSE join."""
    return _pace_batched_w2(key) or bool(
        key.early_lse
        and key.nblocks == 6
        and not key.bw
        and key.opt & k2.OPT_DOWN_STREAM
        and use_w2_five(key)
        and can_early_lse(key)
    )


def use_band_lnorm(key: RunBuild) -> bool:
    """Have each of the seven UP waves wait only for its own K band."""
    if key.bw:
        # The first seven slots are reserved even when premix is disabled.
        return bool(
            key.lat_pair == 2
            and key.tokens == key.qlen == 8
            and not (key.o_tile or key.owner_final)
            and key.write_up_at == 848640 + 7 * premix.STRIDE
            and can_mx_write_up(key)
        )
    if key.nblocks in (1, 2) or key.pack_column != -1:
        return bool(
            key.lat_pair == key.up_front == 2
            and can_mx_up(key)
            and key.snapshot == int(key.nblocks >= 7)
            and not (key.owner_final or key.o_tile or key.xnap or key.cflag or key.ent)
            and use_w2_five(key)
            and (
                (key.pack_column == -1 and use_ug_stream(key))
                or (key.nblocks, key.pack_column) in ((4, 78), (5, 117))
            )
        )
    return bool(
        key.lat_pair == 2
        and can_tile_o(key)
        and (
            # NB6 pacing depends on early LSE, which itself requires this band.
            _pace_batched_w2(key)
            or can_owner_final(key)
            or (key.o_tile and key.nblocks in (3, 5) and use_compact_inter(key))
            or (key.o_tile and use_inter_prefetch(key))
        )
    )


def can_early_lse(key: RunBuild) -> bool:
    """C1 schedules with 128 pulled splits and an isolated receipt area."""
    if key.bw:
        return bool(
            key.nblocks in (2, 3, 5, 6)
            and key.write_premix
            and key.pack_column == -1
            and not (key.final_join or key.dense_first or key.snapshot)
            and key.inline_top
            and key.share_off
            and can_write_premix(key)
            and use_exit_regs(key)
        )
    if key.nblocks == 2:
        # DSA 15 and 19 use untiled O. Keep their paired PV stores, compact
        # INTER and band normalization independent of the other widths.
        return bool(
            key.premix_at == 848640
            and key.pack_column == -1
            and key.inline_top
            and key.group_heads
            and key.k2tile == 2
            and use_exit_regs(key)
            and not (key.o_tile or key.write_up_at or key.write_premix)
            and not (key.terminal or key.final_join or key.dense_first)
            and use_band_lnorm(key)
            and use_compact_inter(key)
            and use_paired_pv(key)
        )
    return bool(
        key.o_tile
        and key.premix_at == 848640
        and key.nblocks in (3, 4, 5, 6, 8)
        and key.group_heads == int(key.nblocks <= 6)
        and not (key.final_join or key.terminal or key.dense_first)
        and not (key.write_up_at or key.write_premix)
        and can_tile_o(key)
        and use_band_lnorm(key)
        and mx_schedule(key) == (key.nblocks if key.nblocks in (4, 8) else 0)
        and (use_compact_inter(key) or use_inter_prefetch(key))
        and use_exit_regs(key)
    )


def can_write_premix(key: RunBuild, *, first: int | None = None) -> bool:
    """Admit the seven writing groups, including their rank-local column shifts."""
    return bool(
        key.bw == 1
        and not key.terminal
        and use_band_lnorm(key)
        and can_mx_gate(key, first=first)
    )


def use_early_logits(key: RunBuild) -> bool:
    """Compute immutable logits at entry on selected block-writing joins."""
    return bool(
        key.write_premix and key.nblocks in (3, 4, 5, 6, 7, 8) and can_write_premix(key)
    )


def premix_base(key: RunBuild) -> int:
    """FP32 basis offsets share one reservation with the four UP panels."""
    if key.write_premix:
        return key.write_up_at - 7 * premix.STRIDE
    return key.premix_at


def use_inter_prefetch(key: RunBuild) -> bool:
    """Overlap the first INTER check with the last three W2 slots."""
    return bool(
        key.up_front == 2
        and not key.bw
        and key.nblocks == 6
        and key.pack_column == -1
        and use_ug_stream(key)
        and can_mx_up(key)
    )


def use_paired_pv(key: RunBuild) -> bool:
    """Use 16-byte stores for the BF16 DSA value partials on C1 joins."""
    return bool(
        key.join == 2
        and not key.bw
        and key.route_grid == key.w2_group == key.w2_scale == key.ug_scale == 1
        and use_ug_epi(key)
        and use_k1_perm(key)
        and can_route_grid(key)
        and key.nblocks in (1, 2, 3, 5, 6, 8)
        and key.final_sync == int(key.nblocks in (4, 7, 8))
    )


def use_latent_poll(key: RunBuild) -> bool:
    """Split SHP and LN readiness only on validated schedules."""
    return use_moment_poll(key) and key.nblocks in (2, 3, 4, 5, 6, 7)


def attn_vals_words(key: RunBuild) -> int:
    """Space for AttnRes sources and the mutually exclusive router fallback."""
    s = key.tokens
    words = kda.vals_words(s, key.nblocks + 1, s * COLS * 4)
    if key.route_grid:
        words = max(words, k2b.R_PARTS * k2b.E)
    return words


def drain_before_final(bid, rank):
    """Drain all DMA workers and any UP wave reading its own local store."""
    return (bid >= NA) | (bid == rank * 8)


def k1_key(key: RunBuild) -> kda.KdaPreBuild:
    """The standalone K1 build this run's K1 stages are."""
    return kda.KdaPreBuild(
        tokens=key.tokens,
        qlen=key.qlen,
        nblocks=key.nblocks,
        delta=True,
        state_len=key.state_len,
        eps=key.eps,
        out_eps=key.out_eps,
        onorm_eps=key.onorm_eps,
        lower_bound=key.lower_bound,
        stream_states=key.stream_states,
        inproj=key.inproj,
        lines=key.lines,
        tiled=key.tiled,
        kda0=key.kda0,
    )


def k2_key(key: RunBuild) -> k2.K2Build:
    """The standalone K2 build this run's K2 stages are."""
    return k2.K2Build(
        tokens=key.tokens,
        nblocks=key.nblocks,
        eps=key.m_eps,
        out_eps=key.m_out_eps,
        ln_eps=key.ln_eps,
        opt=key.opt & K2_OPT_KNOWN,
    )


def k1s_layout(key: RunBuild) -> dict:
    """The run's own scratch (``k1s``): K1's regions (its standalone layout),
    then the core hand-off's tagged rows (CT) and flags (CF) and the HRDY
    flags. K2's regions stay in the runner's scratch: K1(i + 1) starts on a
    CTA while others still poll K2(i)'s."""
    lay = dict(kda.scratch_layout(k1_key(key)))
    end = max(o + n for o, n in lay.values())
    s = key.tokens
    more = pair_layout(
        {
            "ct": s * PROJ // 2,
            "cf": (s // key.qlen) * NH * NVCH,
            "hrdy": NA,
        }.items(),
        start=(end + 63) // 64 * 64,
    )
    lay.update(more)
    if key.xpad:
        # the padded flag regions (``RunBuild.xpad``), 64 B aligned: K1's and
        # K2's are apart (K1(i + 1) runs while K2(i)'s are still polled)
        end = max(o + n for o, n in lay.values())
        lay.update(
            pair_layout(
                {
                    "xr1": NA * 8,
                    "xr2": NA * 8,
                    "wg1": s * wgt_stride(key),
                    "wg2": s * wgt_stride(key),
                }.items(),
                align=64,
                start=(end + 63) // 64 * 64,
            )
        )
    if key.premix_at:
        end = max(o + n for o, n in lay.values())
        if (
            type(key.premix_at) is not int
            or key.premix_at % 256
            or key.premix_at < end
            or key.premix_at + PREMIX_BYTES >= 1 << 31
        ):
            raise ValueError("Invalid AttnRes premix scratch offset")
        lay["premix"] = (key.premix_at, PREMIX_BYTES)
        if use_raw_moments(key):
            base = key.premix_at + PREMIX_BYTES
            if base + MOMENT_BYTES >= 1 << 31:
                raise ValueError("Invalid AttnRes moment scratch offset")
            lay["moments"] = (base, MOMENT_BYTES)
    if key.write_up_at:
        end = max(o + n for o, n in lay.values())
        if (
            key.write_up_at % 256
            or key.write_up_at - 7 * premix.STRIDE < end
            or key.write_up_at + premix.STRIDE >= 1 << 31
        ):
            raise ValueError("Invalid writing MX up scratch offset")
        if key.write_premix:
            lay["write_premix"] = (premix_base(key), 7 * premix.STRIDE)
        lay["write_up"] = (key.write_up_at, premix.STRIDE)
    if key.early_lse:
        if not can_early_lse(key) or max(o + n for o, n in lay.values()) > EARLY_LSE_AT:
            raise ValueError("Invalid early_lse scratch layout")
        lay["early_lse"] = (EARLY_LSE_AT, EARLY_LSE_BYTES)
    return lay


def can_terminal(key: RunBuild) -> bool:
    """One pulled DSA row with inline selection and a normal FINAL output."""
    return bool(
        key.tokens == key.qlen == key.nblocks == 8
        and key.join == 2
        and key.omap
        and use_sd_pair(key)
        and not (key.bw or key.snapshot or key.dense_first or key.final_join)
        and not (key.exit_pre or key.exit_regs or key.share_off or key.ar_ahead)
        and not (
            key.k2tile
            or key.owner_final
            or key.o_tile
            or key.final_sync
            or key.route_grid
        )
        and not (key.ug_scale or key.w2_scale or key.w2_group or key.premix_at)
        and not (key.mx_input or key.mx_gate or key.up_front)
    )


def k1s_bytes(key: RunBuild) -> int:
    return max(o + n for o, n in k1s_layout(key).values())


# ---------------------------------------------------------------- hand-offs
@traced
def delta_to_lds(c, task, dst):
    """The run's first layer: columns 128 task .. of the delta rows (the launch
    before wrote them) -> LDS ``dst``, as f32 (what ``kda.stage_slice`` reads)."""
    s, tid = c["S"], c["tid"]
    a = c["args"]
    n = s * QC
    for i in range_constexpr((n + THREADS - 1) // THREADS):
        e = fx.min(tid + THREADS * i, n - 1)
        t = e // QC
        cc = (e % QC) * 4
        v = ld_bf4(a["delta"], t * HIDDEN + task * COLS + cc)
        if tid + THREADS * i < n:
            for j in range_constexpr(4):
                fx.ptr_store(v[j], dst + (t * COLS + cc + j))
    gpu.barrier()


@traced
def reduce_keep(c, j, dst, out):
    """``moe.stage_reduce`` (one-shot, sentinel regions) of columns 128 j ..,
    kept: FINAL in rank order -> bf16 -> LDS ``dst`` as f32. ``c``: the layer's
    (the one before the slice that reads ``dst``) S, ``mb`` and ``finals_own``.
    ``out`` (checks only): also the plain rows the standalone K2 writes."""
    s, tid = c["S"], c["tid"]
    for i in range_constexpr((s * 64 + THREADS - 1) // THREADS):
        idx = tid + THREADS * i
        if idx < s * 64:
            t, cp = k2a.sent_item(idx, s)
            col = j * 128 + 2 * cp
            if const_expr(c["owner_final"]):
                # Seven consecutive 128-column slices share one UP owner.
                src = k2b.final_owner(j, COLS)
                index = k2a.sent_ix(src, col, t, s, HIDDEN)
                pair = k2a.poll_sent(c["mb"], c["finals_own"], [index], rearm=False)
                lo, hi = k2a.bf2_f32(pair[0])
            else:
                lo, hi = k2a.sent_sum(c, c["finals_own"], col, t, HIDDEN, rearm=False)
            fx.ptr_store(bf16_round(lo), dst + (t * COLS + 2 * cp))
            fx.ptr_store(bf16_round(hi), dst + (t * COLS + 2 * cp + 1))
            if const_expr(out is not None):
                w = (
                    fx.Vector.from_elements([lo, hi], fx.Float32)
                    .to(fx.BFloat16)
                    .bitcast(fx.Int32)[0]
                )
                bo.buffer_store(w, rsrc(out), (t * HIDDEN + col) // 2)
    if const_expr(c.get("final_sync", 0) != 0):
        # End the overlap before any wave can reuse UP's reduction LDS.
        # Includes the last KDA → DSA handoff. This drain is additional
        # to the data-dependent waits in the one-shot sentinel polls.
        llvm.inline_asm(
            None, [], "s_waitcnt vmcnt(0)", "~{memory}", has_side_effects=True
        )
    gpu.barrier()


@traced
def rearm_final(c, j):
    """Re-arm every source on both paths. The owner publishes its result
    only after reading the other seven sources for the same pair.
    """
    s, tid = c["S"], c["tid"]
    for i in range_constexpr((s * 64 + THREADS - 1) // THREADS):
        idx = tid + THREADS * i
        if idx < s * 64:
            t, cp = k2a.sent_item(idx, s)
            col = j * 128 + 2 * cp
            rearm_sent(
                c["finals_own"],
                [k2a.sent_ix(src, col, t, s, HIDDEN) for src in range(TP_)],
            )


@traced
def kda_norm_run(c, c2, req, h, ch, task, k):
    """``kda.kda_norm`` with the core rows handed to this launch's o_proj: the
    same gated RMSNorm, bf16, as tagged pairs (K2's tag) -> CT, then the task's
    flag CF, put without a drain (the rows carry their own tags)."""
    L, tid = c["L"], c["tid"]
    ct_panel = c2.get("ct_panel", False)
    a = c["args"]
    if tid < L * VCH:
        j = tid // VCH
        e = tid % VCH
        vr = ch * VCH + e
        # (``nwp`` 1) the norm weight's load in flight under the poll, not
        # one more round trip behind it
        wn = kda.ld_bf(a["on_w"], vr) if c["nwp"] else None
        if const_expr(c["gate_norm"]):
            # Sixteen consecutive lanes own a token. Poll one panel per
            # lane and broadcast the first eight lanes' payloads in panel
            # order. Keep the same FP32 additions as sum_polled.
            idx = ((req * NH + h) * L + j) * NVCH
            own = c["poll"]([(c["onrm"], idx + e % NVCH, 1)])[0][0]
            row = c["lane"] // VCH * VCH
            ss = kda.f32_of(lane_gather(own, row))
            for q in range_constexpr(1, NVCH):
                ss = ss + kda.f32_of(lane_gather(own, row + q))
            act = k["out_gate"]
            stamp(c["on"], c["rtl"], tid, 8)
        else:
            got = c["poll"](
                [
                    (c["onrm"], ((req * NH + h) * L + j) * NVCH + q, 1)
                    for q in range(NVCH)
                ]
                + [
                    (
                        c["proj"],
                        (req * L + j) * kda.NPROJ + kda.G2_0 + h * kda.HD + vr,
                        1,
                    )
                ]
            )
            stamp(c["on"], c["rtl"], tid, 8)
            ss = kda.sum_polled(got[:NVCH])
            act = kda.sigmoid(kda.f32_of(got[NVCH][0]))
        r = hw_rsq(ss * fx.Float32(1.0 / kda.HD) + fx.Float32(c["onorm_eps"]))
        y = (
            fx.ptr_load(c["ol"] + (j * VCH + e))
            * r
            * (wn if c["nwp"] else kda.ld_bf(a["on_w"], vr))
            * act
        )
        at = (req * L + j) * PROJ + h * kda.HD + vr
        # lane e ^ 1 holds the pair's other half (VCH even: the same branch)
        w = bf16_pair(y, xshfl(y, 1))
        if e % 2 == 0:
            if const_expr(ct_panel):
                cp = task * 64 + j * 8 + e // 2
                c2["put_words"](c2["ct"], cp, [w.bitcast(fx.Int32)])
            else:
                c2["put_words"](c2["ct"], at // 2, [w.bitcast(fx.Int32)])
        if const_expr(c["dbg"]):
            bo.buffer_store(y.to(fx.BFloat16), rsrc(a["core"]), at)
        if tid == 0:
            c2["put"](c2["cf"], task, fx.Int32(1))
    gpu.barrier()


def grouped_task(task):
    """Map 96 CTA indices to the 12 heads and their eight state panels.

    Spread the first eight heads over the eight low CTA residues, then
    use two residues per remaining head. This only changes ownership.
    State, norm and core addresses are indexed by the logical task.
    """
    first = task % 8 * 8 + task // 8
    tail = 64 + task % 4 * 8 + (task - 64) // 4
    return (task < 64).select(first, tail)


@traced
def kda_tasks_run(c, c2, on, tls):
    """``kda.kda_tasks`` with ``kda_norm_run``."""
    s, L, tid, bid = c["S"], c["L"], c["tid"], c["bid"]
    if const_expr(c["pre"] >= 1):
        c["args"].pin(PIN_KDA)
    for task in range(first_task(bid, c["kda0"]), (s // L) * NH * NVCH, BLOCKS):
        if const_expr(c["group_heads"]):
            task = grouped_task(task)
        req = task // (NH * NVCH)
        h = (task // NVCH) % NH
        ch = task % NVCH
        k = kda.kda_stage(c, req, h, ch)
        stamp(on, tls, tid, 7)
        if const_expr(c["reorder"]):
            stamp(on, tls, tid, 8)
            kda.projected_gates(c, k, h, ch)
        else:
            if const_expr(c["kfast"] & 2):
                kda.kda_conv_rows(c, k, req, h, ch)
            else:
                kda.kda_conv(c, k, req, h, ch)
            stamp(on, tls, tid, 8)
            kda.kda_gates(c, k, req, h)
        stamp(on, tls, tid, 9)
        kda.kda_recur(c, k, req, h, ch)
        stamp(on, tls, tid, 10)
        kda_norm_run(c, c2, req, h, ch, task, k)
        stamp(on, tls, tid, 11)
        if const_expr(c["st_defer"]):
            kda.kda_state_flush(c, k)


NAP_ROUNDS = 1 << 15  # a nap wait gives way to the mailbox's poll (its limit)


@traced
def nap_wait(mb, a, i, nap):
    """Ahead of a poll of pair ``i`` of scratch region ``a``: the pair re-loaded
    every ``nap`` x 64 clocks until it carries this launch's tag (or
    NAP_ROUNDS: the poll behind it has the fail-stop)."""

    def load():
        return fx.Vector(
            bo.buffer_load(
                rsrc(a.value),
                fx.Int32(i) * 2,
                vec_width=2,
                dtype=T.i32,
                cache_modifier=CM_DEV,
            )
        )

    tag = mb.tag
    v = load()
    n = fx.Int32(0)
    while (v[1] != tag) & (n < NAP_ROUNDS):
        rocdl.s_sleep(nap)
        v = load()
        n = uniform(n + 1)


def omap_of(ntask):
    """``RunBuild.omap``: (first o_proj CTA, o_proj CTAs, rounds). o_proj's 448
    tasks on the CTAs behind the KDA tasks' (CTAs 0 .. ntask - 1 are busy with
    the KDA tail until the core rows exist; the others are idle from their
    gemv's end and hold o_proj's weights by then). At most half the grid is
    left out: past 128 KDA tasks the last KDA CTAs take o_proj tasks too."""
    ob0 = min(ntask, BLOCKS // 2)
    n_o = BLOCKS - ob0
    return ob0, n_o, (k2.OTASKS + n_o - 1) // n_o


def o_core_offsets(chunk, lane, panel=True):
    """Pairs of BF16 words for one 128-column chunk, in CT mailbox order."""
    group = lane // 16
    token = lane % 8
    half = (lane // 8) % 2
    if not panel:
        start = token * 768 + chunk * 64 + group * 4 + half * 2
        return [start + 16 * q for q in range(4)]
    start = chunk * 512 + (group // 2) * 64 + token * 8 + (group % 2) * 4 + half * 2
    return [start + 128 * q for q in range(4)]


@traced
def o_core_registers(c, g, step, rounds):
    """Queue CT packets between weight tiles on the panel path.

    The first tile supplies eight weight loads per wave. Issue both
    tagged reads before requesting the last two tiles. The first tag
    check then needs only the older reads to have retired. A stale
    packet follows the usual bounded retry path. Token-major CT keeps
    the three weight tiles together.
    """
    wave = c["wave"]

    def packet(chunk):
        offsets = o_core_offsets(chunk, c["lane"], c["ct_panel"])
        return [(c["ct"], off, 2) for off in offsets]

    def tile(j):
        group = g + step * j
        return k2a.o_loads(
            c,
            fx.min(group, k2.OTASKS - 1),
            (group < k2.OTASKS) if j == 2 else None,
        )

    def words(pairs):
        return fx.Vector.from_elements([v for pair in pairs for v in pair], fx.Int32)

    count = 1 if c["ct_panel"] else rounds
    start = [tile(j) for j in range(count)]
    if const_expr(c["ct_panel"]):
        rocdl.sched_barrier(0)
    raw = c["poll"](packet(wave), batch=4, issue=True)
    if const_expr(not c["ct_panel"]):
        rocdl.sched_barrier(0)
    tail = fx.Vector.filled(16, 0, fx.Int32)
    if wave < 4:
        tail = c["poll"](packet(wave + WAVES), batch=4, issue=True)
    rocdl.sched_barrier(0)
    end = [tile(j) for j in range(count, rounds)]
    if const_expr(c["ct_panel"]):
        rocdl.sched_barrier(0)
    first = words(c["poll"](packet(wave), batch=4, initial=raw))
    second = fx.Vector.filled(8, 0, fx.Int32)
    if wave < 4:
        second = words(c["poll"](packet(wave + WAVES), batch=4, initial=tail))
    return start + end, (first, second)


def o_fragments(packets):
    # In each group of 16 lanes, lanes 0..7 supply the first four BF16s
    # and lanes 8..15 the second four for the same eight output tokens.
    # DPP shifts the upper half into the lanes with live accumulators.
    def other(v):
        return fx.Int32(update_dpp_i32(v, v, 0x108, 0xF, 0x3, False))

    return [
        fx.Vector.from_elements(
            [v[2 * q], v[2 * q + 1], other(v[2 * q]), other(v[2 * q + 1])],
            fx.Int32,
        )
        for v in packets
        for q in range(4)
    ]


def o_partial_offset(tid):
    # Swap the two eight-token halves on alternate sets of four rows.
    return (tid ^ ((tid >> 1) & 8)) * 4


def o_reduce_pair(partials, token, pair):
    start = o_partial_offset(16 * (pair // 2) + token) + 2 * (pair & 1)
    lo, hi = fx.Float32(0.0), fx.Float32(0.0)
    for wave in range(WAVES):
        values = fx.Vector(
            fx.ptr_load(
                partials + start + 256 * wave,
                result_type=fx.Vector.make_type(2, fx.Int32),
            )
        ).bitcast(fx.Float32)
        lo = lo + values[0]
        hi = hi + values[1]
    return bf16_round(lo), bf16_round(hi)


def o_product(xs, ops):
    acc = fx.Vector.filled(4, 0.0, fx.Float32)
    for q in range(8):
        acc = k2a.mfma_bf16(
            ops[q // 4][q % 4].bitcast(fx.BFloat16), xs[q].bitcast(fx.BFloat16), acc
        )
    return acc


@traced
def staggered_oproj(c, g, step, rounds):
    """Wave j sends tile j while the other waves start the next product.

    Each tile owns 8 KiB of retired XL storage. Its partials stay live
    until the last barrier. No sender waits for another tile's reduction.
    """
    assert (rounds, step, k2.OTASKS) == (3, 160, 448)
    assert rounds * THREADS * 4 * 4 <= DMA_BASE
    wave, lane = c["wave"], c["lane"]
    ops, packets = o_core_registers(c, g, step, rounds)
    xs = o_fragments(packets)
    for j in range_constexpr(rounds):
        tile = g + j * step
        if tile < k2.OTASKS:
            acc = o_product(xs, ops[j])
            dst = c["xl"] + j * 2048
            fx.ptr_store(acc.bitcast(fx.Int32), dst + o_partial_offset(c["tid"]))
            gpu.barrier()
            if wave == j:
                token, pair = lane // 8, lane % 8
                lo, hi = o_reduce_pair(dst, token, pair)
                word = k2a.sent_word(bf16_pair(lo, hi))
                idx = k2a.sent_ix(c["rank"], tile * 16 + 2 * pair, token, 8, HIDDEN)
                for p in range_constexpr(TP_):
                    k2a.put_sent(c["ars_peer"][p], idx, word)
    gpu.barrier()


@traced
def oproj_tasks(c, g, step, rounds, on, rtl):
    """o_proj tasks g, g + step, .. (``rounds``; past 447: none) on the core
    rows this launch's KDA tasks hand over: the tasks' weights in flight, then
    the KDA tasks' flags (a thread a flag), then the tagged rows -> LDS."""
    tid = c["tid"]
    nf = c["ntask"]
    assert nf <= THREADS

    def loads():
        return [
            k2a.o_loads(
                c,
                fx.min(g + step * j, k2.OTASKS - 1),
                (g + step * j < k2.OTASKS) if (j + 1) * step > k2.OTASKS else None,
            )
            for j in range(rounds)
        ]

    if const_expr(not c["ohold"]):
        ops = loads()
    if const_expr(c["cflag"]):
        if const_expr(c["cflag"] == 2):
            # one thread of the CTA waits for one of the last KDA tasks' flags
            # (the gemv CTAs' tasks end last) before a thread a flag spins:
            # device-scope loads from ~100 threads on each of 160 CTAs
            late = nf - min(nf, 40) + c["bid"] % min(nf, 40)
            if tid == 0:
                c["poll"]([(c["cf"], late, 1)])
            gpu.barrier()
        if tid < nf:
            if const_expr(c["nap"] > 0):
                nap_wait(c["mb"], c["cf"], tid, c["nap"])
            c["poll"]([(c["cf"], tid, 1)])
        gpu.barrier()
    if const_expr(c["ohold"]):
        ops = loads()
    stamp(on, rtl, tid, 1)
    for t0, n in gemv.token_tiles(c["S"]):
        if const_expr(c.get("ct_panel", False)):
            # In panel order each wave reads twelve 16-column tiles.
            # Each poll reads two packed BF16 words, with both tags.
            offsets = [c["wave"] * 12 * 64 + c["lane"] * 2 + i * 128 for i in range(6)]
            data = c["poll"]([(c["ct"], a, 2) for a in offsets], batch=6)
            for i in range_constexpr(6):
                fx.ptr_store(
                    fx.Vector.from_elements(data[i], fx.Int32), c["xl"] + offsets[i]
                )
            gpu.barrier()
        else:
            kda.poll_rows_to_lds(
                c, c["ct"], k2a.OK, n, c["xl"], k2a.OK + k2a.LDS_PAD, k2a.OK, 0, t0
            )
        stamp(on, rtl, tid, 2)
        for j in range_constexpr(rounds):
            t = g + step * j
            if t < k2.OTASKS:
                k2a.stage_o(c, t, ops[j], t0, n)


@traced
def stage_oproj_run(c, gi, on, rtl):
    """``layer.stage_oproj`` in the run: ``gi`` the CTA's standalone o_proj
    task index (``omap`` 0: tasks gi, gi + 256); ``omap`` 1: ``omap_of``'s
    placement (a CTA in front of it has no o_proj task and no core poll)."""
    if const_expr(c["omap"]):
        ob0, step, rounds = omap_of(c["ntask"])
        staggered = c.get("staggered_o", False)
        if c["bid"] >= ob0:
            if const_expr(staggered):
                staggered_oproj(c, c["bid"] - ob0, step, rounds)
            else:
                oproj_tasks(c, c["bid"] - ob0, step, rounds, on, rtl)
    else:
        oproj_tasks(c, gi, k2.O_N, k2.O_ROUNDS, on, rtl)


@traced
def run_sdown_early(c, bid, w_sd):
    """(``tail``) Every shared-down task on the stream CTAs, task k on CTA
    56 + k mod 200 (k -> row group (k + 56 rank) mod 448, as ``moe.run_sdown*``:
    the same tasks, the same arithmetic): a CTA's tasks' weights in flight
    before H is polled."""
    lo = c["rank"] * k2b.UP_TASKS
    n = BLOCKS - NA
    last = k2b.SD_TASKS - 1
    ks = [bid - NA + n * i for i in range((k2b.SD_TASKS + n - 1) // n)]
    ops = [
        gemv.loads(
            c["lane"],
            c["wave"],
            w_sd,
            ((fx.min(k, last) + lo) % k2b.SD_TASKS) * k2b.ROWS,
            k2b.SI,
        )
        for k in ks
    ]
    k2b.load_h(c)
    for i in range_constexpr(len(ks)):
        if ks[i] < k2b.SD_TASKS:
            k2b.stage_sdown(c, (ks[i] + lo) % k2b.SD_TASKS, ops[i])


# ---------------------------------------------------------------- a layer
def load_x(c, t0, n):
    """``kda.load_x``; ``RunBuild.xb``: loads-first."""
    if c["xb"]:
        gemv.rows_to_lds_first(
            c["tid"],
            c["xbuf"],
            HIDDEN,
            n,
            c["xl"],
            HIDDEN + kda.LDS_PAD,
            CM_DEV,
            t0=t0,
            batch=c["xbn"],
        )
    else:
        kda.load_x(c, t0, n)


# The tail of K2's xl is idle after the early projections. Keep the last
# 64 KiB of the next K1 projection here. The first row primes itself.
DMA_BASE = 60 * 1024
DMA_BYTES = 64 * 1024


def dma_byte(lane, wave, rg, q, tiled, lines):
    """Same four 16-byte operands as kda.gemv_loads, in byte units."""
    ch = wave + WAVES * (kda.PER_WAVE - 1)
    if tiled:
        return rg * 16 * HIDDEN * 2 + ch * 4096 + q * 1024 + lane * 16
    if lines:
        r = rg * 16 + lane % 8 + 8 * (q % 2)
        k = ch * 128 + lane % 16 // 8 * 32 + lane // 16 * 8 + 64 * (q // 2)
    else:
        r = rg * 16 + lane % 16
        k = ch * 128 + lane // 16 * 8 + 32 * q
    return 2 * (r * HIDDEN + k)


def dma_pos(lane, q, lines):
    """Consume DMA's whole lines directly in MFMA order."""
    if lines:
        return (
            (2 * (q // 2) + lane % 16 // 8) * 64
            + lane // 16 * 16
            + (q % 2) * 8
            + lane % 8
        )
    return q * 64 + lane


@traced
def dma_prime(c, key, w_in, dst):
    entry_mx = getattr(key, "dense_mx", 0)  # DensePairBuild is exact
    lane, wave, bid = c["lane"], c["wave"], c["bid"]
    if bid >= NA:
        # The last CTA can have one live group. All following CTAs
        # duplicate the last weight group and suppress the result.
        # Match the paired GEMV's ownership even for the first row.
        g = 2 * (reordered_tile(bid - NA) if key.reorder else bid - NA)
        base = fx.Int32(fx.ptrtoint(dst)) + wave * 8192
        for j in range_constexpr(2):
            rg = fx.min(g + j, kda.GEMV_TASKS - 1)
            for q in range_constexpr(4):
                # With lookup there is no entry DMA. Only dense down ->
                # layer 1, and layer 1 MoE -> layer 2 issue DMA.
                if const_expr(key.mx_input or entry_mx):
                    tile = rg * 56 + 8 * (5 + q // 2) + wave
                    offset = (
                        kda.GEMV_TASKS * 56 * 848 * 4
                        + (tile * 2 + q % 2) * 1024
                        + lane * 16
                    )
                elif const_expr(key.packed_input):
                    chunk = wave + WAVES * (5 if q == 0 else 6)
                    plane = max(0, q - 1)
                    offset = ((rg * 56 + chunk) * 3 + plane) * 1024 + lane * 16
                else:
                    offset = dma_byte(lane, wave, rg, q, key.tiled, key.lines)
                src = fx.to_llvm_ptr(
                    fx.inttoptr(
                        fx.PointerType.get(T.i8, fx.AddressSpace.Global),
                        fx.Int64(w_in) + fx.Int64(offset),
                    )
                )
                target = fx.to_llvm_ptr(
                    fx.inttoptr(
                        fx.PointerType.get(T.i8, fx.AddressSpace.Shared),
                        fx.Int64(uniform(base + (j * 4 + q) * 1024)),
                    )
                )
                rocdl.global_load_lds(
                    src, target, 16, 0, aux=ir.IntegerAttr.get(T.i32, CM_NT)
                )


def dma_operands(c, j):
    start = c["dma"] + (c["wave"] * 2 + j) * 1024
    return [
        fx.Vector(
            fx.ptr_load(
                start + 4 * dma_pos(c["lane"], q, c["lines"]),
                result_type=fx.Vector.make_type(4, fx.Int32),
            )
        )
        for q in range(4)
    ]


def mx_input_weight(c, rg):
    lane, wave = c["lane"], c["wave"]
    desc = rsrc(c["args"]["w_in"])
    rg = fx.min(rg, kda.GEMV_TASKS - 1)
    # Preserve the original prefix for the exact fallback. The suffix is
    # [row group, chunk, half, 64 lanes, 16 bytes] followed by two packed
    # scale words per lane. Chunks 5 and 6 of each wave arrive via DMA.
    at = kda.GEMV_TASKS * 56 * 848
    scales = [
        fx.Int32(
            bo.buffer_load(
                desc,
                at + kda.GEMV_TASKS * 56 * 512 + ((rg * 2 + j) * 8 + wave) * 64 + lane,
                vec_width=1,
                dtype=T.i32,
                cache_modifier=CM_NT,
            )
        )
        for j in range(2)
    ]
    data = []
    for i in range(5):
        base = at + (rg * 56 + 8 * i + wave) * 512 + 4 * lane
        data.append(
            [
                fx.Vector(
                    bo.buffer_load(
                        desc,
                        base + q * 256,
                        vec_width=4,
                        dtype=T.i32,
                        cache_modifier=CM_NT,
                    )
                )
                for q in range(2)
            ]
        )
    return scales, data


def mx_x(c):
    desc = rsrc(c["xbuf"])
    lane, wave = c["lane"], c["wave"]
    # Duplicate eight live tokens over both halves of the MFMA tile.
    # Lane group g contributes the E8M0 code for group g and payload
    # fragments from groups g // 2 and 2 + g // 2.
    row = (lane // 16) * 8 + lane % 8
    out = []
    for i in range(7):
        chunk = wave + i * 8
        code = fx.Int32(
            bo.buffer_load(
                desc,
                14336 + chunk * 32 + row,
                vec_width=1,
                dtype=T.i32,
                cache_modifier=CM_DEV,
            )
        )
        payload = [
            fx.Vector(
                bo.buffer_load(
                    desc,
                    chunk * 256 + row * 4 + 128 * q,
                    vec_width=4,
                    dtype=T.i32,
                    cache_modifier=CM_DEV,
                )
            )
            for q in range(2)
        ]
        out.append((code, payload))
        # Compiler boundary only. Queue all seven X chunks before the
        # first wait, then retire the reads as the MFMAs consume them.
        if i in (0, 6):
            rocdl.sched_barrier(0)
    return out


def mx_pair(payload):
    return fx.Vector.from_elements([p[j] for p in payload for j in range(4)], fx.Int32)


def mx_input_gemv(c, x, ops0, ops1):
    acc = [fx.Vector.filled(4, 0.0, fx.Float32) for _ in range(2)]
    base = c["dma"] + c["wave"] * 2048 + c["lane"] * 4
    dma = [
        [
            fx.Vector(
                fx.ptr_load(
                    base + group * 1024 + q * 256,
                    result_type=fx.Vector.make_type(4, fx.Int32),
                )
            )
            for q in range(4)
        ]
        for group in range(2)
    ]
    rocdl.sched_barrier(0)
    for i in range(7):
        code, payload = x[i]
        xv = mx_pair(payload)
        for group, (scales, data) in enumerate((ops0, ops1)):
            w = data[i] if i < 5 else dma[group][2 * (i - 5) : 2 * (i - 4)]
            acc[group] = mfma_scaled(
                mx_pair(w), xv, acc[group], scales[i // 4], code, FP8, FP8, i % 4, 0
            )
    return acc[0], acc[1]


def exact_weight(c, rg):
    """One wave per K=128 chunk. Each lane owns 32 exact BF16 operands."""
    lane, wave = c["lane"], c["wave"]
    ptr = rsrc(c["args"]["w_in"])
    rg = fx.min(rg, kda.GEMV_TASKS - 1)
    chunks = kda.GEMV_TASKS * 56
    result = []
    for i in range(7):
        tile = rg * 56 + wave + WAVES * i
        planes = []
        for p in range(3):
            # dma_prime stages plane 0 of chunk 5 and all of chunk 6.
            if i < 5 or (i == 5 and p > 0):
                planes.append(
                    fx.Vector(
                        bo.buffer_load(
                            ptr,
                            (tile * 3 + p) * 256 + lane * 4,
                            vec_width=4,
                            dtype=T.i32,
                            cache_modifier=CM_NT,
                        )
                    )
                )
        sign = fx.Int32(
            bo.buffer_load(
                ptr,
                chunks * 768 + tile * 64 + lane,
                vec_width=1,
                dtype=T.i32,
                cache_modifier=CM_NT,
            )
        )
        base = fx.Int32(
            bo.buffer_load(
                ptr,
                chunks * 832 + tile * 16 + lane % 16,
                vec_width=1,
                dtype=T.i32,
                cache_modifier=CM_NT,
            )
        )
        result.append((planes, sign, base))
    return result


def exact_frag(c, group, ops, i):
    raw, sign, base = ops[i]
    packed = []
    for p in range(3):
        if i == 6 or (i == 5 and p == 0):
            q = p + 1 if i == 6 else 0
            at = ((c["wave"] * 2 + group) * 4 + q) * 64 + c["lane"]
            packed.append(
                fx.Vector(
                    fx.ptr_load(
                        c["dma"] + 4 * at, result_type=fx.Vector.make_type(4, fx.Int32)
                    )
                )
            )
        else:
            packed.append(raw[p - 1 if i == 5 else p])
    return packed, sign, base, c["pack_column"], c["lane"]


def _k1_permute(high, low, odd):
    """Combine two 4-bit offsets with even or odd low bytes."""
    # Shift the two halfwords separately so each upper byte holds
    # only its nibble. A 32-bit shift would leak bits across lanes.
    shifted = llvm.inline_asm(
        T.i32,
        [fx.Int32(high).ir_value()],
        "v_pk_lshrrev_b16 $0, 4, $1 op_sel_hi:[0,1]",
        "=v,v",
        has_side_effects=False,
    )
    # Bytes 0..3 come from low and 4..7 from shifted. Select upper
    # bytes 5 and 7 and interleave the matching pair of low bytes.
    select = fx.Int32(0x07030501 if odd else 0x07020500)
    return fx.Int32(
        llvm.inline_asm(
            T.i32,
            [fx.Int32(shifted).ir_value(), fx.Int32(low).ir_value(), select.ir_value()],
            "v_perm_b32 $0, $1, $2, $3",
            "=v,v,v,s",
            has_side_effects=False,
        )
    )


def exact_bf(ops, q, perm=False):
    packed, sign, base, column, lane = ops
    a, b, d = [p[q] for p in packed]
    if perm:
        vals = [
            a & 0x0FFF0FFF,
            b & 0x0FFF0FFF,
            _k1_permute(a, d, False),
            _k1_permute(b, d, True),
        ]
    else:
        vals = [
            a & 0x0FFF0FFF,
            b & 0x0FFF0FFF,
            ((a >> 4) & 0x0F000F00) | (d & 0x00FF00FF),
            ((b >> 4) & 0x0F000F00) | ((d >> 8) & 0x00FF00FF),
        ]
    # Adding the base cannot carry across halves. The packer admits
    # only 12-bit differences and the original magnitudes fit 15 bits.
    si = fx.Int32(-2147450880)  # 0x80008000
    words = [base + (vals[j] | ((sign << (4 * q + j)) & si)) for j in range(4)]
    if column >= 0 and q == column // 32:
        # Each lane holds 8 columns per quarter. The encoder checked that
        # the biased magnitude fits 15 bits, so neither half can borrow.
        j = (column % 8) // 2
        bias = COLUMN_OFFSET << (16 * (column % 2))
        offset = (lane // 16 == (column // 8) % 4).select(fx.Int32(-bias), fx.Int32(0))
        words[j] = words[j] + offset
    return fx.Vector.from_elements(words, fx.Int32).bitcast(fx.BFloat16)


def exact_staging(c, group, q):
    # A lane owns both the store and the load, with no wave exchange.
    at = (c["wave"] * 8 + group * 4 + q) * 64 + c["lane"]
    return c["xl"] + 4 * at


def exact_decode(c, ops0, ops1, start, stop):
    """Keep decoded chunks in registers, except chunk 4 in the K1 LDS tile.

    Chunks 5 and 6 read the separate DMA area and must follow the VMEM
    drain in native_input. No other wave reads this lane's staging words.
    """
    result: list[list[list]] = [[], []]
    for i in range(start, stop):
        for group, ops in enumerate((ops0, ops1)):
            raw = exact_frag(c, group, ops, i)
            ready = []
            for q in range(4):
                v = exact_bf(raw, q, c.get("k1_perm", False)).bitcast(fx.Int32)
                if i == 4:
                    fx.ptr_store(v, exact_staging(c, group, q))
                else:
                    # Keep unpacked payloads live at this issue point.
                    llvm.inline_asm(
                        None,
                        [fx.Int32(v[j]).ir_value() for j in range(4)],
                        "",
                        "v,v,v,v,~{memory}",
                        has_side_effects=True,
                    )
                    ready.append(v)
            result[group].append(ready)
    return result


def exact_predecode(c, ops0, ops1):
    """Overlap decoding chunks 0..4 with X production."""
    result = exact_decode(c, ops0, ops1, 0, 5)
    return result[0] + ops0[5:], result[1] + ops1[5:]


def exact_operand(c, group, ops, i, q):
    if not c["predecode"] or (i >= 5 and not c.get("k1_stream", False)):
        return exact_bf(ops, q)
    if i == 4:
        v = fx.Vector(
            fx.ptr_load(
                exact_staging(c, group, q), result_type=fx.Vector.make_type(4, fx.Int32)
            )
        )
        return v.bitcast(fx.BFloat16)
    return ops[q].bitcast(fx.BFloat16)


def stream_unpack(c, ops0, ops1, i):
    a, b = exact_decode(c, ops0, ops1, i, i + 1)
    return a[0], b[0]


def exact_gemv(c, x, ops0, ops1):
    a = fx.Vector.filled(4, 0.0, fx.Float32)
    b = fx.Vector.filled(4, 0.0, fx.Float32)
    stream = c.get("k1_stream", False)
    if stream:
        tail5 = stream_unpack(c, ops0, ops1, 5)
        rocdl.sched_barrier(0)
    for i in range(7):
        if stream and i == 2:
            # Retire 64 weight registers before requesting the last 24 X
            # words and expanding chunk 6 into another 32 registers.
            rocdl.sched_barrier(0)
            x = x + native_x_reads(c, 4, 7)
            rocdl.sched_barrier(0)
            tail6 = stream_unpack(c, ops0, ops1, 6)
            rocdl.sched_barrier(0)
        if stream and i >= 5:
            w0, w1 = tail5 if i == 5 else tail6
        elif c["predecode"] and i < 5:
            w0, w1 = ops0[i], ops1[i]
        else:
            w0 = exact_frag(c, 0, ops0, i)
            w1 = exact_frag(c, 1, ops1, i)
        for q in range(4):
            v = x[i][q // 2]
            if q % 2:
                v = kda.native_odd(v)
            v = v.bitcast(fx.BFloat16)
            a = kda.mfma_bf16(exact_operand(c, 0, w0, i, q), v, a)
            b = kda.mfma_bf16(exact_operand(c, 1, w1, i, q), v, b)
    return a, b


def native_x_reads(c, start=0, stop=kda.PER_WAVE):
    """Read a range of this wave's chunks after stage_mix publishes X."""
    desc = rsrc(c["xbuf"])
    lane, wave = c["lane"], c["wave"]
    return [
        [
            fx.Vector(
                bo.buffer_load(
                    desc,
                    dsa_pre.wave_word(wave + WAVES * i, p, lane),
                    vec_width=4,
                    dtype=T.i32,
                    cache_modifier=CM_DEV,
                )
            )
            for p in range(2)
        ]
        for i in range(start, stop)
    ]


def stream_front(c):
    # Prioritize chunk 0. These compiler barriers schedule the X reads
    # ahead of chunk 5's unpack without waiting for the reads to retire.
    x0 = native_x_reads(c, 0, 1)
    rocdl.sched_barrier(0)
    x1 = native_x_reads(c, 1, 4)
    rocdl.sched_barrier(0)
    return x0 + x1


def native_gemv(c, gi, x, ops0, ops1):
    """Two 16x8 outputs, one register copy of the BF16 input tile."""
    a = fx.Vector.filled(4, 0.0, fx.Float32)
    b = fx.Vector.filled(4, 0.0, fx.Float32)
    for i in range(kda.PER_WAVE):
        if i == kda.PER_WAVE - 1:
            w0, w1 = dma_operands(c, 0), dma_operands(c, 1)
        else:
            w0 = kda.line_ops(ops0[i]) if c["lines"] else ops0[i]
            w1 = kda.line_ops(ops1[i]) if c["lines"] else ops1[i]
        for q in range(4):
            v = x[i][q // 2]
            if q % 2:
                v = kda.native_odd(v)
            v = v.bitcast(fx.BFloat16)
            a = kda.mfma_bf16(w0[q].bitcast(fx.BFloat16), v, a)
            b = kda.mfma_bf16(w1[q].bitcast(fx.BFloat16), v, b)
        if len(ops0) < kda.PER_WAVE - 1:
            ops0 = ops0 + kda.gemv_loads(c, 2 * gi, [len(ops0)])
        if len(ops1) < kda.PER_WAVE - 1:
            ops1 = ops1 + kda.gemv_loads(c, 2 * gi + 1, [len(ops1)])
    return a, b


def reordered_tile(g):
    """Swap the 48 G2 tiles ahead of the 144 Q/K/V tiles. CTAs 56..95
    can start their KDA state loads without first doing a convolution.
    """
    return (g < 48).select(g + 144, (g < 192).select(g - 48, g))


def conv_meta(c):
    a = c["args"]
    slot = uniform(ld_i32(a["st_idx"], 0))
    off = uniform(ld_i32(a["num_acc"], 0)) - 1
    cs = a["conv_st"] + fx.Int64(fx.max(slot, 0)) * fx.Int64(a["cs_seq"]) * 2
    return slot, off, cs, a["cs_dim"], a["cs_tok"], a["conv_w"]


@traced
def native_halo(c, gi, meta):
    """Load each of the 96 prior samples and 32 four-tap kernels once."""
    tid, hand = c["tid"], c["delta_lds"]
    _, off, cs, dim, stride, weight = meta
    chan = gi * 32 + tid % 32
    if tid < 96:
        old = kda.ld_bf(cs, chan * dim + (off + tid // 32) * stride)
        fx.ptr_store(old, hand + tid)
    if tid < 32:
        cw = fx.Vector(bo.buffer_load(rsrc(weight), chan * 4, vec_width=4, dtype=T.f32))
        fx.ptr_store(cw, hand + (352 + tid * 4))


@traced
def native_convolve(c, gi, meta, cached=False):
    """One CTA owns a 32-channel tile, including all state loads and writes.

    Only input CTAs use this handoff scratch. The barrier below
    makes the history (0..95) and weights (352..479) visible before
    any state write. Rows 96..351 hold the BF16-rounded projections.
    """
    tid, hand = c["tid"], c["delta_lds"]
    slot, _, cs, dim, stride, _ = meta
    t, r = tid // 32, tid % 32
    chan = gi * 32 + r
    if tid < 256:
        if const_expr(cached):
            val = kda.ld_bf(c["args"]["w_in"], t * kda.NPROJ + gi * 32 + r)
        else:
            val = kda.bf16r(kda.row_sum(c["red"], r % 16, t + 8 * (r // 16)))
        fx.ptr_store(val, hand + 96 + tid)
    gpu.barrier()
    if tid < 256:
        cw = fx.Vector(
            fx.ptr_load(
                hand + (352 + 4 * r), result_type=fx.Vector.make_type(4, fx.Float32)
            )
        )
        seq = [fx.ptr_load(hand + tid + 32 * i) for i in range(4)]
        acc = fx.Float32(0.0)
        for i in range_constexpr(4):
            acc = acc + cw[i] * seq[i]
        y = kda.bf16r(acc * kda.sigmoid(acc))
        c["put"](c["proj"], t * kda.NPROJ + chan, y)
        if slot > 0:
            dst = rsrc(cs)
            if t == 0:
                for i in range_constexpr(2):
                    bo.buffer_store(
                        seq[i + 1].to(fx.BFloat16), dst, chan * dim + i * stride
                    )
            bo.buffer_store(seq[3].to(fx.BFloat16), dst, chan * dim + (t + 2) * stride)


@traced
def native_tiles(c, gi):
    tid = c["tid"]
    tt, r = tid // 32, tid % 16
    half = tid // 16 % 2
    rg = 2 * gi + half
    if (tid < 256) & (rg < kda.GEMV_TASKS):
        v = kda.bf16r(kda.row_sum(c["red"], r, tt + 8 * half))
        c["put"](c["proj"], tt * kda.NPROJ + rg * 16 + r, v)


@traced
def prime_state(c, accepted):
    """CTAs 56..95 are both input GEMV and recurrent panel owners."""
    panel = fx.Vector.filled(21, 0, fx.Int32)
    bid = c["bid"]
    if bid < NH * NVCH:
        task = grouped_task(bid) if c["group_heads"] else bid
        h, tid = task // NVCH, c["tid"]
        row = task % NVCH * VCH + tid // 32
        slots = kda.state_slots(c, accepted)
        offset = (h * kda.HD + row) * kda.HD + tid % 32 * 4
        panel = kda.state_panel(c, h, slots, offset)
    return panel


@traced
def native_input(c, gi):
    """Read X once into registers, with one reduction barrier."""
    tid, lane, wave, red = c["tid"], c["lane"], c["wave"], c["red"]
    on, tls, rtl = c["on"], c["tls"], c["rtl"]
    xp = c.get("xpad", 1)
    # Nine weight chunks (144 vector registers) in flight before X.
    # Stream three more as the preceding MFMAs retire. Two arrived by DMA.
    if const_expr(c["reorder"]):
        meta = conv_meta(c)
    prestate = c.get("prestate", False)
    if const_expr(prestate):
        pending = prime_state(c, meta[1])
    mx_in = c.get("mx_in", False)
    if const_expr(mx_in):
        ops0 = mx_input_weight(c, 2 * gi)
        ops1 = mx_input_weight(c, 2 * gi + 1)
    elif const_expr(c["packed_input"]):
        ops0 = exact_weight(c, 2 * gi)
        ops1 = exact_weight(c, 2 * gi + 1)
    else:
        ops0 = kda.gemv_loads(c, 2 * gi, range(5))
        ops1 = kda.gemv_loads(c, 2 * gi + 1, range(4))
    stamp(on, rtl, tid, 5)
    if const_expr(c["reorder"]):  # noqa: SIM102 - compile-time guard
        if gi < 144:
            native_halo(c, gi, meta)
    if const_expr(c["predecode"] and not mx_in):
        ops0, ops1 = exact_predecode(c, ops0, ops1)
    # The single-source layer-zero RMS publishes one full row per token.
    # Every consumer wave reads columns from all eight rows. Other K1
    # launches publish one flag per 128-column slice.
    token_x = c.get("token_x", False)
    row = c.get("dense_row")
    if const_expr(row is not None):
        # Row zero publishes the eight token flags. The later layers
        # publish 56 slices, with one redundant first flag on lane 7.
        if lane < 8:
            i = (row == 0).select(lane, wave + WAVES * (lane % kda.PER_WAVE))
            c["poll"]([(c["xrdy"], i * xp, 1)])
    elif const_expr(token_x):
        if lane < 8:
            c["poll"]([(c["xrdy"], lane * xp, 1)])
    else:
        if lane < kda.PER_WAVE:
            c["poll"]([(c["xrdy"], (wave + WAVES * lane) * xp, 1)])
    # All lanes consume only the words polled by this wave. Its last
    # weight chunks have the same owner. Complete DMA before the LDS reads.
    llvm.inline_asm(None, [], "s_waitcnt vmcnt(0)", "~{memory}", has_side_effects=True)
    stream = c.get("k1_stream", False)
    if const_expr(prestate):
        # Stage after the wait. The existing GEMV barriers precede the
        # same thread's read of its words during kda_stage.
        kda.save_state_panel(c, pending)
    x = mx_x(c) if mx_in else (stream_front(c) if stream else native_x_reads(c))
    stamp(on, tls, tid, 4)
    if const_expr(mx_in):
        a, b = mx_input_gemv(c, x, ops0, ops1)
    elif const_expr(c["packed_input"]):
        a, b = exact_gemv(c, x, ops0, ops1)
    else:
        a, b = native_gemv(c, gi, x, ops0, ops1)
    if lane % 16 < 8:
        # Accumulator columns 8..15 are dead. Use their slots for group 1.
        at = (wave * 64 + lane) * 4
        fx.ptr_store(a, red + at)
        fx.ptr_store(b, red + (at + 32))
    gpu.barrier()
    stamp(on, tls, tid, 5)
    if const_expr(c["reorder"]):
        if gi < 144:
            native_convolve(c, gi, meta)
        else:
            native_tiles(c, gi)
    else:
        native_tiles(c, gi)
    gpu.barrier()
    stamp(on, tls, tid, 6)


@traced
def store_embedding(c, token):
    # These eight CTAs still own the block-zero side effect. As in stock,
    # readers in this launch use the immutable embedding via the descriptor.
    tid, args = c["tid"], c["args"]
    for j in range_constexpr(2):
        group = tid + j * 512
        if group < HIDDEN // 8:
            col = group * 8
            x = fx.Vector(
                bo.buffer_load(
                    rsrc(args["delta"]),
                    (token * HIDDEN + col) // 2,
                    vec_width=4,
                    dtype=T.i32,
                )
            )
            bo.buffer_store(
                x, rsrc(args["blocks"]), (token * args["blk_sm"] + col) // 2
            )
    gpu.barrier()


@traced
def lookup_input(c, gi):
    # w_in is redirected to an immutable contiguous BF16 projection of this
    # exact eight-token panel, prepared by the preceding embedding kernel.
    tid = c["tid"]
    if gi < 144:
        meta = conv_meta(c)
        native_halo(c, gi, meta)
        # Halo writes use 0..95 and 352..479. This CTA stores its projection
        # at 96..351. native_convolve has a full barrier before reading either.
        native_convolve(c, gi, meta, cached=True)
    else:
        col = gi * 32 + tid % 32
        if (tid < 256) & (col < kda.NPROJ):
            at = (tid // 32) * kda.NPROJ + col
            value = kda.ld_bf(c["args"]["w_in"], at)
            c["put"](c["proj"], at, value)
    gpu.barrier()


@traced
def dense_mix(c, bid):
    # Layer zero has one source, the immutable embedding in descriptor
    # field delta. Write the real bank for later launches. All reads of
    # block zero in this launch use that same immutable embedding.
    a = c["args"]
    t = {
        "S": 8,
        "NB": 0,
        "NS": 1,
        "write_idx": 0,
        "delta": False,
        "native_x": True,
        "tk_own": True,
        "ar_tok": 3,
        "tid": c["tid"],
        "lane": c["lane"],
        "red": c["red"],
        "xpad": c["xpad"],
        "xrdy": c["xrdy"],
        "xbuf": c["xbuf"],
        "put": c["put"],
        "out_eps": c["out_eps"],
        "args": {
            "prefix": a["delta"],
            "blocks": a["blocks"],
            "blk_sm": a["blk_sm"],
            "blk_sr": a["blk_sr"],
            "in_nw": a["in_nw"],
        },
    }
    kda.stage_tmix(t, bid, kda.tmix_loads(t, bid), None)


@traced
def dense_k2(c, key, env, scratch):
    # KDA1 and 2 use the same 128-column seam owners as this prefix restart.
    # Leave the FINAL sentinels live for KDA1's normal reduce_keep.
    bid, tid = c["bid"], c["tid"]
    gpu.barrier()
    a = c["args"]
    z = dict(c)
    a.pinned["blocks"] = a["delta"]
    a.pinned["blk_sm"] = fx.Int32(HIDDEN)
    a.pinned["blk_sr"] = fx.Int32(HIDDEN)
    z["reset"], z["tag_x"] = True, False
    z["red2"] = env["k1_vals"]
    z["h"] = sreg(scratch, k2.tag_layout()["xt"][0], "h")
    mx_gu = key.dense_mx == 3
    stage_oproj_run(z, bid, False, z["rtl"])
    if bid < NA:
        sld = k2a.slice_loads(z, bid)
        k2a.stage_reduce(z, bid)
        k2a.stage_slice_pre(z, bid, sld)
        kda.stage_gates(z, bid)
        if const_expr(mx_gu):
            mix = dict(z)
            mix["mx_in"] = True
            mix["native_x"] = True
            kda.stage_mix(mix, bid, None, True)
        else:
            kda.stage_mix(z, bid)
        k2a.rearm_ar(z, bid)
    z["w_gu"] = a["w_sgu"]
    if const_expr(mx_gu):
        # Fetch both projections while the 56 mix CTAs publish X. One
        # XRDY acquire covers the seven register operands and their scales.
        gates = dense.mx_loads(z, bid)
        ups = dense.mx_loads(z, bid + dense.N)
        kda.wait_x(z)
        x = dense.mx_input(z)
        dense.mx_gate_up(z, bid, x, gates, ups)
        if bid >= 248:
            second = dense.mx_loads(z, bid + 8)
            both = dense.mx_loads(z, bid + 8 + dense.N)
            dense.mx_gate_up(z, bid + 8, x, second, both)
    else:
        gates = dense.loads(z, z["w_gu"], bid, HIDDEN)
        kda.wait_x(z)
        gemv.rows_to_lds_first(
            tid, z["xbuf"], HIDDEN, 8, z["xl"], HIDDEN + gemv.LDS_PAD, CM_DEV
        )
        dense.gate_up(z, bid, gates)
        if bid >= 248:
            dense.gate_up(z, bid + 8, dense.loads(z, z["w_gu"], bid + 8, HIDDEN))

    # gate_up releases red2 at byte zero of MainLds. Stage down there,
    # leaving the range after RouteLds + DMA_BASE to the next projection.
    dma_prime(z, key, z["next_w_in"](), z["xl"] + DMA_BASE // 4)
    z["xl"] = env["k1_xl"]
    wd = a["w_sd"]
    d0 = dense.loads(z, wd, bid, dense.D)
    kda.poll_rows_to_lds(
        z, z["h"], dense.D, 8, z["xl"], dense.D + gemv.LDS_PAD, dense.D, 0, 0
    )
    if bid < 192:
        d1 = dense.loads(z, wd, bid + BLOCKS, dense.D)
        dense.down(z, bid, d0)
        dense.down(z, bid + BLOCKS, d1)
    else:
        dense.down(z, bid, d0)


@traced
def k1_body(c, c2, cp, key, li, lookup=False):
    """K1 of the layer (``kda.build``'s kernel body, its stages) behind the
    hand-off in. ``c``: K1's context, ``c2``: the core hand-off's (this layer's K2
    mailbox, CT and CF), ``cp``: the previous layer's FINAL (its mailbox)."""
    s = key.tokens
    tid, bid = c["tid"], c["bid"]
    on, tls, rtl = c["on"], c["tls"], c["rtl"]
    hand = c["delta_lds"]
    if const_expr(key.pre >= 2):
        c["args"].pin(PIN_K1)
    if const_expr(key.dense_first):  # noqa: SIM102 - compile-time guard
        if (li == 0) & (bid < 8):
            if const_expr(lookup):
                store_embedding(c, bid)
            else:
                dense_mix(c, bid)
    regular = ((bid < NA) & (li > 0)) if key.dense_first else (bid < NA)
    if regular:
        # INVARIANT (the AttnRes worker's jobs megaar_rk1 / rk3 / rk4,
        # megakernel/attnres.md 12.5 - 12.7): inside one launch a prefix word is
        # stored and then loaded again by the SAME THREAD of the SAME CTA, in
        # every layer. K1's slice stage and K2's seam (``k2_body``'s
        # ``stage_slice_pre`` / ``stage_slice``) use one thread order (e = tid +
        # THREADS i, row = e // QC, t = row // ns, src = row % ns; the thread
        # with src == nb folds prefix + delta, stores it, and is the one whose
        # later load of that word is used). Nothing else orders these accesses:
        # the stores are plain (XCD-local, not CM_DEV), no store is drained
        # between a wave's store and another wave's load or store of the same
        # word, and there is no flag. So a stage that stores the prefix from
        # another CTA (another XCD) is read stale or not at all by the slices
        # behind it in the same launch, and one that stores it from another
        # thread of the right CTA races the seam's load and store. Across
        # launches there is no such constraint.
        # the slice's loads first: in flight under the hand-off's poll
        if const_expr(key.ar_ahead):
            if const_expr(premix_base(key) != 0):
                ld = premix.loads(c, bid)
                reduce_keep(cp, bid, hand, None)
                premix.finish(c, bid, ld, premix_schedule(key))
            else:
                ld = kda.ahead_loads(c, bid)
                reduce_keep(cp, bid, hand, None)
                kda.ahead_finish(c, bid, ld)
            rearm_final(cp, bid)
        else:
            sld = k2a.slice_loads(c, bid)
            stamp(on, rtl, tid, 4)
            if li > 0:
                reduce_keep(cp, bid, hand, cp["out_dbg"])
            if li == 0:
                delta_to_lds(c, bid, hand)
            stamp(on, rtl, tid, 0)
            if const_expr(key.late == 2):  # noqa: SIM102 - compile-time guard
                if tid == 0:
                    c["put"](c["hrdy"], bid, fx.Int32(1))
            k2a.stage_slice_pre(c, bid, sld)
            stamp(on, tls, tid, 1)
            kda.stage_gates(c, bid)
            stamp(on, tls, tid, 2)
            kda.stage_mix(c, bid, None, key.dense_mx != 0)
            stamp(on, tls, tid, 3)
            if li > 0:
                rearm_final(cp, bid)
    if bid >= NA:
        gi = bid - NA
        rg0 = 2 * gi
        rg1 = 2 * gi + 1
        stamp(on, rtl, tid, 7)
        if const_expr(key.late == 1):
            if li > 0:  # noqa: SIM102 - uniform before per-thread guard
                if tid < s:
                    cp["mb"].poll([(cp["lnrdy"], tid, 1)])
            gpu.barrier()
        if const_expr(key.late == 2):
            if tid < NA:
                c["poll"]([(c["hrdy"], tid, 1)])
            gpu.barrier()
        if const_expr(key.dma_in):
            if const_expr(lookup):
                if li == 0:
                    lookup_input(c, reordered_tile(gi))
                else:
                    native_input(c, reordered_tile(gi))
            else:
                native_input(c, reordered_tile(gi) if key.reorder else gi)
        else:
            ops0 = kda.gemv_loads(c, rg0, range(kda.PER_WAVE))
            # group 1's first ``pre`` chunks in flight before the XRDY poll
            pre = key.inproj if s <= kda.XT else 0
            ops1 = kda.gemv_loads(c, rg1, range(pre))
            stamp(on, rtl, tid, 5)
            if const_expr(key.xnap > 0):  # noqa: SIM102 - compile-time guard
                # the XRDY wait throttled: a gemv CTA is here long before x
                # (``late`` 0), and its spin's loads share the path its own and
                # the other CTAs' in_proj streams come in on
                if tid < NA:
                    nap_wait(
                        c["mb"], c["xrdy"], tid * (8 if key.xpad & 1 else 1), key.xnap
                    )
            kda.wait_x(c)
            if const_expr(s <= kda.XT):
                load_x(c, 0, s)
                stamp(on, tls, tid, 4)
                ops1 = ops1 + kda.gemv_loads(c, rg1, range(pre, max(pre, 4)))
                kda.stage_gemv(c, rg0, ops0, 0, s)
                stamp(on, tls, tid, 5)
                ops1 = ops1 + kda.gemv_loads(c, rg1, range(max(pre, 4), kda.PER_WAVE))
                kda.stage_gemv(c, rg1, ops1, 0, s)
                stamp(on, tls, tid, 6)
            else:
                stamp(on, tls, tid, 4)
                for t0, n in gemv.token_tiles(s, kda.XT):
                    load_x(c, t0, n)
                    kda.stage_gemv(c, rg0, ops0, t0, n)
                stamp(on, tls, tid, 5)
                ops1 = kda.gemv_loads(c, rg1, range(kda.PER_WAVE))
                for t0, n in gemv.token_tiles(s, kda.XT):
                    load_x(c, t0, n)
                    kda.stage_gemv(c, rg1, ops1, t0, n)
                stamp(on, tls, tid, 6)
    kda_tasks_run(c, c2, on, tls)


def rekey(c, key):
    """``RunBuild.fw`` 2: this thread's indices rebuilt (``c``'s) behind a
    fresh read of the opaque zero -> (tid, bid)."""
    if key.fw >= 2:
        tid, bid, lane, wave = c["fresh"]()
        c.update(tid=tid, bid=bid, lane=lane, wave=wave)
    return c["tid"], c["bid"]


def first_ug_task(c, bid):
    # Permute within groups of four. No change to the expert, iteration
    # count or slot since both 12 groups per expert and 256 divide by four.
    task = BLOCKS - 1 - bid
    return task ^ ((task >> 5) & 3) if c.get("ug_interleave", False) else task


def swap_w2_row(bid, total):
    """Move rows 16..31 to CTAs 240..255 when the final round is full there.

    W13 assigns tasks in reverse CTA order with a permutation inside
    each quartet. Each expert adds 12 tasks, so the last round starts
    on a quartet boundary. The two ranges do the same number of W13
    tasks when the cutoff is at most 16. Only the high range gets an
    early first tile, and these workers have one shared-down pair each.
    """
    cut = (1536 - total) & 255
    alternate = ((bid & 31) >= 16) & (((bid >> 5) == 0) | ((bid >> 5) == 7))
    return (cut <= 16) & alternate


def w2_short_worker(bid, row, nt):
    """True for early W2 workers that miss the last round of W13.

    Twelve tasks per expert, 256 workgroups and a permutation within
    each quartet leave a contiguous prefix of workgroups one round
    short. A full last round gives a zero cutoff. Keep the H producers
    and any reassigned rows on their original schedule.
    """
    cut = (1536 - nt * 12) & 255
    return (nt >= 40) & (bid >= 32) & (bid < 224) & (bid < cut) & (bid == row)


@traced
def pace_w2(bid, row, nt):
    # Stagger the first five W2 slots while the last W13 products are
    # still streaming. Neither the delay nor its duration orders memory.
    if w2_short_worker(bid, row, nt):
        rocdl.sched_barrier(0)
        if (bid & 8) == 0:
            rocdl.s_sleep(16)
        else:
            rocdl.s_sleep(32)
        rocdl.sched_barrier(0)


def use_next_k1_pacing(key: RunBuild) -> bool:
    """Pace the high, single-pair SD workers only in the NB4 early-LSE join."""
    return bool(
        key.early_lse
        and key.nblocks == 4
        and key.up_front == 2
        and key.dma_in
        and not (key.bw or key.snapshot)
        and can_early_lse(key)
        and use_w2_pacing(key)
        and use_sd_pair(key)
    )


@traced
def pace_next_k1(bid, more):
    # After its last peer send, delay only the next K1 weight burst. On this
    # schedule CTAs 228..255 have no W2 and one remote SD pair. No correctness
    # dependency uses this hint. Scalar sleep must also skip an empty EXEC.
    rocdl.sched_barrier(0)
    if (bid >= 228) & more:
        llvm.inline_asm(
            None,
            [],
            "s_cbranch_execz 4\ns_sleep 56\ns_sleep 56\ns_sleep 56\ns_sleep 56",
            "~{memory}",
            has_side_effects=True,
        )
    rocdl.sched_barrier(0)


@traced
def k2_body(c, key):
    """K2 of the layer (``layer.build``'s kernel body for a KDA layer, its
    stages) up to ``up``: the final reduce is the next layer's hand-off in (or,
    for the run's last layer, after the loop)."""
    s = key.tokens
    tid, bid = c["tid"], c["bid"]
    on, tls, rtl = c["tl_on"], c["tls"], c["rtl"]
    a = c["args"]
    if const_expr(key.pre >= 2):
        a.pin(PIN_K2)
    sent = k2.k2_sent(k2_key(key))
    rlogp = c["rlog_parts"]
    h0 = 20 if key.opt & k2.OPT_H20 else k2.H0
    h_late = bool(key.opt & k2.OPT_H_LATE) and not key.tail
    stamp(on, tls, tid, 0)
    # ---- o_proj on every CTA past AttnRes's
    eb = bid - k2.E0
    lb = eb - k2b.R_TASKS
    is_r = (bid >= k2.E0) & (eb < k2b.R_TASKS)
    is_l = (bid >= k2.E0 + k2b.R_TASKS) & (lb < k2b.L_TASKS)
    if is_r:
        stage_oproj_run(c, bid - k2.O0, on, rtl)
        stamp(on, tls, tid, 1)
        rops = k2b.early_loads(c, 0, eb // k2b.R_PARTS, eb % k2b.R_PARTS)
        k2b.early_compute(c, 0, eb // k2b.R_PARTS, eb % k2b.R_PARTS, rops)
    if is_l:
        stage_oproj_run(c, bid - k2.O0, on, rtl)
        stamp(on, tls, tid, 1)
        lops = k2b.early_loads(c, 1, lb // k2b.L_PARTS, lb % k2b.L_PARTS)
        k2b.early_compute(c, 1, lb // k2b.L_PARTS, lb % k2b.L_PARTS, lops)
    if (bid >= k2.O0) & ~is_r & ~is_l:
        stage_oproj_run(c, bid - k2.O0, on, rtl)
        stamp(on, tls, tid, 1)
        gi = bid - k2.O0
        if gi < k2b.G_TASKS:
            k2b.early_compute(c, 2, gi, 0, k2b.early_loads(c, 2, gi, 0))
    # ---- AttnRes: the reduced o_proj -> x; then route / SiTU
    if bid < NA:
        stage_oproj_run(c, bid + BLOCKS - NA, on, rtl)
        stamp(on, tls, tid, 18)
        if const_expr(key.ar_ahead):
            if const_expr(premix_base(key) != 0):
                ld = premix.loads(c, bid)
                k2a.stage_reduce(c, bid)
                premix.finish(c, bid, ld, premix_schedule(key))
            else:
                ld = kda.ahead_loads(c, bid)
                k2a.stage_reduce(c, bid)
                kda.ahead_finish(c, bid, ld)
            k2a.rearm_ar(c, bid)
        else:
            if const_expr(key.opt & k2.OPT_PRELOAD):
                sld = k2a.slice_loads(c, bid)
                k2a.stage_reduce(c, bid)
                stamp(on, tls, tid, 1)
                k2a.stage_slice_pre(c, bid, sld)
            else:
                k2a.stage_reduce(c, bid)
                stamp(on, tls, tid, 1)
                kda.stage_slice(c, bid)
            stamp(on, tls, tid, 2)
            kda.stage_gates(c, bid)
            stamp(on, tls, tid, 8)
            kda.stage_mix(c, bid, None, key.dense_mx >= 2)
            if const_expr(sent and (key.opt & k2.OPT_SENT)):
                k2a.rearm_ar(c, bid)
        stamp(on, tls, tid, 9)
        hb = (bid + NA - h0) % NA
        if const_expr(not h_late):
            for rr in range_constexpr((s + NA - 1) // NA):
                if hb + NA * rr < s:
                    k2b.stage_h(c, hb + NA * rr)
            stamp(on, tls, tid, 13)
        for rr in range_constexpr((s + NA - 1) // NA):
            if bid + NA * rr < s:
                if const_expr(key.route_grid):
                    k2b.route_grid(c, bid + NA * rr)
                elif const_expr(rlogp and bool(waits_of(key) & 1)):
                    # (layer.OPT_WAITS) the bias loads before the parts' poll
                    bias_v = k2b.route_bias(c)
                    k2b.route_parts(c, bid + NA * rr)
                    stamp(on, tls, tid, 19)
                    k2b.stage_route(c, bid + NA * rr, bias_v)
                else:
                    if const_expr(rlogp):
                        k2b.route_parts(c, bid + NA * rr)
                        stamp(on, tls, tid, 19)
                    k2b.stage_route(c, bid + NA * rr)
        stamp(on, tls, tid, 10)
    if bid >= NA:
        stamp(on, tls, tid, 2)
        if const_expr(key.tail):
            run_sdown_early(c, bid, a["w_sd"])
            stamp(on, rtl, tid, 6)
    # ---- the routed experts
    tid, bid = rekey(c, key)
    if const_expr(key.dma_in):  # noqa: SIM102 - compile-time guard
        # Read the descriptor inside the guard, including at MAX_LAYERS.
        if c["more_layers"]:
            dma_prime(c, key, c["next_w_in"](), c["xl"] + DMA_BASE // 4)
    if const_expr(use_early_union(key)):
        pending, first = k2b.early_union_issue(c, first_ug_task(c, bid))
    elif const_expr(use_ug_first_row(key)):
        first = k2b.ug_first_issue(c, BLOCKS - 1 - bid)
    if const_expr(use_early_union(key)):
        nt = k2b.gather_latq4_and_routes(c, pending)
    elif const_expr(key.route_wave):
        nt = k2b.gather_latq4_and_routes(c)
    elif const_expr(k2b.few_rows(s)):
        k2b.load_latq4(c)
    else:
        k2b.load_latq(c)
    stamp(on, tls, tid, 12)
    latent = k2b.ug_latent(c, key.ugp)
    if const_expr(not key.route_wave):
        nt = k2b.load_route(c)
    stamp(on, tls, tid, 11)
    total = nt * k2b.UG_GROUPS
    last = total - 1
    task = first_ug_task(c, bid)
    # A wave needs at most six IDs. Read them in parallel and select
    # the next one by lane, outside the transaction for the weight tiles.
    if const_expr(use_ug_issue(key) and key.ug_issue == 2):
        index = k2b.ug_slot(task + (c["lane"] % 8) * BLOCKS)
        cached = k2b.ug_lookup(c, fx.min(index, nt - 1))
    else:
        cached = None
    if const_expr(use_ug_first_row(key)):
        initial = k2b.ug_first_finish(c, task, last, first, cached)
    else:
        initial = k2b.ug_loads(c, fx.min(task, last), cached)
    if const_expr(use_shared_w13_scales(key)):
        # Reuse the payload descriptor for all three successor bursts.
        c["w13_res"] = rsrc(c["args"]["w13"])
    ops = initial
    if const_expr(bool(lean_of(key) & 8)):
        # the CTA's last task issues no task after it (a full clamped set of
        # loads the wave would retire in front of the next stage's first load)
        while task + BLOCKS < total:
            nxt = task + BLOCKS
            if const_expr(use_ug_stream(key)):
                ops_n = k2b.stage_ug(c, task, ops, latent, cached, nxt)
            else:
                ops_n = k2b.ug_loads(c, nxt, cached)
                k2b.stage_ug(c, task, ops, latent, cached)
            if const_expr(on):  # noqa: SIM102 - compile-time guard
                if task < 3 * BLOCKS:
                    stamp(on, tls, tid, 14 + 3 * (task // BLOCKS))
            task = nxt
            ops = ops_n
        if task < total:
            k2b.stage_ug(c, task, ops, latent, cached)
            if const_expr(on):  # noqa: SIM102 - compile-time guard
                if task < 3 * BLOCKS:
                    stamp(on, tls, tid, 14 + 3 * (task // BLOCKS))
    else:
        while task < total:
            nxt = task + BLOCKS
            ops_n = k2b.ug_loads(c, fx.min(nxt, last))
            k2b.stage_ug(c, task, ops, latent)
            if const_expr(on):  # noqa: SIM102 - compile-time guard
                # (timeline builds) the CTA's first three ug tasks' ends: 14, 17, 20
                if task < 3 * BLOCKS:
                    stamp(on, tls, tid, 14 + 3 * (task // BLOCKS))
            task = nxt
            ops = ops_n
    tid, bid = rekey(c, key)
    stamp(on, tls, tid, 3)
    if const_expr(h_late):  # noqa: SIM102 - compile-time guard
        if bid < NA:
            hb = (bid + NA - h0) % NA
            for rr in range_constexpr((s + NA - 1) // NA):
                if hb + NA * rr < s:
                    k2b.stage_h(c, hb + NA * rr)
            stamp(on, tls, tid, 13)
    # Keep physical CTA ownership for SD, normalization and UP.
    down_bid = bid
    if const_expr(use_w2_swap(key)):
        down_bid = swap_w2_row(bid, total).select(bid ^ 224, bid)
    if down_bid < k2b.DOWN_TASKS:
        if const_expr(use_w2_pacing(key)):
            pace_w2(bid, down_bid, nt)
        if const_expr(key.opt & k2.OPT_DOWN_STREAM and s <= 8):
            dops = k2b.down_win_loads(c, down_bid, nt)
        else:
            dops = k2b.down_loads(c, down_bid, nt, fx.min(c["wave"], nt - 1))
        if const_expr(k2b.inter_lds(s) and not key.w2_group):
            k2b.load_inter(c)
        stamp(on, tls, tid, 15)
        if const_expr(key.opt & k2.OPT_DOWN_STREAM and s <= 8):
            k2b.stage_down_win(c, down_bid, nt, dops)
        else:
            k2b.stage_down(c, down_bid, nt, dops)
        stamp(on, tls, tid, 16)
    if const_expr(key.tail):
        pass
    elif const_expr(use_sd_pair(key)):
        if const_expr(key.up_front >= 2):
            k2b.us_remote(c, bid)
        else:
            k2b.sd_two_jobs(c, bid, a["w_sd"])
    elif const_expr(key.opt & k2.OPT_SDOWN_FIRST):
        k2b.run_sdown_first(c, bid, a["w_sd"])
        k2b.run_sdown_rest(c, bid, a["w_sd"])
    else:
        k2b.run_sdown_rest(c, bid, a["w_sd"])
        k2b.run_sdown(c, bid, a["w_sd"])
    stamp(on, tls, tid, 4)
    if (bid >= k2b.LN0) & (bid < k2b.LN0 + k2b.LN_TASKS):
        k2b.run_lnorm(c, bid)
    stamp(on, tls, tid, 5)
    if bid < k2b.UP_TASKS * k2b.up_splits(s):
        k2b.run_up(c, bid)
    stamp(on, tls, tid, 6)
    stamp(on, rtl, tid, 3)
    if const_expr(key.final_sync != 0):
        # DMA CTAs always drain here. Also drain on the one potential
        # overlap between this wave's send group and its next local read:
        # 56*rank + bid == 8*bid + 0. Cross-wave consumers use SENT.
        if drain_before_final(bid, c["rank"]):
            llvm.inline_asm(
                None, [], "s_waitcnt vmcnt(0)", "~{memory}", has_side_effects=True
            )
        # Preserve program order of system-scope peer operations.
        llvm.inline_asm(None, [], "", "~{memory}", has_side_effects=True)
    elif const_expr(key.kdr):
        rocdl.s_waitcnt(vmcnt=0)
    if const_expr(use_next_k1_pacing(key)):
        pace_next_k1(bid, c["more_layers"])


# The K1-only words of the first row alias DSA/M1b launch fields. The row's
# K2 words stay in their usual places. M1b at DCP1 uses dense partials.
_DSA_SLOTS = (
    "ares_nw",
    "ares_qk",
    "in_nw",
    "w_in",
    "w_fb",
    "conv_w",
    "conv_st",
    "a_log",
    "dt_bias",
    "on_w",
    "rstate",
    "st_idx",
    "num_acc",
    "cs_seq",
    "cs_dim",
    "cs_tok",
)


def entry_key(key):
    """The folded, BF16 W_UV, no-final-reduce DSA K2 of the entry row."""
    return k2.K2Build(
        tokens=8,
        nblocks=key.nblocks - key.bw,
        opt=key.opt,
        eps=key.m_eps,
        out_eps=key.m_out_eps,
        ln_eps=key.ln_eps,
        reduce=False,
        m1b_qlen=8,
        m1b_ranks=1,
        m1b_splits=16,
        dsa=2,
        dsa_p=16,
        dsa_fold=True,
        dsa_ib=3,
        dsa_pull=(key.join == 2),
        uv_bf16=True,
    )


def dsa_row(
    key,
    *,
    prefix,
    blocks,
    ares_nw,
    ares_qk,
    in_nw,
    m1b_in,
    dsa_in,
    layer,
    core=None,
    out=None,
    **weights,
):
    """Encode an entry K2 layer. core and out stay internal until its successor."""
    assert key.join in (1, 2) and key.tokens == key.qlen == 8
    assert m1b_in is not None and dsa_in is not None
    assert 128 <= layer < 256 and m1b_in["w_v_scale"] is None
    assert m1b_in["o"].dtype == torch.bfloat16 and blocks.size(1) >= key.nblocks
    dk = entry_key(key)
    wa = k2.m1b.host_args(1, **m1b_in)
    dsa_in = dict(dsa_in)
    inline = dsa_in.pop("inline_pair4", None)
    assert bool(key.inline_top) == (inline is not None)
    fields = [wa[i] for i in (0, 3, 8, 9, 10, 15)] + k2.dsa_args(dk, m1b_in, dsa_in)
    assert len(fields) == len(_DSA_SLOTS)
    v = {k: 0 for k in ROW_FIELDS}
    assert set(weights) == {
        "w_o",
        "w_gate",
        "bias",
        "w_ld",
        "w_sgu",
        "w_sd",
        "w13",
        "w13s",
        "w2",
        "w2s",
        "ln_w",
        "w_up",
    }
    v.update({name: value.data_ptr() for name, value in weights.items()})
    v.update(
        prefix=prefix.data_ptr(),
        blocks=blocks.data_ptr(),
        blk_sm=blocks.stride(0),
        blk_sr=blocks.stride(1),
        m_ares_nw=ares_nw.data_ptr(),
        m_ares_qk=ares_qk.data_ptr(),
        m_in_nw=in_nw.data_ptr(),
        slot=layer - 128,
        skip_k1=1,
    )
    if key.terminal:
        # The only joined entry with a materialized output. M1b still
        # delivers the internal core through the tagged CT region.
        assert layer == 220 and out is not None
        assert out.dtype == torch.bfloat16 and out.device == prefix.device
        assert out.shape == prefix.shape == (8, 7168) and out.is_contiguous()
        assert out.data_ptr() % 16 == 0 and out.data_ptr() != prefix.data_ptr()
        v["out"] = out.data_ptr()
    v.update(zip(_DSA_SLOTS, fields))
    row = [v[name] for name in ROW_FIELDS] + [0] * (ROW_WORDS - len(ROW_FIELDS))
    if inline is not None:
        scores, ends, scratch, local = inline
        device = dsa_in["q"].device
        assert key.join == 2 and device.type == "cuda"
        assert scores.device == ends.device == scratch.device == device
        assert scores.shape in ((1, 1048576), (1, 1049600))
        assert scores.dtype == torch.float32 and scores.is_contiguous()
        assert scores.data_ptr() % 16 == 0 and local and local % 4 == 0
        assert ends.dtype == torch.int32 and ends.shape == (1,)
        assert scratch.nbytes == 295168 and scratch.data_ptr() % 256 == 0
        assert scratch.dtype == torch.uint8 and scratch.is_contiguous()
        row[-4:] = [scores.data_ptr(), ends.data_ptr(), scratch.data_ptr(), local]
    return row


def can_start_exit(key):
    """Dense delta -> two packed KDA layers -> unshared DSA projection."""
    return (
        key.join == 0
        and key.handoff == key.reorder == key.dma_in == 1
        and key.tokens == key.qlen == 8
        and key.nblocks == 1
        and key.state_len == 10
        and key.packed_input
        and key.group_heads
        and key.route_wave
        and key.tab
        and key.omap
        and not (key.bw or key.share_off or key.inline_top or key.snapshot)
        and not (key.ent or key.timeline or key.cflag or key.dbg or key.tail)
        and bool(key.opt & k2.OPT_PRELOAD)
        and bool(key.opt & k2.OPT_WAITS)
        and bool(key.opt & k2.OPT_FIN_ONE)
    )


def use_exit_regs(key: RunBuild) -> bool:
    """Keep the private X and Q_C layout local to a scored, shared C1 exit."""
    return bool(
        key.exit_regs and key.exit_pre > 0 and key.share_off and use_sd_pair(key)
    )


def exit_build(key):
    return dsa_pre.DsaPreBuild(
        tokens=8,
        nblocks=key.nblocks,
        delta=True,
        idx=True,
        iw_scale=key.exit_pre,
        tiled=True,
        opt=253,
        score_ctas=BLOCKS,
        pair_iq=True,
    )


def exit_fields(env, row):
    return {
        name: ent32(env, row + i) if name in dsa_pre.EXIT_INTS else ent64(env, row + i)
        for i, name in enumerate(dsa_pre.EXIT_FIELDS)
    }


@traced
def dsa_exit(env, key, cp, row, share_off, native_x, ahead, final_join, write):
    """Finish the last K2 in the following DSA projection.

    Keep the KDA prefix ownership (same CTA, thread, source count and
    word) through the last prefix update. Non-AttnRes workers can issue
    the next projection immediately. Its scratch is disjoint from K2.
    """
    s, ns = key.tokens, key.nblocks + 1
    tid, bid = env["tid_end"], env["bid"]
    lay = dsa_pre.scratch_layout(key)
    fields = exit_fields(env, row)
    scratch = fields["scratch"]
    layer = fields["layer"]
    mb = Mailbox(
        env["tagbase"] + layer, env["health"], env["alarm"], region_ids(dsa_pre.REGIONS)
    )
    c = {
        "S": s,
        "NS": ns,
        "NB": key.nblocks,
        "tid": tid,
        "bid": bid,
        "lane": tid % 64,
        "wave": tid // 64,
        "delta": key.delta,
        "delta_lds": env["hand"],
        "eps": key.eps,
        "out_eps": key.out_eps,
        "q_eps": key.q_eps,
        "kv_eps": key.kv_eps,
        "k_eps": key.k_eps,
        "dump": key.dump,
        "idx": key.idx,
        "iw_scale": key.iw_scale,
        "score_ctas": key.score_ctas,
        "native_x": native_x,
        "pair_iq": key.pair_iq,
        # Same-grid consumers can run on a different XCD. The writer
        # must use device scope as well as draining before publication.
        "score_cm": dsa_pre.CM_DEV if key.score_ctas else 0,
        "tiled": key.tiled,
        "opt": key.opt,
        "ar_tok": 0,
        "ar_pre": bool(key.opt & dsa_pre.OPT_SLICE),
        "tk_own": True,
        "vals_all": dsa_pre.vals_all(s, ns),
        "put": mb.put,
        "put_bf": mb.put_bf,
        "put_words": mb.put_words,
        "poll": mb.poll,
        "red": env["red"],
        "vals": env["vals"],
        "xl": env["xl"],
        "ukq": env["ukq"],
        "ukp": env["ukp"],
        "xbuf": scratch + fx.Int64(lay["x"][0]),
        "qc": scratch + fx.Int64(lay["qc"][0]),
        "kvn": scratch + fx.Int64(lay["kvn"][0]),
        "args": fields,
    }
    for region in dsa_pre.REGIONS:
        c[region] = dsa_pre.sreg(scratch, lay[region][0], region)
    if const_expr(ahead):
        c["ar_write"] = write
        c["ahead"] = sreg(
            env["k1s"], AR_START + (2 * env["nlayers"] - 1) * AR_STRIDE, "part"
        )
    if const_expr(final_join):
        fields["delta"] = ent64(env, 2 * ROW_WORDS + 4)
        c["snapshot"] = bid < NA
        c["packed5"] = ent64(env, 2 * ROW_WORDS + 5)
    c["on"], c["tls"] = False, env["tls"]
    if bid < NA:
        if const_expr(ahead):
            ld = kda.ahead_loads(c, bid)
            reduce_keep(cp, bid, env["hand"], None)
            kda.ahead_finish(c, bid, ld)
            rearm_final(cp, bid)
        else:
            sld = k2a.slice_loads(c, bid)
            reduce_keep(cp, bid, env["hand"], None)
            k2a.stage_slice_pre(c, bid, sld)
            kda.stage_gates(c, bid)
            kda.stage_mix(c, bid)
            rearm_final(cp, bid)
    if const_expr(share_off):
        # Unique layer slot on each rank. The intervening K2 reductions
        # prevent next-step stores until all receivers finish this step.
        if const_expr(final_join):
            at = fx.Int64(share_off + len(dsa_pre.SHARE_LAYERS) * dsa_pre.SHARE_BYTES)
        else:
            at = fx.Int64(share_off) + fx.Int64((layer - 7) // 4) * dsa_pre.SHARE_BYTES
        z = env["z_end"]
        own = peer64(env, env["rank"], z) + at
        c["qa"] = preg(own, 0, "qa")
        c["ikr"] = preg(own, dsa_pre.SHARE_IKR, "ikr")
        c["qa_all"] = [preg(peer64(env, p, z) + at, 0, "qa") for p in range(TP_)]
        dsa_pre.shared_projections(c, env["rank"])
        dsa_pre.score_stage(
            c,
            fields["score_logits"],
            fields["score_table"],
            fields["score_end"],
            fields["score_last"],
            fields["score_row"],
            fields["score_pitch"],
        )
    else:
        dsa_pre.projections(
            c,
            key,
            fields["score_logits"],
            fields["score_table"],
            fields["score_end"],
            fields["score_last"],
            fields["score_row"],
            fields["score_pitch"],
        )


def ahead_field(env, seam, name):
    """K2 row 0, alternating K1/K2 rows 1..3, then DSA exit row 4."""
    row = (seam + 1) // 2
    m = _AT[_K2_NAMES.get(name, name)] // 8
    offset = (seam % 2 == 0).select(fx.Int32(m), fx.Int32(_AT[name] // 8))
    out = dsa_pre.EXIT_FIELDS.index("layer" if name == "slot" else name)
    off = (row == env["nlayers"]).select(fx.Int32(out), offset)
    return (ent32 if name in ROW_INTS else ent64)(env, row * ROW_WORDS + off)


@traced
def ahead_entry(env, key, bid, tid, appended=False):
    # One CTA per seam and token. K2 uses slot + 128, the exit its
    # actual DSA layer. Publish using the precise tag of the later poll.
    # With writing premix, entry covers seams 0 and 1 on the old bank.
    # For seams 2..7 the K1 helper can reuse immutable logits from entry.
    # Other premix shapes do all their work on the complete bank after K1.
    # With plain logits, that helper adds only the new block to those seams.
    seam = (bid - 56) // 8
    a = {
        name: ahead_field(env, seam, name)
        for name in ("blocks", "blk_sm", "blk_sr", "ares_nw", "ares_qk")
    }
    slot = ahead_field(env, seam, "slot") + (seam % 2 == 0).select(
        fx.Int32(128), fx.Int32(0)
    )
    mb = Mailbox(
        env["tagbase"] + slot, env["health"], env["alarm"], region_ids(REGIONS)
    )
    ahead = sreg(env["k1s"], AR_START + seam * AR_STRIDE, "part")
    n = (key.nblocks if key.write_premix else 1) if appended else key.nblocks - key.bw
    if const_expr(use_early_logits(key)):
        t, lane, wave = bid % 8, tid % 64, tid // 64
        # Release only logits until the corresponding basis really exists.
        # The final header at AR_START never aliases this interim mailbox.
        if seam < 7:
            ptr = env["k1s"] + fx.Int64(premix_base(key) + seam * premix.STRIDE)
            seed = sreg(ptr, premix.LOGIT_OFFSET, "part")
            if const_expr(appended):
                premix.prepare_append(
                    a,
                    env["red"],
                    ahead,
                    seed,
                    mb.poll,
                    mb.put_words,
                    t,
                    lane,
                    wave,
                    key.nblocks,
                    ptr,
                )
            else:
                if seam < 2:
                    premix.prepare(
                        a, env["red"], ahead, mb.put_words, t, lane, wave, n, ptr
                    )
                else:
                    kda.ahead_static(a, env["red"], seed, mb.put, t, lane, wave, n)
        else:
            # Ordinary two-pass exit. No output at this site is a basis header.
            kda.ahead_static(
                a,
                env["red"],
                ahead,
                mb.put,
                t,
                lane,
                wave,
                1 if appended else n,
                key.nblocks - 1 if appended else 0,
            )
    elif const_expr(premix_base(key) != 0):
        # The eighth seam feeds the scored DSA exit, which reads plain logits.
        if seam < 7:
            ptr = env["k1s"] + fx.Int64(premix_base(key) + seam * premix.STRIDE)
            premix.prepare(
                a,
                env["red"],
                ahead,
                mb.put_words,
                bid % 8,
                tid % 64,
                tid // 64,
                n,
                ptr,
                use_compact_inter(key),
                env["k1s"] + fx.Int64(key.premix_at + PREMIX_BYTES)
                if use_raw_moments(key)
                else None,
                seam,
                appended,
            )
        else:
            kda.ahead_static(
                a,
                env["red"],
                ahead,
                mb.put,
                bid % 8,
                tid % 64,
                tid // 64,
                n,
                0,
                appended,
            )
    else:
        origin = key.nblocks - 1 if appended else 0
        kda.ahead_static(
            a, env["red"], ahead, mb.put, bid % 8, tid % 64, tid // 64, n, origin
        )


@traced
def _terminal_fc(src, weight, partial, red, bid, tid):
    """Compute the same seven local projection parts as mx_context.kernels."""
    part = (bid < 56).select(fx.Int32(0), fx.Int32(3))
    end = (bid < 56).select(fx.Int32(3), fx.Int32(7))
    tile = bid % 56
    scales = weight + fc_layout.N * fc_layout.K
    while part < end:
        task = part * 56 + tile
        value = mx_context.product(src, weight, scales, tid, task)
        fx.ptr_store(value, red + tid * 4)
        gpu.barrier()
        if tid < 64:
            mx_context.store_parts(red, partial, task, tid)
        # Wave zero has read all eight partials before the next product
        # or DSA role can overwrite the same MainLds allocation.
        gpu.barrier()
        part = part + 1


@traced
def dsa_entry(env, key):
    """The top 128 CTAs produce split partials; 48 tasks merge into tagged CT."""
    dk = entry_key(key)
    attn = k2.dsa_build(dk)
    _, cta0 = k2.dsa.geometry(attn)
    assert cta0 == 128
    tid, bid = fx.thread_idx.x, fx.block_idx.x
    slot = ent32(env, _AT["slot"] // 8)
    mb = Mailbox(
        env["tagbase"] + (128 + slot), env["health"], env["alarm"], region_ids(REGIONS)
    )
    # In the ordinary path reuse 128 tagged pairs at PART. These are
    # unused until the next row consumes FINAL, which depends on the
    # full core and all ARDY producers. Their address is block-count
    # independent, including across a block-write seam.
    part, capacity = k1s_layout(key)["part"]
    assert capacity >= 128 * 8
    if const_expr(key.early_lse):
        assert attn.heads == 12 and attn.splits == 16 and attn.pull
        assert attn.groups == 1 and not attn.standalone and not attn.part_fp32
        assert k2.m1b_ctok(dk) == 2 and k2.m1b.CB == 8
        assert (WAVES, THREADS, BLOCKS) == (8, 512, 256)
        ardy = sreg(env["k1s"], EARLY_LSE_AT, "ardy")
    else:
        ardy = sreg(env["k1s"], part, "ardy")
    ct = sreg(env["k1s"], k1s_layout(key)["ct"][0], "ct")

    def p(i):
        return ent64(env, _AT[_DSA_SLOTS[i]] // 8)

    def n(i):
        return ent32(env, _AT[_DSA_SLOTS[i]] // 8)

    if const_expr(bool(key.inline_top)):
        # All DSA consumers receive the same next generation before
        # publication races ahead. Reuse the DSA arena only after the CTA
        # has finished reading its own candidates and output indices.
        sel_tag = fx.Int32(
            env["select"](
                ent64(env, ROW_WORDS - 4),
                ent64(env, ROW_WORDS - 3),
                ent64(env, ROW_WORDS - 2),
                ent64(env, ROW_WORDS - 1),
                p(8),
                fx.Int32(fx.ptrtoint(env["dlds"])),
            )
        )
        gpu.barrier()
    if const_expr(key.local_fc):  # noqa: SIM102 - compile-time guard
        # The selector has released MainLds. CTAs 128..255 own the
        # attention splits. Do three parts before merge or four before O.
        if (bid >= 0) & (bid < 112):
            _terminal_fc(
                ent64(env, ROW_WORDS),
                ent64(env, ROW_WORDS + 1),
                ent64(env, ROW_WORDS + 2),
                env["fc_red"],
                bid,
                tid,
            )
    if const_expr(key.ar_ahead):  # noqa: SIM102 - compile-time guard
        # No DSA merge or split task uses this range. The selector has
        # returned and its LDS is free. Resume the usual O schedule below.
        limit = 72 if key.write_premix and not use_early_logits(key) else 120
        if (bid >= 56) & (bid < limit):
            ahead_entry(env, key, bid, tid)
    if const_expr(key.final_join):  # noqa: SIM102
        if (bid >= 56) & (bid < 112):
            src = (bid - 56) // 14
            vec = (bid - 56) % 14 * THREADS + tid
            token = vec // (HIDDEN // 8)
            w = bo.buffer_load(
                rsrc(ent64(env, 2 * ROW_WORDS + src)), vec * 4, vec_width=4, dtype=T.i32
            )
            pos = vec + (4 * token + src) * (HIDDEN // 8)
            bo.buffer_store(w, rsrc(ent64(env, 2 * ROW_WORDS + 5)), pos * 4)
    if bid >= cta0:
        dargs = {
            "q": p(6),
            "pair_pv": use_paired_pv(key),
            "stride_q": k2.dsa.NH * k2.dsa.ENTRY,
            "stride_qh": k2.dsa.ENTRY,
            "kv": p(7),
            "idx": p(8),
            "iptr": p(9),
            "topk": p(8),
            "topk_st": k2.dsa.TOPK,
            "bt": p(12),
            "bt_st": n(13),
            "part_o": p(0),
            "part_lse": p(1),
            "c_log2": n(10),
            "idx_bytes": n(11),
            "bsr": n(14),
            "bsm": p(15),
        }
        if const_expr(bool(key.inline_top)):
            dargs["inline_tag"] = uniform(sel_tag)
        if const_expr(key.early_lse):
            dargs["early_lse"] = key.early_lse
            dargs["lse_put"] = mb.put
            dargs["lse_region"] = ardy
        k2.dsa_stage(
            {"put": mb.put, "ardy": ardy}, attn, bid - cta0, tid, env["dlds"], dargs
        )
    if bid < NA:
        m = {
            "S": 8,
            "Q": 8,
            "R": 1,
            "TC": k2.m1b_ctok(dk),
            "src": "dsa",
            "uv": "bf16",
            "splits": 16,
            "part_fp32": False,
            "bid": bid,
            "tid": tid,
            "wave": tid // 64,
            "lane": tid % 64,
            "ct": ct,
            "ct_panel": mx_schedule(key) == 8,
            "put_words": mb.put_words,
            "poll": mb.poll,
            "ardy": ardy,
            "lat": env["mlat"],
            "cw": env["mcw"],
            "args": {
                "o": p(0),
                "lse": p(1),
                "w_v": p(2),
                "wv_sh": n(3),
                "wv_sn": n(4),
                "gate": p(5),
            },
        }
        if const_expr(key.early_lse):
            m["early_lse"] = key.early_lse
            m["lse_region"] = ardy
        k2.m1b.combine_tasks(m, NA)


_BUILDS: dict = {}


def inline_digest() -> str:
    """Include the exact device code, outside mono's source tree, in the JIT key."""
    from vllm.models.kimi_k3.amd.compact_topk.build import inline_path

    bitcode = inline_path().read_bytes()
    if not bitcode.startswith(b"BC\xc0\xde"):
        raise ValueError("Kimi inline Pair4 expects LLVM bitcode")
    return hashlib.sha256(bitcode).hexdigest()


def _selector(digest):
    from flydsl.compiler.extern_link import BoundExternFunction

    from vllm.models.kimi_k3.amd.compact_topk.build import inline_path

    if inline_digest() != digest:
        raise ValueError("Kimi inline Pair4 bitcode changed during compilation")
    return BoundExternFunction(
        "k31_inline_pair4",
        ["uint64"] * 5 + ["uint32"],
        "uint32",
        bitcode_path=str(inline_path()),
    )


def build(key: RunBuild, *, dense_lookup: bool = False):
    if key.dense_mx and not dense_lookup:
        raise ValueError("Dense MX requires the lookup panel")
    if dense_lookup and replace(key, dense_mx=0) != dense_grid_key(_dense_entry()):
        raise ValueError("Dense lookup requires the checked three-layer grid")
    cache_key = (key, "dense_lookup") if dense_lookup else key
    if cache_key in _BUILDS:
        return _BUILDS[cache_key]
    s, L = key.tokens, key.qlen
    ns = key.nblocks + 1
    _, kk2 = k1_key(key), k2_key(key)
    assert 1 <= s <= k2.SENT_ROWS and s % L == 0 and L <= 16 and key.nblocks >= 1
    # the hand-off's reduce is the one-shot sentinel all-reduce
    assert k2.k2_sent(kk2) and (key.opt & k2.OPT_SENT_FINAL)
    assert s <= 8 or (key.opt & k2.OPT_FIN_ONE)
    assert key.late in (0, 1, 2)
    assert key.snapshot == 0 or (key.join and key.snapshot == 1)
    if key.exit_pre:
        assert key.exit_pre > 0 and (key.join == 2 or can_start_exit(key))
        assert key.reorder and key.nblocks <= 8 and not key.dbg
        assert len(dsa_pre.EXIT_FIELDS) <= ROW_WORDS
        assert dsa_pre.uk_tpad(s) <= 16 and kda.vals_all(s, ns, s * COLS * 4)
    if key.k2tile:
        assert use_exit_regs(key) and key.omap and not key.dense_first
        assert (TP_, WAVES, gemv.ROWS, gemv.KCH) == (8, 8, 16, 128)
        assert (HIDDEN, k2b.E, k2b.LAT, k2b.SI) == (7168, 896, 3584, 768)
        assert (k2b.R_PARTS, k2b.L_PARTS) == (4, 2)
    if key.local_fc:
        assert key.terminal and key.inline_top and use_terminal_k2(key)
        assert NA == 56 and WAVES == 8 and ROW_WORDS + 3 <= PEER0
        assert _AT["skip_k1"] // 8 >= 3 and THREADS * 4 <= WAVES * 8 * 128
        assert (fc_layout.PARTS, fc_layout.N, fc_layout.K) == (7, 896, 35840)
    if key.terminal:
        assert can_terminal(key)
        assert (BLOCKS, THREADS, TP_, HIDDEN) == (256, 512, 8, 7168)
    if key.final_join:
        assert use_exit_regs(key) and key.nblocks == 8 and not key.bw
        assert not (key.snapshot or key.dense_first or key.k2tile or key.ar_ahead)
        assert key.omap and ROW_WORDS >= 6
        assert len(dsa_pre.SHARE_LAYERS) == 22
        assert (BLOCKS, THREADS, NA, HIDDEN) == (256, 512, 56, 7168)
    if use_exit_regs(key):
        assert (HIDDEN, dsa_pre.QL, WAVES, gemv.KCH) == (7168, 1536, 8, 128)
        assert gemv.token_tiles(s, dsa_pre.XT) == gemv.token_tiles(s) == [(0, 8)]
        assert (dsa_pre.QB_SUB, dsa_pre.NORM_FIRST) == (12, 179)
        pre = exit_build(key)
        assert pre.idx and pre.tiled and pre.pair_iq and pre.score_ctas == BLOCKS
    if key.share_off:
        assert key.share_off == (k2.extra_peer_end() + 255) // 256 * 256 + 16384
        assert key.inline_top and key.exit_pre > 0 and key.join == 2
        assert (TP_, BLOCKS, THREADS) == (8, 256, 512)
        assert (dsa_pre.A_TASKS, dsa_pre.GEMV_TASKS, NA) == (132, 238, 56)
        assert (dsa_pre.QB0, dsa_pre.UK0, dsa_pre.SHARE_BYTES) == (64, 208, 71680)
    select = None
    if key.inline_top:
        assert key.join == 2 and (BLOCKS, THREADS) == (256, 512)
        assert len(ROW_FIELDS) + 4 <= ROW_WORDS
        select = _selector(key.inline_top)
    if key.join:
        assert key.join in (1, 2) and s == L == 8
        assert key.handoff and key.dma_in and key.tab and key.omap
        assert not key.cflag and not key.ent and not key.timeline
        assert key.opt & k2.OPT_PRELOAD and key.opt & k2.OPT_WAITS
        assert key.bw in (0, 1) and key.nblocks > key.bw
        k2.dsa.check(k2.dsa_build(entry_key(key)))
    if key.dma_in:
        # A skipped K1 cannot consume the first row's transfers. Delayed
        # in_proj and the CTA-wide X wait use a different schedule.
        assert key.dma_in == 1 and s == L == 8 and key.state_len == 10
        assert not (key.ent or key.late or key.xnap)
        assert (WAVES, kda.PER_WAVE, kda.KCH, kda.ROWS) == (8, 7, 128, 16)
        assert NA == WAVES * kda.PER_WAVE and HIDDEN == NA * kda.KCH
    if key.reorder:
        assert key.dma_in and key.kfast == 3 and not key.kda0
        assert (PROJ, kda.QKV, kda.FA_0, kda.BETA_0) == (1536, 4608, 6144, 6272)
        assert (kda.HD, VCH, kda.CONV_W) == (128, 16, 4)
        assert BLOCKS - NA == 200 and THREADS == 512
    if key.packed_input:
        assert can_pack_input(key)
        assert kda.GEMV_TASKS == 393 and HIDDEN == 7168
    if key.group_heads:
        assert key.reorder and key.std and not key.cflag
        assert (NH, NVCH, s, L) == (12, 8, 8, 8)
    assert not key.handoff or (
        s == L == 8
        and key.handoff == 1
        and key.opt & k2.OPT_FIN_ONE
        and not (key.ent or key.late or key.dbg or key.timeline)
    )
    # a block-write row: every source's slice in LDS (no block re-read behind
    # its store), the MLP seam on preloaded words (``back.stage_slice_pre``)
    assert not key.bw or (
        key.nblocks >= 2 and kda.vals_all(s, ns) and (key.opt & k2.OPT_PRELOAD)
    )
    lay1 = k1s_layout(key)
    lay2 = k2.scratch_layout(kk2)
    play = k2.peer_layout(s)
    half = k2.peer_bytes(s) // 2
    vextra = s * COLS * 4
    xrow = HIDDEN + kda.LDS_PAD

    few = k2b.few_rows(s)
    pad_lq = few and bool(key.opt & k2.OPT_LDS_PAD)
    pad_ip = k2b.inter_lds(s) and bool(key.opt & k2.OPT_LDS_PAD)
    nkof = k2b.max_u(s) * s if few else 1
    nslot = 1 if few else k2b.max_u(s) + 1
    npick = 1 if few else s * k2b.TOPK
    ntile = 1 if few else k2b.max_tiles(s)
    nq = s * k2b.TOPK if k2b.inter_lds(s) else 1
    ntl = MAX_LAYERS * TL_POINTS if key.timeline else 2

    # ---- K2's LDS (``layer.build``'s)
    @fx.struct
    class RouteLds:
        route: fx.Array[fx.Int32, s * 2 * k2b.TOPK, 16]
        eslot: fx.Array[fx.Int32, k2b.E, 16]
        expert: fx.Array[fx.Int32, k2b.max_u(s), 16]
        kof: fx.Array[fx.Int32, nkof, 16]
        first: fx.Array[fx.Int32, nslot, 16]
        tfirst: fx.Array[fx.Int32, nslot, 16]
        order: fx.Array[fx.Int32, npick, 16]
        tslot: fx.Array[fx.Int32, ntile, 16]
        scan: fx.Array[fx.Int32, WAVES, 16]

    @fx.struct
    class RedF:
        v: fx.Array[fx.Float32, WAVES * 64 * 4, 16]

    @fx.struct
    class RedI:
        v: fx.Array[fx.Int32, WAVES * 64 * 4, 16]

    @fx.union
    class RedLds:
        f: RedF
        i: RedI

    route_vote = use_route_vote(key)
    route_radix = use_route_radix(key)
    ug_issue = key.ug_issue if use_ug_issue(key) else 0
    ug_first_row = use_ug_first_row(key)
    if ug_first_row:
        assert (s, k2b.TOPK, k2b.E) == (8, 16, 896)
        assert k2b.few_rows(s) and k2b.UG_PLAN + k2b.max_u(s) <= k2b.E
    if ug_issue or ug_first_row:
        assert (BLOCKS, WAVES, k2b.max_u(s), k2b.UG_GROUPS) == (256, 8, 128, 12)
        assert (k2b.ROWS, k2b.RI, k2b.W13_K, k2b.W13_STEPS) == (16, 384, 3584, 28)
    if route_vote:
        assert (s, L, TP_, THREADS, WAVES) == (8, 8, 8, 512, 8)
        assert key.route_wave and (k2b.E, k2b.TOPK) == (896, 16)
        assert 4 * k2b.vote_payload(192) <= lds_bytes(RedLds)
    ar_coalesce = use_ar_coalesce(key)
    if key.ar_ahead:
        assert can_ar_ahead(key, write=bool(key.bw))
        assert (kda.GSL, kda.COLS, kda.HIDDEN, NA) == (7, 128, 7168, 56)
        assert (WAVES, THREADS, BLOCKS) == (8, 512, 256)
        assert not key.bw or (key.kda0 == 0 and NH * NVCH == 96 and key.dma_in)
        assert k1s_layout(key)["part"][0] == 0
        assert k1s_layout(key)["part"][1] >= AR_START + 8 * AR_STRIDE
    if use_sd_pair(key):
        # The eight LN workers finish before the paired SD worker range.
        assert s == L == 8 and key.dma_in and key.reorder
        assert (TP_, BLOCKS, THREADS, WAVES) == (8, 256, 512, 8)
        assert (k2b.LN0, k2b.LN_TASKS, k2b.up_splits(s)) == (56, 28, 1)
        assert (k2b.DOWN_TASKS, k2b.SD_TASKS, k2b.UP_TASKS) == (224, 448, 56)
        assert (k2b.ROWS, k2b.SI, gemv.LDS_PAD) == (16, 768, 8)
        assert 2 * s * (k2b.SI + gemv.LDS_PAD) <= DMA_BASE
    w2_fold = use_w2_fold(key)
    if w2_fold:
        assert (s, L, TP_, k2b.ROWS, k2b.TOPK) == (8, 8, 8, 16, 16)
        assert key.gate_norm and route_vote
    xl_words = k2.xl_words(s)
    if key.dma_in:
        xl_words = max(xl_words, (DMA_BASE + DMA_BYTES) // 4)

    @fx.struct
    class EarlyLds:
        xl: fx.Array[fx.Int32, xl_words, 16]
        av: fx.Array[fx.Float32, THREADS, 16]

    @fx.struct
    class AttnLds:
        vals: fx.Array[fx.Float32, attn_vals_words(key), 16]
        dl: fx.Array[fx.Float32, s * COLS, 16]

    @fx.struct
    class UgLds:
        latq: fx.Array[fx.Int32, s * (k2b.LAT // 8 + 4 * pad_lq), 16]
        latsc: fx.Array[fx.Int32, k2b.latsc_words(s) + s * pad_lq, 16]

    @fx.struct
    class DownLds:
        interq: fx.Array[fx.Int32, nq * (48 + 4 * pad_ip), 16]
        intsc: fx.Array[fx.Int32, nq * k2b.UG_GROUPS, 16]
        contrib: fx.Array[fx.Float32, s * k2b.TOPK * k2b.ROWS, 16]

    @fx.union
    class StageLds:
        early: EarlyLds
        attn: AttnLds
        ug: UgLds
        down: DownLds

    @fx.struct
    class K2Lds:
        route: RouteLds
        stage: StageLds

    # ---- K1's roles (``kda.build``'s)
    @fx.struct
    class K1AttnLds:
        vals: fx.Array[fx.Float32, kda.vals_words(s, ns), 16]

    @fx.struct
    class K1GemvLds:
        xl: fx.Array[fx.Int32, min(s, kda.XT) * xrow // 2, 16]

    @fx.struct
    class K1KdaLds:
        fa: fx.Array[fx.Float32, L * kda.HD, 16]
        qkl: fx.Array[fx.Float32, L * 2 * kda.HD, 16]
        decay: fx.Array[fx.Float32, L * kda.HD, 16]
        vloc: fx.Array[fx.Float32, L * VCH, 16]
        ol: fx.Array[fx.Float32, L * VCH, 16]
        beta: fx.Array[fx.Float32, 16, 16]

    dbytes = k2.dsa.lds_bytes(k2.dsa_build(entry_key(key))) if key.join else 1

    @fx.struct
    class DsaLds:
        raw: fx.Array[fx.Uint8, dbytes, 16]

    @fx.struct
    class M1bLds:
        lat: fx.Array[fx.Int32, k2.m1b.TT * k2.m1b.LROW, 16]
        cw: fx.Array[fx.Float32, k2.m1b.TT * (k2.m1b.WMAX + k2.m1b.KVL), 16]

    # a CTA is in one layer's K1 role or in its K2 at a time
    @fx.struct
    class UkLds:
        q: fx.Array[fx.Float32, 16 * dsa_pre.NOPE, 16]
        p: fx.Array[fx.Float32, WAVES * 8 * 128, 16]

    @fx.union
    class MainLds:
        uk: UkLds
        k2: K2Lds
        attn: K1AttnLds
        gemv: K1GemvLds
        kda: K1KdaLds
        dsa: DsaLds
        m1b: M1bLds

    # what outlives a role: the stamps, the reductions' scratch, the hand-off
    @fx.struct
    class Smem:
        tls: fx.Array[fx.Int64, ntl, 16]
        hand: fx.Array[fx.Float32, s * COLS, 16]
        ltab: fx.Array[fx.Int32, 2 * ENTRIES if key.tab else 2, 16]

    if key.dma_in:
        # StageLds aliases xl. From the end of the early K2 projections
        # until the next K1 GEMV, only UG, down, shared-down and latent-up
        # can write this region. The latter two use the low part of xl.
        # Only GEMV CTAs (bid >= NA) issue DMA. They never run K1 AttnRes
        # and finish reading these weights before entering any KDA task.
        assert max(lds_bytes(UgLds), lds_bytes(DownLds)) <= DMA_BASE
        if use_shared_w13_scales(key):
            offset = k2b.W13_SCALE_LDS * 4
            assert max(lds_bytes(UgLds), lds_bytes(DownLds)) <= offset
            assert offset + THREADS * 4 <= DMA_BASE
            assert (WAVES, THREADS, k2b.UG_GROUPS) == (8, 512, 12)
            assert (k2b.RI, k2b.W13_K, k2b.W13_STEPS) == (384, 3584, 28)
        assert 2 * s * (max(k2b.SI, k2b.LAT) + gemv.LDS_PAD) <= DMA_BASE
        assert DMA_BYTES == WAVES * 2 * 4 * 64 * 16
    predecode = bool(key.packed_input and key.route_wave and not key.tail)
    k1_stream = use_k1_stream(key)
    tag_tree = use_tag_tree(key)
    fold_suffix = "_pe2" if tag_tree else "_wf1"
    ug_epi, w2_five = use_ug_epi(key), use_w2_five(key)
    if ug_epi or w2_five:
        assert (s, WAVES, THREADS, k2b.TOPK, k2b.ROWS) == (8, 8, 512, 16, 16)
        assert k2.pack_down_enabled(s, key.opt) and k2b.few_rows(s)
        assert lds_bytes(RedF) >= 2048 * 4 and k2b.DOWN_SLOTS == 16
        fold_suffix = "_ew1" if ug_epi and w2_five else "_ep1" if ug_epi else "_ww3"
    if key.ug_scale:
        if not can_pack_w13(key):
            raise ValueError("W13 packed scales require the streamed C1 join")
        assert (k2b.RI, k2b.W13_STEPS, k2b.UG_GROUPS) == (384, 28, 12)
        fold_suffix = f"_ec{key.ug_scale}"
    if key.w2_scale:
        if not can_pack_w2(key):
            raise ValueError("W2 packed scales require the streamed C1 W13 join")
        assert (k2b.W2_STEPS, k2b.DOWN_TASKS, k2b.LAT) == (3, 224, 3584)
        fold_suffix = f"_wc{key.ug_scale}"
    if key.final_sync:
        if not can_overlap_final(key):
            raise ValueError("KDA final_sync requires a non-writing WC1 join")
        assert k2b.up_splits(s) == 1
        assert (s, L, WAVES, THREADS, BLOCKS, TP_) == (8, 8, 8, 512, 256, 8)
        assert (k2b.UP_TASKS, k2b.UP_N, k2b.ROWS, NA, COLS) == (56, 896, 16, 56, 128)
        assert gemv.token_tiles(s, gemv.tile_rows(k2b.LAT)) == [(0, 8)]
        fold_suffix = "_bs1"
    if mx_schedule(key):
        assert key.ug_issue == 2 and use_ug_first_row(key) and use_ug_epi(key)
        assert (k2b.W13_STEPS, k2b.UG_GROUPS, k2b.max_u(s)) == (28, 12, 128)
        assert gemv.token_tiles(s) == [(0, 8)]
        assert key.omap and k2.m1b.GROWS == k2a.OK
        assert (k2a.OK, k2.OTASKS, omap_of(96)) == (1536, 448, (96, 160, 3))
    if key.owner_final:
        if not can_owner_final(key):
            raise ValueError("KDA owner_final requires the regular eight-block MX join")
        # Seven UP waves stage one word per lane in the retired W2 panel.
        # RedLds holds the UP partials in a separate allocation.
        assert WAVES == TP_ == k2b.TP == 8 and THREADS == WAVES * 64
        assert xl_words >= (WAVES - 1) * 64
        assert DMA_BASE >= (WAVES - 1) * 64 * 4
    if key.early_lse and not can_early_lse(key):
        raise ValueError("early_lse requires a supported C1 join")
    if key.o_tile and not can_tile_o(key):
        raise ValueError("Tiled O requires a regular unshifted eight-row MX join")
    if key.up_front:
        if not (can_mx_up(key) or can_mx_write_up(key)):
            raise ValueError("MX latent up requires a paired eight-row MX projection")
        assert (s, L, THREADS, WAVES, NA, MAX_LAYERS) == (8, 8, 512, 8, 56, 8)
        assert (k2b.LAT, k2b.UP_TASKS, k2b.up_splits(s)) == (3584, 56, 1)
        assert premix.STRIDE == 4 * 65536
        if use_band_lnorm(key):
            assert (k2b.LN0, k2b.LN_TASKS, k2b.ROWS) == (56, 28, 16)
            assert lds_bytes(RedF) >= (k2b.BAND_RED + 7 * 32) * 4
            assert k2b.BAND_SUMS * 4 >= 32768 + 15 * 8
            assert (k2b.BAND_SUMS + 7 * 32) * 4 <= 40960
    prestate = use_prestate(key)
    if prestate:
        assert (s, L, NA, NH, NVCH, VCH, kda.HD) == (8, 8, 56, 12, 8, 16, 128)
        assert key.reorder and key.dma_in
        # MX input reads X in registers. The saved panel in MainLds
        # lies above K1KdaLds and below the following weight DMA.
        assert lds_bytes(K1KdaLds) <= kda.STATE_SLOTS * 4
        assert min(lds_bytes(K1GemvLds), DMA_BASE) >= kda.STATE_END * 4
    if key.dense_mx:
        assert lay2["xrow"][1] >= 7168 * 9 and lay1["x"][1] >= 7168 * 9
        assert lay1["xr1"][1] == lay1["xr2"][1] == 56 * 8 * 8
    if key.mx_gate:
        if not can_mx_gate(key):
            raise ValueError("K2 MXFP8 requires a tiled join and tagged router X")
        if key.bw:
            assert prestate and not mx_schedule(key)
            assert not use_ug_stream(key) and not use_moment_poll(key)
        assert (s, L, TP_, WAVES, THREADS, BLOCKS) == (8, 8, 8, 8, 512, 256)
        assert (k2b.ROWS, k2b.LAT, k2b.SI, k2b.L_PARTS, HIDDEN) == (
            16,
            3584,
            768,
            2,
            7168,
        )
        assert lay2["xrow"][1] >= 7168 * 9 and lay1["xr2"][1] == 56 * 8 * 8
    if key.mx_input:
        if not can_mx_input(key):
            raise ValueError("KDA MXFP8 input requires a compatible packed K1 join")
        assert (s, WAVES, kda.GEMV_TASKS, kda.PER_WAVE) == (8, 8, 393, 7)
    if key.write_premix:
        if not can_write_premix(key):
            raise ValueError("Writing premix requires the banded MX UP join")
        assert not use_raw_moments(key) and not use_compact_inter(key)
        assert lds_bytes(RedF) >= 1546 * 4
    if key.premix_at:
        if not can_premix(key):
            raise ValueError("AttnRes premix requires an eligible non-writing exit")
        assert lds_bytes(RedF) >= 1546 * 4
    if key.w2_group:
        # WC1 already requires the streamed packed down path, five slots,
        # 224 W2 tasks and twelve W13 tasks per expert.
        assert w2_five and use_early_union(key) and key.handoff == 1
        assert (BLOCKS, WAVES, TP_) == (256, 8, 8) and k2b.inter_lds(s)
    if key.route_grid:
        if not can_route_grid(key):
            raise ValueError("KDA route_grid requires a compatible WC1 join with RLOGP")
        assert (s, L, TP_, THREADS, WAVES) == (8, 8, 8, 512, 8)
        # Both the larger fallback and the delta fit below the K1 DMA
        # region. EarlyLds already determines the size of this union.
        assert lds_bytes(AttnLds) <= DMA_BASE <= lds_bytes(EarlyLds)
        assert (k2b.E, k2b.TOPK, k2b.R_PARTS) == (896, 16, 4)
        assert lds_bytes(RedF) >= (THREADS + WAVES) * 4
    if k1_stream:
        assert predecode and key.reorder and key.std and key.kda0 == 0
        assert (s, L, kda.PER_WAVE, WAVES, THREADS) == (8, 8, 7, 8, 512)
    if predecode:
        # The previous K2 releases MainLds at the down fold or shared
        # down barrier. K1 reads X directly into registers. Its staging
        # starts at MainLds byte zero, while DMA starts inside K2's xl,
        # after RouteLds. The GEMV reduction barrier ends both lifetimes.
        size = WAVES * 2 * 4 * 64 * 16
        assert size <= lds_bytes(K1GemvLds)
        assert size <= lds_bytes(RouteLds) + DMA_BASE
    if key.dense_first:
        assert can_start_exit(key) and key.exit_pre > 0 and key.pack_column == -1
        assert key.stream_states and key.gate_norm and key.pre == 1 and key.xpad == 15
        assert lds_bytes(K1AttnLds) >= THREADS * 16
        assert lds_bytes(RouteLds) >= THREADS * 16
        assert 2 * s * (dense.D + gemv.LDS_PAD) <= lds_bytes(RouteLds) + DMA_BASE
        assert k2.tag_layout()["xt"][1] >= dense.D * s * 4
        assert dense.K == HIDDEN and dense.D == 4224
    if key.gate_norm:
        assert s == L == 8 and key.reorder and THREADS == 512
        assert VCH == 16 and NVCH == WAVES == 8
    total_lds = lds_bytes(Smem) + lds_bytes(RedLds) + lds_bytes(MainLds)
    assert total_lds <= LDS_BYTES, total_lds
    if key.inline_top:
        # Keep room for the inlined AITER helper's static LDS.
        assert lds_bytes(MainLds) >= 108544 and total_lds + 4096 <= LDS_BYTES

    up_panel = key.write_up_at or key.premix_at + 7 * premix.STRIDE
    sources = kda._SOURCES + ("/dense_lookup" if dense_lookup else "")
    keyed = key_tuple(key, sources)
    name = (
        f"k3_mono_kda_run_s{s}_l{L}_nb{key.nblocks}_o{key.opt}_late{key.late}"
        f"_ip{key.inproj}_k{key.kda0}_cf{key.cflag}_tail{key.tail}_tab{key.tab}_nap{key.nap}"
        f"_xb{key.xb}n{key.xbn}_pre{key.pre}"
        # The tiled schedule fixes ohold=xnap=0. Keep long NB8 names short.
        + ("_op" if key.o_tile else f"_oh{key.ohold}_xn{key.xnap}")
        + f"_om{key.omap}_wv{key.wv}_kd{key.kdr}"
        + (
            "_eh2"
            if use_early_union(key)
            else f"_fr{ug_issue}"
            if ug_first_row
            else f"_ui{ug_issue}"
            if ug_issue
            else f"_ug{key.ugp}"
        )
        + f"_fw{key.fw}_nw{key.nwp}_sd{key.std}_gx{key.gx}"
        + (f"_kf{key.kfast}" if key.kfast else "")
        + ("_dma" if key.dma_in else "")
        + ("_reorder1" if key.reorder else "")
        + (f"_sel{key.inline_top[:10]}" if key.inline_top else "")
        + ("_gh1" if key.group_heads else "")
        + ("_bf13" if key.packed_input else "")
        + (f"_col{key.pack_column}d{COLUMN_OFFSET}" if key.pack_column >= 0 else "")
        + ("_dec5" if predecode else "")
        + ("_xpre1" if key.exit_pre else "")
        + ("_dshare1" if key.share_off else "")
        + (f"_join{key.join}" if key.join else "")
        + ("_sdp1" if use_sd_pair(key) else "")
        + ("_aux" if key.snapshot else "")
        + ("_bp" if use_w2_pacing(key) else "_bx" if use_batched_mx_x(key) else "")
        + ("_fo" if key.owner_final else "")
        + ("_oc" if key.owner_final and use_staggered_o(key) else "")
        + ("_os" if not key.owner_final and use_staggered_o(key) else "")
        + ("_dw" if use_w2_swap(key) else "")
        + (f"_en{key.ent}" if key.ent else "")
        + (
            ("_lP2" if use_early_logits(key) else "_mP2")
            if key.early_lse and key.bw
            else f"_P2j{key.premix_at // 256:x}"
            if key.early_lse
            else f"_wt2j{key.premix_at // 256:x}"
            if use_late_w13_tail(key)
            else f"_rs2j{key.premix_at // 256:x}"
            if use_raw_moments(key)
            else f"_ws2j{key.premix_at // 256:x}"
            if use_shared_w13_scales(key)
            else f"_r2j{key.premix_at // 256:x}"
            if use_compact_inter(key)
            else f"_i2j{key.premix_at // 256:x}"
            if use_inter_prefetch(key)
            else f"_u{key.up_front}j{key.premix_at // 256:x}"
            if key.up_front and not key.bw
            else "_lg2"
            if use_early_logits(key)
            else "_mp2"
            if key.write_premix
            else "_wu2"
            if key.write_up_at
            else "_zw2"
            if key.bw and key.mx_gate
            else f"_j{key.premix_at // 256:x}"
            if mx_schedule(key)
            else f"_v{key.premix_at // 256:x}"
            if prestate
            else f"_m{key.premix_at // 256:x}"
            if key.mx_gate
            else "_wx9"
            if key.mx_input and key.bw
            else f"_f{key.premix_at // 256:x}"
            if key.mx_input
            else f"_p{key.premix_at // 256:x}"
            if key.premix_at
            else "_pv2"
            if use_paired_pv(key)
            else "_mw5"
            if use_latent_poll(key)
            else "_mw1"
            if use_moment_poll(key)
            else "_us2"
            if use_ug_stream(key)
            else "_wg1"
            if key.w2_group
            else f"_hf{key.handoff}"
            if key.handoff
            else ""
        )
        + (f"_ln{lean_of(key)}" if lean_of(key) else "")
        + (f"_db{dbt_of(key)}" if dbt_of(key) else "")
        + (f"_xp{key.xpad}" if key.xpad else "")
        + (f"_wt{waits_of(key)}" if waits_of(key) else "")
        + (
            f"_qv{_grid_mode(key)}"
            if key.route_grid
            else "_rx1"
            if route_radix
            else "_rv1"
            if route_vote
            else "_rw1"
            if key.route_wave
            else ""
        )
        + ("_dx1" if use_exit_regs(key) else "")
        + (
            "_ks3"
            if use_k1_perm(key)
            else "_ks2"
            if k1_stream
            else "_ac2"
            if ar_coalesce
            else "_ar2"
            if key.ar_ahead
            else ""
        )
        + (f"_k2t{key.k2tile}" if key.k2tile else "")
        + ("_final1" if key.final_join else "")
        + ("_term1" if key.terminal else "")
        + ("_ctx1" if key.local_fc else "")
        + (fold_suffix if w2_fold else "_gn1" if key.gate_norm else "")
        + (
            "_dense0lut"
            if dense_lookup
            else "_dense0compact"
            if key.dense_first
            else ""
        )
        + (f"_mq{key.dense_mx}" if key.dense_mx else "")
        + ("_ns" if key.stream_states else "")
        + (
            "_tile"
            if key.tiled
            else "_lb"
            if use_band_lnorm(key)
            else ("_lr" if key.lat_pair == 2 else "_lp")
            if use_lat_pair(key)
            else "_ln"
            if key.lines
            else ""
        )
        + ("_t" if key.timeline else "")
        + ("_dbg" if key.dbg else "")
        + ("_bw" if key.bw else "")
    )

    if key.o_tile and len(name) > 249:
        raise ValueError("Tiled O kernel symbol too long")

    @traced
    def layer_iter(env, li):
        """Layer ``li`` of the run on this CTA."""
        r0 = li * ROW_WORDS
        # the row's opaque zero (``ROW_INTS``): nothing below is loop-invariant
        z64 = ent64(env, r0 + _AT["zero"] // 8)
        z = fx.Int32(z64)

        def indices(zz):
            """(tid, bid, lane, wave) behind the opaque zero ``zz``."""
            t = (env["w64"] + lane_iota(zz)) & (THREADS - 1)
            b = (env["bid"] + zz) & (BLOCKS - 1)
            if const_expr(key.wv):
                return (
                    t,
                    b,
                    lane_iota(zz) & 63,
                    (env["w64"] // 64 + zz) & (THREADS // 64 - 1),
                )
            return t, b, t % 64, t // 64

        def fresh():
            return indices(ent32(env, r0 + _AT["zero"] // 8))

        tid, bid, lane, wave = indices(z)
        scratch, k1s = env["scratch"] + z64, env["k1s"] + z64
        rank = env["rank"] + z
        tagbase, health, alarm = env["tagbase"], env["health"] + z64, env["alarm"] + z64
        slot = ent32(env, r0 + _AT["slot"] // 8)
        # the layer before (its FINAL regions): row li - 1 (li > 0)
        p0 = fx.max(li - 1, 0) * ROW_WORDS
        pslot = ent32(env, p0 + _AT["slot"] // 8)
        if const_expr(key.handoff):
            pslot = (li == 0).select(slot - 1, pslot)
        on = key.timeline
        tl0 = env["tls"] + li * TL_POINTS
        # (a wait record's constant words too: + the opaque zero)
        ids = {n: fx.Int32(i) + z for n, i in region_ids(REGIONS).items()}
        mb1 = Mailbox(tagbase + slot, health, alarm, ids, tag_tree=tag_tree)
        mb2 = Mailbox(tagbase + (128 + slot), health, alarm, ids, tag_tree=tag_tree)
        mbp = Mailbox(tagbase + (128 + pslot), health, alarm, ids)
        # ---- K1's context (``kda.build``)
        c1 = {
            "S": s,
            "L": L,
            "NS": ns,
            "NB": key.nblocks,
            "SL": key.state_len,
            "tid": tid,
            "bid": bid,
            "lane": lane,
            "wave": wave,
            "delta": True,
            "delta_lds": env["hand"],
            "snapshot": (li == 1) if key.snapshot else None,
            "eps": key.eps,
            "out_eps": key.out_eps,
            "onorm_eps": key.onorm_eps,
            "lb": key.lower_bound,
            "kda0": key.kda0,
            "write_idx": -1,
            # the row is a block-write layer (0 / 1; ``RunBuild.bw``)
            "bw": ent32(env, r0 + _AT["bw"] // 8) if key.bw else None,
            "st_cm": (CM_NT | CM_DEV) if key.stream_states else 0,
            "ring": False,
            "vals_all": kda.vals_all(s, ns),
            "lines": key.lines and not key.tiled,
            "tiled": key.tiled,
            "put": mb1.put,
            "poll": mb1.poll,
            "mb": mb1,
            "red": env["red"],
            "vals": env["k1_vals"],
            "xl": env["k1_xl"],
            "fa": env["fa"],
            "qkl": env["qkl"],
            "decay": env["decay"],
            "vloc": env["vloc"],
            "ol": env["ol"],
            "beta": env["beta"],
            "xbuf": k1s + fx.Int64(lay1["x"][0]),
            "args": RowArgs(env, r0),
            "on": on,
            "tls": tl0,
            "rtl": tl0 + TL_RUN,
            "dbg": key.dbg,
            "xb": key.xb,
            "xbn": key.xbn,
            "pre": key.pre,
            "nwp": key.nwp,
            "native_x": bool(key.dma_in),
            "dense_row": slot if key.dense_first else None,
            "reorder": key.reorder,
            "group_heads": key.group_heads,
            "packed_input": key.packed_input,
            "mx_in": key.mx_input or bool(key.dense_mx),
            "prestate": prestate,
            "gate_norm": key.gate_norm,
            "pack_column": key.pack_column,
            "predecode": predecode,
            "k1_stream": k1_stream,
            "k1_perm": use_k1_perm(key),
            "dma": env["xl"] + DMA_BASE // 4 if key.dma_in else None,
            "st_defer": bool(key.std),
            "kfast": key.kfast if L == 8 and key.state_len == 10 else 0,
        }
        for region in kda.REGIONS + ("hrdy",):
            c1[region] = sreg(k1s, lay1[region][0], region)
        if key.ar_ahead:
            c1["rotate"] = use_lat_pair(key) and key.lat_pair == 2
            c1["ar_write"] = key.bw
            c1["ar_coalesce"] = ar_coalesce
            if premix_base(key):
                c1["basis"] = k1s + fx.Int64(
                    premix_base(key) + fx.max(2 * li - 1, 0) * premix.STRIDE
                )
                c1["cross"] = sreg(c1["basis"], premix.ROW_BYTES, "part")
                if use_raw_moments(key):
                    c1["moments"] = k1s + fx.Int64(
                        key.premix_at
                        + PREMIX_BYTES
                        + fx.max(2 * li - 1, 0) * premix.MOMENT_BYTES
                    )
            c1["moment_poll"] = use_moment_poll(key)
            c1["put_words"] = mb1.put_words
            c1["ahead"] = sreg(
                k1s, AR_START + fx.max(2 * li - 1, 0) * AR_STRIDE, "part"
            )
        if key.xpad & 1:
            c1["xrdy"] = sreg(k1s, lay1["xr1"][0], "xr1")
            c1["xpad"] = 8
        if key.xpad & 4:
            c1["wgt"] = sreg(k1s, lay1["wg1"][0], "wg1")
            c1["wst"] = wgt_stride(key)
        c1["waits"] = bool(waits_of(key) & 2)
        if const_expr(key.dma_in and not key.join and not dense_lookup):  # noqa: SIM102
            # Use the actual table row even on a previous-FINAL handoff.
            if li == 0:
                dma_prime(c1, key, c1["args"]["w_in"], c1["dma"])
        par = env["par"]
        # the core hand-off (K1's KDA tasks -> K2's o_proj): the run's scratch
        ch = {
            "put": mb2.put,
            "put_words": mb2.put_words,
            "ct_panel": mx_schedule(key) == 8,
        }
        for region in ("ct", "cf"):
            ch[region] = sreg(k1s, lay1[region][0], region)
        # the layer before: its FINAL sentinel region and its mailbox
        cp = {
            "S": s,
            "tid": tid,
            "mb": mbp,
            "owner_final": key.owner_final,
            "final_sync": key.final_sync,
            "finals_own": shift(
                preg(
                    peer64(env, rank, z),
                    k2.sent_offset() + k2.sent_layout()["finals"][0],
                    "finals",
                ),
                fx.Int64((128 + pslot) % 2) * k2.sent_half_bytes(),
            ),
            "out_dbg": ent64(env, p0 + _AT["out"] // 8) if key.dbg else None,
            # the layer before's LN flags (``late`` 1)
            "lnrdy": sreg(scratch, lay2["lnrdy"][0], "lnrdy"),
        }

        # ---- K2's context (``layer.build``), built behind K1: a CTA's K2
        # addresses are not held (in SGPRs, or spilled) across its K1 work
        def k2_ctx(mb, lslot, args, tls):
            # every rank's peer buffer base, once a layer
            bases = [peer64(env, p, z) for p in range(TP_)]
            own = peer64(env, rank, z)
            peer = {}
            for region in ("rlog", "lat", "latq4", "latr", "final", "ar"):
                off = play[region][0]
                peer[region] = [
                    shift(preg(b, off, region), fx.Int64(par) * half) for b in bases
                ]
                peer[region + "_own"] = shift(
                    preg(own, off, region), fx.Int64(par) * half
                )
            rt = env["rt"]
            tid2, bid2, lane2, wave2 = fresh() if key.fw else (tid, bid, lane, wave)
            c = {
                "S": s,
                "NS": ns,
                "NB": key.nblocks,
                "tid": tid2,
                "bid": bid2,
                "lane": lane2,
                "wave": wave2,
                "fresh": fresh,
                "rank": rank,
                "delta": True,
                "reset": False,
                "reset_rt": ent32(env, r0 + _AT["bw"] // 8) if key.bw else None,
                "vals_all": kda.vals_all(s, ns, vextra),
                "eps": key.m_eps,
                "out_eps": key.m_out_eps,
                "ln_eps": key.ln_eps,
                "put": mb.put,
                "put_bf": mb.put_bf,
                "put_words": mb.put_words,
                "poll": mb.poll,
                "red": env["red"],
                "redi": env["redi"],
                "peer": peer,
                "ar_peer": peer["ar"],
                "ar_own": peer["ar_own"],
                "xl": env["xl"],
                "vals": env["vals"],
                "delta_lds": env["dl"],
                "latq": env["latq"],
                "latsc": env["latsc"],
                "av": env["av"],
                "interq": env["interq"],
                "intsc": env["intsc"],
                "contrib": env["contrib"],
                "scan": env["scan"],
                "rt": rt,
                "xbuf": scratch + fx.Int64(lay2["xrow"][0]),
                "xflags": NA,
                "tl_on": on,
                "tls": tls,
                "rtl": tl0 + TL_RUN,
                "ln": scratch + fx.Int64(lay2["ln"][0]),
                "shp": scratch + fx.Int64(lay2["shp"][0]),
                "m1b": False,
                "args": args,
                "ntask": (s // L) * NH * NVCH,
                "cflag": key.cflag,
                "nap": key.nap,
                "ohold": key.ohold,
                "omap": key.omap,
                "more_layers": (li + 1 < env["nlayers"]) if key.dma_in else None,
                "next_w_in": lambda: ent64(env, r0 + ROW_WORDS + _AT["w_in"] // 8),
                "loads_first": bool(key.xb and key.gx),
                "ug_ptr": key.ugp,
            }
            c["ug_wave"] = bool(key.opt & k2.OPT_UG_WAVE) and s <= 8
            c["w2_fold"] = w2_fold
            c["ug_scale"] = key.ug_scale
            c["w2_scale"] = key.w2_scale
            c["w2_group"] = key.w2_group
            c["route_mantissa"] = key.route_mantissa
            c["route_tilt"] = _grid_tilt(key)
            if const_expr(use_compact_inter(key)):
                c["compact_inter"] = True
                c["inter_data"] = k1s + fx.Int64(
                    key.premix_at + (2 * li) * premix.STRIDE + premix.INTER_OFFSET
                )
            c["inter_prefetch"] = use_inter_prefetch(key)
            c["ug_interleave"] = mx_schedule(key) == 4
            c["o_tile"] = key.o_tile
            c["ct_panel"] = mx_schedule(key) == 8
            c["staggered_o"] = use_staggered_o(key)
            c["moment_poll"] = use_moment_poll(key)
            c["latent_poll"] = use_latent_poll(key)
            c["final_sync"] = key.final_sync
            c["ug_epi"] = ug_epi
            c["w2_window"] = 5 if w2_five else k2b.DOWN_WIN
            c["pack_down"] = k2.pack_down_enabled(s, key.opt)
            # Only the two nonzero rows call k2_body / early_loads.
            c["k2tile"] = 2 if key.dense_mx >= 2 else key.k2tile
            c["mx_gate"] = key.mx_gate or key.dense_mx >= 2
            c["batch_mx_x"] = use_batched_mx_x(key)
            if key.up_front:
                c["up_front"] = key.up_front
                # Four 64 KiB panels in premix slot 7, one per layer.
                # Bytes 0..32255 hold latent FP8 data and scales, followed
                # by tags at 32768, optional FP32 subtotals at 33024
                # and shared activations at 40960..47871.
                c["band_lnorm"] = use_band_lnorm(key)
                c["uf_panel"] = k1s + fx.Int64(up_panel + li * 65536)
                c["uf_ready"] = sreg(c["uf_panel"], 32768, "lnrdy")
            c["route_wave"] = key.route_wave
            c["route_vote"] = route_vote
            c["route_radix"] = route_radix
            c["ug_issue"] = ug_issue
            c["ug_first_row"] = ug_first_row
            c["owner_final"] = key.owner_final
            c["shared_w13_scales"] = use_shared_w13_scales(key)
            c["late_w13_tail"] = use_late_w13_tail(key)
            c["route_bound"] = bool(key.opt & k2.OPT_ROUTE_BOUND) and s <= 8
            c["tag_x"] = bool(key.opt & k2.OPT_TAG_X)
            c["batch"] = bool(key.opt & k2.OPT_BATCH)
            c["pad_lq"] = pad_lq
            c["pad_ip"] = pad_ip
            c["inter_light"] = 1 if lean_of(key) & 16 else 0
            c["lean"] = lean_of(key) & 7
            c["waits"] = bool(waits_of(key) & 1)
            c["down_batch"] = dbt_of(key) or (
                2 if key.opt & k2.OPT_DOWN2 else k2b.DOWN_BATCH
            )
            c["sgu_regs"] = bool(key.opt & k2.OPT_SGU_REGS)
            c["sd_nodrain"] = bool(key.opt & OPT_SD_NODRAIN)
            c["fin_one"] = bool(key.opt & k2.OPT_FIN_ONE) and s <= k2.SENT_ROWS
            c["front_only"] = False
            # On a short grid join the standalone K2 key sees only the
            # original AttnRes allocation. The joined view holds every part.
            rlogp = bool(key.route_grid) or k2.k2_rlogp(kk2)
            c["rlog_parts"] = rlogp
            if rlogp:
                roff = k2.rlogp_offset()
                rhalf = fx.Int64(par) * k2.rlogp_half_bytes()
                c["rlogp"] = [shift(preg(b, roff, "rlogp"), rhalf) for b in bases]
                c["rlogp_own"] = shift(preg(own, roff, "rlogp"), rhalf)
            if key.opt & k2.OPT_TAG_X:
                c["xt"] = sreg(scratch, k2.tag_layout()["xt"][0], "xt")
            # this layer parity's sentinel regions
            lpar = fx.Int64(lslot % 2) * k2.sent_half_bytes()
            sl = k2.sent_layout()
            c["sent_ar"] = bool(key.opt & k2.OPT_SENT)
            c["sent_latr"] = bool(key.opt & k2.OPT_SENT_LATR)
            c["latr4"] = k2.latr4_enabled(s, key.opt)
            c["lat_pair"] = use_lat_pair(key)
            c["rotate"] = use_lat_pair(key) and key.lat_pair == 2
            c["sent_final"] = bool(key.opt & k2.OPT_SENT_FINAL)
            c["mb"] = mb
            for region in ("ars", "latrs", "finals"):
                off = k2.sent_offset() + sl[region][0]
                c[region + "_peer"] = [shift(preg(b, off, region), lpar) for b in bases]
                c[region + "_own"] = shift(preg(own, off, region), lpar)
            for region in (
                "part",
                "wgt",
                "msq",
                "xrdy",
                "sgu",
                "h",
                "rpart",
                "lpart",
                "route",
                "inter",
                "isc",
                "lnrdy",
                "shrdy",
            ):
                c[region] = sreg(scratch, lay2[region][0], region)
            if key.ar_ahead:
                c["ar_write"] = key.bw
                c["ar_coalesce"] = ar_coalesce
                if premix_base(key):
                    c["basis"] = k1s + fx.Int64(
                        premix_base(key) + (2 * li) * premix.STRIDE
                    )
                    c["cross"] = sreg(c["basis"], premix.ROW_BYTES, "part")
                    if use_raw_moments(key):
                        c["moments"] = k1s + fx.Int64(
                            key.premix_at
                            + PREMIX_BYTES
                            + (2 * li) * premix.MOMENT_BYTES
                        )
                c["ahead"] = sreg(k1s, AR_START + 2 * li * AR_STRIDE, "part")
            if key.xpad & 2:
                c["xrdy"] = sreg(k1s, lay1["xr2"][0], "xr2")
                c["xpad"] = 8
            if key.xpad & 8:
                c["wgt"] = sreg(k1s, lay1["wg2"][0], "wg2")
                c["wst"] = wgt_stride(key)
            c.update(ch)
            if key.join and key.bw:
                # DSA immediately before a block-write KDA sees one fewer
                # source. Keep identical owner threads without writing a block.
                c["bw"] = (li == 0).select(fx.Int32(1), fx.Int32(0))
                c["skip_block"] = True
            return c

        if const_expr(key.terminal):
            # dsa_entry produced CT for this single row.
            pass
        elif const_expr(key.join):
            if li > 0:
                k1_body(c1, ch, cp, key, li)
        elif const_expr(key.dense_first):
            # Only the 0,1,2 prefix is admitted. Keep addresses of the first
            # row opaque to the optimizer to avoid loop-invariant spilling.
            k1_body(c1, ch, cp, key, slot, dense_lookup)
        elif const_expr(key.ent):
            if ent32(env, r0 + _AT["skip_k1"] // 8) == 0:
                k1_body(c1, ch, cp, key, li)
        elif const_expr(key.handoff):
            # Keep K1. Its li > 0 path consumes the previous FINAL directly,
            # including row zero when its delta pointer is null.
            pending = ent64(env, r0 + _AT["delta"] // 8) == fx.Int64(0)
            k1_body(c1, ch, cp, key, li + pending.select(fx.Int32(1), fx.Int32(0)))
        else:
            k1_body(c1, ch, cp, key, li)

        if const_expr(key.ar_ahead and key.bw):  # noqa: SIM102
            # CTAs 96..143 have polled all 56 XRDY flags in native_input
            # and synchronized all waves. Both mix paths publish XRDY after
            # a vmcnt(0) and CTA barrier covering the CM_DEV block stores.
            # The 96 recurrence CTAs are independent of this scratch.
            if (li == 1) & (bid >= 96) & (bid < 144):
                ahead_entry(env, key, bid - 24, tid, True)

        def body():
            return k2_ctx(mb2, 128 + slot, RowArgs(env, r0, _K2_NAMES), tl0 + TL_K2)

        if const_expr(key.dense_first):
            if slot == 0:
                dense_k2(body(), key, env, scratch)
            else:
                k2_body(body(), key)
        else:
            k2_body(body(), key)

    @traced
    def last_reduce(env, n):
        """The run's last layer: the standalone K2's final reduce -> ``out``."""
        tid, bid = env["tid_end"], env["bid"]
        r0 = (n - 1) * ROW_WORDS
        slot = ent32(env, r0 + _AT["slot"] // 8)
        own = peer64(env, env["rank"], env["z_end"])
        mb = Mailbox(
            env["tagbase"] + (128 + slot),
            env["health"],
            env["alarm"],
            region_ids(REGIONS),
        )
        lpar = fx.Int64((128 + slot) % 2) * k2.sent_half_bytes()
        off = k2.sent_offset() + k2.sent_layout()["finals"][0]
        c = {
            "S": s,
            "tid": tid,
            "rank": env["rank"],
            "mb": mb,
            "poll": mb.poll,
            "sent_final": True,
            "final_sync": key.final_sync,
            "owner_final": key.owner_final,
            "fin_one": True,
            "finals_own": shift(preg(own, off, "finals"), lpar),
            "args": RowArgs(env, r0, _K2_NAMES),
            "tl_on": key.timeline,
            "tls": env["tls"] + (n - 1) * TL_POINTS + TL_K2,
        }
        if const_expr(key.exit_pre):
            dsa_exit(
                env,
                exit_build(key),
                c,
                n * ROW_WORDS,
                key.share_off,
                use_exit_regs(key),
                key.ar_ahead,
                key.final_join,
                key.bw,
            )
        else:
            if (bid >= k2b.RED0) & (bid < k2b.RED0 + k2b.RED_TASKS):
                k2b.stage_reduce(c, bid - k2b.RED0)
        stamp(key.timeline, c["tls"], tid, 7)

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def run(
        table: Int64,
        nlayers: Int32,
        scratch: Int64,
        k1s: Int64,
        peers: Int64,
        rank: Int32,
        epoch: Int64,
        health: Int64,
        alarm: Int64,
        tl: Int64,
    ):
        _ = keyed
        tid = fx.thread_idx.x
        bid = fx.block_idx.x
        alloc = fx.SharedAllocator()
        lds = alloc.allocate(Smem).peek()
        rd = alloc.allocate(RedLds)
        main = alloc.allocate(MainLds)
        mk2 = main.k2
        rl = mk2.route.peek()
        st = mk2.stage
        el, al, ul, dl = st.early.peek(), st.attn.peek(), st.ug.peek(), st.down.peek()
        a1, g1, kl = main.attn.peek(), main.gemv.peek(), main.kda.peek()
        ep = uniform(ld_i32(epoch, 0))
        tls = lds.tls.ptr
        ltab = None
        if const_expr(key.tab):
            # the table's rows and the peer bases -> LDS, a thread an entry
            ltab = lds.ltab.ptr
            assert ENTRIES <= THREADS
            if tid < ENTRIES:
                wt = fx.Vector(
                    bo.buffer_load(
                        rsrc(table),
                        fx.min(tid, PEER0 - 1) * 2,
                        vec_width=2,
                        dtype=T.i32,
                    )
                )
                wp = fx.Vector(
                    bo.buffer_load(
                        rsrc(peers),
                        fx.max(tid - PEER0, 0) * 2,
                        vec_width=2,
                        dtype=T.i32,
                    )
                )
                isp = tid >= PEER0
                fx.ptr_store(isp.select(wp[0], wt[0]), ltab + 2 * tid)
                fx.ptr_store(isp.select(wp[1], wt[1]), ltab + (2 * tid + 1))
            gpu.barrier()
        env = {
            # this wave's first thread: a layer's thread index is ``lane_iota``
            "w64": uniform(tid),
            "bid": bid,
            "table": table,
            "nlayers": nlayers,
            "ltab": ltab,
            "scratch": scratch,
            "k1s": k1s,
            "rank": rank,
            "health": health,
            "alarm": alarm,
            # a launch's tag is tagbase + its slot + 1 (``kda.step_tag``)
            "tagbase": (ep % (1 << 22)) * kda.TAG_SLOTS,
            "par": ep % 2,
            "peers": peers,
            "tls": tls,
            "hand": lds.hand.ptr,
            "red": rd.f.peek().v.ptr,
            "redi": rd.i.peek().v.ptr,
            "xl": el.xl.ptr,
            "av": el.av.ptr,
            "vals": al.vals.ptr,
            "dl": al.dl.ptr,
            "latq": ul.latq.ptr,
            "latsc": ul.latsc.ptr,
            "interq": dl.interq.ptr,
            "intsc": dl.intsc.ptr,
            "contrib": dl.contrib.ptr,
            "scan": rl.scan.ptr,
            "rt": {
                "route": rl.route.ptr,
                "eslot": rl.eslot.ptr,
                "expert": rl.expert.ptr,
                "kof": rl.kof.ptr,
                "first": rl.first.ptr,
                "tfirst": rl.tfirst.ptr,
                "order": rl.order.ptr,
                "tslot": rl.tslot.ptr,
            },
            "k1_vals": a1.vals.ptr,
            "k1_xl": g1.xl.ptr,
            "fa": kl.fa.ptr,
            "qkl": kl.qkl.ptr,
            "decay": kl.decay.ptr,
            "vloc": kl.vloc.ptr,
            "ol": kl.ol.ptr,
            "beta": kl.beta.ptr,
        }
        if const_expr(key.timeline):
            for i in range_constexpr((ntl + THREADS - 1) // THREADS):
                if tid + THREADS * i < ntl:
                    fx.ptr_store(fx.Int64(0), tls + (tid + THREADS * i))
            gpu.barrier()
            if tid == 0:
                fx.ptr_store(memrealtime(), tls + (TL_RUN + 9))
        if const_expr(key.join):
            if const_expr(key.local_fc):
                env["fc_red"] = main.uk.peek().p.ptr
            env["dlds"] = main.dsa.peek().raw.ptr
            env["mlat"] = main.m1b.peek().lat.ptr
            env["mcw"] = main.m1b.peek().cw.ptr
            if const_expr(bool(key.inline_top)):
                env["select"] = select
            dsa_entry(env, key)
        li = fx.Int32(0)
        while li < nlayers:
            layer_iter(env, li)
            li = li + 1
        # (behind the loop too: the entry's thread index is not kept, and the
        # compiler knows a lane index from a constant for that same value)
        z_end = ent32(env, _AT["zero"] // 8)
        tid_e = (env["w64"] + lane_iota(z_end)) & (THREADS - 1)
        env["tid_end"] = tid_e
        env["z_end"] = z_end
        if const_expr(key.exit_pre):
            env["ukq"] = main.uk.peek().q.ptr
            env["ukp"] = main.uk.peek().p.ptr
        last_reduce(env, nlayers)
        if const_expr(key.timeline):
            gpu.barrier()
            for i in range_constexpr((ntl + THREADS - 1) // THREADS):
                e = tid_e + THREADS * i
                if e < ntl:
                    fx.generic_store(
                        fx.inttoptr(
                            fx.PointerType.get(
                                fx.Int64.ir_type, fx.AddressSpace.Global, 8
                            ),
                            tl + fx.Int64((bid * ntl + e) * 8),
                        ),
                        fx.ptr_load(tls + e),
                    )

    @flyc.jit
    def launch(
        table: Int64,
        nlayers: Int32,
        scratch: Int64,
        k1s: Int64,
        peers: Int64,
        rank: Int32,
        epoch: Int64,
        health: Int64,
        alarm: Int64,
        tl: Int64,
        stream: fx.Stream = k2._STREAM,
    ):
        _ = keyed
        run(
            table,
            nlayers,
            scratch,
            k1s,
            peers,
            rank,
            epoch,
            health,
            alarm,
            tl,
        ).launch(grid=(BLOCKS,), block=(THREADS,), stream=stream)

    ABI.check(run, launch)
    _BUILDS[cache_key] = launch
    return launch


# ---------------------------------------------------------------- host
def row_words(
    *,
    prefix,
    delta,
    blocks,
    ares_nw,
    ares_qk,
    in_nw,
    w_in,
    w_fb,
    conv_w,
    conv_state,
    a_log,
    dt_bias,
    on_w,
    rstate,
    st_idx,
    num_acc,
    core,
    w_o,
    m_ares_nw,
    m_ares_qk,
    m_in_nw,
    w_gate,
    bias,
    w_ld,
    w_sgu,
    w_sd,
    w13,
    w13s,
    w2,
    w2s,
    ln_w,
    w_up,
    out,
    slot,
    skip_k1=0,
    bw=0,
) -> list[int]:
    """One layer's descriptor row (``ROW_FIELDS`` order): K1's arguments as
    ``kda.kda_pre``'s (``delta`` of the run's first layer only; ``core`` and
    ``out`` of an inner layer only for a ``dbg`` build, else 0 / None), K2's as
    ``layer.k2_launch``'s (``m_*`` its AttnRes weights), ``slot`` the layer's
    mailbox slot (its index); ``skip_k1``: ``ROW_INTS``; ``bw`` 1 for a block-write
    layer (the first row of a ``RunBuild.bw`` build)."""
    p = kda.ptr
    v = {
        "prefix": prefix.data_ptr(),
        "delta": p(delta),
        "blocks": blocks.data_ptr(),
        "ares_nw": ares_nw.data_ptr(),
        "ares_qk": ares_qk.data_ptr(),
        "in_nw": in_nw.data_ptr(),
        "w_in": w_in.data_ptr(),
        "w_fb": w_fb.data_ptr(),
        "conv_w": conv_w.data_ptr(),
        "conv_st": conv_state.data_ptr(),
        "a_log": a_log.data_ptr(),
        "dt_bias": dt_bias.data_ptr(),
        "on_w": on_w.data_ptr(),
        "rstate": rstate.data_ptr(),
        "st_idx": st_idx.data_ptr(),
        "num_acc": num_acc.data_ptr(),
        "core": p(core),
        "w_o": w_o.data_ptr(),
        "m_ares_nw": m_ares_nw.data_ptr(),
        "m_ares_qk": m_ares_qk.data_ptr(),
        "m_in_nw": m_in_nw.data_ptr(),
        "w_gate": w_gate.data_ptr(),
        "bias": bias.data_ptr(),
        "w_ld": w_ld.data_ptr(),
        "w_sgu": w_sgu.data_ptr(),
        "w_sd": w_sd.data_ptr(),
        "w13": w13.data_ptr(),
        "w13s": w13s.data_ptr(),
        "w2": w2.data_ptr(),
        "w2s": w2s.data_ptr(),
        "ln_w": ln_w.data_ptr(),
        "w_up": w_up.data_ptr(),
        "out": p(out),
        "blk_sm": blocks.stride(0),
        "blk_sr": blocks.stride(1),
        "cs_seq": conv_state.stride(0),
        "cs_dim": conv_state.stride(1),
        "cs_tok": conv_state.stride(2),
        "rs_seq": rstate.stride(0),
        "st_stride": st_idx.stride(0),
        "slot": slot,
        "zero": 0,
        "skip_k1": skip_k1,
        "bw": bw,
    }
    words = [v[name] for name in ROW_FIELDS]
    return words + [0] * (ROW_WORDS - len(words))


def fill_table(table: torch.Tensor, rows: list[list[int]]) -> None:
    """``rows`` (``row_words``) -> the device table [MAX_LAYERS, ROW_WORDS]
    int64 (a row past the run's stays as it is)."""
    assert table.dtype == torch.int64 and table.shape == (MAX_LAYERS, ROW_WORDS)
    assert len(rows) <= MAX_LAYERS
    assert not any(r[_AT["skip_k1"] // 8] for r in rows[1:]), "skip_k1: the first row"
    host = torch.tensor(rows, dtype=torch.int64)
    table[: len(rows)].copy_(host)


def run_launch(
    key: RunBuild,
    *,
    table,
    nlayers: int,
    scratch,
    k1s,
    peers,
    rank,
    epoch,
    health,
    alarm,
    tl=None,
    dense_lookup: bool = False,
):
    """Host launcher: ``table`` the device descriptor table (``fill_table``),
    ``nlayers`` (1 .. MAX_LAYERS) its rows to run; ``scratch`` the runner's (K2's
    regions), ``k1s`` the run's own (``k1s_bytes``); the rest as
    ``layer.k2_launch``'s. ``tl``: a timeline build's
    [BLOCKS, MAX_LAYERS * TL_POINTS] int64 record."""
    assert 1 <= nlayers <= MAX_LAYERS
    if key.terminal:
        assert nlayers == 1 and can_terminal(key)
        assert table.shape[0] >= 1 + int(key.local_fc) and table.shape[1] == ROW_WORDS
        assert k1s.device == scratch.device == table.device
        assert k1s.is_contiguous() and k1s.data_ptr() % 256 == 0
        assert k1s.dtype == torch.uint8 and k1s.nbytes >= k1s_bytes(key)
    elif key.final_join:
        assert nlayers == 1 and key.join == 2 and key.exit_pre and key.share_off
        assert table.shape[0] >= 3 and table.shape[1] == ROW_WORDS
    else:
        assert not key.join or nlayers in (3, 4)
    assert not key.ar_ahead or nlayers == 4
    assert not key.exit_pre or nlayers < MAX_LAYERS
    assert not key.exit_pre or key.join or nlayers == 2 + key.dense_first
    assert k2.SENT_READY and k2.TAG_READY, "the runner's peer / tag regions"
    if (key.early_lse or use_raw_moments(key)) and (
        nlayers != 4
        or k1s.dtype != torch.uint8
        or k1s.device != scratch.device
        or not k1s.is_contiguous()
        or k1s.data_ptr() % 256
        or k1s.nbytes < k1s_bytes(key)
    ):
        if key.early_lse:
            raise ValueError("Invalid early LSE scratch or layer count")
        raise ValueError("Invalid AttnRes moment scratch or layer count")
    assert k1s.numel() * k1s.element_size() >= k1s_bytes(key)
    f = build(key, dense_lookup=True) if dense_lookup else build(key)
    _run_compiled(
        f,
        table.data_ptr(),
        nlayers,
        scratch.data_ptr(),
        k1s.data_ptr(),
        peers.data_ptr(),
        rank,
        epoch.data_ptr(),
        health.data_ptr(),
        alarm,
        0 if tl is None else tl.data_ptr(),
        torch.cuda.current_stream(),
    )

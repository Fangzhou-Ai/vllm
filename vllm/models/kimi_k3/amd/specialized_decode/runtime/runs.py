# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""KDA runs (``VLLM_KIMI_SD_RUN``): consecutive KDA layers of a step as ONE
persistent launch, the KDA run kernel (``mono/run.py``), instead of a K1 and a
K2 launch a layer (``layers.WholeLayer``).

- Grouping (``run_groups``): the model's kernel layers in order; consecutive
  KDA layers form a run of 2 .. ``VLLM_KIMI_SD_RUN`` layers that share one
  build. A block-write layer starts a run (or, while the run kernel has no
  prefix restart, keeps its own launches); a layer the stock loop reads the
  stream after (an aux hidden state) ends its run.
- Launch: the run's first layer (``KdaRun``) issues the whole run and returns
  what its last layer would; the others (``RunMember``) pass their inputs on.
  Nothing between the layers of a run exists outside the kernel.
- Descriptor tables (``RunTables``): a row a layer (``run.row_words``). A row
  holds addresses of the step's tensors (the prefix, the block bank, the delta
  in, the out), which a CUDA graph fixes at capture: a table belongs to one
  launch of one graph. It is taken at capture and written once, when the
  capture is over (a host-to-device copy cannot run in a capture), before the
  graph's first replay (``SpecializedDecode.before_step``). An eager launch
  writes its run's own table when a row changed.
- Fallbacks, each one log line: a deployment the run kernel does not serve, a
  build that does not compile on every TP rank (its runs keep the separate
  launches), a step without a pending delta.
"""

import os
from dataclasses import fields, replace
from typing import TYPE_CHECKING, Any, NamedTuple

import torch

from vllm.logger import init_logger
from vllm.models.kimi_k3.amd.specialized_decode.runtime import WHOLE

if TYPE_CHECKING:
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.bf16_pack import PackedInput
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.decode import Step
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.dense_mx import DenseMX
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.layers import WholeLayer
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.mx_input import MXInput
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.mx_up import MXUp
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.tiled import K2Tiles
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.w2_scale import W2Scales
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.w13_scale import W13Scales

logger = init_logger(__name__)

ON = "Kimi-K3 specialized decode: KDA run kernel on"
STUB = "Kimi-K3 specialized decode: KDA run stub on"
OFF = "Kimi-K3 specialized decode: KDA run kernel off"


def run_limit() -> int:
    """``VLLM_KIMI_SD_RUN``: the most KDA layers a launch; under 2: no runs.
    Unset: ``levers.switch`` (3 in the measured conc 1 deployment, else 0)."""
    from vllm.models.kimi_k3.amd.specialized_decode.levers import switch

    n = int(switch("VLLM_KIMI_SD_RUN"))
    return n if n >= 2 else 0


_NOT_OVERRIDABLE = frozenset(
    (
        "tokens",
        "qlen",
        "nblocks",
        "state_len",
        "bw",
        "dbg",
        "timeline",
        "tiled",
        "join",
        "snapshot",
        "exit_pre",
        "k2tile",
        "ug_scale",
        "w2_scale",
        "o_tile",
        "owner_final",
        "final_sync",
        "route_grid",
        "route_mantissa",
        "route_tilt",
        "w2_group",
        "premix_at",
        "early_lse",
        "mx_input",
        "mx_gate",
        "up_front",
        "write_up_at",
        "write_premix",
        "ar_ahead",
        "final_join",
        "terminal",
        "local_fc",
        "dense_first",
        "dense_mx",
        "share_off",
        "inline_top",
        "packed_input",
        "pack_column",
    )
)


def build_overrides(names) -> dict[str, int]:
    """``VLLM_KIMI_SD_RUN_BUILD`` ("late=2,tail=1"): fields of the served
    ``RunBuild`` (``names``: the fields it has)."""
    import vllm.envs as envs

    # the served step's shape (the layers' rows, blocks, conv state, which
    # layer writes a block) and the checks-only stores / timeline are not
    # build knobs: their buffers are sized and laid out by the runner
    names = set(names) - _NOT_OVERRIDABLE
    out: dict[str, int] = {}
    for item in filter(None, envs.VLLM_KIMI_SD_RUN_BUILD.replace(" ", "").split(",")):
        name, _, value = item.partition("=")
        if name not in names or not value.lstrip("-").isdigit():
            raise ValueError(
                f"VLLM_KIMI_SD_RUN_BUILD: {item!r} (name=int of {sorted(names)})"
            )
        out[name] = int(value)
    # Reject bad values while install() can still agree on fallback.
    if out.get("lat_pair", 0) not in (0, 1, 2):
        raise ValueError("KDA lat_pair must be 0, 1 or 2")
    if out.get("ug_issue", 0) not in (0, 1, 2):
        raise ValueError("KDA ug_issue must be 0, 1 or 2")
    if out.get("ug_first_row", 0) not in (0, 1):
        raise ValueError("KDA ug_first_row must be 0 or 1")
    if out.get("early_union", 0) not in (0, 1):
        raise ValueError("KDA early_union must be 0 or 1")
    if out.get("ug_epi", 0) not in (0, 1):
        raise ValueError("KDA ug_epi must be 0 or 1")
    if out.get("w2_five", 0) not in (0, 1):
        raise ValueError("KDA w2_five must be 0 or 1")
    if out.get("w2_fold", 0) not in (0, 1):
        raise ValueError("KDA w2_fold must be 0 or 1")
    if out.get("exit_regs", 0) not in (0, 1):
        raise ValueError("KDA exit_regs must be 0 or 1")
    if out.get("route_vote", 0) not in (0, 1):
        raise ValueError("KDA route_vote must be 0 or 1")
    if out.get("route_radix", 0) not in (0, 1):
        raise ValueError("KDA route_radix must be 0 or 1")
    if out.get("ar_coalesce", 0) not in (0, 1):
        raise ValueError("KDA ar_coalesce must be 0 or 1")
    if out.get("k1_stream", 0) not in (0, 1):
        raise ValueError("KDA k1_stream must be 0 or 1")
    if out.get("k1_perm", 0) not in (0, 1):
        raise ValueError("KDA k1_perm must be 0 or 1")
    if out.get("tag_tree", 0) not in (0, 1):
        raise ValueError("KDA tag_tree must be 0 or 1")
    if out.get("sd_pair", 0) not in (0, 1):
        raise ValueError("KDA sd_pair must be 0 or 1")
    return out


def run_groups(
    kinds: dict[int, str],
    limit: int,
    writes=(),
    breaks=(),
    same=None,
    write_first: bool = False,
) -> list[tuple[int, ...]]:
    """The runs of a step: tuples of consecutive KDA layers, 2 .. ``limit`` each.

    ``kinds``: ``runtime.layer_kinds`` (kernel layer -> kind). ``writes``: the
    block-write layers; one starts a run when ``write_first`` (the kernel
    restarts the prefix on a run's first layer), else it is in no run.
    ``breaks``: layers that end their run (the stock loop reads the stream
    after them). ``same(i, j)``: layers i and j run one build. Layers left over
    (a run of one) keep their own launches."""
    runs: list[tuple[int, ...]] = []
    cur: list[int] = []

    def close():
        if len(cur) >= 2:
            runs.append(tuple(cur))
        cur.clear()

    for i in sorted(kinds):
        if kinds[i] != WHOLE:
            close()
            continue
        if i in writes:
            close()
            if write_first and limit >= 2:
                cur.append(i)
        elif (
            cur
            and cur[-1] == i - 1
            and len(cur) < limit
            and (same is None or same(cur[0], i))
        ):
            cur.append(i)
        else:
            close()
            if limit >= 2:
                cur.append(i)
        if i in breaks:
            close()
    close()
    return runs


class RunTables:
    """The runs' device descriptor tables ([rows, words] int64 each, from an
    arena allocated outside any capture) and the rows still to be written."""

    CHUNK = 128

    def __init__(self, device, rows: int, words: int):
        self.device, self.rows, self.words = device, rows, words
        self.free: list[torch.Tensor] = []
        # every allocation, for good: a captured launch holds a table's
        # address, not the tensor
        self.keep: list[torch.Tensor] = []
        self.pending: list[tuple[torch.Tensor, list[list[int]]]] = []
        self.taken = 0
        self._grow()

    def _grow(self) -> None:
        chunk = torch.zeros(
            self.CHUNK, self.rows, self.words, dtype=torch.int64, device=self.device
        )
        self.keep.append(chunk)
        self.free.extend(chunk.unbind(0))

    def take(self) -> torch.Tensor:
        """A table of its own for a launch site."""
        if not self.free:
            if torch.cuda.is_current_stream_capturing():
                # no kernel may run here (it would be captured): uninitialized
                # memory, written by ``flush`` before any replay
                table = torch.empty(
                    self.rows, self.words, dtype=torch.int64, device=self.device
                )
                self.keep.append(table)
                self.free.append(table)
            else:
                self._grow()
        self.taken += 1
        return self.free.pop()

    @staticmethod
    def write(table: torch.Tensor, rows: list[list[int]]) -> None:
        table[: len(rows)].copy_(torch.tensor(rows, dtype=torch.int64))

    def defer(self, table: torch.Tensor, rows: list[list[int]]) -> None:
        """A launch being captured: its rows are written after the capture."""
        self.pending.append((table, rows))

    def flush(self) -> int:
        """Writes the captured launches' rows; outside a capture only. Returns
        how many tables it wrote."""
        if not self.pending or torch.cuda.is_current_stream_capturing():
            return 0
        pending, self.pending = self.pending, []
        for table, rows in pending:
            self.write(table, rows)
        if len(self.free) < self.CHUNK // 2:
            self._grow()
        return len(pending)


class _Ptr:
    """A row's address (and strides) where a host launcher takes a tensor."""

    def __init__(self, ptr: int, strides: tuple[int, ...] = ()):
        self.ptr, self.strides = ptr, strides

    def data_ptr(self) -> int:
        return self.ptr

    def stride(self, i: int) -> int:
        return self.strides[i]


class DsaEntry(NamedTuple):
    """Keep all dynamic tensor owners alive until the adjacent run launches."""

    key: Any
    row: list[int]
    m1b_in: dict
    dsa_in: dict

    @classmethod
    def prepare(cls, key, entry, params):
        from vllm.models.kimi_k3.amd.specialized_decode.mono import run

        if replace(entry, m1b_off=0) != run.entry_key(key):
            raise RuntimeError("Kimi folded DSA build changed after compilation")
        row = run.dsa_row(key, **params)
        return cls(key, row, params["m1b_in"], params["dsa_in"])

    def prepend(self, rows):
        from vllm.models.kimi_k3.amd.specialized_decode.mono import run

        # The same thread in consecutive rows must own each prefix word.
        slot = run.ROW_FIELDS.index("slot")
        if (
            len(rows) not in (2, 3)
            or rows[0][slot] != self.row[slot] + 1
            or rows[0][run.ROW_FIELDS.index("bw")] != self.key.bw
            or any(
                self.row[run.ROW_FIELDS.index(name)]
                != rows[0][run.ROW_FIELDS.index(name)]
                for name in ("prefix", "blocks", "blk_sm", "blk_sr")
            )
        ):
            raise RuntimeError("Kimi joined DSA consumer changed before launch")
        return [self.row, *rows]


class PendingFinal(NamedTuple):
    """A single consumer must drain this adjacent layer's sentinel region."""

    slot: int
    consumer: "KdaRun"
    entry: DsaEntry | None = None
    snapshot: torch.Tensor | None = None

    def with_snapshot(self, prefix, out):
        if self.entry is None or not self.entry.key.snapshot:
            raise RuntimeError("Unexpected auxiliary boundary at Kimi FINAL")
        if (
            out.shape != prefix.shape
            or out.shape != (8, 7168)
            or out.dtype != torch.bfloat16
            or out.device != prefix.device
            or not out.is_contiguous()
            or out.data_ptr() == prefix.data_ptr()
        ):
            raise RuntimeError("Invalid Kimi auxiliary snapshot layout")
        return self._replace(snapshot=out)

    def validate(self, consumer):
        if self.consumer is not consumer or self.slot + 1 != consumer.layer.layer_idx:
            raise RuntimeError("Kimi FINAL consumer changed after the producer ran")


class DenseEntry(NamedTuple):
    """Keep the embedding and the original pair launch alive through DSA 3."""

    consumer: "KdaRun"
    params: dict
    panel: torch.Tensor | None = None

    def materialize(self):
        from vllm.models.kimi_k3.amd.specialized_decode.mono import dense_pair

        dense_pair.launch(**self.params)
        return self.params["tail_out"]

    def prepend(self, rows, exit_row):
        from vllm.models.kimi_k3.amd.specialized_decode.mono import run
        from vllm.models.kimi_k3.amd.specialized_decode.mono.attention import dsa_pre

        p = self.params
        w = p["weights"]
        # Preserve the ordinary first-exit rows for the no-score fallback.
        zero = _Ptr(0)
        first = run.row_words(
            slot=0,
            prefix=p["tail_prefix"],
            delta=p["prefix"],
            blocks=p["blocks"],
            ares_nw=zero,
            ares_qk=zero,
            in_nw=p["in_nw"],
            w_in=p["w_in"],
            w_fb=p["w_fb"],
            conv_w=p["conv_w"],
            conv_state=p["conv_state"],
            a_log=p["a_log"],
            dt_bias=p["dt_bias"],
            on_w=p["on_w"],
            rstate=p["rstate"],
            st_idx=p["st_idx"],
            num_acc=p["num_acc"],
            w_o=w["w_o"],
            m_ares_nw=w["ares_nw"],
            m_ares_qk=w["ares_qk"],
            m_in_nw=w["in_nw"],
            w_sgu=w["w_gu"],
            w_sd=w["w_down"],
            w_gate=zero,
            bias=zero,
            w_ld=zero,
            w13=zero,
            w13s=zero,
            w2=zero,
            w2s=zero,
            ln_w=zero,
            w_up=zero,
            core=None,
            out=None,
        )
        at = run.ROW_FIELDS.index
        if (
            [row[at("slot")] for row in rows] != [1, 2]
            or rows[0][at("delta")] != p["tail_out"].data_ptr()
            or any(
                row[at(name)] != first[at(name)]
                for row in rows
                for name in ("prefix", "blocks", "blk_sm", "blk_sr")
            )
        ):
            raise RuntimeError("Kimi dense join changed during capture")

        # Block zero is the sole block in all three readers. Use its immutable
        # source to avoid racing the plain bank stores of K1's eight token CTAs.
        def reader(row, fields):
            out = row.copy()
            out[fields.index("blocks")] = p["prefix"].data_ptr()
            out[fields.index("blk_sm")] = out[fields.index("blk_sr")] = 7168
            return out

        kda = [reader(row, run.ROW_FIELDS) for row in rows]
        kda[0][at("delta")] = 0
        return [first, *kda, reader(exit_row, dsa_pre.EXIT_FIELDS)]


def _check_ar_rows(rows, at, write=0):
    common = [at(name) for name in ("prefix", "blocks", "blk_sm", "blk_sr")]
    if len(rows) != 4 or any(
        row[at("bw")] != int(write and i == 1)
        or any(row[j] != rows[0][j] for j in common)
        or (write and row[at("slot")] != rows[0][at("slot")] + i)
        for i, row in enumerate(rows)
    ):
        if write:
            raise RuntimeError("Kimi early AttnRes requires a single first KDA write")
        raise RuntimeError(
            "Kimi early AttnRes requires one fixed nonwriting block bank"
        )


class PendingExit(NamedTuple):
    """Delay a captured KDA run until the following DSA allocates its outputs.

    Keep the incoming DSA buffers and snapshot, or the dense delta, alive
    across allocation. A step with no sharded score row launches the original
    KDA build and materializes its delta before the DSA starts.
    """

    head: Any
    consumer: Any
    key: Any
    rows: list[list[int]]
    out: torch.Tensor
    incoming: PendingFinal | DenseEntry | torch.Tensor

    def issue(self, key, rows, *, dense_lookup=False):
        from vllm.models.kimi_k3.amd.specialized_decode.mono import run

        owner = self.head.owner
        runner = self.head.runner
        table = owner.tables.take()
        owner.tables.defer(table, rows)
        run.run_launch(
            key,
            table=table,
            nlayers=len(self.rows) + int(key.dense_first),
            dense_lookup=dense_lookup,
            k1s=owner.k1s,
            **runner.launch_args(),
            **runner.peer_args(),
        )

    def materialize(self):
        if isinstance(self.incoming, DenseEntry):
            # The unmodified first KDA row reads the pair output.
            self.incoming.materialize()
        self.issue(self.key, self.rows)
        return self.out

    def emit(self, pre, fields):
        from vllm.models.kimi_k3.amd.specialized_decode.mono import run
        from vllm.models.kimi_k3.amd.specialized_decode.mono.attention import dsa_pre

        key = self.head.exit_key
        params = dict(zip(dsa_pre.EXIT_FIELDS, fields, strict=True))
        last = dict(
            zip(run.ROW_FIELDS, self.rows[-1][: len(run.ROW_FIELDS)], strict=True)
        )
        if (
            key is None
            or run.exit_build(key) != pre
            or (
                key.share_off
                and (
                    params["layer"] not in dsa_pre.SHARE_LAYERS
                    or params["score_row"] != self.head.runner.rank
                    or key.share_off != self.head.runner.share_off
                    or params["w_qkv"] != self.consumer.tiled_pre["w_qkv"].data_ptr()
                )
            )
            or params["layer"] != last["slot"] + 1
            or params["scratch"] != self.head.exit_scratch.data_ptr()
            or any(
                params[name] != last[name]
                for name in ("prefix", "blocks", "blk_sm", "blk_sr")
            )
        ):
            raise RuntimeError("Kimi DSA projection changed during capture")
        row = fields + [0] * (run.ROW_WORDS - len(fields))
        if isinstance(self.incoming, DenseEntry):
            joined = self.head.dense_exit
            expected = replace(key, dense_first=True)
            if joined is not None and run.use_dense_grid(joined):
                grid = run.dense_grid_key(expected)
                if grid is None:
                    raise RuntimeError(
                        "Kimi dense router schedule changed during capture"
                    )
                expected = grid
            if joined is None or joined != expected:
                raise RuntimeError("Kimi dense exit changed during capture")
            rows = self.incoming.prepend(self.rows, row)
            panel = self.incoming.panel
            if panel is not None:
                # Only this private descriptor sees the short panel. Both
                # materialize() paths retain the packed weight and ordinary key.
                if not run.use_dense_grid(joined) or not (
                    panel.shape == (8, 6288)
                    and panel.dtype == torch.bfloat16
                    and panel.device == self.incoming.params["prefix"].device
                    and panel.is_contiguous()
                ):
                    raise RuntimeError("Kimi dense lookup changed during capture")
                rows[0][run.ROW_FIELDS.index("w_in")] = panel.data_ptr()
                mx = getattr(self.head, "dense_mx", None)
                if mx is not None:
                    joined = mx.redirect(joined, rows)
            self.issue(joined, rows, dense_lookup=panel is not None)
        else:
            rows = self.rows
            if key.k2tile:
                if self.head.k2_tiles is None:
                    raise RuntimeError("Missing K2 tiles for the joined exit")
                rows = self.head.k2_tiles.rows(
                    rows, mx_gate=bool(key.mx_gate), o_tile=bool(key.o_tile)
                )
                if key.up_front:
                    if self.head.mx_up is None:
                        raise RuntimeError("Missing joined K2 MX up weights")
                    self.head.mx_up.redirect(rows, key.up_front, run.ROW_FIELDS.index)
                if key.ug_scale:
                    scales = self.head.w13_scales
                    if scales is None:
                        raise RuntimeError("Missing W13 scales for the joined exit")
                    scales.redirect(rows, key.ug_scale, run.ROW_FIELDS.index)
                    if key.w2_scale:
                        down = self.head.w2_scales
                        if down is None:
                            raise RuntimeError("Missing W2 scales for the joined exit")
                        down.redirect(rows, run.ROW_FIELDS.index)
                if key.ar_ahead:
                    # The helper may read the last row at kernel entry.
                    # Recheck the write schedule before capturing any descriptor.
                    _check_ar_rows(rows, run.ROW_FIELDS.index, key.bw)
            self.issue(key, [*rows, row])


class KdaRun:
    """A run's first layer: the launch of all its layers. ``key`` its
    ``RunBuild``; ``layers`` the layers' own kernels (the separate launches: a
    step the run does not serve, the stub)."""

    def __init__(self, owner: "Runs", layers: "list[WholeLayer]", key):
        self.owner, self.layers, self.key = owner, layers, key
        self.runner, self.width = layers[0].runner, layers[0].width
        self.layer = layers[0].layer
        self.first = layers[0].first
        # this step's launch covered the run's other layers
        self.issued = False
        self.packed_inputs: list[PackedInput] | list[MXInput] | None = None
        self.join_key = None
        self.k2_tiles: K2Tiles | None = None
        self.mx_up: MXUp | None = None
        self.w13_scales: W13Scales | None = None
        self.w2_scales: W2Scales | None = None
        self.exit_key = None
        self.dense_exit = None
        self.dense_mx: DenseMX | None = None
        self.exit_layer = None
        self.exit_scratch = None
        self.table = owner.tables.take()
        self.table_rows: list[list[int]] | None = None

    def builds(self) -> list:
        # the separate launches' builds (the run's own is compiled by ``Runs``)
        return [b for k in self.layers for b in k.builds()]

    def caches(self):
        return self.layers[0].caches()

    def takes_dense(self, step) -> bool:
        return (
            self.dense_exit is not None
            and torch.cuda.is_current_stream_capturing()
            and step.kernels.get(1) is self
            and getattr(step.kernels.get(2), "head", None) is self
            and step.kernels.get(3) is self.exit_layer
        )

    def step_reason(self, prefix_sum, prefix_delta) -> str | None:
        """Why this step's run keeps the separate launches (None: it runs)."""
        if prefix_delta is None:
            return "no pending delta"
        conv_state, _ = self.layers[0].caches()
        if conv_state.size(-1) != self.key.state_len:
            return (
                f"conv state of {conv_state.size(-1)} entries (the build: "
                f"{self.key.state_len})"
            )
        return None

    def rows(self, step: "Step", prefix, blocks, delta, out, every=None):
        """The run's descriptor rows. ``every`` (the stub): [(core, out)] a
        layer, each layer's delta the out before it; else the first layer's
        delta and the last layer's out alone."""
        from vllm.models.kimi_k3.amd.specialized_decode.mono import run
        from vllm.models.kimi_k3.amd.specialized_decode.mono.attention import kda
        from vllm.models.kimi_k3.amd.specialized_decode.mono.stages import moe

        rows = []
        last = len(self.layers) - 1
        for n, kernel in enumerate(self.layers):
            layer = kernel.layer
            attn, m = layer.self_attn, layer.mlp
            md: Any = step.attn_metadata[attn.prefix]
            conv_state, rstate = kernel.caches()
            ex = getattr(m.experts, "routed_experts", m.experts)
            w_up = m.routed_expert_up_proj.weight
            if not getattr(m.routed_output_transform, "row_sharded", False):
                w_up = w_up.narrow(0, self.runner.rank * moe.UP_N, moe.UP_N)
            if every is not None:
                core, o = every[n]
                d = delta if n == 0 else every[n - 1][1]
            else:
                core = None
                o = out if n == last else None
                d = delta if n == 0 else None
            w_in = kernel.input_weight()
            if self.packed_inputs is not None:
                w_in = self.packed_inputs[n].for_weight(w_in, self.key.pack_column)
            rows.append(
                run.row_words(
                    prefix=prefix,
                    delta=d,
                    blocks=blocks,
                    ares_nw=layer.self_attention_res_norm.weight,
                    ares_qk=layer.self_attention_res_proj.weight.view(kda.HIDDEN),
                    in_nw=layer.input_layernorm.weight,
                    w_in=w_in,
                    w_fb=attn.f_b_proj.weight,
                    conv_w=attn.conv1d.weight.view(kda.QKV, 4),
                    conv_state=conv_state,
                    a_log=attn.A_log,
                    dt_bias=attn.dt_bias,
                    on_w=attn.o_norm.weight,
                    rstate=rstate,
                    st_idx=md.spec_state_indices_tensor,
                    num_acc=md.num_accepted_tokens,
                    core=core,
                    w_o=attn.o_proj.weight,
                    m_ares_nw=layer.mlp_res_norm.weight,
                    m_ares_qk=layer.mlp_res_proj.weight.view(kda.HIDDEN),
                    m_in_nw=layer.post_attention_layernorm.weight,
                    w_gate=m.gate.weight,
                    bias=m.gate.e_score_correction_bias,
                    w_ld=m.routed_expert_down_proj.weight,
                    w_sgu=m.shared_experts.gate_up_proj.weight,
                    w_sd=m.shared_experts.down_proj.weight,
                    w13=ex.w13_weight,
                    w13s=ex.w13_weight_scale,
                    w2=ex.w2_weight,
                    w2s=ex.w2_weight_scale,
                    ln_w=m.routed_expert_norm.weight,
                    w_up=w_up,
                    out=o,
                    slot=layer.layer_idx,
                    # a block-write layer (the run's first): ``RunBuild.bw``
                    **({"bw": 1} if n == 0 and getattr(self.key, "bw", False) else {}),
                )
            )
        return rows

    def launch(self, step: "Step", positions, prefix_sum, block_residual, prefix_delta):
        owner, runner = self.owner, self.runner
        why = self.step_reason(prefix_sum, prefix_delta)
        if isinstance(prefix_delta, DenseEntry):
            if prefix_delta.consumer is not self:
                raise RuntimeError("Kimi dense join changed consumer")
            if why or owner.stub or not self.takes_dense(step):
                prefix_delta = prefix_delta.materialize()
        pending = isinstance(prefix_delta, PendingFinal)
        if pending:
            prefix_delta.validate(self)
            if why or not self.key.handoff or owner.stub:
                raise RuntimeError("Kimi FINAL cannot fall back after the producer ran")
        if why is not None:
            # every rank reads the same metadata: the same branch on all
            self.issued = False
            logger.info_once(
                "%s for a step of layers %d .. %d (%s): their own launches",
                OFF,
                self.layers[0].layer.layer_idx,
                self.layers[-1].layer.layer_idx,
                why,
                scope="process",
            )
            return self.layers[0].launch(
                step, positions, prefix_sum, block_residual, prefix_delta
            )
        self.issued = True
        owner.engaged(self.width)
        if owner.stub:
            return self._stub(step, prefix_sum, block_residual, prefix_delta)
        from vllm.models.kimi_k3.amd.specialized_decode.mono import run

        if self.first:
            runner.step_begin()
        out = torch.empty_like(prefix_sum)
        incoming = None if pending else prefix_delta
        if isinstance(incoming, DenseEntry):
            incoming = incoming.params["tail_out"]
        rows = self.rows(step, prefix_sum, block_residual, incoming, out)
        key = self.key
        if pending and prefix_delta.entry is not None:
            entry = prefix_delta.entry
            if entry.key != self.join_key:
                raise RuntimeError("Kimi DSA join was not compiled for this run")
            if entry.key.snapshot:
                if prefix_delta.snapshot is None:
                    raise RuntimeError("Missing Kimi auxiliary snapshot destination")
                rows[0][run.ROW_FIELDS.index("delta")] = (
                    prefix_delta.snapshot.data_ptr()
                )
            rows = entry.prepend(rows)
            key = entry.key
            if self.exit_key is not None and torch.cuda.is_current_stream_capturing():
                following = self.layers[-1].layer.layer_idx + 1
                if step.kernels.get(following) is self.exit_layer:
                    return (
                        prefix_sum,
                        block_residual,
                        PendingExit(
                            self, self.exit_layer, key, rows, out, prefix_delta
                        ),
                    )
        elif (
            self.exit_key is not None
            and not self.exit_key.join
            and isinstance(prefix_delta, (torch.Tensor, DenseEntry))
            and torch.cuda.is_current_stream_capturing()
            and step.kernels.get(3) is self.exit_layer
            and getattr(step.kernels.get(2), "head", None) is self
        ):
            # Row zero still points at the dense layer's materialized
            # delta. Keep it alive until emit or materialize has launched.
            return (
                prefix_sum,
                block_residual,
                PendingExit(self, self.exit_layer, key, rows, out, prefix_delta),
            )
        if torch.cuda.is_current_stream_capturing():
            table = owner.tables.take()
            owner.tables.defer(table, rows)
        else:
            table = self.table
            if rows != self.table_rows:
                owner.tables.write(table, rows)
                self.table_rows = rows
        run.run_launch(
            key,
            table=table,
            nlayers=len(rows),
            k1s=owner.k1s,
            **runner.launch_args(),
            **runner.peer_args(),
        )
        return prefix_sum, block_residual, out

    def _stub(self, step: "Step", prefix_sum, block_residual, prefix_delta):
        """The run as its layers' separate K1 and K2 launches, every argument
        read back from the run's descriptor rows."""
        from vllm.models.kimi_k3.amd.specialized_decode.mono import layer as k2
        from vllm.models.kimi_k3.amd.specialized_decode.mono import run
        from vllm.models.kimi_k3.amd.specialized_decode.mono.attention import kda
        from vllm.models.kimi_k3.amd.specialized_decode.runtime.layers import _k2_key

        runner = self.runner
        if self.first:
            runner.step_begin()
        s = prefix_sum.size(0)
        every = [
            (prefix_sum.new_empty(s, kda.PROJ), torch.empty_like(prefix_sum))
            for _ in self.layers
        ]
        rows = self.rows(step, prefix_sum, block_residual, prefix_delta, None, every)
        for kernel, words in zip(self.layers, rows):
            f = dict(zip(run.ROW_FIELDS, words))
            p = {name: _Ptr(f[name]) for name in run.ROW_PTRS}
            blocks = _Ptr(f["blocks"], (f["blk_sm"], f["blk_sr"]))
            kda.kda_pre(
                kernel._k1_key(self.key.qlen, self.key.state_len, True),
                prefix=p["prefix"],
                delta=p["delta"],
                blocks=blocks,
                ares_nw=p["ares_nw"],
                ares_qk=p["ares_qk"],
                in_nw=p["in_nw"],
                w_in=p["w_in"],
                w_fb=p["w_fb"],
                conv_w=p["conv_w"],
                conv_state=_Ptr(f["conv_st"], (f["cs_seq"], f["cs_dim"], f["cs_tok"])),
                a_log=p["a_log"],
                dt_bias=p["dt_bias"],
                on_w=p["on_w"],
                rstate=_Ptr(f["rstate"], (f["rs_seq"],)),
                st_idx=_Ptr(f["st_idx"], (f["st_stride"],)),
                num_acc=p["num_acc"],
                core_out=p["core"],
                layer=f["slot"],
                **runner.launch_args(),
            )
            k2.k2_launch(
                # (a block-write layer: the prefix restarts in place)
                _k2_key(
                    kernel.layer, runner, self.width, kernel.layer.is_block_write_layer
                ),
                core=p["core"],
                w_o=p["w_o"],
                prefix=p["prefix"],
                blocks=blocks,
                ares_nw=p["m_ares_nw"],
                ares_qk=p["m_ares_qk"],
                in_nw=p["m_in_nw"],
                w_gate=p["w_gate"],
                bias=p["bias"],
                w_ld=p["w_ld"],
                w_sgu=p["w_sgu"],
                w_sd=p["w_sd"],
                w13=p["w13"],
                w13s=p["w13s"],
                w2=p["w2"],
                w2s=p["w2s"],
                ln_w=p["ln_w"],
                w_up=p["w_up"],
                out=p["out"],
                layer=128 + f["slot"],
                **runner.launch_args(),
                **runner.peer_args(),
            )
        return prefix_sum, block_residual, every[-1][1]


class RunMember:
    """A layer of a run past its first: the run's launch covered it."""

    def __init__(self, head: KdaRun, kernel: "WholeLayer"):
        self.head, self.kernel = head, kernel
        self.layer = kernel.layer

    def builds(self) -> list:
        return []

    def caches(self):
        return self.kernel.caches()

    def launch(self, step: "Step", positions, prefix_sum, block_residual, prefix_delta):
        if self.head.issued:
            return prefix_sum, block_residual, prefix_delta
        return self.kernel.launch(
            step, positions, prefix_sum, block_residual, prefix_delta
        )


def deployment_reasons(runner, kernels: "list[WholeLayer]") -> list[str]:
    """Why the run kernel does not serve this deployment (empty: it does). Each
    is the same on every TP rank (config and env only)."""
    checks = (
        (
            getattr(runner, "akr_k1", None) is not None
            or getattr(runner, "akr_k2", None) is not None,
            "amd_kernels K1 / K2 (VLLM_KIMI_AKR_K1 / _K2)",
        ),
        (
            any(k.layer.self_attn.use_kda_replayssm for k in kernels),
            "the ReplaySSM ring",
        ),
        (
            getattr(runner, "k2_tl", None) is not None,
            "the K2 timeline (VLLM_KIMI_SD_K2_TIMELINE)",
        ),
        (bool(runner.fault), "the fault hook"),
    )
    return [why for bad, why in checks if bad]


def run_key(run, kernel: "WholeLayer", width: int, over: dict, bw: bool = False):
    """The ``RunBuild`` of a run whose layers are as ``kernel``'s, at ``width``
    rows: K1's and K2's constants as the separate launches' builds. ``bw``:
    ``kernel`` is a block-write layer that starts the run (``RunBuild.bw``: the
    build's nblocks is the layers' behind it)."""
    from vllm.models.kimi_k3.amd.specialized_decode.levers import KDAK1, lever_on
    from vllm.models.kimi_k3.amd.specialized_decode.mono.attention import kda
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.layers import k2_opt

    layer, runner = kernel.layer, kernel.runner
    attn = layer.self_attn
    base = dict(
        tokens=width,
        qlen=runner.num_spec + 1,
        nblocks=layer.prev_valid_blocks + (1 if bw else 0),
        # the conv state keeps CONV_W - 1 + num_spec entries
        state_len=kda.CONV_W - 1 + runner.num_spec,
        eps=layer.self_attention_res_norm.variance_epsilon,
        out_eps=layer.input_layernorm.variance_epsilon,
        onorm_eps=attn.o_norm.eps,
        lower_bound=attn.gate_lower_bound,
        stream_states=lever_on(KDAK1),
        tiled=kernel.tiled_w_in is not None,
        m_eps=layer.mlp_res_norm.variance_epsilon,
        m_out_eps=layer.post_attention_layernorm.variance_epsilon,
        ln_eps=layer.mlp.routed_expert_norm.variance_epsilon,
        opt=k2_opt(),
        **({"bw": 1} if bw else {}),
    )
    if over.get("handoff") and (width != 8 or runner.num_spec != 7 or runner.dcp != 1):
        over = dict(over, handoff=0)
    # built with the overrides (not ``replace``d after): the fields derived in
    # ``__post_init__`` (lean, dbt, waits, xpad, xbn, inproj) follow an
    # overridden ``opt`` / ``tokens``-dependent knob as the served build does
    return run.RunBuild(**{**base, **over})


def compile_run(run, key, *, dense_lookup=False) -> None:
    """Compiles a run build without launching it (``layers.compile_build``)."""
    import os

    launch = run.build(key, dense_lookup=True) if dense_lookup else run.build(key)
    old = os.environ.get("COMPILE_ONLY")
    os.environ["COMPILE_ONLY"] = "1"
    try:
        launch(*[0] * len(run.ABI.names), stream=torch.cuda.current_stream())
    finally:
        if old is None:
            del os.environ["COMPILE_ONLY"]
        else:
            os.environ["COMPILE_ONLY"] = old


class Runs:
    """The executor's runs: built once the layer kernels of every width exist
    (``install``), it replaces the kernels of the layers in a run."""

    def __init__(self, device, limit: int, stub: bool, over: dict):
        from vllm.models.kimi_k3.amd.specialized_decode.mono import run

        self.limit, self.stub, self.over = limit, stub, over
        self.tables = RunTables(device, run.MAX_LAYERS, run.ROW_WORDS)
        self.k1s: torch.Tensor | None = None
        self.premix_at = 0
        # width -> (runs, layers in runs, KDA layers, layers left out)
        self.stats: dict[int, tuple[int, int, int, tuple[int, ...]]] = {}
        self.heads: dict[int, list[KdaRun]] = {}
        self.said: set[int] = set()  # widths whose engagement line is out

    def engaged(self, width: int) -> None:
        """One line a worker (every TP rank's), at the first run launch."""
        if width in self.said:
            return
        self.said.add(width)
        runs, layers, kda, left = self.stats[width]
        logger.info_once(
            "%s: %d runs, %d layers of %d KDA layers at width %d, %d in their "
            "own launches %s (VLLM_KIMI_SD_RUN=%d, build %s)",
            STUB if self.stub else ON,
            runs,
            layers,
            kda,
            width,
            len(left),
            str(list(left)),
            self.limit,
            str(self.heads[width][0].key),
            scope="process",
        )


def configure_input_packing(heads: list[KdaRun], cpu) -> None:
    """Publish packed descriptors only for groups admitted on every rank."""
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.peer import tp_agree

    enabled = (
        os.getenv("K31_KDA_BF16_PACK") == "1" and cpu is not None and cpu.size() == 8
    )
    if not tp_agree(enabled, cpu):
        return
    from vllm.models.kimi_k3.amd.specialized_decode.mono import run
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.bf16_pack import pack_group

    compiled = {}
    layers: list[int] = []
    for head in heads:
        key = head.key
        eligible = (
            run.can_pack_input(key)
            and head.runner.dcp == 1
            and len(head.layers) in (2, 3)
        )
        if not tp_agree(bool(eligible), cpu):
            continue
        first = head.layer.layer_idx
        candidate = replace(key, packed_input=True)
        if candidate not in compiled:
            try:
                compile_run(run, candidate)
                compiled[candidate] = True
            except Exception as exc:
                logger.warning(
                    "KDA BF16 pack build failed at layer %d (%s)", first, exc
                )
                compiled[candidate] = False
        packed = None
        if compiled[candidate]:
            try:
                packed = pack_group([k.input_weight() for k in head.layers])
                if packed[0].column >= 0:
                    candidate = replace(candidate, pack_column=packed[0].column)
                    compile_run(run, candidate)
            except Exception as exc:
                packed = None
                logger.warning("KDA BF16 pack failed at layer %d (%s)", first, exc)
        # The decoder is rank-local. No peer observes packed data. Every
        # rank must agree on success before any descriptor is published.
        if tp_agree(packed is not None, cpu):
            head.packed_inputs = packed
            head.key = candidate
            layers.extend(k.layer.layer_idx for k in head.layers)
        else:
            logger.info("KDA BF16 pack disabled for run starting at layer %d", first)
        del packed
    logger.info("K31_KDA_BF16_PACK enabled on layers %s", layers)


def _link_handoffs(by, heads, aux, cpu):
    """Defer fused DSA K2's last reduce to the adjacent run's first K1."""
    from vllm.models.kimi_k3.amd.specialized_decode.mono import layer as k2
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.dsa import DsaM1Layer
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.layers import (
        _k2_key,
        compile_build,
    )
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.peer import tp_agree

    built = {}
    linked = []
    join_aux = tp_agree(
        os.getenv("K31_JOIN") == "1" and os.getenv("K31_JOIN_AUX") == "1", cpu
    )
    for head in heads:
        first = head.layer.layer_idx
        if not head.key.handoff or (first in aux and not join_aux):
            continue
        dsa = by.get(first - 1)
        eligible = (
            type(dsa) is DsaM1Layer
            and dsa.width == dsa.q == 8
            and dsa.runner.dcp == 1
            and dsa.key is not None
            and not dsa.key.standalone
            and dsa.pre
            and dsa.front is None
            and len(dsa.chunks) == 1
        )
        if not tp_agree(eligible, cpu):
            continue
        key = _k2_key(dsa.layer, dsa.runner, 8, False, True, dsa.key, uv_bf16=True)
        key = replace(key, reduce=False)
        if key not in built:
            ready = False
            if (
                key.dsa == 2
                and key.experts
                and k2.k2_sent(key)
                and key.opt & k2.OPT_SENT_FINAL
                and key.opt & k2.OPT_FIN_ONE
            ):
                try:
                    compile_build(key)
                    ready = True
                except Exception as err:  # noqa: BLE001 - default to ordinary K2
                    logger.warning(
                        "Kimi FINAL build failed at layer %d (%s)", first - 1, err
                    )
            built[key] = ready
        if tp_agree(built[key], cpu):
            dsa.next_run = head
            dsa.next_snapshot = first in aux
            linked.append(first - 1)
    logger.info("Kimi FINAL handoff from DSA layers %s", linked)


def joined_key(base, entry, count: int):
    """Build only when the exact DSA K2 can share the following KDA run."""
    from vllm.models.kimi_k3.amd.specialized_decode.mono import run

    if (
        count not in (2, 3)
        or not base.handoff
        or not base.dma_in
        or not base.tab
        or not base.omap
        or base.cflag
        or base.ent
        or base.dbg
        or base.timeline
        or base.join
        or base.snapshot
        or base.nblocks <= base.bw
    ):
        return None
    candidate = replace(base, join=2 if entry.dsa_pull else 1)
    # The DCP1 combine does not use the CMB peer offset.
    if replace(entry, m1b_off=0) != run.entry_key(candidate):
        return None
    return candidate


def _can_share(layer, weight, device, *, final=False):
    from vllm.models.kimi_k3.amd.specialized_decode.mono.attention import dsa_pre

    return (
        (layer == 92 if final else layer in dsa_pre.SHARE_LAYERS)
        and weight is not None
        and weight.device == device
        and weight.dtype == torch.bfloat16
        and weight.shape == (2112, 7168)
        and weight.is_contiguous()
    )


def _first_exit_ready(runner, by, aux, run):
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.layers import WholeLayer

    dense, head, member = by.get(0), by.get(1), by.get(2)
    return (
        os.getenv("K31_FIRST_EXIT") == "1"
        and runner.world == 8
        and runner.dcp == 1
        and runner.num_spec == 7
        and runner.first_layer == 0
        and 2 not in aux
        and 3 not in aux
        and isinstance(dense, WholeLayer)
        and dense.dense_tail is not None
        and isinstance(head, KdaRun)
        and not head.owner.stub
        and not head.first
        and head.width == 8
        and head.join_key is None
        and head.packed_inputs is not None
        and [k.layer.layer_idx for k in head.layers] == [1, 2]
        and isinstance(member, RunMember)
        and member.head is head
        and run.can_start_exit(head.key)
    )


def _dense_join(first, head, aux, cpu):
    """After ordinary first-exit admission, try adding the dense pair."""
    from vllm.models.kimi_k3.amd.specialized_decode.mono import run
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.peer import tp_agree

    candidate = None
    if (
        os.getenv("K31_DENSE_JOIN") == "1"
        and first.paired_dense is not None
        and 1 not in aux
    ):
        pair = first.paired_dense[0]
        key = head.exit_key
        if (
            key.pack_column == -1
            and key.gate_norm
            and key.stream_states
            and key.xpad == 15
            and key.pre == 1
            and pair.out_eps == key.out_eps
            and pair.onorm_eps == key.onorm_eps
            and pair.mlp_eps == key.m_eps
            and pair.mlp_out_eps == key.m_out_eps
            and key.lower_bound == -5.0
        ):
            candidate = replace(key, dense_first=True)
    if not tp_agree(candidate is not None, cpu):
        return
    assert candidate is not None
    grid = run.dense_grid_key(candidate) if os.getenv("K31_ROUTE_GRID") == "1" else None
    options = [candidate]
    # The grid changes the number of peer router partials. Every rank
    # must compile the same variant before any rank captures it.
    if tp_agree(grid is not None, cpu):
        assert grid is not None
        options.insert(0, grid)
    for option in options:
        try:
            compile_run(run, option)
            ready = True
        except Exception as exc:
            logger.warning("K31_DENSE_JOIN compilation failed (%s)", exc)
            ready = False
        if tp_agree(ready, cpu):
            first.dense_head = head
            head.dense_exit = option
            logger.info("K31_DENSE_JOIN enabled through DSA 3 projection")
            return


def _w2_mode(w13_mode, cpu):
    """Agree once on W2 scales (1) or scales with grouped issue (2)."""
    from .peer import tp_min

    level = int(os.getenv("K31_W2_SCALE") == "1")
    if level and w13_mode == 1 and os.getenv("K31_W2_GROUP") == "1":
        level = 2
    return tp_min(level, cpu)


def _w2_options(key, ready, cpu, *, grid=False, group=False):
    """Agree on W2 options first. A grid compile failure keeps that ordering."""
    from vllm.models.kimi_k3.amd.specialized_decode.mono import run

    from .peer import tp_agree, tp_min

    wc = replace(key, w2_scale=1)
    # A shifted column can be local to a single rank. All ranks must
    # enter the same sequence of compilation checks, including fallback.
    level = int(ready)
    # TP8 replay only improved on these block counts. Six blocks
    # regressed even though the receive layout was compatible.
    if (
        ready
        and os.getenv("K31_FINAL_SYNC") == "1"
        and wc.nblocks in (4, 7, 8)
        and run.can_overlap_final(wc)
    ):
        level = 2
    agreed = tp_min(level, cpu)
    if not agreed:
        return []
    options = [wc]
    if agreed == 2:
        options.insert(0, replace(wc, final_sync=1))
    # This branch depends on the common startup decision. Check per-group
    # eligibility separately, including rank-local shifted input columns.
    if grid and tp_agree(run.can_route_grid(wc), cpu):
        options.insert(0, replace(options[0], route_grid=1))
    # Add only the best agreed schedule with grouped issue. A failure
    # on any rank resumes the original grid, FINAL and WC1 fallback list.
    # Four-block non-writing joins only improved consistently when
    # combined with both scheduling options. Use the agreed options
    # here since a shifted column may be present on just one rank.
    use_group = (
        wc.nblocks != 4 or wc.bw or (options[0].route_grid and options[0].final_sync)
    )
    # At DSA 43 only one rank has a shifted column. All ranks got
    # the same negative grid vote above. Recheck the full schedule
    # together and leave WC1 as the fallback if any worker declines.
    if (
        grid
        and group
        and wc.ug_scale == 1
        and not use_group
        and not options[0].route_grid
    ):
        joint = replace(wc, w2_group=1, route_grid=1, final_sync=1)
        if tp_agree(
            os.getenv("K31_FINAL_SYNC") == "1" and run.can_route_grid(joint), cpu
        ):
            options.insert(0, joint)
    if group and wc.ug_scale == 1 and use_group:
        options.insert(0, replace(options[0], w2_group=1))
    # Retest after grouping when the first agreement failed. A shifted
    # column may be local to one rank, so branch on the agreed grid
    # decision. Keep grouped W2 as a fallback on a grid compile failure.
    if (
        grid
        and group
        and use_group
        and not options[0].route_grid
        and tp_agree(run.can_route_grid(options[0]), cpu)
    ):
        options.insert(0, replace(options[0], route_grid=1))
    return options


def _reserved_at(run, head, key, device) -> int:
    """Start of the rank-local eight-slot reservation, zero if unavailable."""
    owner = getattr(head, "owner", None)
    at = getattr(owner, "premix_at", 0)
    buf = getattr(owner, "k1s", None)
    if (
        type(at) is int
        and at > 0
        and at % 256 == 0
        and not getattr(owner, "stub", False)
        and len(head.layers) == 3
        and key.join == 2
        and isinstance(buf, torch.Tensor)
        and buf.dtype == torch.uint8
        and buf.device == device
        and buf.is_contiguous()
        and buf.data_ptr() != 0
        and buf.data_ptr() % 256 == 0
        and at + run.PREMIX_BYTES <= buf.nbytes
        and at >= run.k1s_bytes(key)
    ):
        return at
    return 0


def _premix_at(run, head, key, device) -> int:
    return _reserved_at(run, head, key, device) if run.can_premix(key) else 0


def _mx_up_key(run, head, key, first, device):
    if not key.bw:
        candidate = replace(key, up_front=2)
        if not run.can_mx_up(candidate):
            return None
        if run.use_raw_moments(candidate):
            at = _reserved_at(run, head, replace(key, premix_at=0), device)
            end = at + run.PREMIX_BYTES + run.MOMENT_BYTES
            if (
                first != 87
                or at != key.premix_at
                or end >= 1 << 31
                or head.owner.k1s.nbytes < end
            ):
                return None
        return candidate
    if key.bw != 1 or key.premix_at or not run.can_mx_gate(key, first=first):
        return None
    at = _reserved_at(run, head, key, device)
    if not at or at + run.PREMIX_BYTES >= 1 << 31:
        return None
    # Slot seven is reserved for UP. The first seven can host premix.
    panel = at + 7 * run.premix.STRIDE
    candidate = replace(key, up_front=2, write_up_at=panel)
    return candidate if run.can_mx_write_up(candidate) else None


def _mx_up_options(run, key, first, cpu, write_blocks=frozenset()):
    """Choose a common MX UP schedule before compiling any rank."""
    from .peer import tp_min

    level = int(key is not None)
    if key is not None and (
        (first == 87 and run.can_owner_final(key))
        or (
            write_blocks
            and key.nblocks in write_blocks
            and run.can_write_premix(key, first=first)
        )
    ):
        # The layer ID is common to all ranks. Only DSA 87 can use owner
        # FINAL. Writing groups reuse this vote for their premix schedule.
        level = 2
    agreed = tp_min(level, cpu)
    if not agreed:
        return []
    assert key is not None
    # A compile or packing failure on any rank keeps the original MX UP option.
    if agreed == 2:
        if first == 87:
            return [replace(key, owner_final=1), key]
        return [replace(key, write_premix=1), key]
    return [key]


def _selected_blocks(name: str, allowed) -> frozenset[int]:
    """An invalid or empty list disables the whole option."""
    value = os.getenv(name, "")
    if value in ("", "0"):
        return frozenset()
    blocks = value.split(",")
    if not set(blocks).issubset(map(str, allowed)):
        logger.warning("Ignoring unsupported %s=%r", name, value)
        return frozenset()
    return frozenset(map(int, blocks))


def _o_tile_blocks(run) -> frozenset[int]:
    return _selected_blocks("K31_O_TILE", run.O_TILE_BLOCKS)


def _write_premix_blocks() -> frozenset[int]:
    return _selected_blocks("K31_WRITE_PREMIX", range(2, 9))


def _tile_o(run, key, tiles, layers, compiled):
    """The ordinary key and MX tiles have already been admitted on every rank.

    O pointers are rank-local. This permutation changes neither the products
    nor the peer protocol. A shifted rank or a failed allocation can keep
    its original key and descriptors without another TP agreement.
    """
    if not run.can_tile_o(key) or (tiles.first + 1) // 12 + 1 != key.nblocks:
        return key, tiles
    candidate = replace(key, o_tile=1)
    if candidate not in compiled:
        try:
            compile_run(run, candidate)
            compiled[candidate] = True
        except Exception as exc:
            logger.warning("O tile build failed at DSA %d (%s)", tiles.first, exc)
            compiled[candidate] = False
    if compiled[candidate]:
        try:
            return candidate, tiles.with_o(layers)
        except Exception as exc:
            logger.warning("O tile setup failed at DSA %d (%s)", tiles.first, exc)
    return key, tiles


# First DSA -> block count. Select new joins by layer so a writer and a
# non-writer of the same width can roll out independently.
_LSE_EXTRA = {
    11: 2,
    15: 2,
    19: 2,
    23: 3,
    27: 3,
    31: 3,
    47: 5,
    51: 5,
    59: 6,
    63: 6,
    67: 6,
}


def _lse_extra():
    return _selected_blocks("K31_EARLY_LSE_GROUPS", _LSE_EXTRA)


def _early_lse(run, runner, head, key, first, blocks, cpu, extra=frozenset()):
    """Retain the local option unless every rank admits the same retry."""
    from .peer import tp_agree

    candidate = key
    words = None
    nb = {39: 4, 87: 8}.get(first)
    enabled = nb in blocks
    if first in _LSE_EXTRA:
        nb = _LSE_EXTRA[first]
        enabled = first in extra
    if (
        enabled
        and nb == key.nblocks
        and key.bw == int((first + 1) % 12 == 0)
        and run.can_early_lse(key)
    ):
        try:
            if key.bw:
                bare = replace(key, write_up_at=0, write_premix=0, up_front=0)
            else:
                bare = replace(key, premix_at=0)
            at = _reserved_at(run, head, bare, runner.scratch.device)
            if at and at == run.premix_base(key):
                candidate = replace(key, early_lse=1)
                buf = head.owner.k1s
                start = run.EARLY_LSE_AT
                if buf.ndim == 1 and buf.nbytes >= run.k1s_bytes(candidate):
                    tail = buf.narrow(0, start, run.EARLY_LSE_BYTES).view(torch.int32)
                    # A runner owns one allocation. Never attach a second buffer
                    # to an epoch whose embedding can only clear the first.
                    existing = getattr(runner, "early_lse_words", None)
                    if existing is None or existing.data_ptr() == tail.data_ptr():
                        compile_run(run, candidate)
                        words = tail
        except Exception as exc:
            logger.warning("Kimi early LSE unavailable at layer %d (%s)", first, exc)
    if tp_agree(words is not None, cpu):
        assert words is not None
        runner.early_lse_words = words
        return candidate
    return key


def _configure_route_mantissa(by, cpu, compile_run):
    """Install approximate grid ranking only if every TP rank can use it."""
    from vllm.models.kimi_k3.amd.specialized_decode import levers
    from vllm.models.kimi_k3.amd.specialized_decode.mono import run

    from .peer import tp_agree, tp_min

    mode = os.getenv("K31_ROUTE_MANTISSA")
    tilt = os.getenv("K31_ROUTE_TILT")
    requested = 0
    if levers.is_conc1():
        if mode in ("4", "5", "6") and tilt in (None, "0"):
            requested = int(mode)
        if tilt in ("12", "16", "32", "34", "36") and mode in (None, "0"):
            requested = int(tilt)
    chosen = tp_min(requested, cpu)
    if not chosen or not tp_agree(requested == chosen, cpu):
        return
    field = "route_tilt" if chosen in (12, 16, 32, 34, 36) else "route_mantissa"
    name = "K31_" + field.upper()

    staged = []
    variants = {}
    try:
        for i in range(4, 89, 4):
            head = by[i]
            key = head.exit_key
            if key is None:
                break
            if key not in variants:
                candidate = replace(key, **{field: chosen})
                if (
                    run.entry_key(candidate) != run.entry_key(key)
                    or run.k1s_layout(candidate) != run.k1s_layout(key)
                    or run.exit_build(candidate) != run.exit_build(key)
                ):
                    break
                compile_run(run, candidate)
                variants[key] = candidate
            staged.append((head, variants[key]))
    except Exception as exc:
        logger.warning("Kimi approximate ranking unavailable (%s)", exc)
    if not tp_agree(len(staged) == 22, cpu):
        logger.warning("%s=%d unavailable, keeping exact grid", name, chosen)
        return
    for head, candidate in staged:
        head.exit_key = candidate
    logger.info("%s=%d admitted on 22 TP8 groups", name, chosen)


def configure_exits(runner, by, cpu, aux):
    """Append one scored DSA projection to each compatible group."""
    from vllm.models.kimi_k3.amd.specialized_decode.mono import run
    from vllm.models.kimi_k3.amd.specialized_decode.mono.attention import dsa_pre
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.dsa import DsaM1Layer
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.peer import tp_agree, tp_min
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.tiled import K2Tiles

    from .mx_input import EXTRA_BYTES, pack_inputs
    from .mx_up import MXUp
    from .tiled import MX_GROUP_BYTES, O_GROUP_BYTES
    from .w2_scale import W2Scales
    from .w13_scale import W13Scales, agreed_mode

    if not tp_agree(os.getenv("K31_JOIN_EXIT") == "1" and runner.pull is not None, cpu):
        return
    scratch = torch.zeros(
        dsa_pre.scratch_bytes(
            dsa_pre.DsaPreBuild(
                tokens=8, nblocks=8, delta=True, idx=True, score_ctas=256
            )
        ),
        dtype=torch.uint8,
        device=runner.scratch.device,
    )
    compiled = {}
    linked: list[int] = []
    shared: list[int] = []
    # All ranks choose the same layout before any descriptor can reference it.
    tile = tp_agree(os.getenv("K31_K2_TILE") == "2", cpu)
    ahead = tile and tp_agree(os.getenv("K31_AR_AHEAD") == "1", cpu)
    write = ahead and tp_agree(os.getenv("K31_AR_WRITE") == "1", cpu)
    mode = agreed_mode(cpu, logger) if ahead else 0
    down_mode = mode and _w2_mode(mode, cpu)
    grid = bool(down_mode) and tp_agree(
        os.getenv("K31_ROUTE_GRID") == "1" and cpu is not None and cpu.size() == 8, cpu
    )
    premix = tp_agree(os.getenv("K31_AR_PREMIX") == "1", cpu)
    mx = (premix or write) and tp_agree(
        os.getenv("K31_K1_MXFP8") == "1"
        and cpu is not None
        and cpu.size() == 8
        and runner.world == 8
        and runner.dcp == 1,
        cpu,
    )
    gate = mx and tp_agree(os.getenv("K31_K2_MXFP8") == "1", cpu)
    up = gate and premix and tp_agree(os.getenv("K31_UP_MXFP8") == "1", cpu)
    o_blocks = _o_tile_blocks(run) if up else frozenset()
    lse_blocks = _selected_blocks("K31_EARLY_LSE", (4, 8)) if up else frozenset()
    lse_extra = _lse_extra() if up else frozenset()
    early_lse = up and tp_agree(bool(lse_blocks or lse_extra), cpu)
    lse_groups: list[int] = []
    write_blocks = _write_premix_blocks() if up and write else frozenset()
    write_groups: list[int] = []
    o_groups: list[int] = []
    up_groups: list[tuple[int, int]] = []
    up_bytes = 0
    gate_groups: list[int] = []
    mx_groups: list[int] = []
    mx_writes: list[int] = []
    premixed: list[int] = []
    gridded: list[int] = []
    down_packed: list[int] = []
    overlapped: list[int] = []
    grouped: list[int] = []
    down_bytes = 0
    packed: list[int] = []
    scale_bytes = 0
    early: list[int] = []
    retained = 0
    first_ready = tp_agree(_first_exit_ready(runner, by, aux, run), cpu)
    for i in sorted(by):
        head = by[i]
        if not isinstance(head, KdaRun):
            continue
        first = i == 1 and first_ready
        front = head.key if first else head.join_key
        if front is None:
            continue
        j = head.layers[-1].layer.layer_idx + 1
        dsa = by.get(j)
        candidate = None
        if (
            j not in aux
            and type(dsa) is DsaM1Layer
            and dsa.pre
            and dsa.front is None
            and dsa.pair_iq
            and dsa.width == dsa.q == 8
            and len(dsa.chunks) == 1
            and not dsa.layer.is_block_write_layer
            and (first or front.join == 2)
            and front.reorder == 1
        ):
            pre = dsa._pre_key(True, score=True)
            key = replace(front, exit_pre=pre.iw_scale)
            if pre.iw_scale > 0 and run.exit_build(key) == pre:
                candidate = key
        # One CPU collective, including when sharing is disabled. A
        # missing reservation or unsuitable matrix keeps the ordinary exit.
        offset = getattr(runner, "share_off", 0)
        level = int(candidate is not None)
        if (
            candidate is not None
            and candidate.inline_top
            and offset
            and runner.world == 8
            and runner.dcp == 1
            and dsa.tiled_pre is not None
            and _can_share(j, dsa.tiled_pre.get("w_qkv"), runner.scratch.device)
        ):
            level = 2
        level = tp_min(level, cpu)
        if not level:
            continue
        assert candidate is not None  # A nonzero minimum requires local support.
        options = [candidate]
        layers: list[Any] = []
        tiles = None
        scales = None
        down = None
        if level == 2:
            shared_key = replace(candidate, share_off=offset)
            options.insert(0, shared_key)
            if tile:
                producer = by.get(i - 1)
                if (
                    run.use_exit_regs(shared_key)
                    and shared_key.omap
                    and type(producer) is DsaM1Layer
                    and producer.next_run is head
                    and len(head.layers) == 3
                ):
                    try:
                        layers = [producer.layer, *(k.layer for k in head.layers)]
                        tiles = K2Tiles.prepare(
                            layers, runner.rank, runner.scratch.device
                        )
                    except (AttributeError, TypeError, ValueError, RuntimeError) as exc:
                        logger.warning("K2 tile setup failed at layer %d (%s)", i, exc)
                if tp_agree(tiles is not None, cpu):
                    tiled = replace(shared_key, k2tile=2)
                    options.insert(0, tiled)
                    if ahead and tp_agree(run.can_ar_ahead(tiled, write=write), cpu):
                        options.insert(0, replace(tiled, ar_ahead=1))
        if mode and level == 2:
            if tiles is not None and run.can_pack_w13(options[0]):
                try:
                    scales = W13Scales.prepare(layers, mode, runner.scratch.device)
                except (AttributeError, TypeError, ValueError, RuntimeError) as exc:
                    logger.warning("W13 scale setup failed at layer %d (%s)", i, exc)
            if tp_agree(scales is not None, cpu):
                options.insert(0, replace(options[0], ug_scale=mode))
                if down_mode:
                    if run.can_pack_w2(options[0]):
                        try:
                            down = W2Scales.prepare(
                                layers, scales, runner.scratch.device
                            )
                        except (
                            AttributeError,
                            TypeError,
                            ValueError,
                            RuntimeError,
                        ) as exc:
                            logger.warning(
                                "W2 scale setup failed at layer %d (%s)", i, exc
                            )
                    extra = _w2_options(
                        options[0],
                        down is not None,
                        cpu,
                        grid=grid,
                        group=down_mode == 2,
                    )
                    if extra:
                        options[:0] = extra
                    else:
                        down = None
            else:
                scales = None
        if premix and not first:
            # Every rank votes, including those with a local column shift or
            # allocation failure. Preserve the existing fallback order.
            at = _premix_at(run, head, options[0], runner.scratch.device)
            if tp_agree(bool(at), cpu):
                options.insert(0, replace(options[0], premix_at=at))
        if (
            mx
            and not first
            and tp_agree(
                (bool(options[0].premix_at) or (write and options[0].bw == 1))
                and run.can_mx_input(options[0])
                and head.packed_inputs is not None
                and head.key.packed_input
                and head.key.pack_column == options[0].pack_column
                and head.table_rows is None
                and head.exit_key is None,
                cpu,
            )
        ):
            options.insert(0, replace(options[0], mx_input=1))
            if gate and tp_agree(
                tiles is not None and run.can_mx_gate(options[0], first=i - 1), cpu
            ):
                options.insert(0, replace(options[0], mx_gate=1))
                if up:
                    # Only one rank may have a shifted column. Both the
                    # original and shifted descriptors read the MX suffix.
                    up_key = _mx_up_key(
                        run, head, options[0], i - 1, runner.scratch.device
                    )
                    options[:0] = _mx_up_options(run, up_key, i - 1, cpu, write_blocks)
        for option in options:
            if option not in compiled:
                try:
                    compile_run(run, option)
                    compiled[option] = True
                except Exception as err:
                    logger.warning(
                        "Kimi projection join failed at layer %d (%s)", j, err
                    )
                    compiled[option] = False
            if tp_agree(compiled[option], cpu):
                packed_up = None
                if option.up_front:
                    try:
                        packed_up = MXUp.prepare(
                            layers, runner.rank, runner.scratch.device, option.up_front
                        )
                    except Exception as exc:
                        logger.warning("K2 MX up setup failed at layer %d (%s)", i, exc)
                    if not tp_agree(packed_up is not None, cpu):
                        del packed_up
                        continue
                candidate_tiles = tiles
                if option.mx_gate:
                    # Keep the original tiles intact until the K1 and K2
                    # allocations both succeed on all ranks.
                    candidate_tiles = None
                    try:
                        assert tiles is not None
                        candidate_tiles = tiles.with_mx()
                    except Exception as exc:
                        logger.warning("K2 MX setup failed at layer %d (%s)", i, exc)
                    if not tp_agree(candidate_tiles is not None, cpu):
                        del candidate_tiles, packed_up
                        continue
                if option.mx_input:
                    # Do not change a descriptor until all three allocations
                    # and the local decoder have succeeded on every rank.
                    prepared = None
                    try:
                        prepared = pack_inputs(head, runner.scratch.device)
                    except Exception as exc:
                        logger.warning("K1 MX setup failed at layer %d (%s)", i, exc)
                    if not tp_agree(prepared is not None, cpu):
                        del prepared, candidate_tiles, packed_up
                        continue
                    assert prepared is not None
                    head.packed_inputs = prepared
                    head.owner.tables.keep.extend(p.row.data for p in prepared)
                    mx_groups.append(i - 1)
                    if option.bw:
                        mx_writes.append(i - 1)
                if option.up_front and option.nblocks in o_blocks:
                    assert candidate_tiles is not None
                    option, candidate_tiles = _tile_o(
                        run, option, candidate_tiles, layers, compiled
                    )
                    if option.o_tile:
                        o_groups.append(i - 1)
                # O tiling can fail locally. Enter the vote even on those ranks.
                if early_lse and (i - 1 in (39, 87) or i - 1 in _LSE_EXTRA):
                    option = _early_lse(
                        run, runner, head, option, i - 1, lse_blocks, cpu, lse_extra
                    )
                    if option.early_lse:
                        lse_groups.append(i - 1)
                head.w13_scales = scales if option.ug_scale else None
                if head.w13_scales is not None:
                    # A graph can retain descriptor addresses after recapture.
                    head.owner.tables.keep.append(head.w13_scales.data)
                    scale_bytes += head.w13_scales.data.nbytes
                    packed.append(i - 1)
                head.w2_scales = down if option.w2_scale else None
                if head.w2_scales is not None:
                    head.owner.tables.keep.append(head.w2_scales.data)
                    down_bytes += head.w2_scales.data.nbytes
                    down_packed.append(i - 1)
                if premix and option.premix_at:
                    premixed.append(i - 1)
                if write_blocks and option.write_premix:
                    write_groups.append(i - 1)
                if option.final_sync:
                    overlapped.append(i - 1)
                if option.w2_group:
                    grouped.append(i - 1)
                if option.route_grid:
                    gridded.append(i - 1)
                head.mx_up = packed_up
                if packed_up is not None:
                    head.owner.tables.keep.append(packed_up.data)
                    up_bytes += packed_up.data.nbytes
                    up_groups.append((i - 1, packed_up.mode))
                head.k2_tiles = candidate_tiles if option.k2tile else None
                if option.mx_gate:
                    assert head.k2_tiles is not None
                    head.owner.tables.keep.extend(
                        dst.tensor
                        for row in head.k2_tiles.layers
                        for _, dst in row.values()
                    )
                    gate_groups.append(i - 1)
                if head.k2_tiles is not None:
                    retained += head.k2_tiles.nbytes
                if option.ar_ahead:
                    early.append(i - 1)
                head.exit_key = option
                head.exit_layer = dsa
                head.exit_scratch = scratch
                if first:
                    _dense_join(by[0], head, aux, cpu)
                linked.append(j)
                if option.share_off:
                    shared.append(j)
                break
    _configure_route_mantissa(by, cpu, compile_run)
    from .final import configure_final

    configure_final(runner, by, cpu, aux)
    if lse_blocks or lse_extra:
        logger.info("K31_EARLY_LSE enabled on DSA groups %s", lse_groups)
    if up:
        logger.info(
            "K31_UP_MXFP8=1 added %.3f GiB per rank for (DSA, mode) %s",
            up_bytes / 2**30,
            up_groups,
        )
    if gate:
        logger.info(
            "K31_K2_MXFP8=1 added %.3f GiB per rank for DSA groups %s",
            len(gate_groups) * MX_GROUP_BYTES / 2**30,
            gate_groups,
        )
    if mx:
        logger.info(
            "K31_K1_MXFP8=1 added %.3f GiB per rank for DSA groups %s",
            3 * len(mx_groups) * EXTRA_BYTES / 2**30,
            mx_groups,
        )
        if write:
            logger.info("K31_K1_MXFP8=1 block-write groups %s", mx_writes)
    if premix:
        logger.info("K31_AR_PREMIX=1 enabled on DSA groups %s", premixed)
    if write_blocks:
        logger.info(
            "K31_WRITE_PREMIX=%s enabled on DSA groups %s",
            ",".join(map(str, sorted(write_blocks))),
            write_groups,
        )
    if mode:
        logger.info(
            "K31_W13_SCALE=%d retained %.3f GiB per rank for DSA groups %s",
            mode,
            scale_bytes / 2**30,
            packed,
        )
    if os.getenv("K31_FINAL_SYNC") == "1":
        logger.info("K31_FINAL_SYNC=1 overlapped FINAL on DSA groups %s", overlapped)
    if os.getenv("K31_W2_GROUP") == "1":
        logger.info("K31_W2_GROUP=1 grouped W2 issue on DSA groups %s", grouped)
    if os.getenv("K31_ROUTE_GRID") == "1":
        logger.info(
            "K31_ROUTE_GRID=1 using eight router waves on DSA groups %s", gridded
        )
    if down_mode:
        logger.info(
            "K31_W2_SCALE=1 retained %.3f GiB per rank for DSA groups %s",
            down_bytes / 2**30,
            down_packed,
        )
    if ahead:
        logger.info("K31_AR_AHEAD precomputed AttnRes for DSA groups %s", early)
    if o_blocks:
        logger.info(
            "K31_O_TILE rank %d retained %d MiB for DSA groups %s",
            runner.rank,
            len(o_groups) * O_GROUP_BYTES // 2**20,
            o_groups,
        )
    if tile:
        logger.info("K31_K2_TILE=2 retained %.3f GiB per rank", retained / 2**30)
    logger.info("K31_JOIN_EXIT compiled DSA projection layers %s", linked)
    if shared:
        logger.info("K31_SHARE_EXIT shared DSA projection layers %s", shared)


def configure_joins(runner, by, cpu, aux=()):
    """After pull setup, compile one variant for each eligible FINAL edge."""
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.dsa import (
        DsaM1Layer,
        verify_on,
    )
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.layers import _k2_key
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.peer import tp_agree

    enabled = (
        os.getenv("K31_JOIN") == "1"
        and runner.akr_k2 is None
        and runner.k2_tl is None
        and not runner.fault
        and not verify_on()
    )
    if not tp_agree(enabled, cpu):
        return
    from vllm.models.kimi_k3.amd.specialized_decode.mono import run

    digest = ""
    if (
        os.getenv("K31_INLINE_PAIR4") == "1"
        and runner.pull is not None
        and runner.pull.fused
    ):
        try:
            digest = run.inline_digest()
        except (OSError, ValueError) as exc:
            logger.warning("Inline Pair4 bitcode unavailable (%s)", exc)
    if not tp_agree(bool(digest), cpu):
        digest = ""

    compiled = {}
    linked: list[int] = []
    inline: list[int] = []
    # _link_handoffs excluded unsupported shapes and stubs and obtained
    # rank agreement on every next_run, including snapshot boundaries.
    for i in sorted(by):
        dsa = by[i]
        if type(dsa) is not DsaM1Layer or dsa.next_run is None:
            continue
        head = dsa.next_run
        entry = _k2_key(dsa.layer, runner, 8, False, True, dsa.key, uv_bf16=True)
        entry = replace(entry, reduce=False, dsa_pull=runner.pull is not None)
        key = joined_key(head.key, entry, len(head.layers))
        if not tp_agree(key is not None, cpu):
            continue
        if dsa.next_snapshot:
            key = replace(key, snapshot=1)
        # Compile before capture. Any failed rank keeps this edge on
        # the ordinary publisher and attempts the original joined build.
        candidates = [key]
        if digest and tp_agree(key.join == 2 and bool(dsa.score_ctas), cpu):
            candidates.insert(0, replace(key, inline_top=digest))
        for candidate in candidates:
            if candidate not in compiled:
                try:
                    compile_run(run, candidate)
                    compiled[candidate] = True
                except Exception as err:
                    logger.warning(
                        "Kimi joined DSA build failed at layer %d (%s)", i, err
                    )
                    compiled[candidate] = False
            if tp_agree(compiled[candidate], cpu):
                head.join_key = candidate
                linked.append(i)
                if candidate.inline_top:
                    inline.append(i)
                break
    if digest:
        logger.info("K31_INLINE_PAIR4 compiled DSA layers %s", inline)
    logger.info(
        "K31_JOIN compiled DSA layers %s (pull=%s)", linked, runner.pull is not None
    )
    configure_exits(runner, by, cpu, aux)


def install(decode, kinds: dict[int, str]) -> Runs | None:
    """``VLLM_KIMI_SD_RUN``: groups the KDA layers of every narrow width into
    runs, compiles the runs' builds and puts ``KdaRun`` / ``RunMember`` in
    place of their ``WholeLayer`` kernels (``decode.kernels``). None: no runs
    (the switch is off, or the fallback line says why). Collective: every TP
    rank calls it at the same point and takes the same decisions."""
    import vllm.envs as envs
    from vllm.distributed import get_tp_group
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.layers import WholeLayer
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.peer import tp_agree

    limit = run_limit()
    if not limit:
        return None
    runner, backbone = decode.runner, decode.backbone
    cpu = get_tp_group().cpu_group
    widths = [
        w
        for w in decode.config.widths
        if any(isinstance(k, WholeLayer) for k in decode.kernels[w].values())
    ]
    if not widths:
        logger.info("%s: no width runs K1 / K2 launches; separate launches", OFF)
        return None
    ref = {
        i: k
        for i, k in decode.kernels[widths[0]].items()
        if i in kinds and isinstance(k, WholeLayer)
    }
    why = deployment_reasons(runner, list(ref.values()))
    run: Any = None
    over: dict = {}
    if not why:
        try:
            from vllm.models.kimi_k3.amd.specialized_decode.mono import run

            over = build_overrides({f.name for f in fields(run.RunBuild)})
        except Exception as exc:  # no run kernel in this tree, a bad ovexcide
            why = [f"{type(exc).__name__}: {exc}"]
    if not tp_agree(not why, cpu):
        logger.info(
            "%s: %s; separate launches",
            OFF,
            "; ".join(why) if why else "another TP rank refused",
        )
        return None
    stub = envs.VLLM_KIMI_SD_RUN_STUB
    # the layers the stock loop reads the stream after (DSpark's captures)
    aux = set(getattr(backbone, "aux_hidden_state_layers", ()))
    breaks = {i for i in ref if i + 1 in aux}
    writes = {i for i, k in ref.items() if k.layer.is_block_write_layer}
    # the kernel takes a block-write layer as a run's first (``RunBuild.bw``)
    write_first = bool(getattr(run, "BLOCK_WRITE", False))
    first = writes if write_first else set()
    keys0 = {i: run_key(run, k, widths[0], over, i in first) for i, k in ref.items()}
    groups = run_groups(
        kinds,
        min(limit, run.MAX_LAYERS),
        writes,
        breaks,
        # Compare both builds under the first layer's write policy.
        # Clearing bw on the leader cannot recover options (group_heads)
        # already disabled by RunBuild for the entire write-first run.
        lambda i, j: keys0[i] == (replace(keys0[j], bw=1) if i in first else keys0[j]),
        write_first=write_first,
    )
    runs = Runs(runner.scratch.device, limit, stub, over)
    k1s = 0
    for w in widths:
        by = decode.kernels[w]
        keys = {g: run_key(run, by[g[0]], w, over, g[0] in first) for g in groups}
        ok: dict = {}
        # a build a key, compiled before memory profiling as the layers' are;
        # in one order on every rank (``tp_agree`` is collective)
        for key in sorted(set(keys.values()), key=repr):
            err = None
            if not stub:
                try:
                    compile_run(run, key)
                except Exception as e:  # noqa: BLE001 - any build error falls back
                    err = e
            ok[key] = tp_agree(err is None, cpu)
            if not ok[key]:
                what = "another TP rank's build"
                if err is not None:
                    what = f"{type(err).__name__}: {err}"
                logger.info(
                    "%s at width %d, nblocks %d (%s); separate launches there",
                    OFF,
                    w,
                    key.nblocks,
                    what,
                )
        heads = []
        for g in groups:
            if not ok[keys[g]]:
                continue
            head = KdaRun(runs, [by[i] for i in g], keys[g])
            by[g[0]] = head
            for i in g[1:]:
                by[i] = RunMember(head, by[i])
            heads.append(head)
            k1s = max(k1s, run.k1s_bytes(keys[g]))
        if not heads:
            continue
        inrun = sum(len(h.layers) for h in heads)
        left = tuple(sorted(i for i, k in by.items() if isinstance(k, WholeLayer)))
        runs.heads[w] = heads
        if not stub and w == 8:
            configure_input_packing(heads, cpu)
        if over.get("handoff") and not stub and w == 8:
            _link_handoffs(by, heads, aux, cpu)
        runs.stats[w] = (len(heads), inrun, len(ref), left)
    if not runs.heads:
        logger.info("%s: no run of 2 .. %d KDA layers; separate launches", OFF, limit)
        return None
    # K1 can start while CTAs still poll K2 in the runner's scratch.
    # Reserve a separate tail once after the maximum across all widths.
    # This tensor stays owned by Runs through capture and graph replay.
    if not stub and 8 in runs.heads and os.getenv("K31_AR_PREMIX") == "1":
        at = (k1s + 255) // 256 * 256
        # An unavailable NB8 suffix must not disable the other premix groups.
        extra = (run.MOMENT_BYTES, 0) if os.getenv("K31_UP_MXFP8") == "1" else (0,)
        if (
            at == 848640
            and extra[0]
            and (_selected_blocks("K31_EARLY_LSE", (4, 8)) or _lse_extra())
        ):
            # Try the enlarged tail first. Preserve both previous fallbacks.
            end = run.EARLY_LSE_AT + run.EARLY_LSE_BYTES
            extra = (end - at - run.PREMIX_BYTES, *extra)
        for size in extra:
            try:
                runs.k1s = torch.zeros(
                    at + run.PREMIX_BYTES + size,
                    dtype=torch.uint8,
                    device=runner.scratch.device,
                )
                runs.premix_at = at
                break
            except torch.OutOfMemoryError as exc:
                logger.warning("Kimi premix reservation failed (%s)", exc)
    if runs.k1s is None:
        runs.k1s = torch.zeros(k1s, dtype=torch.uint8, device=runner.scratch.device)
    return runs

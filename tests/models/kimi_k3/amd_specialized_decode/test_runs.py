# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi-K3's specialized decode, KDA runs (``VLLM_KIMI_SD_RUN``) on CPU: the
grouping, the switches, the descriptor tables' deferred write, the launch of a
run and its fallbacks. The run kernel itself is launched by a recorder."""

from types import SimpleNamespace

import pytest
import torch
from vllm.transformers_utils.configs.kimi_linear import KimiLinearConfig

from vllm.models.kimi_k3.amd.specialized_decode.runtime import (
    FFN,
    WHOLE,
    layer_kinds,
)
from vllm.models.kimi_k3.amd.specialized_decode.runtime import runs as runs_mod
from vllm.models.kimi_k3.amd.specialized_decode.runtime.decode import (
    SpecializedDecode,
    Step,
)
from vllm.models.kimi_k3.amd.specialized_decode.runtime.runs import (
    KdaRun,
    RunMember,
    RunTables,
    build_overrides,
    run_groups,
    run_limit,
)


def _k31_kinds():
    """Kimi-K3.1's kernel layers: layer 0 stock, K K D, 22 x K K K D, D."""
    dsa = {i for i in range(93) if i % 4 == 3} | {92}
    config = KimiLinearConfig(
        num_hidden_layers=93,
        attn_res_block_size=12,
        num_experts=896,
        first_k_dense_replace=1,
        linear_attn_config={
            "kda_layers": [i + 1 for i in range(93) if i not in dsa],
            "full_attn_layers": [i + 1 for i in sorted(dsa)],
        },
    )
    return layer_kinds(config)


WRITES = set(range(12, 93, 12))


def test_runs_follow_the_k31_pattern():
    kinds = _k31_kinds()
    assert sum(k == WHOLE for k in kinds.values()) == 68
    runs = run_groups(kinds, 3, WRITES, write_first=True)
    assert runs[0] == (1, 2) and runs[1] == (4, 5, 6) and runs[-1] == (88, 89, 90)
    assert len(runs) == 23 and sum(map(len, runs)) == 68
    # a block-write layer starts its run
    assert all(r[0] in WRITES for r in runs if WRITES & set(r))
    assert (12, 13, 14) in runs


def test_block_write_layers_keep_their_launches_without_the_prefix_restart():
    runs = run_groups(_k31_kinds(), 3, WRITES)
    assert len(runs) == 23 and sum(map(len, runs)) == 61
    assert not WRITES & {i for r in runs for i in r}
    assert (13, 14) in runs and (4, 5, 6) in runs


@pytest.mark.parametrize(
    "limit, runs, layers",
    [(0, 0, 0), (1, 0, 0), (2, 23, 46), (3, 23, 68), (16, 23, 68)],
)
def test_run_length_follows_the_switch(limit, runs, layers):
    got = run_groups(_k31_kinds(), limit, WRITES, write_first=True)
    assert len(got) == runs and sum(map(len, got)) == layers
    assert all(2 <= len(r) <= max(limit, 2) for r in got)


def test_a_long_stretch_splits_at_the_limit():
    kinds = {i: WHOLE for i in range(1, 8)}
    assert run_groups(kinds, 3) == [(1, 2, 3), (4, 5, 6)]
    assert run_groups(kinds, 4) == [(1, 2, 3, 4), (5, 6, 7)]


def test_runs_end_where_the_stream_is_read_and_where_builds_differ():
    kinds = {1: WHOLE, 2: WHOLE, 3: WHOLE, 4: FFN, 5: WHOLE, 6: WHOLE, 7: WHOLE}
    # an aux hidden state after layer 2: it ends its run
    assert run_groups(kinds, 3, breaks={2}) == [(1, 2), (5, 6, 7)]
    assert run_groups(kinds, 3, breaks={1}) == [(2, 3), (5, 6, 7)]
    # layers 6 and 7 run another build than layer 5
    assert run_groups(kinds, 3, same=lambda i, j: (i < 6) == (j < 6)) == [
        (1, 2, 3),
        (6, 7),
    ]


def test_the_switch(monkeypatch):
    monkeypatch.delenv("VLLM_KIMI_SD_RUN", raising=False)
    assert run_limit() == 0
    for value, want in (("0", 0), ("1", 0), ("2", 2), ("3", 3)):
        monkeypatch.setenv("VLLM_KIMI_SD_RUN", value)
        assert run_limit() == want


def test_build_overrides(monkeypatch):
    names = {"late", "tail", "cflag"}
    monkeypatch.delenv("VLLM_KIMI_SD_RUN_BUILD", raising=False)
    assert build_overrides(names) == {}
    monkeypatch.setenv("VLLM_KIMI_SD_RUN_BUILD", "late=2, tail=1")
    assert build_overrides(names) == {"late": 2, "tail": 1}
    for bad in ("nope=1", "late", "late=x"):
        monkeypatch.setenv("VLLM_KIMI_SD_RUN_BUILD", bad)
        with pytest.raises(ValueError, match="VLLM_KIMI_SD_RUN_BUILD"):
            build_overrides(names)
    # the step's shape and the checks-only fields are not build knobs
    for shape in (
        "tokens=8",
        "nblocks=3",
        "dbg=1",
        "timeline=1",
        "bw=1",
        "join=2",
        "snapshot=1",
        "terminal=1",
        "inline_top=1",
        "share_off=16384",
        "packed_input=1",
        "pack_column=74",
    ):
        monkeypatch.setenv("VLLM_KIMI_SD_RUN_BUILD", shape)
        with pytest.raises(ValueError, match="VLLM_KIMI_SD_RUN_BUILD"):
            build_overrides(
                names
                | {
                    "tokens",
                    "nblocks",
                    "dbg",
                    "timeline",
                    "bw",
                    "join",
                    "snapshot",
                    "terminal",
                    "inline_top",
                    "share_off",
                    "packed_input",
                    "pack_column",
                }
            )


def test_lossless_input_pack_rejects_overflow_and_stale_sources():
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.bf16_pack import PackedInput

    weight = torch.zeros((6288, 7168), dtype=torch.bfloat16)
    bits = weight.view(torch.int16)
    bits[-1, -2:] = torch.tensor([4095, -32768], dtype=torch.int16)
    packed = PackedInput.prepare(weight)
    assert packed.for_weight(weight).nbytes == 22008 * 848 * 4
    with pytest.raises(RuntimeError, match="changed"):
        packed.for_weight(weight.view_as(weight))
    bits[-1, -2] = 4096
    with pytest.raises(RuntimeError, match="changed"):
        packed.for_weight(weight)
    with pytest.raises(ValueError, match="span"):
        PackedInput.prepare(weight)


def test_lossless_input_pack_retries_the_whole_group():
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.bf16_pack import (
        pack_group,
    )

    ordinary = torch.zeros((6288, 7168), dtype=torch.bfloat16)
    outlier = torch.zeros_like(ordinary)
    row = outlier.view(torch.int16)[-1, -128:]
    row.fill_(4383)
    row[117] = -32768  # negative zero, 4095 counts from the maximum after bias
    first, last = pack_group([ordinary, outlier])
    assert first.column == last.column == 117
    assert first.for_weight(ordinary, 117) is first.data
    with pytest.raises(RuntimeError, match="column"):
        last.for_weight(outlier, 116)

    # The first layer fitted before the retry. Biasing it would overflow
    # a halfword despite a small range, so the whole group must fail.
    ordinary.view(torch.int16)[0, :128] = 32480
    with pytest.raises(ValueError, match="15 bits"):
        pack_group([ordinary, outlier])
    row[0] = 4384
    with pytest.raises(ValueError, match="12 bits"):
        pack_group([outlier])


@pytest.fixture
def capturing(monkeypatch):
    """Whether the stream is in a capture (a CPU stand-in)."""
    state = SimpleNamespace(on=False)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: state.on)
    return state


def test_tables_of_a_capture_are_written_after_it(capturing):
    tables = RunTables(torch.device("cpu"), 4, 6)
    eager = tables.take()
    tables.write(eager, [[1] * 6])
    assert eager[0].tolist() == [1] * 6 and not tables.pending
    capturing.on = True
    a, b = tables.take(), tables.take()
    assert a.data_ptr() not in (b.data_ptr(), eager.data_ptr())
    tables.defer(a, [[2] * 6, [3] * 6])
    tables.defer(b, [[4] * 6])
    # nothing is written inside the capture
    assert tables.flush() == 0 and len(tables.pending) == 2
    assert not a.any() and not b.any()
    capturing.on = False
    assert tables.flush() == 2 and not tables.pending
    assert a[:2].tolist() == [[2] * 6, [3] * 6] and b[0].tolist() == [4] * 6
    assert tables.flush() == 0


def test_tables_never_run_out(capturing):
    tables = RunTables(torch.device("cpu"), 2, 3)
    seen = set()
    for i in range(3 * RunTables.CHUNK):
        capturing.on = i % 2 == 0
        t = tables.take()
        assert t.shape == (2, 3) and t.dtype == torch.int64
        seen.add(t.data_ptr())
        del t  # a captured launch keeps the address only
    assert len(seen) == 3 * RunTables.CHUNK


class _Whole:
    """A layer's own kernel (``layers.WholeLayer``): records its launch."""

    def __init__(self, idx, log, state_len=10):
        self.layer = SimpleNamespace(layer_idx=idx)
        self.runner = SimpleNamespace(
            step_begin=lambda: log.append("epoch"),
            launch_args=lambda: {},
            peer_args=lambda: {},
        )
        self.width, self.first, self.log = 8, idx == 1, log
        self.state = torch.zeros(4, 6, state_len)

    def builds(self):
        return [("k1", self.layer.layer_idx), ("k2", self.layer.layer_idx)]

    def caches(self):
        return self.state, None

    def launch(self, step, positions, prefix, blocks, delta):
        self.log.append(("sep", self.layer.layer_idx))
        return prefix, blocks, ("out", self.layer.layer_idx)


def _run(monkeypatch, log, layers=(1, 2, 3), stub=False):
    """A run over ``layers`` whose rows and kernel launch are recorded."""
    pytest.importorskip("flydsl")
    from vllm.models.kimi_k3.amd.specialized_decode.mono import run

    owner = SimpleNamespace(
        tables=RunTables(torch.device("cpu"), run.MAX_LAYERS, run.ROW_WORDS),
        k1s=torch.zeros(8, dtype=torch.uint8),
        stub=stub,
        engaged=lambda width: log.append(("engaged", width)),
    )
    kernels = [_Whole(i, log) for i in layers]
    head = KdaRun(owner, kernels, SimpleNamespace(state_len=10))  # type: ignore
    monkeypatch.setattr(
        KdaRun,
        "rows",
        lambda self, step, prefix, blocks, delta, out, every=None: [
            [
                k.layer.layer_idx,
                id(prefix),
                id(out) if out is not None and k is self.layers[-1] else 0,
            ]
            + [0] * (run.ROW_WORDS - 3)
            for k in self.layers
        ],
    )
    monkeypatch.setattr(
        run,
        "run_launch",
        lambda key, *, table, nlayers, k1s, **kw: log.append(("run", table, nlayers)),
    )
    members = [RunMember(head, k) for k in kernels[1:]]
    return head, members, owner


def test_a_run_is_one_launch_and_its_other_layers_pass_through(monkeypatch, capturing):
    log: list = []
    head, members, owner = _run(monkeypatch, log)
    prefix, blocks, delta = torch.zeros(8, 4), torch.zeros(8, 2, 4), torch.ones(8, 4)
    got = head.launch(None, None, prefix, blocks, delta)
    assert got[0] is prefix and got[1] is blocks and got[2].shape == prefix.shape
    for m in members:
        # nothing between a run's layers exists outside the kernel
        assert m.launch(None, None, *got) == got
    assert [e[0] if isinstance(e, tuple) else e for e in log] == [
        "engaged",
        "epoch",
        "run",
    ]
    _, table, n = log[-1]
    assert n == 3 and table is head.table
    # an eager launch wrote its rows at once
    assert table[:3, 0].tolist() == [1, 2, 3] and not owner.tables.pending
    assert table[2, 2].item() == id(got[2]) and table[0, 2].item() == 0
    # the separate launches' builds stay compiled (a step the run does not serve)
    assert head.builds() == [(k, i) for i in (1, 2, 3) for k in ("k1", "k2")]
    assert all(m.builds() == [] for m in members)


def test_a_captured_run_takes_its_own_table(monkeypatch, capturing):
    log: list = []
    head, _, owner = _run(monkeypatch, log)
    prefix, blocks, delta = torch.zeros(8, 4), torch.zeros(8, 2, 4), torch.ones(8, 4)
    capturing.on = True
    tabs = []
    for _ in range(2):  # two graphs
        head.launch(None, None, prefix, blocks, delta)
        tabs.append(log[-1][1])
    assert tabs[0] is not tabs[1]
    assert all(t is not head.table for t in tabs)
    assert len(owner.tables.pending) == 2 and not tabs[0].any()
    capturing.on = False
    decode = object.__new__(SpecializedDecode)
    decode.runs = owner  # type: ignore[assignment]
    decode.before_step()
    assert not owner.tables.pending
    assert all(t[:3, 0].tolist() == [1, 2, 3] for t in tabs)


def test_an_eager_run_rewrites_its_table_when_a_row_changed(monkeypatch, capturing):
    log: list = []
    head, _, owner = _run(monkeypatch, log)
    writes = []
    write = owner.tables.write

    def count_write(t, rows):
        writes.append(1)
        return write(t, rows)

    owner.tables.write = count_write
    prefix, blocks, delta = torch.zeros(8, 4), torch.zeros(8, 2, 4), torch.ones(8, 4)
    monkeypatch.setattr(torch, "empty_like", lambda t: prefix)
    for _ in range(3):
        head.launch(None, None, prefix, blocks, delta)
    assert len(writes) == 1
    head.launch(None, None, torch.zeros(8, 4), blocks, delta)
    assert len(writes) == 2


@pytest.mark.parametrize("why", ["delta", "state"])
def test_a_step_the_run_does_not_serve_keeps_the_separate_launches(
    monkeypatch, capturing, why
):
    log: list = []
    head, members, _ = _run(monkeypatch, log)
    prefix, blocks = torch.zeros(8, 4), torch.zeros(8, 2, 4)
    delta = None if why == "delta" else torch.ones(8, 4)
    if why == "state":
        head.layers[0].state = torch.zeros(4, 6, 7)
    got = head.launch(None, None, prefix, blocks, delta)
    for m in members:
        got = m.launch(None, None, *got)
    assert log == [("sep", 1), ("sep", 2), ("sep", 3)]
    assert got[2] == ("out", 3)


def test_step_layers_route_through_the_run(monkeypatch, capturing):
    log: list = []
    head, members, _ = _run(monkeypatch, log, layers=(4, 5, 6))
    step = Step(8, {}, {4: head, 5: members[0], 6: members[1]})  # type: ignore
    x = (torch.zeros(8, 4), torch.zeros(8, 2, 4), torch.ones(8, 4))
    for i in (4, 5, 6):
        x = step.layer(i)(None, *x)  # type: ignore[misc]
    assert [e[0] for e in log if isinstance(e, tuple)] == ["engaged", "run"]
    assert step.layer(7) is None


def _install(
    monkeypatch,
    limit,
    fail=(),
    reasons=(),
    stub=False,
    aux=(),
    restart=True,
    widths=(8,),
):
    """``runs.install`` over a 16-layer model (K K K D ...; block-write layer
    12) with recorded compiles; returns (runs, kernels by layer, log lines).
    ``restart``: the run kernel takes a block-write layer as a run's first."""
    pytest.importorskip("flydsl")
    import vllm.distributed as distributed

    from vllm.models.kimi_k3.amd.specialized_decode.mono import run as run_mod
    from vllm.models.kimi_k3.amd.specialized_decode.runtime import layers as layers_mod

    monkeypatch.setattr(run_mod, "BLOCK_WRITE", restart, raising=False)

    monkeypatch.setenv("VLLM_KIMI_SD_RUN", str(limit))
    monkeypatch.setenv("VLLM_KIMI_SD_RUN_STUB", "1" if stub else "0")
    monkeypatch.setattr(
        distributed, "get_tp_group", lambda: SimpleNamespace(cpu_group=None)
    )
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    class Whole(_Whole):
        pass

    monkeypatch.setattr(layers_mod, "WholeLayer", Whole)
    log: list = []
    kinds = {i: FFN if i % 4 == 3 else WHOLE for i in range(1, 16)}
    kernels = {i: Whole(i, log) for i, k in kinds.items() if k == WHOLE}
    for i, k in kernels.items():
        k.layer.is_block_write_layer = i % 12 == 0
        k.layer.prev_valid_blocks = -(-i // 12)
    compiled = []

    def compile_run(run, key):
        compiled.append(key)
        if key.nblocks in fail:
            raise RuntimeError("no build")

    monkeypatch.setattr(runs_mod, "compile_run", compile_run)
    monkeypatch.setattr(
        runs_mod,
        "run_key",
        lambda run, kernel, width, over, bw=False: run.RunBuild(
            tokens=width,
            qlen=8,
            nblocks=kernel.layer.prev_valid_blocks + (1 if bw else 0),
            state_len=10,
            **over,
            **({"bw": 1} if bw else {}),
        ),
    )
    monkeypatch.setattr(
        runs_mod, "deployment_reasons", lambda runner, kernels: list(reasons)
    )
    lines: list = []
    monkeypatch.setattr(runs_mod.logger, "info", lambda msg, *a: lines.append(msg % a))
    decode = SimpleNamespace(
        runner=SimpleNamespace(scratch=torch.zeros(1), fault={}),
        backbone=SimpleNamespace(aux_hidden_state_layers=aux),
        config=SimpleNamespace(widths=widths),
        kernels={w: dict(kernels) for w in widths},
    )
    return runs_mod.install(decode, kinds), decode.kernels[8], lines, compiled


def test_premix_scratch_after_all_widths(monkeypatch):
    from dataclasses import fields

    from vllm.models.kimi_k3.amd.specialized_decode.mono import run

    monkeypatch.setenv("VLLM_KIMI_SD_RUN_BUILD", "premix_at=256")
    with pytest.raises(ValueError, match="premix_at"):
        build_overrides(f.name for f in fields(run.RunBuild))
    monkeypatch.setenv("VLLM_KIMI_SD_RUN_BUILD", "")
    monkeypatch.setattr(run, "k1s_bytes", lambda k: 513 if k.tokens == 16 else 123)
    monkeypatch.setenv("K31_AR_PREMIX", "1")
    monkeypatch.delenv("K31_UP_MXFP8", raising=False)
    owner, _, _, compiled = _install(monkeypatch, 3, widths=(16, 8))
    assert owner.premix_at == 768
    assert owner.k1s.nbytes == 768 + run.PREMIX_BYTES
    monkeypatch.setenv("K31_UP_MXFP8", "1")
    extended, *_ = _install(monkeypatch, 3, widths=(16, 8))
    assert extended.k1s.nbytes == owner.k1s.nbytes + run.MOMENT_BYTES
    assert all(k.premix_at == 0 for k in compiled)
    stub, *_ = _install(monkeypatch, 3, stub=True)
    assert stub.premix_at == 0 and stub.k1s.nbytes == 123

    zeros = torch.zeros
    deny = {256 + run.PREMIX_BYTES + run.MOMENT_BYTES}

    def no_space(*args, **kwargs):
        if len(args) == 1 and isinstance(args[0], int) and args[0] in deny:
            raise torch.OutOfMemoryError("optional workspace")
        return zeros(*args, **kwargs)

    monkeypatch.setattr(torch, "zeros", no_space)
    smaller, *_ = _install(monkeypatch, 3)
    assert smaller.premix_at == 256
    assert smaller.k1s.nbytes == 256 + run.PREMIX_BYTES
    deny.add(256 + run.PREMIX_BYTES)
    fallback, *_ = _install(monkeypatch, 3)
    assert fallback.premix_at == 0 and fallback.k1s.nbytes == 123


def _aligned_bytes(size):
    buf = torch.empty(size + 255, dtype=torch.uint8)
    return buf.narrow(0, -buf.data_ptr() % 256, size)


def test_premix_scratch_guards():
    run = SimpleNamespace(
        PREMIX_BYTES=512, k1s_bytes=lambda k: 513, can_premix=lambda k: True
    )
    head = SimpleNamespace(owner=SimpleNamespace(), layers=[1, 2, 3])
    key = SimpleNamespace(join=2)
    buf = _aligned_bytes(1280)

    def offset():
        return runs_mod._premix_at(run, head, key, buf.device)

    assert offset() == 0
    head.owner.k1s = buf
    head.owner.premix_at = 768
    assert offset() == 768
    for at in (0, 512, 767, 1024):
        head.owner.premix_at = at
        assert offset() == 0
    head.owner.premix_at = 768
    for invalid in (None, buf[:-1], buf.view(torch.int32), _aligned_bytes(1281)[1:]):
        head.owner.k1s = invalid
        assert offset() == 0
    head.owner.k1s = buf
    head.owner.stub = True
    assert offset() == 0


@pytest.mark.parametrize("case", ["off", "denied", "remote", "compile", "ok"])
def test_premix_compile_fallback(monkeypatch, case):
    from dataclasses import replace

    from vllm.models.kimi_k3.amd.specialized_decode.mono import run
    from vllm.models.kimi_k3.amd.specialized_decode.runtime import dsa, peer

    # Isolate the exit option list from the real kernel's geometry checks.
    head, _, owner = _run(monkeypatch, [], layers=(4, 5, 6))
    runner = head.runner
    runner.pull, runner.scratch = object(), torch.empty(1)
    base = _w2_scale_base()
    head.join_key = replace(base, exit_pre=0, share_off=0)
    owner.premix_at = 768
    owner.k1s = _aligned_bytes(768 + run.PREMIX_BYTES)
    nxt = object.__new__(dsa.DsaM1Layer)
    nxt.layer = SimpleNamespace(layer_idx=7, is_block_write_layer=False)
    nxt.pre, nxt.pair_iq, nxt.front = True, True, None
    nxt.width = nxt.q = 8
    nxt.chunks = [(0, 8, 7)]
    monkeypatch.setattr(nxt, "_pre_key", lambda delta, score: run.exit_build(base))
    monkeypatch.setenv("K31_JOIN_EXIT", "1")
    monkeypatch.setenv("K31_AR_PREMIX", "0" if case == "off" else "1")
    for name in ("K31_FIRST_EXIT", "K31_FINAL_JOIN", "K31_K2_TILE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(run, "k1s_bytes", lambda k: 512)
    monkeypatch.setattr(run, "can_premix", lambda k: case != "denied")
    attempts = []

    def record(_, key):
        attempts.append(key.premix_at)
        if case == "compile" and key.premix_at:
            raise RuntimeError("optional kernel unavailable")

    def agree(ok, cpu):
        return ok and not (case == "remote" and attempts == [768])

    monkeypatch.setattr(peer, "tp_agree", agree)
    monkeypatch.setattr(runs_mod, "compile_run", record)
    runs_mod.configure_exits(runner, {4: head, 7: nxt}, None, ())
    expected = {
        "off": [0],
        "denied": [0],
        "remote": [768, 0],
        "compile": [768, 0],
        "ok": [768],
    }
    assert attempts == expected[case]
    assert head.join_key.premix_at == 0
    assert head.exit_key == replace(base, share_off=0, premix_at=attempts[-1])


@pytest.mark.parametrize(
    "case",
    [
        "off",
        "no_premix",
        "dcp",
        "tp4",
        "denied",
        "stale",
        "shift",
        "compile",
        "peer_compile",
        "oom",
        "peer_oom",
        "ok",
    ],
)
@pytest.mark.parametrize("write", [False, True])
def test_mx_input_exit_votes(monkeypatch, case, write):
    from dataclasses import fields, replace

    from vllm.models.kimi_k3.amd.specialized_decode.mono import run
    from vllm.models.kimi_k3.amd.specialized_decode.runtime import dsa, mx_input, peer

    # Isolate option ordering from real kernel geometry and storage checks.
    head, _, owner = _run(monkeypatch, [], layers=(4, 5, 6))
    runner = head.runner
    runner.pull, runner.scratch = object(), torch.empty(1)
    runner.world, runner.dcp = 8, 2 if case == "dcp" else 1
    cpu = SimpleNamespace(size=lambda: 4 if case == "tp4" else 8)
    admit = case == "ok" or (write and case == "no_premix")
    base = replace(_w2_scale_base(), pack_column=78, bw=int(write))
    head.key = replace(base, pack_column=-1 if case == "shift" else 78)
    head.join_key = replace(base, exit_pre=0, share_off=0)
    origin = head.packed_inputs = [object(), object(), object()]
    if case == "stale":
        head.table_rows = [[123]]
    before = list(owner.tables.keep)
    owner.premix_at = 768
    owner.k1s = _aligned_bytes(768 + run.PREMIX_BYTES)
    nxt = object.__new__(dsa.DsaM1Layer)
    nxt.layer = SimpleNamespace(layer_idx=7, is_block_write_layer=False)
    nxt.pre, nxt.pair_iq, nxt.front = True, True, None
    nxt.width = nxt.q = 8
    nxt.chunks = [(0, 8, 7)]
    monkeypatch.setattr(nxt, "_pre_key", lambda delta, score: run.exit_build(base))
    monkeypatch.setenv("K31_JOIN_EXIT", "1")
    monkeypatch.setenv("K31_AR_PREMIX", "0" if case == "no_premix" else "1")
    monkeypatch.setenv("K31_K1_MXFP8", "0" if case == "off" else "1")
    monkeypatch.setenv("VLLM_KIMI_SD_RUN_BUILD", "mx_input=1")
    with pytest.raises(ValueError, match="mx_input"):
        build_overrides(f.name for f in fields(run.RunBuild))
    for name in ("K31_FIRST_EXIT", "K31_FINAL_JOIN", "K31_K2_TILE"):
        monkeypatch.delenv(name, raising=False)
    if write:
        monkeypatch.setenv("K31_K2_TILE", "2")
        monkeypatch.setenv("K31_AR_AHEAD", "1")
        monkeypatch.setenv("K31_AR_WRITE", "1")
        monkeypatch.setenv("K31_W13_SCALE", "0")
    monkeypatch.setattr(run, "k1s_bytes", lambda k: 512)
    monkeypatch.setattr(run, "can_premix", lambda k: not k.bw)
    monkeypatch.setattr(run, "can_mx_input", lambda k: case != "denied")
    calls = []
    staged = [
        SimpleNamespace(row=SimpleNamespace(data=torch.empty(1))) for _ in range(3)
    ]

    def compile_run(_, key):
        calls.append(key.mx_input)
        if case == "compile" and key.mx_input:
            raise RuntimeError("MX compile unavailable")

    def pack(h, device):
        assert h is head and head.packed_inputs is origin
        calls.append("pack")
        if case == "oom":
            raise torch.OutOfMemoryError("projection")
        return staged

    def agree(ok, group):
        assert head.packed_inputs is origin or admit
        return (
            ok
            and not (case == "peer_compile" and calls == [1])
            and not (case == "peer_oom" and calls == [1, "pack"])
        )

    monkeypatch.setattr(peer, "tp_agree", agree)
    monkeypatch.setattr(peer, "tp_min", lambda level, group: level)
    monkeypatch.setattr(runs_mod, "compile_run", compile_run)
    monkeypatch.setattr(mx_input, "pack_inputs", pack)
    runs_mod.configure_exits(runner, {4: head, 7: nxt}, cpu, ())
    if admit:
        assert calls == [1, "pack"]
        assert head.packed_inputs is staged
        assert owner.tables.keep == before + [row.row.data for row in staged]
    else:
        if case in ("compile", "peer_compile"):
            assert calls == [1, 0]
        elif case in ("oom", "peer_oom"):
            assert calls == [1, "pack", 0]
        else:
            assert calls == [0]
        assert head.packed_inputs is origin
        assert owner.tables.keep == before
    assert head.key.mx_input == head.join_key.mx_input == 0
    assert head.exit_key == replace(
        base,
        share_off=0,
        premix_at=0 if write or case == "no_premix" else 768,
        mx_input=int(admit),
    )


def test_a_block_write_layer_starts_its_run(monkeypatch):
    runs, by, lines, compiled = _install(monkeypatch, 3)
    assert runs is not None and not lines
    heads = {i for i, k in by.items() if isinstance(k, KdaRun)}
    members = {i for i, k in by.items() if isinstance(k, RunMember)}
    assert heads == {1, 4, 8, 12} and members == {2, 5, 6, 9, 10, 13, 14}
    assert runs.stats[8] == (4, 11, 11, ())
    # layer 12's run: the build of the layers behind it (2 blocks), its first
    # row a block-write row
    assert sorted((k.nblocks, k.bw) for k in compiled) == [(1, 0), (2, 1)]
    assert by[12].key.bw == 1 and by[12].key.nblocks == 2 and by[8].key.bw == 0


def test_c1_group_heads_preserves_write_first_runs(monkeypatch):
    monkeypatch.setenv(
        "VLLM_KIMI_SD_RUN_BUILD", "kfast=3,dma_in=1,reorder=1,group_heads=1"
    )
    runs, by, _, compiled = _install(monkeypatch, 3)
    assert runs is not None
    assert sorted((k.nblocks, k.bw, k.group_heads) for k in compiled) == [
        (1, 0, 1),
        (2, 1, 0),
    ]
    assert by[8].key.group_heads == 1
    assert by[12].key.bw == 1 and by[12].key.group_heads == 0
    assert all(isinstance(by[i], RunMember) for i in (13, 14))


def test_install_replaces_the_layers_of_a_run(monkeypatch):
    runs, by, lines, compiled = _install(monkeypatch, 3, restart=False)
    assert runs is not None and not lines
    heads = {i for i, k in by.items() if isinstance(k, KdaRun)}
    members = {i for i, k in by.items() if isinstance(k, RunMember)}
    # a kernel without the prefix restart: layer 12 keeps its launches
    assert heads == {1, 4, 8, 13} and members == {2, 5, 6, 9, 10, 14}
    assert runs.stats[8] == (4, 10, 11, (12,))
    assert sorted(k.nblocks for k in compiled) == [1, 2]
    assert runs.k1s is not None and runs.k1s.numel() > 0
    once: list = []
    monkeypatch.setattr(
        runs_mod.logger, "info_once", lambda msg, *a, **k: once.append(msg % a)
    )
    runs.engaged(8)
    assert once[0].startswith(
        runs_mod.ON + ": 4 runs, 10 layers of 11 KDA layers at width 8, 1 in "
        "their own launches [12] (VLLM_KIMI_SD_RUN=3, build RunBuild("
    )


def test_install_off_is_untouched(monkeypatch):
    runs, by, lines, compiled = _install(monkeypatch, 0)
    assert runs is None and not lines and not compiled
    assert not any(isinstance(k, KdaRun | RunMember) for k in by.values())


def test_a_build_that_does_not_compile_falls_back_with_one_line(monkeypatch):
    runs, by, lines, _ = _install(monkeypatch, 3, fail={2})
    assert runs is not None
    assert {i for i, k in by.items() if isinstance(k, KdaRun)} == {1, 4, 8}
    assert not any(isinstance(by[i], KdaRun | RunMember) for i in (12, 13, 14))
    assert len(lines) == 1 and lines[0].startswith(runs_mod.OFF + " at width 8")
    assert "nblocks 2" in lines[0] and "RuntimeError: no build" in lines[0]


def test_no_build_at_all_is_off_with_its_lines(monkeypatch):
    runs, by, lines, _ = _install(monkeypatch, 3, fail={1, 2})
    assert runs is None
    assert not any(isinstance(k, KdaRun | RunMember) for k in by.values())
    assert len(lines) == 3 and all(line.startswith(runs_mod.OFF) for line in lines)


def test_an_excluded_deployment_is_off_with_one_line(monkeypatch):
    runs, by, lines, compiled = _install(monkeypatch, 3, reasons=["the ReplaySSM ring"])
    assert runs is None and not compiled
    assert lines == [runs_mod.OFF + ": the ReplaySSM ring; separate launches"]


def test_the_stub_compiles_no_run_build(monkeypatch):
    runs, by, lines, compiled = _install(monkeypatch, 3, stub=True)
    assert runs is not None and runs.stub and not compiled and not lines
    assert {i for i, k in by.items() if isinstance(k, KdaRun)} == {1, 4, 8, 12}


def test_an_aux_hidden_state_ends_a_run(monkeypatch):
    runs, by, _, _ = _install(monkeypatch, 3, aux=(6,))
    # the stock loop reads the stream after layer 5 (aux layer 6)
    assert isinstance(by[4], KdaRun) and isinstance(by[5], RunMember)
    assert not isinstance(by[6], KdaRun | RunMember)
    assert runs is not None and runs.stats[8][:2] == (4, 10)


def test_dsa_final_handoff_requires_matching_consumer(monkeypatch, capturing):
    """Auxiliary capture, an uncompiled partner or a stale slot blocks handoff."""
    pytest.importorskip("flydsl")
    from vllm.models.kimi_k3.amd.specialized_decode.mono import layer as k2
    from vllm.models.kimi_k3.amd.specialized_decode.runtime import dsa, layers

    head, _, _ = _run(monkeypatch, [], layers=(4, 5, 6))
    head.key.handoff = 1
    prev = object.__new__(dsa.DsaM1Layer)
    prev.layer = SimpleNamespace(layer_idx=3)
    prev.runner = SimpleNamespace(dcp=1)
    prev.q = prev.width = 8
    prev.pre = True
    prev.key = SimpleNamespace(standalone=False)
    prev.chunks = [(0, 8, 3)]
    prev.front = prev.next_run = None
    key = k2.K2Build(tokens=8, nblocks=4, dsa=2)
    monkeypatch.setattr(layers, "_k2_key", lambda *args, **kwargs: key)
    compiled: list = []
    monkeypatch.setattr(layers, "compile_build", compiled.append)
    runs_mod._link_handoffs({3: prev}, [head], {4}, None)
    assert prev.next_run is None and not compiled
    runs_mod._link_handoffs({3: prev}, [head], set(), None)
    assert (
        id(prev.next_run) == id(head) and len(compiled) == 1 and not compiled[0].reduce
    )

    seen = []
    monkeypatch.setattr(
        dsa, "_k2", lambda *args, **kwargs: seen.append(kwargs["defer_final"])
    )
    prefix, blocks = torch.zeros(8, 4), torch.zeros(8, 2, 4)
    head.key.state_len = 9
    assert prev.post(None, prefix, blocks, None, None) is None and seen == [False]
    head.key.state_len = 10
    marker = prev.post(None, prefix, blocks, None, None)
    assert seen == [False, True] and marker == runs_mod.PendingFinal(3, head)
    rows = head.rows

    def record(step, prefix, blocks, delta, out):
        assert delta is None and out is not None
        return rows(step, prefix, blocks, delta, out)

    monkeypatch.setattr(head, "rows", record)
    assert head.launch(None, None, prefix, blocks, marker)[2].shape == prefix.shape
    with pytest.raises(RuntimeError, match="consumer changed"):
        head.launch(None, None, prefix, blocks, runs_mod.PendingFinal(2, head))
    _check_dsa_join()
    monkeypatch.setenv("K31_JOIN", "1")
    monkeypatch.setenv("K31_JOIN_AUX", "1")
    runs_mod._link_handoffs({3: prev}, [head], {4}, None)
    assert prev.next_snapshot
    assert prev.post(None, prefix, blocks, None, None) is None
    assert not seen[-1]  # The join is inactive. Materialize the delta.


def test_c1_route_wave_guards(monkeypatch):
    from dataclasses import fields, replace

    from vllm.models.kimi_k3.amd.specialized_decode.mono import run

    base = run.RunBuild(tokens=8, qlen=8, nblocks=4, state_len=10)
    assert base.route_wave == 0
    monkeypatch.setenv("VLLM_KIMI_SD_RUN_BUILD", "route_wave=1")
    key = replace(base, **build_overrides(f.name for f in fields(base)))
    assert key.route_wave == 1
    assert replace(key, tokens=16).route_wave == 0
    assert replace(key, qlen=4).route_wave == 0
    with pytest.raises(ValueError, match="route_wave"):
        replace(base, route_wave=2)


def test_c1_ug_first_row_guards(monkeypatch):
    from dataclasses import fields, replace

    from vllm.models.kimi_k3.amd.specialized_decode.mono import layer, run

    base = run.RunBuild(
        tokens=8, qlen=8, nblocks=4, state_len=10, kfast=3, reorder=1, dma_in=1,
        gate_norm=1, handoff=1, group_heads=1, route_wave=1, sd_pair=1,
        opt=layer.K2_OPT | layer.K2_OPT_MORE | layer.K2_OPT_EXPERIMENTAL,
        packed_input=True, join=2, inline_top="a" * 64, exit_regs=1, k2tile=2,
        exit_pre=0.125, share_off=(layer.extra_peer_end()+255)//256*256+16384,
        lat_pair=2, route_vote=1, ar_ahead=1, ugp=6,
    )  # fmt: skip
    assert not run.use_ug_first_row(base)
    names = [f.name for f in fields(base)]
    with pytest.raises(ValueError, match="ug_first_row"):
        replace(base, ug_first_row=2)
    monkeypatch.setenv("VLLM_KIMI_SD_RUN_BUILD", "ug_first_row=-1")
    with pytest.raises(ValueError, match="ug_first_row"):
        build_overrides(names)
    monkeypatch.setenv("VLLM_KIMI_SD_RUN_BUILD", "ug_first_row=1,ug_issue=2,w2_fold=1")
    key = replace(base, **build_overrides(names))
    assert run.use_ug_first_row(key)
    assert run.use_ug_issue(key) and run.use_w2_fold(key)
    assert run.k1s_layout(key) == run.k1s_layout(base)
    assert run.entry_key(key) == run.entry_key(base)
    assert run.exit_build(key) == run.exit_build(base)
    for nb in range(1, 9):
        for write in range(int(nb > 1) + 1):
            k = replace(key, nblocks=nb, bw=write, snapshot=int(nb >= 7))
            for issue in (0, 1, 2):
                assert run.use_ug_first_row(replace(k, ug_issue=issue, w2_fold=0))
            assert run.use_ug_first_row(replace(k, pack_column=122))
    for changes in (
        {"ugp": 4},
        {"lean": 7},
        {"lat_pair": 1},
        {"route_vote": 0},
        {"route_wave": 0},
        {"ar_ahead": 0},
        {"inline_top": ""},
        {"k2tile": 0},
        {"dense_first": True},
        {"final_join": True},
        {"nblocks": 9},
        {"timeline": True},
        {"tokens": 16},
        {"opt": key.opt & ~layer.OPT_DOWN_PACK},
    ):
        assert not run.use_ug_first_row(replace(key, **changes)), changes


def test_c1_ug_first_row_mapping():
    from vllm.models.kimi_k3.amd.specialized_decode.mono.stages import moe

    assert 128 <= moe.UG_PLAN <= moe.E - 128
    # Test every union size, including the smallest (identical top-k
    # sets) and largest (disjoint rows). Put the high IDs in row zero
    # and reverse their order, so cached W13 slots differ from W2.
    first = list(range(moe.E - 1, moe.E - 17, -1))
    for n in range(16, 129):
        order = first + list(range(n - 16))
        sorted_ids = sorted(order)
        slots = {e: i for i, e in enumerate(sorted_ids)}
        table = [moe.ug_plan_word(e, slots[e]) for e in order]
        assert sorted(map(moe.ug_plan_slot, table)) == list(range(n))
        for task in range(256):
            cache = [
                table[min(moe.ug_slot(task + 256 * lane), n - 1)] for lane in range(8)
            ]
            for j in range(task, n * 12, 256):
                word = cache[j >> 8]
                e = moe.ug_plan_expert(word)
                assert e == order[j // 12] == sorted_ids[moe.ug_plan_slot(word)]
                if j < 192:
                    assert first[j // 12] == e


def test_c1_ug_issue_guards(monkeypatch):
    from dataclasses import fields, replace

    from vllm.models.kimi_k3.amd.specialized_decode.mono import layer, run

    base = run.RunBuild(
        tokens=8, qlen=8, nblocks=4, state_len=10, kfast=3, reorder=1, dma_in=1,
        gate_norm=1, handoff=1, group_heads=1, route_wave=1, sd_pair=1,
        opt=layer.K2_OPT | layer.K2_OPT_MORE | layer.K2_OPT_EXPERIMENTAL,
        packed_input=True, join=2, inline_top="a" * 64, exit_regs=1, k2tile=2,
        exit_pre=0.125, share_off=(layer.extra_peer_end()+255)//256*256+16384,
        lat_pair=2, route_vote=1, ar_ahead=1, ugp=6,
    )  # fmt: skip
    assert not run.use_ug_issue(base)
    with pytest.raises(ValueError, match="ug_issue"):
        replace(base, ug_issue=3)
    monkeypatch.setenv("VLLM_KIMI_SD_RUN_BUILD", "ug_issue=-1")
    with pytest.raises(ValueError, match="ug_issue"):
        build_overrides(f.name for f in fields(base))
    for mode in (1, 2):
        monkeypatch.setenv("VLLM_KIMI_SD_RUN_BUILD", f"ug_issue={mode}")
        key = replace(base, **build_overrides(f.name for f in fields(base)))
        assert key.ug_issue == mode and run.use_ug_issue(key)
        assert run.k1s_layout(key) == run.k1s_layout(base)
        for nb in range(1, 9):
            for write in range(int(nb > 1) + 1):
                k = replace(key, nblocks=nb, bw=write, snapshot=int(nb >= 7))
                assert run.use_ug_issue(k)
                assert run.use_ug_issue(replace(k, pack_column=122))
        for changes in (
            {"ugp": 4},
            {"lean": 7},
            {"lat_pair": 1},
            {"route_vote": 0},
            {"route_wave": 0},
            {"ar_ahead": 0},
            {"final_join": True},
            {"nblocks": 9},
            {"timeline": True},
            {"tokens": 16},
        ):
            assert not run.use_ug_issue(replace(key, **changes)), changes


def test_c1_ug_issue_slots_and_offsets():
    from vllm.models.kimi_k3.amd.specialized_decode.mono.stages import moe

    # All 256 initial tasks, including clamped reads by idle CTAs.
    for n in range(1, 129):
        last = n * moe.UG_GROUPS - 1
        for task in range(256):
            cached = [min(moe.ug_slot(task + lane * 256), n - 1) for lane in range(8)]
            for j in range(min(task, last), last + 1, 256):
                assert cached[j >> 8] == j // moe.UG_GROUPS
    assert all(moe.ug_slot(i) == i // 12 for i in range(2048))

    for expert in (0, moe.E // 2, moe.E - 1):
        for group in range(moe.UG_GROUPS):
            for wave in range(8):
                rg = (wave % 4 // 2) * (moe.RI // 16) + 2 * group + wave % 2
                for lane in range(64):
                    w, sc = moe.ug_offsets(expert, group, wave, lane)
                    for i in range(14):
                        step = (wave // 4) * 14 + i
                        row = expert * (2 * moe.RI // 16) + rg
                        assert w + i * 256 == (row * 28 + step) * 256 + lane * 4
                        assert sc + (i // 2) * 64 == moe.w13_scale_word(
                            expert, rg, step, lane
                        )


def test_c1_route_vote_guards(monkeypatch):
    from dataclasses import fields, replace

    from vllm.models.kimi_k3.amd.specialized_decode.mono import layer, run

    base = run.RunBuild(
        tokens=8, qlen=8, nblocks=4, state_len=10, kfast=3, reorder=1, dma_in=1,
        gate_norm=1, handoff=1, group_heads=1, route_wave=1, sd_pair=1,
        opt=layer.K2_OPT | layer.K2_OPT_MORE | layer.K2_OPT_EXPERIMENTAL,
        packed_input=True, join=2, inline_top="a" * 64, exit_regs=1, k2tile=2,
        exit_pre=0.125, share_off=(layer.extra_peer_end()+255)//256*256+16384,
    )  # fmt: skip
    assert not run.use_route_vote(replace(base, ar_ahead=1))
    monkeypatch.setenv("VLLM_KIMI_SD_RUN_BUILD", "route_vote=1")
    k = replace(base, **build_overrides(f.name for f in fields(base)))
    assert k.route_vote == 1 and not run.use_route_vote(k)
    with pytest.raises(ValueError, match="route_vote"):
        replace(base, route_vote=2)
    monkeypatch.setenv("VLLM_KIMI_SD_RUN_BUILD", "route_vote=-1")
    with pytest.raises(ValueError, match="route_vote"):
        build_overrides(f.name for f in fields(base))

    for nb in range(1, 9):
        for write in range(int(nb > 1) + 1):
            a = replace(k, nblocks=nb, bw=write, ar_ahead=1, snapshot=int(nb >= 7))
            assert run.use_route_vote(a)
            assert run.use_route_vote(replace(a, pack_column=122))
            assert run.k1s_layout(a) == run.k1s_layout(replace(a, route_vote=0))
    # Terminal 91 -> 92 has no KDA rows or AR-ahead schedule.
    assert not run.use_route_vote(replace(k, final_join=True, nblocks=8, k2tile=0))
    active = replace(k, ar_ahead=1)
    for args in (
        {"tokens": 16},
        {"qlen": 4},
        {"route_wave": 0},
        {"k2tile": 0},
        {"inline_top": ""},
        {"dense_first": True},
        {"final_join": True},
        {"timeline": True},
        {"dbg": True},
        {"opt": k.opt & ~layer.OPT_ROUTE_BOUND},
    ):
        assert not run.use_route_vote(replace(active, **args)), args


def test_c1_w2_fold_guards(monkeypatch):
    from dataclasses import fields, replace

    from vllm.models.kimi_k3.amd.specialized_decode.mono import layer, run

    base = run.RunBuild(
        tokens=8, qlen=8, nblocks=4, state_len=10, kfast=3, reorder=1, dma_in=1,
        gate_norm=1, handoff=1, group_heads=1, route_wave=1, sd_pair=1,
        opt=layer.K2_OPT | layer.K2_OPT_MORE | layer.K2_OPT_EXPERIMENTAL,
        packed_input=True, join=2, inline_top="a" * 64, exit_regs=1, k2tile=2,
        exit_pre=0.125, share_off=(layer.extra_peer_end()+255)//256*256+16384,
        lat_pair=2, route_vote=1, ar_ahead=1, ugp=6,
    )  # fmt: skip
    assert not run.use_w2_fold(base)
    with pytest.raises(ValueError, match="w2_fold"):
        replace(base, w2_fold=2)
    names = [f.name for f in fields(base)]
    monkeypatch.setenv("VLLM_KIMI_SD_RUN_BUILD", "w2_fold=-1")
    with pytest.raises(ValueError, match="w2_fold"):
        build_overrides(names)
    monkeypatch.setenv("VLLM_KIMI_SD_RUN_BUILD", "w2_fold=1")
    key = replace(base, **build_overrides(names))
    assert key.w2_fold == 1 and run.use_w2_fold(key)
    assert run.k1s_layout(key) == run.k1s_layout(base)
    for nb in range(1, 9):
        for write in range(int(nb > 1) + 1):
            k = replace(key, nblocks=nb, bw=write, snapshot=int(nb >= 7))
            assert run.use_w2_fold(k)
            assert run.use_w2_fold(replace(k, pack_column=122))
    for bit in (
        layer.OPT_DOWN_STREAM,
        layer.OPT_DOWN_PACK,
        layer.OPT_UG_WAVE,
        layer.OPT_LDS_PAD,
    ):
        assert not run.use_w2_fold(replace(key, opt=key.opt & ~bit))
    for changes in (
        {"ugp": 4},
        {"lat_pair": 1},
        {"route_vote": 0},
        {"gate_norm": 0},
        {"ar_ahead": 0},
        {"inline_top": ""},
        {"join": 0},
        {"final_join": True},
        {"dense_first": True},
        {"nblocks": 9},
        {"timeline": True},
        {"tokens": 16},
        {"qlen": 4},
        {"state_len": 9},
    ):
        assert not run.use_w2_fold(replace(key, **changes)), changes


def test_c1_w2_fold_layout():
    from vllm.models.kimi_k3.amd.specialized_decode.mono.stages import moe

    # Four live lanes per token write two adjacent words per top-k slot.
    # Give every BF16 half its original unpacked LDS index as a marker.
    words = {}
    for k in range(moe.TOPK):
        for lane in range(64):
            if lane & 8:
                continue
            t, kb = lane & 7, lane // 16
            base = (t * moe.TOPK + k) * moe.ROWS + kb * 4
            at = moe.w2_fold_offset(k, t * 8 + kb * 2)
            assert at % 2 == 0
            for j in range(2):
                assert at + j not in words
                lo = base + 2 * j
                words[at + j] = lo | ((lo + 1) << 16)
    assert sorted(words) == list(range(1024))
    for idx in range(64):
        t, rp = divmod(idx, moe.ROWS // 2)
        for k in range(moe.TOPK):
            word = words[moe.w2_fold_offset(k, idx)]
            base = (t * moe.TOPK + k) * moe.ROWS + 2 * rp
            assert (word & 0xFFFF, word >> 16) == (base, base + 1)


def test_c1_route_vote_coverage():
    from vllm.models.kimi_k3.amd.specialized_decode.mono.stages import moe

    # Disjoint compacted keys, dummy writes, both payloads and the
    # existing serial top-16 renormalization. All pair stores are aligned.
    slots = [*range(64), *range(128, 192)]
    used = {*slots, *range(192, 208)}
    for dst in slots:
        p = moe.vote_payload(dst)
        assert p % 2 == 0 and 0 <= p < 2048
        assert p not in used and p + 1 not in used
        used.update((p, p + 1))

    for n in range(16, 33):
        keys = [0x007FFFFF, 0xFF800000, 0x7FFFFFFF, 0x80000000] * 8
        keys[n:] = [0] * (32 - n)
        order = sorted(range(n), key=lambda j: (-keys[j], j))
        for i in range(n):
            rank = 0
            for lane in (i, i ^ 32):
                q, first = moe.vote_lane(lane)
                assert q == i
                rank += sum(
                    keys[j] + (j < q) > keys[q] for j in range(first, first + 16)
                )
            assert rank == order.index(i)


def test_c1_gate_norm_guards(monkeypatch):
    from dataclasses import fields, replace

    from vllm.models.kimi_k3.amd.specialized_decode.mono import run

    base = run.RunBuild(
        tokens=8, qlen=8, nblocks=4, state_len=10, kfast=3, dma_in=1, reorder=1
    )
    assert base.gate_norm == 0
    monkeypatch.setenv("VLLM_KIMI_SD_RUN_BUILD", "gate_norm=1")
    key = replace(base, **build_overrides(f.name for f in fields(base)))
    assert key.gate_norm == 1
    for args in ({"tokens": 16}, {"qlen": 4}, {"reorder": 0}, {"kfast": 1}):
        assert replace(key, **args).gate_norm == 0
    with pytest.raises(ValueError, match="gate_norm"):
        replace(key, gate_norm=2)

    # The prefetch phase runs on all 512 threads. The output phase uses
    # two waves of four tokens each, with 16 values per token.
    for tid in range(512):
        token = tid // 16 % 8
        assert 0 <= token < 8
        if tid >= 128:
            continue
        assert (token, tid % 64 % 16) == divmod(tid, 16)
        first = tid % 64 // 16 * 16
        panels = [(tid // 64 * 64 + first + q) for q in range(8)]
        assert [divmod(t, 16) for t in panels] == [(token, q) for q in range(8)]


def test_ar_ahead_guards(monkeypatch):
    from dataclasses import fields, replace

    from vllm.models.kimi_k3.amd.specialized_decode.mono import layer, run

    k = run.RunBuild(
        tokens=8, qlen=8, nblocks=4, state_len=10, kfast=3, reorder=1, dma_in=1,
        gate_norm=1, handoff=1, group_heads=1, route_wave=1, sd_pair=1,
        opt=layer.K2_OPT | layer.K2_OPT_MORE | layer.OPT_LATR4,
        packed_input=True, join=2, inline_top="a" * 64, exit_regs=1, k2tile=2,
        exit_pre=0.125, share_off=(layer.extra_peer_end()+255)//256*256+16384,
    )  # fmt: skip
    assert k.ar_ahead == 0 and run.can_ar_ahead(k)
    lat = replace(k, lat_pair=1, ar_ahead=1, lines=True)
    assert run.use_lat_pair(lat)
    assert run.use_lat_pair(replace(lat, lat_pair=2))
    assert run.use_lat_pair(replace(lat, bw=1))
    for changes in (
        dict(lat_pair=0),
        dict(ar_ahead=0),
        dict(final_join=True),
        dict(lines=False),
        dict(opt=k.opt & ~layer.OPT_LATR4),
    ):
        assert not run.use_lat_pair(replace(lat, **changes))
    with pytest.raises(ValueError, match="lat_pair"):
        replace(k, lat_pair=3)
    for nb in range(2, 9):
        w = replace(k, bw=1, nblocks=nb, snapshot=int(nb == 8))
        assert not run.can_ar_ahead(w)
        assert run.can_ar_ahead(w, write=True)
        assert not run.can_ar_ahead(replace(w, kda0=1), write=True)
        assert not run.can_ar_ahead(replace(w, dense_first=True), write=True)
        assert not run.can_ar_ahead(replace(w, final_join=True), write=True)
        assert not run.can_ar_ahead(replace(w, k2tile=0), write=True)
        assert run.k1s_layout(w) == run.k1s_layout(replace(w, ar_ahead=1))
        assert run.exit_build(w) == run.exit_build(replace(w, ar_ahead=1))
        assert run.entry_key(w).nblocks == nb - 1
        assert run.exit_build(w).nblocks == nb
    assert not run.can_ar_ahead(replace(k, bw=1, nblocks=1), write=True)
    assert not run.can_ar_ahead(replace(k, bw=2), write=True)
    assert not run.can_ar_ahead(replace(k, final_join=True), write=True)
    with pytest.raises(ValueError, match="ar_ahead"):
        replace(k, ar_ahead=2)
    monkeypatch.setenv("VLLM_KIMI_SD_RUN_BUILD", "ar_ahead=1")
    with pytest.raises(ValueError, match="ar_ahead"):
        build_overrides(f.name for f in fields(k))
    for args in (
        {"k2tile": 0},
        {"exit_regs": 0},
        {"share_off": 0},
        {"exit_pre": 0},
        {"bw": 1},
        {"dense_first": True},
        {"nblocks": 9},
        {"packed_input": False},
        {"tokens": 16},
        {"qlen": 4},
        {"handoff": 0},
        {"join": 1},
        {"tab": 0},
        {"omap": 0},
        {"eps": 1.0e-4},
        {"m_eps": 1.0e-4},
        {"timeline": True},
        {"opt": k.opt & ~layer.OPT_TAG_X},
    ):
        assert not run.can_ar_ahead(replace(k, **args)), args
    for nb in range(1, 9):
        old = replace(k, nblocks=nb, snapshot=int(nb >= 7))
        new = replace(old, ar_ahead=1)
        assert run.can_ar_ahead(new)
        assert run.k1s_layout(old) == run.k1s_layout(new)
        assert run.exit_build(old) == run.exit_build(new)
        start, size = run.k1s_layout(new)["part"]
        assert start == 0 and run.AR_START >= 8 * 56 * 8 * 2
        assert size >= run.AR_START + 8 * run.AR_STRIDE


def test_ordered_sum_dpp():
    # Distinct symbols represent the reduction leaves. Keep the tree
    # intact while identifying a+b with b+a at each node.
    lanes = range(64)
    for offsets in ((8, 4, 2, 1), (16, 8, 4, 2, 1), (32, 16, 8, 4, 2, 1)):
        ref = rot = list(map(chr, lanes))
        for off in offsets:
            ref = ["".join(sorted((ref[i], ref[i ^ off]))) for i in lanes]
            if off in (8, 4):
                src = [i // 16 * 16 + (i - off) % 16 for i in lanes]
            elif off in (2, 1):
                ctrl = 0x4E if off == 2 else 0xB1
                src = [i // 4 * 4 + ((ctrl >> (2 * (i % 4))) & 3) for i in lanes]
            else:
                src = [i ^ off for i in lanes]
            rot = ["".join(sorted((rot[i], rot[src[i]]))) for i in lanes]
            assert ref == rot


def test_lat_pair_layout():
    from vllm.models.kimi_k3.amd.specialized_decode.mono.stages import moe

    # All source ranks and all aligned packets written by down_fold.
    live = set()
    for rank in range(8):
        for t in range(8):
            for col in range(0, moe.LAT, 8):
                off = moe.latr_pair_ix(rank, col, t)
                assert off % 4 == 0
                assert off == moe.latr_pair_ix(0, col, t) + rank * 4 * moe.LAT
                for j in range(4):
                    assert moe.latr_pair_ix(rank, col + 2 * j, t) == off + j
                    live.add(off + j)
    assert live == set(range(8 * 8 * moe.LAT // 2))


def _ar_coalesce_base():
    from vllm.models.kimi_k3.amd.specialized_decode.mono import layer, run

    return run.RunBuild(
        tokens=8, qlen=8, nblocks=4, state_len=10, kfast=3, reorder=1, dma_in=1,
        gate_norm=1, handoff=1, group_heads=1, route_wave=1, sd_pair=1,
        opt=layer.K2_OPT | layer.K2_OPT_MORE | layer.K2_OPT_EXPERIMENTAL,
        packed_input=True, join=2, inline_top="a" * 64, exit_regs=1, k2tile=2,
        exit_pre=0.125, share_off=(layer.extra_peer_end()+255)//256*256+16384,
        lat_pair=2, route_vote=1, ar_ahead=1, ugp=6,
    )  # fmt: skip


def test_ar_coalesce_guards(monkeypatch):
    from dataclasses import fields, replace

    from vllm.models.kimi_k3.amd.specialized_decode.mono import run

    base = _ar_coalesce_base()
    assert not run.use_ar_coalesce(base)
    with pytest.raises(ValueError, match="ar_coalesce"):
        replace(base, ar_coalesce=2)
    monkeypatch.setenv("VLLM_KIMI_SD_RUN_BUILD", "ar_coalesce=-1")
    with pytest.raises(ValueError, match="ar_coalesce"):
        build_overrides(f.name for f in fields(base))
    monkeypatch.setenv("VLLM_KIMI_SD_RUN_BUILD", "ar_coalesce=1")
    key = replace(base, **build_overrides(f.name for f in fields(base)))
    for nb in range(1, 9):
        for write in range(int(nb > 1) + 1):
            k = replace(key, nblocks=nb, bw=write, snapshot=int(nb >= 7))
            assert run.use_ar_coalesce(k)
            assert run.use_ar_coalesce(replace(k, pack_column=122))
            plain = replace(k, ar_coalesce=0)
            assert run.k1s_layout(k) == run.k1s_layout(plain)
            assert run.entry_key(k) == run.entry_key(plain)
            assert run.exit_build(k) == run.exit_build(plain)
    for changes in (
        {"ar_ahead": 0},
        {"ugp": 4},
        {"lat_pair": 1},
        {"route_vote": 0},
        {"route_wave": 0},
        {"join": 0, "inline_top": ""},
        {"k2tile": 0},
        {"final_join": True},
        {"nblocks": 9},
        {"nblocks": 1, "bw": 1},
        {"timeline": True},
        {"tokens": 16},
    ):
        assert not run.use_ar_coalesce(replace(key, **changes)), changes


def test_c1_k1_stream_guards(monkeypatch):
    from dataclasses import fields, replace

    from vllm.models.kimi_k3.amd.specialized_decode.mono import run

    base = replace(_ar_coalesce_base(), ug_issue=2, w2_fold=1, ar_coalesce=1)
    assert not run.use_k1_stream(base)
    with pytest.raises(ValueError, match="k1_stream"):
        replace(base, k1_stream=2)
    monkeypatch.setenv("VLLM_KIMI_SD_RUN_BUILD", "k1_stream=-1")
    with pytest.raises(ValueError, match="k1_stream"):
        build_overrides(f.name for f in fields(base))
    monkeypatch.setenv("VLLM_KIMI_SD_RUN_BUILD", "k1_stream=1")
    key = replace(base, **build_overrides(f.name for f in fields(base)))
    for nb, write in ((1, 0), (4, 0), (4, 1), (7, 0), (8, 1)):
        k = replace(key, nblocks=nb, bw=write, snapshot=int(nb >= 7))
        assert run.use_k1_stream(k)
        assert run.use_k1_stream(replace(k, pack_column=122, ug_first_row=1))
        plain = replace(k, k1_stream=0)
        assert run.k1s_layout(k) == run.k1s_layout(plain)
        assert run.entry_key(k) == run.entry_key(plain)
        assert run.exit_build(k) == run.exit_build(plain)
    for changes in (
        {"packed_input": False},
        {"dma_in": 0},
        {"kda0": 1},
        {"reorder": 0},
        {"group_heads": 0},
        {"ar_coalesce": 0},
        {"ug_issue": 1},
        {"w2_fold": 0},
        {"tokens": 16},
        {"qlen": 4},
        {"state_len": 6},
        {"final_join": True},
        {"dense_first": True},
    ):
        assert not run.use_k1_stream(replace(key, **changes)), changes


def test_c1_k1_perm_guards(monkeypatch):
    from dataclasses import fields, replace

    from vllm.models.kimi_k3.amd.specialized_decode.mono import run

    base = replace(
        _ar_coalesce_base(), ug_issue=2, w2_fold=1, ar_coalesce=1, k1_stream=1
    )
    assert not run.use_k1_perm(base)
    with pytest.raises(ValueError, match="k1_perm"):
        replace(base, k1_perm=2)
    monkeypatch.setenv("VLLM_KIMI_SD_RUN_BUILD", "k1_perm=-1")
    with pytest.raises(ValueError, match="k1_perm"):
        build_overrides(f.name for f in fields(base))
    monkeypatch.setenv("VLLM_KIMI_SD_RUN_BUILD", "k1_perm=1")
    key = replace(base, **build_overrides(f.name for f in fields(base)))
    for nb, write in ((1, 0), (4, 0), (4, 1), (7, 0), (8, 1)):
        k = replace(key, nblocks=nb, bw=write, snapshot=int(nb >= 7))
        assert run.use_k1_perm(k) is (not write)
        shifted = replace(k, pack_column=122, ug_first_row=1)
        assert run.use_k1_perm(shifted) is (not write)
        plain = replace(k, k1_perm=0)
        assert run.k1s_layout(k) == run.k1s_layout(plain)
        assert run.entry_key(k) == run.entry_key(plain)
        assert run.exit_build(k) == run.exit_build(plain)
    for changes in (
        {"k1_stream": 0},
        {"packed_input": False},
        {"dma_in": 0},
        {"kda0": 1},
        {"reorder": 0},
        {"group_heads": 0},
        {"ar_coalesce": 0},
        {"ug_issue": 1},
        {"w2_fold": 0},
        {"tokens": 16},
        {"qlen": 4},
        {"state_len": 6},
        {"final_join": True},
        {"dense_first": True},
    ):
        assert not run.use_k1_perm(replace(key, **changes)), changes


@pytest.mark.parametrize("option", ("ug_epi", "w2_five"))
def test_c1_w13_w2_guards(monkeypatch, option):
    from dataclasses import fields, replace

    from vllm.models.kimi_k3.amd.specialized_decode.mono import layer, run

    base = replace(
        _ar_coalesce_base(),
        ug_issue=2,
        ug_first_row=1,
        w2_fold=1,
        ar_coalesce=1,
        k1_stream=1,
        tag_tree=1,
        early_union=1,
    )
    enabled = getattr(run, "use_" + option)
    assert not enabled(base)
    with pytest.raises(ValueError, match=option):
        replace(base, **{option: 2})
    names = [f.name for f in fields(base)]
    monkeypatch.setenv("VLLM_KIMI_SD_RUN_BUILD", f"{option}=-1")
    with pytest.raises(ValueError, match=option):
        build_overrides(names)
    monkeypatch.setenv("VLLM_KIMI_SD_RUN_BUILD", f"{option}=1")
    key = replace(base, **build_overrides(names))
    assert enabled(key)
    write = replace(key, nblocks=8, bw=1, snapshot=1, pack_column=122)
    assert enabled(write) == (option != "ug_epi")
    for other in (
        replace(key, tag_tree=0),
        replace(key, early_union=0),
        replace(key, k1_stream=0),
        replace(key, w2_fold=0),
        replace(key, opt=key.opt & ~layer.OPT_DOWN_STREAM),
        replace(key, opt=key.opt & ~layer.OPT_UG_WAVE),
        replace(key, opt=key.opt & ~layer.OPT_DOWN_PACK),
        replace(key, tokens=4, qlen=4),
        replace(key, final_join=True),
        replace(key, timeline=True),
    ):
        assert not enabled(other)


def test_c1_route_radix_guards(monkeypatch):
    from dataclasses import fields, replace

    from vllm.models.kimi_k3.amd.specialized_decode.mono import layer, run

    base = replace(
        _ar_coalesce_base(),
        ug_issue=2,
        ug_first_row=1,
        w2_fold=1,
        ar_coalesce=1,
        k1_stream=1,
        tag_tree=1,
        early_union=1,
    )
    assert not run.use_route_radix(base)
    names = [f.name for f in fields(base)]
    with pytest.raises(ValueError, match="route_radix"):
        replace(base, route_radix=2)
    monkeypatch.setenv("VLLM_KIMI_SD_RUN_BUILD", "route_radix=-1")
    with pytest.raises(ValueError, match="route_radix"):
        build_overrides(names)
    monkeypatch.setenv("VLLM_KIMI_SD_RUN_BUILD", "route_radix=1")
    key = replace(base, **build_overrides(names))
    assert run.use_route_radix(key)
    assert run.k1s_layout(key) == run.k1s_layout(base)
    assert run.entry_key(key) == run.entry_key(base)
    write = replace(key, nblocks=8, bw=1, snapshot=1, pack_column=122)
    assert run.use_route_radix(write)
    for other in (
        replace(key, route_vote=0),
        replace(key, early_union=0),
        replace(key, tag_tree=0),
        replace(key, opt=key.opt & ~layer.OPT_ROUTE_BOUND),
        replace(key, tokens=4, qlen=4),
        replace(key, final_join=True),
        replace(key, timeline=True),
    ):
        assert not run.use_route_radix(other)


def test_route_prefix_search(monkeypatch):
    """The lower bound may be unaligned, or miss above or below a tied key."""
    from vllm.models.kimi_k3.amd.specialized_decode.mono.stages import moe

    class Count(int):
        def __ge__(self, value):
            return SimpleNamespace(select=lambda a, b: a if int(self) >= value else b)

    monkeypatch.setattr(moe, "fx", SimpleNamespace(min=min, max=max))
    monkeypatch.setattr(moe, "ballot", lambda mask: mask.count_nonzero().item())
    monkeypatch.setattr(moe, "_route_count", Count)
    for pivot in (0, 65, 0xBF13, 65535):
        low, upper = moe._route_interval(pivot)
        assert 0 <= low <= pivot <= upper <= 65535 and upper - low == 255
        for target in (low - 1, low, upper, upper + 1):
            if not 0 <= target <= 65535:
                continue
            high = torch.tensor([pivot] + [65535] * 14 + [target] * 17 + [0] * 32)
            base = low
            if target < low or target > upper:
                base = moe._route_binary(high, 0, 15, 8)
            assert moe._route_binary(high, base, 7, 0) == target


def test_c1_w13_scale_guards(monkeypatch):
    from dataclasses import fields, replace

    from vllm.models.kimi_k3.amd.specialized_decode.mono import run
    from vllm.models.kimi_k3.amd.specialized_decode.runtime import peer, w13_scale

    base = replace(
        _ar_coalesce_base(),
        ug_issue=2,
        ug_first_row=1,
        w2_fold=1,
        ar_coalesce=1,
        k1_stream=1,
        tag_tree=1,
        early_union=1,
        ug_epi=1,
        route_radix=1,
        w2_five=1,
    )
    assert base.ug_scale == 0
    with pytest.raises(ValueError, match="ug_scale"):
        replace(base, ug_scale=3)
    monkeypatch.setenv("VLLM_KIMI_SD_RUN_BUILD", "ug_scale=1")
    with pytest.raises(ValueError, match="ug_scale"):
        build_overrides(f.name for f in fields(base))
    cpu = SimpleNamespace(size=lambda: 8)
    monkeypatch.setattr(peer, "tp_min", lambda level, cpu: level)
    for mode in (1, 2):
        monkeypatch.setenv("K31_W13_SCALE", str(mode))
        assert w13_scale.agreed_mode(cpu, runs_mod.logger) == mode
        for key in (base, replace(base, nblocks=8, bw=1, snapshot=1, pack_column=122)):
            assert run.can_pack_w13(key)
            packed = replace(key, ug_scale=mode)
            assert run.entry_key(key) == run.entry_key(packed)
            assert run.exit_build(key) == run.exit_build(packed)
            assert run.k1s_layout(key) == run.k1s_layout(packed)
    assert not w13_scale.agreed_mode(None, runs_mod.logger)
    assert not w13_scale.agreed_mode(SimpleNamespace(size=lambda: 4), runs_mod.logger)
    monkeypatch.setattr(peer, "tp_min", lambda level, cpu: min(level, 1))
    assert not w13_scale.agreed_mode(cpu, runs_mod.logger)
    monkeypatch.setenv("K31_W13_SCALE", "bad")
    assert not w13_scale.agreed_mode(cpu, runs_mod.logger)
    for changes in (
        {"w2_five": 0},
        {"ug_epi": 0},
        {"early_union": 0},
        {"ug_issue": 1},
        {"timeline": True},
        {"ar_ahead": 0},
        {"k2tile": 0},
        {"final_join": True},
        {"dense_first": True},
    ):
        assert not run.can_pack_w13(replace(base, **changes)), changes


@pytest.mark.parametrize("mode", [1, 2])
def test_c1_w13_scale_bytes(mode):
    from vllm.models.kimi_k3.amd.specialized_decode.mono.stages import moe
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.w13_scale import pack_part

    # All header values including words with the sign bit set.
    shape = (2, 48, 2, 64, 14)
    bands = (torch.arange(64, dtype=torch.uint8) % 16 + 109).view(1, 1, 1, 64, 1)
    y = bands + torch.randint(4, shape, dtype=torch.uint8)
    y[..., 0] = bands[..., 0]
    raw = y.view(2, 24, 2, 2, 64, 7, 2).permute(0, 1, 3, 5, 4, 6, 2).contiguous()
    before = raw.clone()
    data, valid = pack_part(raw, mode)
    assert valid and torch.equal(raw, before)
    w = data.view(torch.int32).squeeze(-1)
    off = (((w >> 22) & 3) | ((w >> 28) & 12)) if mode == 1 else (w >> 28) & 15
    sw = [(off + 109) * 0x01010101 + ((w >> (2 * i)) & 0x03030303) for i in range(4)]
    for i in range(14):
        value, byte = moe._ug_scale_byte(sw, mode, i, None, None)
        assert torch.equal(((value >> (8 * byte)) & 255).byte(), y[..., i])
    for bad in (0, 108, 125, 255):
        assert not pack_part(raw.fill_(bad), mode)[1]
    raw.fill_(109).view(-1)[0] = 113
    assert not pack_part(raw, mode)[1]


def test_c1_w13_scale_redirect():
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.w13_scale import (
        W13Scales,
        _identity,
    )

    sources = tuple(torch.zeros(64, dtype=torch.uint8) for _ in range(4))
    dst = torch.zeros((4, 16), dtype=torch.uint8)
    ids = tuple(_identity(t) for t in (*sources, dst))
    group = W13Scales(3, 2, sources, dst, ids)
    at = ("slot", "skip_k1", "w13s", "w2s").index
    raw = [[3 + i, int(i == 0), t.data_ptr(), 51] for i, t in enumerate(sources)]
    rows = [r.copy() for r in raw]
    group.redirect(rows, 2, at)
    for i, row in enumerate(rows):
        assert raw[i][2] == sources[i].data_ptr()
        assert row == [3 + i, int(i == 0), dst[i].data_ptr(), 51]
    for bad, mode in ((raw[:-1], 2), (raw[::-1], 2), (raw, 1), (rows, 2)):
        with pytest.raises(RuntimeError, match="layout changed"):
            group.redirect(bad, mode, at)
    sources[2].zero_()
    with pytest.raises(RuntimeError, match="layout changed"):
        group.redirect(raw, 2, at)


def _w2_scale_base():
    from dataclasses import replace

    return replace(
        _ar_coalesce_base(),
        ug_issue=2,
        ug_first_row=1,
        w2_fold=1,
        ar_coalesce=1,
        k1_stream=1,
        tag_tree=1,
        early_union=1,
        ug_epi=1,
        route_radix=1,
        w2_five=1,
    )


def test_c1_w2_scale_guards(monkeypatch):
    from dataclasses import fields, replace

    from vllm.models.kimi_k3.amd.specialized_decode.mono import run

    base = _w2_scale_base()
    assert base.w2_scale == 0 and not run.can_pack_w2(base)
    with pytest.raises(ValueError, match="w2_scale"):
        replace(base, w2_scale=1)
    with pytest.raises(ValueError, match="w2_scale"):
        replace(base, ug_scale=1, w2_scale=2)
    monkeypatch.setenv("VLLM_KIMI_SD_RUN_BUILD", "w2_scale=1")
    with pytest.raises(ValueError, match="w2_scale"):
        build_overrides(f.name for f in fields(base))
    for mode in (1, 2):
        up = replace(base, ug_scale=mode)
        for key in (up, replace(up, nblocks=8, bw=1, snapshot=1, pack_column=122)):
            assert run.can_pack_w2(key)
            down = replace(key, w2_scale=1)
            assert run.entry_key(key) == run.entry_key(down)
            assert run.exit_build(key) == run.exit_build(down)
            assert run.k1s_layout(key) == run.k1s_layout(down)
        assert not run.can_pack_w2(replace(up, route_radix=0))
        assert not run.can_pack_w2(replace(up, w2_five=0))
        assert not run.can_pack_w2(replace(up, final_join=True))


def test_c1_final_sync_guards(monkeypatch):
    from dataclasses import fields, replace

    from vllm.models.kimi_k3.amd.specialized_decode.mono import run

    up = replace(_w2_scale_base(), stream_states=True, k1_perm=1, ug_scale=1)
    wc = replace(up, w2_scale=1)
    assert not wc.final_sync and not run.can_overlap_final(up)
    with pytest.raises(ValueError, match="final_sync"):
        replace(wc, final_sync=2)
    with pytest.raises(ValueError, match="final_sync"):
        replace(up, final_sync=1)
    monkeypatch.setenv("VLLM_KIMI_SD_RUN_BUILD", "final_sync=1")
    with pytest.raises(ValueError, match="final_sync"):
        build_overrides(f.name for f in fields(wc))
    monkeypatch.delenv("K31_FINAL_SYNC", raising=False)
    assert runs_mod._w2_options(up, True, None) == [wc]
    monkeypatch.setenv("K31_FINAL_SYNC", "1")
    assert runs_mod._w2_options(up, False, None) == []
    for nb in range(1, 9):
        k = replace(wc, nblocks=nb, snapshot=int(nb >= 7))
        bs = replace(k, final_sync=1)
        assert run.can_overlap_final(k)
        expected = [bs, k] if nb in (4, 7, 8) else [k]
        assert runs_mod._w2_options(replace(k, w2_scale=0), True, None) == expected
        assert run.entry_key(k) == run.entry_key(bs)
        assert run.exit_build(k) == run.exit_build(bs)
        assert run.k1s_layout(k) == run.k1s_layout(bs)
        assert not run.can_overlap_final(replace(k, snapshot=1 - k.snapshot))
        assert not run.can_overlap_final(replace(k, bw=1))
    for shifted in (replace(up, pack_column=78), replace(up, ug_scale=2)):
        candidate = replace(shifted, w2_scale=1)
        assert runs_mod._w2_options(shifted, True, None) == [candidate]
    for change in (
        {"pack_column": 78},
        {"ug_scale": 2},
        {"k1_perm": 0},
        {"dma_in": 0},
        {"kdr": 0},
        {"ar_ahead": 0},
        {"inline_top": ""},
        {"exit_pre": 0},
        {"final_join": True},
        {"dense_first": True},
        {"timeline": True},
        {"dbg": True},
    ):
        assert not run.can_overlap_final(replace(wc, **change)), change


def test_c1_route_grid_options(monkeypatch):
    """The eight-wave route is optional even on an eligible W2 join."""
    from dataclasses import fields, replace

    from vllm.models.kimi_k3.amd.specialized_decode.mono import layer, run

    up = replace(_w2_scale_base(), stream_states=True, k1_perm=1, ug_scale=1)
    wc = replace(up, w2_scale=1)
    assert not wc.route_grid and not run.can_route_grid(up)
    with pytest.raises(ValueError, match="route_grid"):
        replace(wc, route_grid=2)
    with pytest.raises(ValueError, match="route_grid"):
        replace(up, route_grid=1)
    monkeypatch.setenv("VLLM_KIMI_SD_RUN_BUILD", "route_grid=1")
    with pytest.raises(ValueError, match="route_grid"):
        build_overrides(f.name for f in fields(wc))
    monkeypatch.delenv("K31_FINAL_SYNC", raising=False)
    assert runs_mod._w2_options(up, True, None) == [wc]
    grid = replace(wc, route_grid=1)
    assert runs_mod._w2_options(up, True, None, grid=True) == [grid, wc]
    assert runs_mod._w2_options(up, False, None, grid=True) == []
    assert run.entry_key(grid) == run.entry_key(wc)
    assert run.exit_build(grid) == run.exit_build(wc)
    assert run.k1s_layout(grid) == run.k1s_layout(wc)
    monkeypatch.setenv("K31_FINAL_SYNC", "1")
    for nb in range(1, 9):
        k = replace(up, nblocks=nb, snapshot=int(nb >= 7))
        base = runs_mod._w2_options(k, True, None)
        assert bool(base[0].final_sync) == (nb in (4, 7, 8))
        # Short joins require grouped W2 in addition to packed W2.
        assert run.can_route_grid(base[0]) == (nb >= 3)
        extra = [replace(base[0], route_grid=1)] if nb >= 3 else []
        assert runs_mod._w2_options(k, True, None, grid=True) == extra + base
    for k in (
        replace(up, bw=1),
        replace(up, pack_column=78),
        replace(up, ug_scale=2),
        replace(up, opt=up.opt & ~layer.OPT_RLOG_PARTS),
    ):
        assert not run.can_route_grid(replace(k, w2_scale=1))
        assert runs_mod._w2_options(k, True, None, grid=True) == runs_mod._w2_options(
            k, True, None
        )


@pytest.mark.parametrize(
    "nb,write,column",
    [
        (1, 0, -1),
        (1, 0, 74),
        (2, 0, -1),
        (2, 1, -1),
        (3, 1, -1),
        (4, 1, 106),
        (5, 1, -1),
        (5, 0, 117),
        (6, 1, -1),
        (7, 1, 96),
        (8, 1, 122),
    ],
)
def test_grouped_route_grid_options(nb, write, column, monkeypatch):
    from dataclasses import replace

    from vllm.models.kimi_k3.amd.specialized_decode.mono import layer, run
    from vllm.models.kimi_k3.amd.specialized_decode.runtime import peer

    up = replace(
        _w2_scale_base(),
        nblocks=nb,
        stream_states=True,
        bw=write,
        snapshot=int(nb >= 7),
        k1_perm=1,
        ug_scale=1,
        pack_column=column,
    )
    wc = replace(up, w2_scale=1)
    grouped = replace(wc, w2_group=1)
    grid = replace(grouped, route_grid=1)
    assert layer.k2_rlogp(run.k2_key(wc)) == (nb >= 3)
    assert not run.can_route_grid(wc) and run.can_route_grid(grouped)
    assert run.attn_vals_words(wc) == 8 * (nb + 1) * 128
    assert run.attn_vals_words(grid) == max(4 * 896, run.attn_vals_words(wc))
    assert 4 * (run.attn_vals_words(grid) + 8 * 128) <= run.DMA_BASE
    assert run.k1s_layout(grid) == run.k1s_layout(grouped)
    assert run.entry_key(grid) == run.entry_key(grouped)
    assert run.exit_build(grid) == run.exit_build(grouped)
    assert runs_mod._w2_options(up, True, None, grid=True) == [wc]
    assert runs_mod._w2_options(up, True, None, group=True) == [grouped, wc]
    assert runs_mod._w2_options(up, True, None, grid=True, group=True) == [
        grid,
        grouped,
        wc,
    ]
    assert runs_mod._w2_options(up, False, None, grid=True, group=True) == []
    assert not run.can_route_grid(
        replace(grouped, opt=grouped.opt & ~layer.OPT_RLOG_PARTS)
    )
    assert not run.can_route_grid(replace(grouped, stream_states=False))
    assert not run.can_route_grid(replace(grouped, final_sync=1))
    monkeypatch.setattr(peer, "tp_agree", lambda value, cpu: False)
    assert runs_mod._w2_options(up, True, None, grid=True, group=True) == [grouped, wc]


@pytest.mark.parametrize("column", [-1, 117])
def test_route_grid_shifted_agreement(column, monkeypatch):
    """At DSA 55 only rank seven has a shifted K1 column."""
    from dataclasses import replace

    from vllm.models.kimi_k3.amd.specialized_decode.runtime import peer

    up = replace(
        _w2_scale_base(),
        stream_states=True,
        k1_perm=1,
        ug_scale=1,
        nblocks=5,
        pack_column=column,
    )
    plain = replace(up, w2_scale=1)
    grouped = replace(plain, w2_group=1)
    votes = []

    def agree(value, cpu):
        votes.append(value)
        return len(votes) == 2

    monkeypatch.setattr(peer, "tp_agree", agree)
    choices = runs_mod._w2_options(up, True, None, grid=True, group=True)
    assert votes == [column == -1, True]
    assert choices == [replace(grouped, route_grid=1), grouped, plain]


@pytest.mark.parametrize("column", [-1, 78])
@pytest.mark.parametrize("approved", [False, True])
def test_four_block_joint_vote(column, approved, monkeypatch):
    from dataclasses import replace

    from vllm.models.kimi_k3.amd.specialized_decode.mono import run
    from vllm.models.kimi_k3.amd.specialized_decode.runtime import peer

    up = replace(
        _w2_scale_base(), stream_states=True, k1_perm=1, ug_scale=1, pack_column=column
    )
    wc = replace(up, w2_scale=1)
    joint = replace(wc, w2_group=1, route_grid=1, final_sync=1)
    assert run.can_overlap_final(wc) == (column == -1)
    assert run.can_route_grid(joint)
    assert run.k1s_layout(joint) == run.k1s_layout(wc)
    assert not run.can_route_grid(replace(joint, pack_column=96))
    assert not run.can_route_grid(replace(joint, snapshot=1))
    votes = []

    def agree(value, cpu):
        votes.append(value)
        return len(votes) == 2 and approved and value

    # Rank three declined standalone FINAL and the plain grid.
    monkeypatch.setattr(peer, "tp_min", lambda value, cpu: 1)
    monkeypatch.setattr(peer, "tp_agree", agree)
    monkeypatch.setenv("K31_FINAL_SYNC", "1")
    opts = runs_mod._w2_options(up, True, None, grid=True, group=True)
    assert votes == [column == -1, True]
    assert opts == ([joint, wc] if approved else [wc])
    votes.clear()
    monkeypatch.delenv("K31_FINAL_SYNC")
    assert runs_mod._w2_options(up, True, None, grid=True, group=True) == [wc]
    assert votes == [column == -1, False]


@pytest.mark.parametrize("column", [-1, 96])
def test_seven_block_write_without_snapshot(column):
    from dataclasses import replace

    from vllm.models.kimi_k3.amd.specialized_decode.mono import run

    up = replace(
        _w2_scale_base(),
        nblocks=7,
        stream_states=True,
        k1_perm=1,
        ug_scale=1,
        bw=1,
        pack_column=column,
        snapshot=0,
    )
    wc = replace(up, w2_scale=1)
    grouped = replace(wc, w2_group=1)
    grid = replace(grouped, route_grid=1)
    assert run.can_route_grid(grouped)
    assert not run.can_route_grid(wc)
    assert not run.can_route_grid(replace(grouped, nblocks=8))
    assert not run.can_route_grid(replace(grouped, bw=0))
    assert run.entry_key(grid) == run.entry_key(grouped)
    assert run.exit_build(grid) == run.exit_build(grouped)
    assert runs_mod._w2_options(up, True, None, grid=True, group=True) == [
        grid,
        grouped,
        wc,
    ]


def test_route_grid_pairs():
    """Pair compaction must preserve expert order, even at source boundaries."""
    from vllm.models.kimi_k3.amd.specialized_decode.mono.stages import moe

    pairs = [moe.route_grid_pair(w, lane) for w in range(8) for lane in range(56)]
    assert pairs == list(range(0, 896, 2))
    indices: list[int] = []
    for e in pairs:
        source, local = divmod(e, 112)
        for part in range(4):
            for t in range(8):
                pos = moe.rlogp_pair(source, part, 8, t, local)
                assert pos % 2 == 0
                assert pos + 1 == moe.rlogp_pair(source, part, 8, t, local + 1)
                indices.extend((pos, pos + 1))
    assert sorted(indices) == list(range(8 * 4 * 896))


def test_c1_final_sync_drain_ownership():
    """Every DMA CTA and the seven local UP wave-zero aliases must drain."""
    from vllm.models.kimi_k3.amd.specialized_decode.mono import run
    from vllm.models.kimi_k3.amd.specialized_decode.mono.attention.back import sent_ix

    for rank in range(8):
        for bid in range(256):
            if bid >= 56:
                assert run.drain_before_final(bid, rank)
                continue
            # Wave zero writes and reads a contiguous group of 64 pairs.
            sent = sent_ix(rank, 896 * rank + 16 * bid, 0, 8, 7168)
            read = sent_ix(rank, 128 * bid, 0, 8, 7168)
            assert run.drain_before_final(bid, rank) == (read == sent)


def test_c1_w2_group_guards(monkeypatch):
    from dataclasses import fields, replace

    from vllm.models.kimi_k3.amd.specialized_decode.mono import run

    up = replace(_w2_scale_base(), stream_states=True, k1_perm=1, ug_scale=1)
    wc = replace(up, w2_scale=1)
    assert wc.w2_group == 0
    for bad in ({"w2_group": 6}, {"w2_group": 1, "ug_scale": 2}):
        with pytest.raises(ValueError, match="w2_group"):
            replace(wc, **bad)
    with pytest.raises(ValueError, match="w2_group"):
        replace(up, w2_group=1)
    monkeypatch.setenv("VLLM_KIMI_SD_RUN_BUILD", "w2_group=1")
    with pytest.raises(ValueError, match="w2_group"):
        build_overrides(f.name for f in fields(wc))

    monkeypatch.delenv("K31_FINAL_SYNC", raising=False)
    monkeypatch.delenv("K31_W2_GROUP", raising=False)
    monkeypatch.setenv("K31_W2_SCALE", "1")
    assert runs_mod._w2_mode(1, None) == 1
    assert runs_mod._w2_options(up, True, None) == [wc]
    monkeypatch.setenv("K31_W2_GROUP", "1")
    assert runs_mod._w2_mode(1, None) == 2
    assert runs_mod._w2_mode(2, None) == 1
    assert runs_mod._w2_options(up, False, None, group=True) == []
    assert runs_mod._w2_options(up, True, None, group=True) == [wc]
    grid = replace(wc, route_grid=1)
    assert runs_mod._w2_options(up, True, None, group=True, grid=True) == [
        grid,
        wc,
    ]
    monkeypatch.setenv("K31_FINAL_SYNC", "1")
    bs = replace(wc, final_sync=1)
    assert runs_mod._w2_options(up, True, None, group=True) == [
        bs,
        wc,
    ]
    full = replace(bs, route_grid=1)
    assert runs_mod._w2_options(up, True, None, group=True, grid=True) == [
        replace(full, w2_group=1),
        full,
        bs,
        wc,
    ]
    assert runs_mod._w2_options(up, True, None, grid=True) == [full, bs, wc]
    assert runs_mod._w2_options(up, False, None, grid=True, group=True) == []
    shifted = replace(up, pack_column=78)
    assert runs_mod._w2_options(shifted, True, None, group=True, grid=True) == [
        replace(full, pack_column=78, w2_group=1),
        replace(shifted, w2_scale=1),
    ]
    for key in (
        replace(shifted, nblocks=5),
        replace(up, bw=1),
        replace(up, nblocks=8, bw=1, snapshot=1),
    ):
        plain = replace(key, w2_scale=1)
        grouped = replace(plain, w2_group=1)
        assert run.can_pack_w2(grouped)
        opts = runs_mod._w2_options(key, True, None, group=True, grid=True)
        assert opts == [replace(grouped, route_grid=1), grouped, plain]
        assert run.entry_key(grouped) == run.entry_key(plain)
        assert run.exit_build(grouped) == run.exit_build(plain)
        assert run.k1s_layout(grouped) == run.k1s_layout(plain)
    monkeypatch.setenv("K31_W2_SCALE", "0")
    assert runs_mod._w2_mode(1, None) == 0


def test_ug_stream_schedule(monkeypatch):
    from dataclasses import replace

    from vllm.models.kimi_k3.amd.specialized_decode.mono import run
    from vllm.models.kimi_k3.amd.specialized_decode.mono.stages import moe

    k = replace(
        _w2_scale_base(),
        stream_states=True,
        k1_perm=1,
        ug_scale=1,
        w2_scale=1,
        w2_group=1,
        route_grid=1,
        final_sync=1,
    )
    for nb in range(1, 9):
        for sync in range(2):
            case = replace(
                k,
                nblocks=nb,
                final_sync=sync,
                group_heads=int(nb <= 6),
                snapshot=int(nb > 6),
            )
            expected = nb in ((4, 7, 8) if sync else (1, 2, 6))
            assert run.use_ug_stream(case) == expected
    assert not run.use_ug_stream(replace(k, k1_perm=0))
    assert not run.use_ug_stream(replace(k, w2_group=0))
    assert not run.use_ug_stream(replace(k, route_grid=0))
    assert not run.use_ug_stream(replace(k, bw=1, final_sync=0))
    assert not run.use_ug_stream(replace(k, ug_epi=0))
    calls = []
    monkeypatch.setattr(moe, "rsrc", lambda ptr: ptr)
    monkeypatch.setattr(moe.rocdl, "sched_barrier", lambda mask: calls.append(mask))
    monkeypatch.setattr(
        moe,
        "fp4_tile_load",
        lambda *args: args,
    )
    ctx = {"args": {"w13": 1234}}
    words = []
    for lo, hi in ((0, 8), (8, 12), (12, 14)):
        words.extend(moe.ug_stream_loads(ctx, 4096, lo, hi))
    assert words == [(1234, 4096, 0, moe.W13_K, i, 0) for i in range(14)]
    assert calls == [0] * 6


def test_c1_moment_and_latent_poll_schedules():
    from dataclasses import replace

    from vllm.models.kimi_k3.amd.specialized_decode.mono import layer, run

    base = replace(
        _w2_scale_base(),
        stream_states=True,
        k1_perm=1,
        ug_scale=1,
        w2_scale=1,
        w2_group=1,
        route_grid=1,
        final_sync=1,
    )
    for nb in range(1, 9):
        k = replace(base, nblocks=nb, group_heads=int(nb <= 6), snapshot=int(nb >= 7))
        assert run.use_moment_poll(k) == (nb in (4, 7, 8))
        assert run.use_latent_poll(k) == (nb in (4, 7))
    for column in (-1, 78):
        k = replace(base, pack_column=column)
        assert run.use_moment_poll(k)
        assert run.use_latent_poll(k)
    for other in (
        replace(base, bw=1, final_sync=0),
        replace(base, final_sync=0),
        replace(base, opt=base.opt & ~layer.OPT_BATCH),
        replace(base, route_grid=0),
        replace(base, w2_group=0),
        replace(base, k1_perm=0),
    ):
        assert not run.use_moment_poll(other)
        assert not run.use_latent_poll(other)


def test_paired_pv_schedule():
    from dataclasses import replace

    from vllm.models.kimi_k3.amd.specialized_decode.mono import run

    base = replace(
        _w2_scale_base(),
        stream_states=True,
        k1_perm=1,
        ug_scale=1,
        w2_scale=1,
        w2_group=1,
        route_grid=1,
    )
    for nb in range(1, 9):
        k = replace(
            base,
            nblocks=nb,
            group_heads=int(nb <= 6),
            snapshot=int(nb >= 7),
            final_sync=int(nb in (4, 7, 8)),
        )
        assert run.use_moment_poll(k) == (nb in (2, 3, 4, 5, 6, 7, 8))
        assert run.use_latent_poll(k) == (nb in (2, 3, 4, 5, 6, 7))
        enabled = nb in (1, 2, 3, 5, 6, 8)
        assert run.use_paired_pv(k) == enabled
        for other in (
            replace(k, bw=1, group_heads=0),
            replace(k, join=1),
            replace(k, final_sync=1 - k.final_sync),
            replace(k, route_grid=0),
            replace(k, w2_group=0),
            replace(k, k1_perm=0),
        ):
            assert not run.use_paired_pv(other)


def test_paired_pv_lane_order():
    # Each 16-lane row starts with four columns per fragment.
    # Swap row 1 of each even fragment with row 0 of the next
    # fragment, and likewise for rows 3 and 2.
    for wave in range(4):
        got = {}
        for pair in range(4):
            start = wave * 128 + pair * 32
            left = [list(range(start + 4 * g, start + 4 * g + 4)) for g in range(4)]
            right = [[x + 16 for x in group] for group in left]
            for g in (0, 2):
                left[g + 1], right[g] = right[g], left[g + 1]
            for g in range(4):
                col = start + (g % 2) * 16 + (g // 2) * 8
                assert col % 8 == 0
                for i, x in enumerate(left[g] + right[g]):
                    assert col + i not in got
                    got[col + i] = x
        assert got == {i: i for i in range(wave * 128, (wave + 1) * 128)}


def test_mx_input_writes_keep_regular_attnres():
    from dataclasses import replace

    from vllm.models.kimi_k3.amd.specialized_decode.mono import run

    base = replace(
        _w2_scale_base(),
        stream_states=True,
        k1_perm=1,
        ug_scale=1,
        w2_scale=1,
        w2_group=1,
        route_grid=1,
        bw=1,
    )
    for nb in range(2, 9):
        key = replace(base, nblocks=nb, snapshot=int(nb >= 7))
        for column in (-1, 106 if nb == 4 else 122):
            k = replace(key, pack_column=column)
            assert not run.can_premix(k)
            assert run.can_mx_input(k)
            mx = replace(k, mx_input=1)
            assert not mx.premix_at
            assert run.k1s_layout(mx) == run.k1s_layout(k)
            assert run.entry_key(mx) == run.entry_key(k)
            assert run.exit_build(mx) == run.exit_build(k)
    assert run.can_mx_input(replace(base, nblocks=7, snapshot=0))
    for bad in (
        replace(base, premix_at=256),
        replace(base, ar_ahead=0),
        replace(base, route_grid=0),
        replace(base, bw=0),
        replace(base, packed_input=False),
        replace(base, join=1),
    ):
        assert not run.can_mx_input(bad)


def test_premix_reservation_and_schedule():
    from dataclasses import replace

    from vllm.models.kimi_k3.amd.specialized_decode.mono import run
    from vllm.models.kimi_k3.amd.specialized_decode.mono.attention import premix

    base = replace(
        _w2_scale_base(),
        stream_states=True,
        k1_perm=1,
        ug_scale=1,
        w2_scale=1,
        w2_group=1,
        route_grid=1,
    )
    keys = [
        replace(
            base,
            nblocks=nb,
            group_heads=int(nb <= 6),
            snapshot=int(nb >= 7),
            final_sync=int(nb in (4, 7, 8)),
        )
        for nb in range(1, 9)
    ]
    keys.extend(
        replace(keys[i - 1], pack_column=column)
        for i, column in ((1, 74), (4, 78), (5, 117))
    )
    at = (max(map(run.k1s_bytes, keys)) + 255) // 256 * 256
    for k in keys:
        assert run.can_premix(k)
        assert not run.can_premix(replace(k, bw=1, group_heads=0, final_sync=0))
        assert not run.can_premix(replace(k, ar_ahead=0))
        assert not run.can_premix(replace(k, route_grid=0))
        assert not run.can_premix(replace(k, final_sync=1 - k.final_sync))
        assert not run.can_premix(replace(k, k1_perm=0))
        assert not run.can_premix(replace(k, join=1))
        for bad in (at - 1, -256, 256, 1 << 31):
            with pytest.raises(ValueError, match="premix scratch"):
                run.k1s_bytes(replace(k, premix_at=bad))
        active = replace(k, premix_at=at)
        assert run.can_premix(active)
        assert not run.can_mx_input(k)
        assert run.can_mx_input(active)
        mx = replace(active, mx_input=1)
        assert run.can_mx_input(mx)
        assert not run.can_mx_input(replace(mx, ar_ahead=0))
        assert not run.can_mx_input(replace(mx, bw=1))
        assert not run.can_mx_input(replace(mx, final_join=True))
        assert run.k1s_layout(mx) == run.k1s_layout(active)
        assert run.entry_key(mx) == run.entry_key(active)
        assert run.exit_build(mx) == run.exit_build(active)
        layout = run.k1s_layout(active)
        assert layout.pop("premix") == (at, run.PREMIX_BYTES)
        assert layout == run.k1s_layout(k)
        assert run.k1s_bytes(active) == at + run.PREMIX_BYTES
    # Each seam is one FP32 tile and 2 tagged words per token per CTA.
    assert run.PREMIX_BYTES == 8 * premix.STRIDE == 2 << 20
    assert premix.ROW_BYTES == 8 * run.HIDDEN * 4
    assert premix.ROW_BYTES + run.NA * 8 * 2 * 8 <= premix.STRIDE


def _raw_moment_base():
    from dataclasses import replace

    return replace(
        _w2_scale_base(),
        nblocks=8,
        group_heads=0,
        snapshot=1,
        stream_states=True,
        k1_perm=1,
        ug_scale=1,
        w2_scale=1,
        w2_group=1,
        route_grid=1,
        final_sync=1,
        premix_at=848640,
        mx_input=1,
        mx_gate=1,
    )


def test_raw_moment_layout():
    from dataclasses import replace

    from vllm.models.kimi_k3.amd.specialized_decode.mono import run
    from vllm.models.kimi_k3.amd.specialized_decode.mono.attention import kda, premix
    from vllm.models.kimi_k3.amd.specialized_decode.mono.common import sync

    base = _raw_moment_base()
    at = base.premix_at
    key = replace(base, up_front=2)
    assert run.use_raw_moments(key)
    for change in (
        dict(up_front=1),
        dict(snapshot=0),
        dict(pack_column=122),
        dict(bw=1),
        dict(final_join=True),
        dict(stream_states=False),
        dict(final_sync=0),
        dict(mx_gate=0),
        dict(ugp=4),
        dict(premix_at=0),
        dict(k1_perm=0),
    ):
        assert not run.use_raw_moments(replace(key, **change))
    end = at + run.PREMIX_BYTES
    lay = run.k1s_layout(key)
    assert lay.pop("moments") == (end, 7 * 7168)
    assert lay == run.k1s_layout(base)
    assert run.k1s_bytes(key) == end + run.MOMENT_BYTES
    with pytest.raises(ValueError, match="moment scratch"):
        run.k1s_layout(replace(key, premix_at=(1 << 31) - run.PREMIX_BYTES - 256))

    # TP admission precedes graph capture. Do not touch a shorter legacy buffer.
    buf = _aligned_bytes(end + run.MOMENT_BYTES)
    owner = SimpleNamespace(k1s=buf, premix_at=at)
    head = SimpleNamespace(owner=owner, layers=[1, 2, 3])
    assert runs_mod._mx_up_key(run, head, base, 87, buf.device) == key
    assert runs_mod._mx_up_key(run, head, base, 83, buf.device) is None
    for bad in (
        buf[:-1],
        buf[:end],
        buf.view(torch.int32),
        _aligned_bytes(buf.numel() + 1)[1:],
    ):
        owner.k1s = bad
        assert runs_mod._mx_up_key(run, head, base, 87, buf.device) is None

    assert sync.SENT == -1 and sync.SENT_NAN & 0xFFFFFFFF == 0xFFC0FFC0
    assert premix.MOMENT_BYTES == 56 * 8 * 16
    assert [
        t * 224 + lane * 4 + j for t in range(8) for lane in range(56) for j in range(4)
    ] == list(range(1792))
    slots = {
        kda.ahead_index(task, t): (task, t) for task in range(56) for t in range(8)
    }
    assert sorted(slots) == list(range(448))
    for lane in range(64):
        for k in range(7):
            assert slots[kda.ahead_read(k, lane)] == (7 * (lane // 8) + k, lane % 8)


def test_owner_final_options(monkeypatch):
    from dataclasses import fields, replace

    from vllm.models.kimi_k3.amd.specialized_decode.mono import run
    from vllm.models.kimi_k3.amd.specialized_decode.runtime import peer

    key = replace(_raw_moment_base(), up_front=2)
    assert not key.owner_final and run.can_owner_final(key)
    owner = replace(key, owner_final=1)
    assert run.entry_key(owner) == run.entry_key(key)
    assert run.exit_build(owner) == run.exit_build(key)
    assert run.k1s_layout(owner) == run.k1s_layout(key)
    monkeypatch.setenv("VLLM_KIMI_SD_RUN_BUILD", "owner_final=1")
    with pytest.raises(ValueError, match="owner_final"):
        build_overrides(f.name for f in fields(key))
    for bad in (-1, True, 2):
        with pytest.raises(ValueError, match="owner_final"):
            replace(key, owner_final=bad)

    options = runs_mod._mx_up_options
    assert options(run, key, 87, None) == [owner, key]
    assert options(run, key, 83, None) == [key]
    assert options(run, None, 87, None) == []
    for change in (
        dict(nblocks=4, snapshot=0, group_heads=1),
        dict(bw=1),
        dict(up_front=1),
        dict(final_sync=0),
        dict(mx_gate=0),
        dict(snapshot=0),
        dict(pack_column=122),
        dict(final_join=True),
    ):
        other = replace(key, **change)
        assert not run.can_owner_final(other)
    # A peer may support ordinary MX UP only, or neither protocol.
    monkeypatch.setattr(peer, "tp_min", lambda level, cpu: min(level, 1))
    assert options(run, key, 87, None) == [key]
    monkeypatch.setattr(peer, "tp_min", lambda level, cpu: 0)
    assert options(run, key, 87, None) == []


def test_owner_final_slots():
    from vllm.models.kimi_k3.amd.specialized_decode.mono.attention import back
    from vllm.models.kimi_k3.amd.specialized_decode.mono.stages import moe

    # The two remote jobs must share one owner. Every nonlocal job is sent
    # once, including the four extra pairs assigned to CTAs 224 through 227.
    for rank in range(8):
        remote: list[int] = []
        for bid in range(64, 256):
            start = bid - 224 if bid >= 224 else bid - 32
            for task in range(start, 196, 192):
                j = ((rank + 1) * 56 + task * 2) % 448
                assert moe.final_owner(j, 16) == moe.final_owner(j + 1, 16) == j // 56
                remote.extend((j, j + 1))
        assert sorted(remote) == [j for j in range(448) if j // 56 != rank]

    # Each of the 56 receive CTAs takes eight adjacent wave tiles. Check
    # that K1 and the last DSA exit read precisely the owner's broadcast.
    assert moe.UP_TASKS == 56 and moe.UP_N == 896
    for bid in range(56):
        for tid in range(512):
            j, lane = divmod(512 * bid + tid, 64)
            t, pair = back.sent_item(tid, 8)
            ix = back.sent_ix(bid // 7, bid * 128 + 2 * pair, t, 8, 7168)
            assert moe.final_owner(bid, 128) == moe.final_owner(j, 16) == bid // 7
            assert ix == back.sent_ix(
                j // 56, j * 16 + 2 * (lane % 8), lane // 8, 8, 7168
            )


def test_owner_final_helpers():
    from vllm.models.kimi_k3.amd.specialized_decode.mono.stages import moe

    class Scalar(int):
        def __ge__(self, other):
            return SimpleNamespace(select=lambda a, b: a if int(self) >= other else b)

        def __lt__(self, other):
            return SimpleNamespace(select=lambda a, b: a if int(self) < other else b)

    # Tag every remote pair by its absolute source address. Each helper
    # must supply a distinct LDS cell for exactly one lane of wave zero.
    for rank in range(8):
        for j in (0, 1, 55):
            tile = 56 * rank + j
            panel = {}
            for wi in range(7):
                for lane in range(64):
                    slot = moe.remote_sd_slot(wi, lane)
                    assert slot not in panel
                    panel[slot] = moe.remote_sd_index(rank, tile * 16, Scalar(wi), lane)
            assert sorted(panel) == list(range(448))
            for lane in range(64):
                want = [(src * 448 + tile) * 64 + lane for src in range(8)]
                words = [panel[moe.remote_sd_slot(i, lane)] for i in range(7)]
                assert words == want[:rank] + want[rank + 1 :]
                terms = moe.remote_sd_terms(Scalar(rank), words)
                terms[rank] = want[rank]
                assert terms == want


def test_owner_final_lds_reuse():
    from vllm.models.kimi_k3.amd.specialized_decode.mono import run
    from vllm.models.kimi_k3.amd.specialized_decode.mono.stages import moe

    assert moe.UP_TASKS == 56 and moe.remote_sd_slot(6, 63) == 447
    assert run.DMA_BASE >= 448 * 4
    # A W2 worker ends in down_fold's barrier. If the swap moves W2
    # elsewhere, the CTA must have reached the last W13 barrier first.
    for count in range(1, 129):
        total = count * moe.UG_GROUPS
        for bid in range(moe.UP_TASKS):
            down = bid ^ 224 if run.swap_w2_row(bid, total) else bid
            if down >= moe.DOWN_TASKS:
                assert 16 <= bid < 32
                assert run.first_ug_task({"ug_interleave": False}, bid) < total


def test_compact_inter_layout():
    from vllm.models.kimi_k3.amd.specialized_decode.mono.attention import premix
    from vllm.models.kimi_k3.amd.specialized_decode.mono.stages import moe

    assert premix.ROW_BYTES + 7168 <= premix.INTER_OFFSET
    assert premix.INTER_OFFSET + 6144 * 4 == premix.STRIDE
    # After the header drains, every producer must see a fresh marker.
    clear = [
        ((t * 3 + j) * 64 + lane) * 4 + k
        for t in range(8)
        for j in range(3)
        for lane in range(64)
        for k in range(4)
    ]
    assert clear == list(range(6144))
    stored = {}
    for pick in range(128):
        for g in range(12):
            at = moe._isc_index({"pack_down": True}, pick, g)
            for j in range(4):
                stored[at * 4 + j] = pick * 52 + g * 4 + j
    assert sorted(stored) == clear
    for tid in range(512):
        for step in range(3):
            at = (tid >> 2) * 52 + (tid & 3) * 4 + step * 16
            for j in range(4):
                assert stored[(tid + 512 * step) * 4 + j] == at + j


def test_compact_inter_escapes_only_negative_zeros():
    from vllm.models.kimi_k3.amd.specialized_decode.mono.stages import moe

    # Each E2M1 nibble in 0x88888888 represents negative zero.
    marker = 0xFFFFFFFF
    assert marker ^ moe.INTER_XOR == 0x88888888
    for word in (0, 0x88888888, 0x88888887, 0x88888889, marker):
        encoded = word ^ moe.INTER_XOR
        if encoded == marker:
            encoded = moe.INTER_XOR
        assert encoded != marker
        assert encoded ^ moe.INTER_XOR == (0 if word == 0x88888888 else word)


def test_c1_inter_poll_layout():
    from vllm.models.kimi_k3.amd.specialized_decode.mono.stages import moe

    activation, scale = object(), object()
    seen: dict[object, list[int]] = {activation: [], scale: []}
    for tid in range(512):
        specs = moe._inter_specs({"tid": tid, "inter": activation, "isc": scale})
        assert len(specs) == 9
        assert sum(n for _, _, n in specs) == 15
        for region, start, count in specs:
            assert start % count == 0
            seen[region].extend(range(start, start + count))
    assert sorted(seen[activation]) == list(range(128 * 48))
    assert sorted(seen[scale]) == list(range(128 * 12))


def test_c1_w2_group_ownership_and_offsets():
    from vllm.models.kimi_k3.amd.specialized_decode.mono.stages import moe

    for nu in range(1, 129):
        rounds = (12 * nu + 255) // 256
        for bid in range(224):
            owns_last = len(range(255 - bid, 12 * nu, 256)) == rounds
            expected = nu >= 40 and owns_last
            assert (not moe.w2_group_miss(nu, bid)) == expected
    for e in (0, 1, 448, 895):
        for bid in range(224):
            for lane in range(64):
                base, scale = moe.w2_group_offsets(e * 224 + bid, lane)
                assert base == e * (3584 * 384 // 8) + bid * 768 + lane * 4
                assert scale == (e * 224 + bid) * 32 + lane // 2


def test_c1_w2_scale_bytes():
    from vllm.models.kimi_k3.amd.specialized_decode.mono.common.mx import scale_index
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.w2_scale import pack_part

    # Address each useful byte via the original reader. Poison all padding.
    lane = torch.arange(64)
    row = 16 * torch.arange(224)[:, None] + lane % 16
    kb = 4 * torch.arange(3) + lane[:, None] // 16
    at = scale_index(row[..., None], kb, 16)
    raw = torch.full((2, 3584 * 16), 255, dtype=torch.uint8)
    codes = torch.randint(112, 128, (2, 224, 64, 3), dtype=torch.uint8)
    codes[:, 0, 0] = 112
    codes[:, -1, -1] = 127
    raw[:, at] = codes
    prior = raw.clone()
    packed, valid = pack_part(raw)
    assert valid and torch.equal(raw, prior)
    assert packed.shape == (2, 224, 32, 4)
    words = packed.contiguous().view(torch.int32).squeeze(-1)
    restored = ((words[..., lane >> 1] >> (4 * (lane & 1))) & 0x0F0F0F) + 0x707070
    for step in range(3):
        assert torch.equal(((restored >> (8 * step)) & 255).byte(), codes[..., step])
    for bad in (0, 111, 128, 255):
        raw[-1, at[-1, -1, -1]] = bad
        assert not pack_part(raw)[1]


def test_c1_w2_scale_redirect():
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.w2_scale import (
        W2Scales,
        _disjoint,
    )
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.w13_scale import _identity

    raw = torch.zeros((4, 64), dtype=torch.uint8)
    sources = tuple(raw.unbind())
    assert _disjoint(sources)
    assert not _disjoint((*sources, raw[2, 32:]))
    data = torch.zeros((4, 32), dtype=torch.uint8)
    group = W2Scales(3, sources, data, tuple(_identity(t) for t in (*sources, data)))
    at = ("slot", "skip_k1", "w13s", "w2s").index
    base = [[3 + i, int(i == 0), 51, src.data_ptr()] for i, src in enumerate(sources)]
    rows = [row.copy() for row in base]
    group.redirect(rows, at)
    for i, row in enumerate(rows):
        assert row == [3 + i, int(i == 0), 51, data[i].data_ptr()]
        assert base[i][-1] == sources[i].data_ptr()
    changed = [row.copy() for row in base]
    changed[-1][-1] = 0
    for bad in (base[:-1], base[::-1], changed, rows):
        prior = [row.copy() for row in bad]
        with pytest.raises(RuntimeError, match="layout changed"):
            group.redirect(bad, at)
        assert bad == prior
    raw[1].zero_()
    with pytest.raises(RuntimeError, match="layout changed"):
        group.redirect(base, at)


def test_c1_early_union_guards(monkeypatch):
    from dataclasses import fields, replace

    from vllm.models.kimi_k3.amd.specialized_decode.mono import run

    base = replace(
        _ar_coalesce_base(),
        ug_issue=2,
        ug_first_row=1,
        w2_fold=1,
        ar_coalesce=1,
        k1_stream=1,
    )
    assert not run.use_early_union(base)
    with pytest.raises(ValueError, match="early_union"):
        replace(base, early_union=2)
    names = [f.name for f in fields(base)]
    monkeypatch.setenv("VLLM_KIMI_SD_RUN_BUILD", "early_union=-1")
    with pytest.raises(ValueError, match="early_union"):
        build_overrides(names)
    monkeypatch.setenv("VLLM_KIMI_SD_RUN_BUILD", "early_union=1")
    key = replace(base, **build_overrides(names))
    assert run.use_early_union(key)
    assert run.use_early_union(
        replace(key, tag_tree=1, nblocks=8, bw=1, snapshot=1, pack_column=122)
    )
    for changes in (
        {"ug_first_row": 0},
        {"k1_stream": 0},
        {"ug_issue": 1},
        {"route_wave": 0},
        {"join": 0, "inline_top": ""},
        {"dense_first": True},
        {"final_join": True},
        {"timeline": True},
    ):
        assert not run.use_early_union(replace(key, **changes)), changes


def test_c1_early_union_payloads():
    from vllm.models.kimi_k3.amd.specialized_decode.mono.stages import moe

    def poll(specs, batch=12):
        assert len(specs) <= batch
        return [list(range(start, start + n)) for _, start, n in specs]

    c = {"poll": poll, "route": "r", "peer": {"latq4_own": "lq"}}
    for lane in range(64):
        a = lane // 8 * 32 + lane % 8 * 2
        ids, weights = moe._union_route(c, a)
        assert ids == [a, a + 1] and weights == [a + 16, a + 17]
        assert moe._union_route({}, a, ids + weights + [0] * 6) == [ids, weights]
    seen = []
    for tid in range(448):
        bs = [tid, tid + 448]
        lat = moe._union_latq4(c, bs)
        pending = [v for pair in lat for v in pair]
        assert moe._union_latq4({}, bs, pending) == lat
        seen.extend(pending)
    assert sorted(seen) == list(range(moe.LAT + 896))


def test_c1_tag_tree_guards(monkeypatch):
    from dataclasses import fields, replace

    from vllm.models.kimi_k3.amd.specialized_decode.mono import run

    base = replace(
        _ar_coalesce_base(), ug_issue=2, ug_first_row=1, w2_fold=1, ar_coalesce=1
    )
    assert not run.use_tag_tree(base)
    with pytest.raises(ValueError, match="tag_tree"):
        replace(base, tag_tree=2)
    monkeypatch.setenv("VLLM_KIMI_SD_RUN_BUILD", "tag_tree=-1")
    with pytest.raises(ValueError, match="tag_tree"):
        build_overrides(f.name for f in fields(base))
    monkeypatch.setenv("VLLM_KIMI_SD_RUN_BUILD", "tag_tree=1")
    key = replace(base, **build_overrides(f.name for f in fields(base)))
    assert run.use_tag_tree(key)
    assert run.use_tag_tree(
        replace(key, nblocks=8, bw=1, snapshot=1, k1_stream=1, pack_column=122)
    )
    for changes in (
        {"ar_coalesce": 0},
        {"ug_issue": 1},
        {"ug_first_row": 0},
        {"w2_fold": 0},
        {"join": 0, "inline_top": ""},
        {"packed_input": False},
        {"final_join": True},
        {"dense_first": True},
        {"timeline": True},
    ):
        assert not run.use_tag_tree(replace(key, **changes)), changes


def test_c1_tag_tree_reduction(monkeypatch):
    from vllm.models.kimi_k3.amd.specialized_decode.mono.common import sync

    def triplet(words, op):
        assert len(words) == 3
        return {"v_min3_u32": min, "v_max3_u32": max}[op](words)

    monkeypatch.setattr(sync, "_tag_triplet", triplet)
    tag = 129
    for n in range(6, 2 * sync.POLL_MAX + 1):
        words = [0xFFFFFFFF, tag] * n
        assert not sync._tags_pending(words, 2 * n, tag)
        for i in range(1, 2 * n, 2):
            for stale in (0, tag - 1, tag + 1, 0x80000000, 0xFFFFFFFF):
                words[i] = stale
                assert sync._tags_pending(words, 2 * n, tag)
            words[i] = tag


def test_ar_coalesce_addresses():
    from vllm.models.kimi_k3.amd.specialized_decode.mono import run
    from vllm.models.kimi_k3.amd.specialized_decode.mono.attention import kda

    # The producer handles all eight tokens of a slice. The seven
    # reads per lane must see them in the original slice order.
    src = {
        kda.ahead_index(task, token): (task, token)
        for task in range(56)
        for token in range(8)
    }
    assert sorted(src) == list(range(448))
    for lane in range(64):
        g, t = divmod(lane, 8)
        ids = [kda.ahead_read(k, lane) for k in range(7)]
        assert ids == [kda.ahead_partial(k, g, t) for k in range(7)]
        assert [src[i] for i in ids] == [(7 * g + k, t) for k in range(7)]
    for k in range(7):
        wave = [kda.ahead_read(k, lane) for lane in range(64)]
        assert wave == list(range(64 * k, 64 * (k + 1)))
    # Two tagged words per PART, one per MSQ. The static logits follow PART.
    assert (max(src) + 1) * 2 * 8 == run.AR_START


def test_ar_ahead_layout():
    from vllm.models.kimi_k3.amd.specialized_decode.mono import run

    # A helper's two 4-column quads interleave the last butterfly bit.
    cols = [
        run.kda.ar8_col(wave, lane, it)
        for wave in range(7)
        for lane in range(64)
        for it in range(2)
    ]
    assert sorted(cols) == list(range(0, 7168, 8))
    assert run.AR_STRIDE == 8 * 8 * 8
    addresses = [
        run.AR_START + ((bid - 56) // 8) * run.AR_STRIDE + (bid % 8 * 8 + src) * 8
        for bid in range(56, 120)
        for src in range(8)
    ]
    assert addresses == list(range(run.AR_START, run.AR_START + 8 * run.AR_STRIDE, 8))
    rows = [list(range(run.ROW_WORDS)) for _ in range(4)]
    at = run.ROW_FIELDS.index
    for i, row in enumerate(rows):
        row[at("bw")] = 0
        row[at("slot")] = 39 + i
        row[at("m_ares_qk")] += i
    runs_mod._check_ar_rows(rows, at)
    for field in ("prefix", "blocks", "blk_sm", "blk_sr", "bw"):
        wrong = [r.copy() for r in rows]
        wrong[2][at(field)] += 1
        with pytest.raises(RuntimeError, match="nonwriting"):
            runs_mod._check_ar_rows(wrong, at)
    with pytest.raises(RuntimeError, match="nonwriting"):
        runs_mod._check_ar_rows(rows[:3], at)
    with pytest.raises(RuntimeError, match="single first KDA write"):
        runs_mod._check_ar_rows(rows, at, 1)
    # The second set of helpers has exactly one CTA per remaining
    # seam and token. No occurrence can target the two early seams.
    assert [((b - 24 - 56) // 8, b % 8) for b in range(96, 144)] == [
        (seam, token) for seam in range(2, 8) for token in range(8)
    ]
    rows[1][at("bw")] = 1
    runs_mod._check_ar_rows(rows, at, 1)
    for i in range(4):
        for name in ("prefix", "blocks", "blk_sm", "blk_sr", "slot", "bw"):
            wrong = [r.copy() for r in rows]
            wrong[i][at(name)] ^= 1
            with pytest.raises(RuntimeError, match="single first KDA write"):
                runs_mod._check_ar_rows(wrong, at, 1)


def test_k2_tile_guards(monkeypatch):
    from dataclasses import fields, replace

    from vllm.models.kimi_k3.amd.specialized_decode.mono import run

    key = run.RunBuild(tokens=8, qlen=8, nblocks=4, state_len=10)
    assert key.k2tile == 0
    with pytest.raises(ValueError, match="k2tile"):
        replace(key, k2tile=4)
    monkeypatch.setenv("VLLM_KIMI_SD_RUN_BUILD", "k2tile=2")
    with pytest.raises(ValueError, match="k2tile"):
        build_overrides(f.name for f in fields(key))


def test_w2_row_ownership():
    from vllm.models.kimi_k3.amd.specialized_decode.mono import run

    for experts in range(16, 129):
        total = 12 * experts
        cut = (-total) % 256
        owners = [
            bid ^ 224 if run.swap_w2_row(bid, total) else bid for bid in range(256)
        ]
        assert sorted(owners) == list(range(256))
        assert [i for i, row in enumerate(owners) if row != i] == (
            [*range(16, 32), *range(240, 256)] if cut <= 16 else []
        )
        for bid, row in enumerate(owners):
            assert (total + bid) // 256 == (total + row) // 256


def test_w2_short_workers():
    from vllm.models.kimi_k3.amd.specialized_decode.mono import run

    assert run.BLOCKS == 256 and run.k2b.DOWN_TASKS == 224
    assert run.k2b.UG_GROUPS == 12
    for interleaved in (False, True):
        c = {"ug_interleave": interleaved}
        for count in range(16, 129):
            total = count * 12
            depth = (total + 255) // 256
            for bid in range(256):
                start = run.first_ug_task(c, bid)
                short = len(range(start, total, 256)) < depth
                expected = short and count >= 40 and 32 <= bid < 224
                assert run.w2_short_worker(bid, bid, count) == expected
                assert not run.w2_short_worker(bid, bid ^ 224, count)


def test_staggered_o_layout():
    from vllm.models.kimi_k3.amd.specialized_decode.mono import run

    # Each CT word is read once. In the live half of every DPP row the
    # two local words and two words from lane + 8 form the old LDS vector.
    words: list[int] = []
    for chunk in range(12):
        for lane in range(64):
            local = run.o_core_offsets(chunk, lane)
            for start in local:
                words.extend((start, start + 1))
            if lane & 8:
                continue
            other = run.o_core_offsets(chunk, lane + 8)
            k = chunk * 128 + (lane // 16) * 8
            for q in range(4):
                ref = (k // 16 + 2 * q) * 64 + (lane % 16) * 8 + k % 16 // 2
                assert (local[q], other[q]) == (ref, ref + 2)
    assert sorted(words) == list(range(6144))

    # The three-block join keeps token-major CT. Its DPP pair must
    # still provide the same eight contiguous BF16 operands to each lane.
    token_words: list[int] = []
    for chunk in range(12):
        for lane in range(64):
            local = run.o_core_offsets(chunk, lane, panel=False)
            for start in local:
                token_words.extend((start, start + 1))
            if lane & 8:
                continue
            other = run.o_core_offsets(chunk, lane + 8, panel=False)
            for q in range(4):
                k = chunk * 128 + q * 32 + (lane // 16) * 8
                ref = ((lane % 16) * 1536 + k) // 2
                assert (local[q], other[q]) == (ref, ref + 2)
    assert sorted(token_words) == list(range(6144))

    # Track every FP32 partial to the sending lane, including the true
    # short tail of 128 tiles in the third round.
    first, step, rounds = run.omap_of(96)
    assert (first, step, rounds) == (96, 160, 3)
    tiles: list[int] = []
    owners = {}
    for j in range(rounds):
        tiles.extend(range(j * step, min((j + 1) * step, 448)))
        for tid in range(512):
            addr = j * 2048 + run.o_partial_offset(tid)
            for k in range(4):
                assert addr + k not in owners
                owners[addr + k] = (j, tid // 64, 4 * (tid % 64 // 16) + k, tid % 16)
    assert tiles == list(range(448))
    assert 4 * (max(owners) + 1) <= run.DMA_BASE
    for j in range(rounds):
        for lane in range(64):
            token, pair = divmod(lane, 8)
            tid = 16 * (pair // 2) + token
            addr = j * 2048 + run.o_partial_offset(tid) + 2 * (pair & 1)
            for wave in range(8):
                for k in range(2):
                    actual = owners[addr + wave * 256 + k]
                    assert actual == (j, wave, 2 * pair + k, token)


def test_k2_mx_early_guards(monkeypatch):
    from dataclasses import fields, replace

    from vllm.models.kimi_k3.amd.specialized_decode.mono import run

    base = replace(
        _w2_scale_base(),
        stream_states=True,
        k1_perm=1,
        ug_scale=1,
        w2_scale=1,
        w2_group=1,
        route_grid=1,
        final_sync=1,
        premix_at=848640,
        mx_input=1,
    )
    assert base.up_front == 0
    monkeypatch.setenv("VLLM_KIMI_SD_RUN_BUILD", "up_front=2")
    with pytest.raises(ValueError, match="up_front"):
        build_overrides(f.name for f in fields(base))
    for bad in (-1, True, 3):
        with pytest.raises(ValueError, match="up_front"):
            replace(base, up_front=bad)
    assert base.mx_gate == 0
    monkeypatch.setenv("VLLM_KIMI_SD_RUN_BUILD", "mx_gate=1")
    with pytest.raises(ValueError, match="mx_gate"):
        build_overrides(f.name for f in fields(base))
    for bad in (-1, True, 2):
        with pytest.raises(ValueError, match="mx_gate"):
            replace(base, mx_gate=bad)
    for nb, col in [(n, -1) for n in range(1, 9)] + [(1, 74), (4, 78), (5, 117)]:
        k = replace(
            base,
            nblocks=nb,
            pack_column=col,
            snapshot=int(nb >= 7),
            group_heads=int(nb <= 6),
            final_sync=int(nb in (4, 7, 8)),
        )
        assert run.can_mx_gate(k)
        assert not run.use_prestate(k)
        packed = replace(k, mx_gate=1)
        assert run.use_prestate(packed)
        assert not run.mx_schedule(k)
        assert run.mx_schedule(packed) == (nb if nb in (4, 8) else 0)
        assert not run.mx_schedule(replace(packed, ohold=1))
        assert not run.can_mx_up(packed)
        for mode in (1, 2):
            up = replace(packed, up_front=mode)
            expected = mode == 2 and nb == 6 and col == -1
            assert run.use_inter_prefetch(up) == expected
            compact = mode == 2 and nb in (2, 3, 4, 5, 8) and col == -1
            assert run.use_compact_inter(up) == compact
            assert not run.use_compact_inter(replace(up, w2_five=0))
            assert not run.use_compact_inter(replace(up, k1_perm=0))
            assert not run.use_compact_inter(replace(up, ug_epi=0))
            assert not run.use_compact_inter(replace(up, route_grid=0))
            assert not (compact and run.use_inter_prefetch(up))
            assert run.use_shared_w13_scales(up) == (compact and nb == 8)
            assert run.use_raw_moments(up) == (compact and nb == 8)
            assert run.use_w2_swap(up) == (compact and nb == 8)
            assert run.use_staggered_o(up) == (compact and nb == 3)
            assert run.use_w2_pacing(up) == (compact and nb == 4)
            assert not run.use_w2_pacing(replace(up, final_sync=0))
            assert not run.use_w2_pacing(replace(up, w2_group=0))
            band = replace(up, owner_final=1) if compact and nb == 8 else up
            enabled = mode == 2 and (
                (col == -1 and nb in (1, 2, 4, 8)) or (nb, col) in ((4, 78), (5, 117))
            )
            assert run.use_band_lnorm(band) == enabled
            assert not run.use_band_lnorm(replace(band, lat_pair=1))
            assert not run.use_band_lnorm(replace(band, bw=1))
            wrong_sync = replace(band, final_sync=1 - band.final_sync)
            assert not run.use_band_lnorm(wrong_sync)
            assert not run.use_band_lnorm(replace(band, mx_gate=0))
            for change in (
                {"omap": 0},
                {"group_heads": 0},
                {"snapshot": 1},
                {"bw": 1},
                {"pack_column": 117},
                {"cflag": 1},
                {"xnap": 1},
                {"ohold": 1},
                {"final_sync": 1},
            ):
                assert not run.use_staggered_o(replace(up, **change))
            owner = replace(up, owner_final=1)
            assert run.use_staggered_o(owner) == (compact and nb == 8)
            assert not run.use_staggered_o(replace(owner, omap=0))
            assert not run.use_staggered_o(replace(owner, cflag=1))
            assert not run.use_staggered_o(replace(owner, xnap=1))
            assert not run.use_w2_swap(replace(up, bw=1))
            assert not run.use_w2_swap(replace(up, k1_perm=0))
            if nb in (3, 5):
                assert run.use_ug_stream(up) == compact
                assert not run.use_ug_stream(replace(up, bw=1))
                assert not run.use_ug_stream(replace(up, final_sync=1))
                assert not run.use_ug_stream(replace(up, mx_gate=0))
                assert not run.use_ug_stream(replace(up, pack_column=117))
            assert run.use_late_w13_tail(up) == (compact and nb in (3, 4, 5))
            assert run.use_batched_mx_x(up) == (compact and nb == 4)
            assert not run.use_batched_mx_x(replace(up, bw=1))
            assert not run.use_batched_mx_x(replace(up, k1_perm=0))
            assert not run.use_batched_mx_x(replace(up, mx_gate=0))
            assert not run.use_batched_mx_x(replace(up, cflag=1))
            assert not run.use_late_w13_tail(replace(up, k1_perm=0))
            assert not run.use_late_w13_tail(replace(up, bw=1))
            assert not run.use_late_w13_tail(replace(up, ugp=4))
            assert not run.use_late_w13_tail(replace(up, ug_epi=0))
            assert not run.use_shared_w13_scales(replace(up, k1_perm=0))
            assert not run.use_shared_w13_scales(replace(up, bw=1))
            assert not run.use_compact_inter(replace(up, premix_at=0))
            assert not run.use_compact_inter(replace(up, bw=1))
            assert not run.use_compact_inter(replace(up, mx_gate=0))
            assert not run.use_inter_prefetch(packed)
            assert not run.use_inter_prefetch(replace(up, mx_gate=0))
            assert run.can_mx_up(up) == (mode == 2 or (nb in (4, 8) and col == -1))
            assert not run.can_mx_up(replace(up, pack_column=96))
            assert not run.can_mx_up(replace(up, ohold=1))
            assert not run.can_mx_up(replace(up, premix_at=0))
            assert not run.can_mx_up(replace(up, mx_gate=0))
            assert not run.can_mx_up(replace(up, final_sync=1 - up.final_sync))
            layout = run.k1s_layout(up)
            if compact and nb == 8:
                assert layout.pop("moments") == (
                    up.premix_at + run.PREMIX_BYTES,
                    run.MOMENT_BYTES,
                )
            assert layout == run.k1s_layout(packed)
            assert run.k2_key(up) == run.k2_key(packed)
        assert run.k1s_layout(k) == run.k1s_layout(packed)
        assert run.k2_key(k) == run.k2_key(packed)
        assert run.exit_build(k) == run.exit_build(packed)
    for bad in (
        replace(base, mx_input=0),
        replace(base, premix_at=0),
        replace(base, bw=1, premix_at=0),
        replace(base, xpad=0),
        replace(base, k2tile=0),
        replace(base, route_grid=0),
        replace(base, opt=base.opt & ~run.k2.OPT_TAG_X),
        replace(base, gate_norm=0),
        replace(base, join=1),
    ):
        assert not run.can_mx_gate(bad)
        assert not run.use_prestate(replace(bad, mx_gate=1))
        assert not run.mx_schedule(replace(bad, mx_gate=1))
    for args in (dict(dense_first=True), dict(kda0=1), dict(pre=2), dict(state_len=9)):
        assert not run.use_prestate(replace(base, mx_gate=1, **args))


def test_shared_w13_scales():
    """Both 1 KiB planes reproduce all eight original per-wave reads."""
    from vllm.models.kimi_k3.amd.specialized_decode.mono.stages import moe

    for expert in (0, 1, 895):
        for group in range(12):
            words = [
                moe.w13_scale_quad(expert, group, plane, lane) + j
                for plane in range(2)
                for lane in range(64)
                for j in range(4)
            ]
            assert len(set(words)) == 512
            for wave in range(8):
                row = 2 * (group + (wave & 2) * 6) + (wave & 1)
                for lane in range(64):
                    offset = moe.w13_scale_lane(wave, lane)
                    expected = ((expert * 48 + row) * 2 + (wave >> 2)) * 64 + lane
                    assert words[offset] == expected


@pytest.mark.parametrize("nb", range(2, 9))
def test_k2_mx_write_groups(nb):
    """Cover ordinary descriptors, shifted K1 columns and the write snapshot."""
    from dataclasses import replace

    from vllm.models.kimi_k3.amd.specialized_decode.mono import run

    base = replace(
        _w2_scale_base(),
        stream_states=True,
        k1_perm=1,
        ug_scale=1,
        w2_scale=1,
        w2_group=1,
        route_grid=1,
        nblocks=nb,
        snapshot=int(nb == 8),
        bw=1,
        mx_input=1,
    )
    # DSA 35, 71 and 83 have a shifted column on one rank only.
    for col in (-1, 96, 106, 122):
        k = replace(base, pack_column=col)
        assert run.can_mx_input(k)
        assert not run.can_premix(k)
        assert not run.use_prestate(k)
        admit = col == -1 or (nb, col) in ((4, 106), (7, 96), (8, 122))
        assert run.can_mx_gate(k) == admit
        packed = replace(k, mx_gate=1)
        assert run.use_prestate(packed) == admit
        assert not run.mx_schedule(packed)
        if admit:
            assert run.k1s_layout(packed) == run.k1s_layout(k)
            assert run.entry_key(packed) == run.entry_key(k)
            assert run.exit_build(packed) == run.exit_build(k)
    for bad in (
        replace(base, mx_input=0),
        replace(base, premix_at=848640),
        replace(base, gate_norm=0),
        replace(base, xpad=0),
        replace(base, opt=base.opt & ~run.k2.OPT_TAG_X),
        replace(base, pre=2),
        replace(base, state_len=9),
        replace(base, snapshot=1 - base.snapshot),
    ):
        assert not run.can_mx_gate(bad)
        assert not run.use_prestate(replace(bad, mx_gate=1))


def test_k2_mx_storage():
    from vllm.models.kimi_k3.amd.specialized_decode.mono import run
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.tiled import (
        MX_GROUP_BYTES,
        K2Tiles,
        _k2_weight,
    )

    device = torch.device("cpu")
    w = torch.empty((3584, 7168), dtype=torch.bfloat16)
    w.normal_(generator=torch.Generator().manual_seed(354))
    w[0, :32] = 0
    w[-1, -32:] = 448
    tiles = {
        name: _k2_weight(name, w[:n], 7, device)
        for name, n in (("w_gate", 896), ("w_ld", 3584), ("w_sgu", 1536))
    }
    plain = K2Tiles(87, device, [tiles] * 4)
    mx = plain.with_mx()
    assert mx.nbytes - plain.nbytes == MX_GROUP_BYTES == 58916864
    at = run.ROW_FIELDS.index
    rows = [[0] * run.ROW_WORDS for _ in range(4)]
    for i, row in enumerate(rows):
        row[at("skip_k1")] = int(i == 0)
        row[at("slot")] = 87 + i
        for name, (src, _) in tiles.items():
            row[at(name)] = src.address
    before = plain.rows(rows)
    _check_o_tile_rows(mx, rows)
    desc = mx.rows(rows, mx_gate=True)
    for name, source, parts in (("w_ld", w[-448:], 2), ("w_sgu", w[:1536], 1)):
        # Decode every physical byte independently, including four padded
        # scale bytes per latent K half and all high/low 16-byte lanes.
        n = len(source)
        m = n // 16
        slab = mx.layers[0][name][1].tensor.flatten()
        end = source.numel()
        assert torch.equal(slab[:end].view_as(source), tiles[name][1].tensor)
        b = slab[end:].view(torch.uint8)
        x = (
            b[:end]
            .view(m, 56, 2, 4, 16, 16)
            .permute(0, 4, 1, 2, 3, 5)
            .reshape(n, 224, 32)
        )
        sc = (
            b[end:]
            .view(m, 2, 8, 4, 16, 4)
            .permute(0, 4, 1, 5, 2, 3)
            .reshape(n, parts, -1)
        )
        assert torch.all(sc[:, :, 224 // parts :] == 127)
        a = source.float().view(n, 224, 32)
        e = torch.log2(a.abs().amax(-1) / 448).ceil().clamp(-126, 126)
        assert torch.equal(sc[:, :, : 224 // parts].reshape(n, 224), e + 127)
        expected = (a / e.exp2().unsqueeze(-1)).to(torch.float8_e4m3fn)
        assert torch.equal(x, expected.view(torch.uint8))
        # Each physical 16-byte lane fragment uses scale group 2*h+d//2.
        # Check all groups, including the last latent row of rank seven.
        lane = torch.arange(64)
        for half in range(2):
            pos = (m * 56 - 1) * 2048 + 1024 * half + 16 * lane
            col = 55 * 128 + 64 * half + 16 * (lane // 16)
            q = n - 16 + lane % 16
            code = e[q, col // 32]
            assert torch.equal(
                b[pos[:, None] + torch.arange(16)],
                (
                    source[q[:, None], col[:, None] + torch.arange(16)].float()
                    / code.exp2()[:, None]
                )
                .to(torch.float8_e4m3fn)
                .view(torch.uint8),
            )
        for i, d in enumerate(desc):
            assert d[at(name)] == mx.layers[i][name][1].address
            assert d[at(name)] % 256 == 0 and d[at(name)] != before[i][at(name)]
            assert d[at("w_gate")] == before[i][at("w_gate")]
    assert len({r[at(k)] for r in desc for k in ("w_ld", "w_sgu")}) == 8
    with pytest.raises(RuntimeError, match="layout"):
        plain.rows(rows, mx_gate=True)
    with pytest.raises(RuntimeError, match="layout"):
        mx.rows(rows)
    assert plain.rows(rows) == before
    src, dst = mx.layers[0]["w_ld"]
    mx.layers[0]["w_ld"] = tiles["w_ld"]
    with pytest.raises(RuntimeError, match="MX"):
        mx.rows(rows, mx_gate=True)
    mx.layers[0]["w_ld"] = mx.layers[1]["w_ld"]
    with pytest.raises(RuntimeError, match="MX"):
        mx.rows(rows, mx_gate=True)
    mx.layers[0]["w_ld"] = (src, dst)
    dst.tensor[-1, -1] = 0
    with pytest.raises(RuntimeError, match="changed"):
        mx.rows(rows, mx_gate=True)
    # The ordinary bank is still usable after a failed conversion.
    bad = w.clone()
    bad[-1, -1] = torch.nan
    last = {**tiles, "w_ld": _k2_weight("w_ld", bad, 7, device)}
    with pytest.raises(ValueError, match="Non-finite"):
        plain._replace(layers=[tiles, tiles, tiles, last]).with_mx()
    assert plain.rows(rows) == before


def test_k2_tile_layout():
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.tiled import _k2_weight

    device = torch.device("cpu")
    w = torch.arange(896 * 7168, dtype=torch.int16).view(torch.bfloat16)
    w = w.view(896, 7168)
    for rank in range(8):
        src, dst = _k2_weight("w_gate", w, rank, device)
        assert src.address == w.data_ptr() and dst.shape == (112, 7168)
        # Invert the MFMA tile layout, including arbitrary BF16 bit patterns.
        bits = dst.tensor.view(torch.int16).view(7, 224, 4, 16, 8)
        actual = bits.permute(0, 3, 1, 2, 4).reshape(112, 7168)
        assert torch.equal(actual, w.narrow(0, 112 * rank, 112).view(torch.int16))
    for bad in (w[:112], w.t(), w.view(torch.int16), w.t().contiguous().t()):
        with pytest.raises(ValueError, match="BF16"):
            _k2_weight("w_gate", bad, 0, device)


@pytest.mark.parametrize(("nb", "split"), [(5, 4), (6, 8)])
def test_tiled_premix_polls(nb, split):
    from dataclasses import replace

    from vllm.models.kimi_k3.amd.specialized_decode.mono import run

    ordinary = replace(
        _raw_moment_base(),
        nblocks=nb,
        snapshot=0,
        group_heads=1,
        final_sync=0,
        up_front=2,
    )
    tiled = replace(ordinary, o_tile=1)
    assert run.premix_schedule(ordinary) == run.mx_schedule(tiled) == 0
    assert run.premix_schedule(tiled) == split
    assert run.use_late_w13_tail(tiled) == (nb == 5)
    assert run.use_inter_prefetch(tiled) == (nb == 6)
    assert not run.use_w2_pacing(tiled)
    assert not run.use_raw_moments(tiled)
    assert run.k1s_layout(ordinary) == run.k1s_layout(tiled)
    for change in (
        dict(nblocks=3),
        dict(pack_column=117),
        dict(premix_at=848896),
        dict(up_front=1),
        dict(snapshot=1),
        dict(group_heads=0),
        dict(final_sync=1),
        dict(lat_pair=1),
        dict(ug_issue=1),
        dict(route_grid=0),
        dict(mx_gate=0),
        dict(bw=1),
    ):
        assert not run.premix_schedule(replace(tiled, **change)), change


def test_o_tile_options(monkeypatch):
    from dataclasses import fields, replace

    from vllm.models.kimi_k3.amd.specialized_decode.mono import run

    monkeypatch.delenv("K31_O_TILE", raising=False)
    assert not runs_mod._o_tile_blocks(run)
    for value in ("0", "1", "4,7", "3,,5", "44", "on"):
        monkeypatch.setenv("K31_O_TILE", value)
        assert not runs_mod._o_tile_blocks(run)
    monkeypatch.setenv("K31_O_TILE", "4")
    assert runs_mod._o_tile_blocks(run) == {4}
    monkeypatch.setenv("K31_O_TILE", "3,4,5,6,8")
    assert runs_mod._o_tile_blocks(run) == {3, 4, 5, 6, 8}

    base = replace(_raw_moment_base(), up_front=2)
    monkeypatch.setenv("VLLM_KIMI_SD_RUN_BUILD", "o_tile=1")
    with pytest.raises(ValueError, match="o_tile"):
        build_overrides(f.name for f in fields(base))
    for bad in (-1, True, 2):
        with pytest.raises(ValueError, match="o_tile"):
            replace(base, o_tile=bad)
    assert not base.o_tile and not run.can_tile_o(base)
    for nb in range(1, 9):
        k = replace(
            base,
            nblocks=nb,
            snapshot=int(nb >= 7),
            group_heads=int(nb <= 6),
            owner_final=int(nb == 8),
            final_sync=int(nb in (4, 7, 8)),
        )
        if nb not in (3, 4, 5, 6, 8):
            assert not run.can_tile_o(k)
            assert run.use_band_lnorm(k) == (nb in (1, 2))
            assert not run.use_band_lnorm(replace(k, w2_five=0))
            assert not run.use_band_lnorm(replace(k, o_tile=1))
            continue
        assert run.can_tile_o(k)
        tiled = replace(k, o_tile=1)
        assert run.use_band_lnorm(k) == (nb in (4, 8))
        assert run.use_band_lnorm(tiled)
        assert not run.use_band_lnorm(replace(tiled, lat_pair=1))
        assert run.entry_key(k) == run.entry_key(tiled)
        assert run.exit_build(k) == run.exit_build(tiled)
        assert run.k1s_layout(k) == run.k1s_layout(tiled)
        for change in (
            dict(pack_column=78),
            dict(terminal=True),
            dict(final_join=True),
            dict(bw=1),
            dict(dense_first=True),
            dict(ohold=1),
            dict(xnap=1),
            dict(up_front=1),
            dict(exit_pre=0.0),
            dict(share_off=0),
            dict(mx_gate=0),
            dict(k2tile=0),
        ):
            assert not run.can_tile_o(replace(k, **change)), change
            assert not run.use_band_lnorm(replace(tiled, **change)), change

    key = replace(base, nblocks=4, snapshot=0, group_heads=1)
    tiles = SimpleNamespace(first=39)
    packed = object()
    tiled = replace(key, o_tile=1)
    seen = []

    def fail(*args):
        raise RuntimeError("injected")

    choose = runs_mod._tile_o
    monkeypatch.setattr(runs_mod, "compile_run", fail)
    tiles.with_o = lambda layers: packed
    assert choose(run, key, tiles, [], {}) == (key, tiles)
    monkeypatch.setattr(runs_mod, "compile_run", lambda mod, k: seen.append(k))
    compiled: dict[object, bool] = {}
    tiles.with_o = fail
    assert choose(run, key, tiles, [], compiled) == (key, tiles)
    tiles.with_o = lambda layers: packed
    assert choose(run, key, tiles, [], compiled) == (tiled, packed)
    tiles.first = 43
    shifted = replace(key, pack_column=78)
    assert choose(run, shifted, tiles, [], compiled) == (shifted, tiles)
    assert choose(run, key, tiles, [], compiled) == (tiled, packed)
    assert seen == [tiled]


@torch.inference_mode(False)
def _check_o_tile_rows(mx, ordinary):
    from vllm.models.kimi_k3.amd.specialized_decode.mono import run
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.tiled import O_GROUP_BYTES

    gen = torch.Generator().manual_seed(635)
    at = run.ROW_FIELDS.index
    raw = torch.randint(
        -32768, 32768, (4, 7168, 1536), dtype=torch.int16, generator=gen
    )
    raw[:, 0, :6] = torch.tensor([0, -32768, 1, -32767, 32704, -1])
    layers = []
    rows = [r.copy() for r in ordinary]
    for i, row in enumerate(rows):
        w = raw[i].view(torch.bfloat16)
        row[at("w_o")] = w.data_ptr()
        proj = SimpleNamespace(weight=w)
        layers.append(
            SimpleNamespace(
                layer_idx=mx.first + i, self_attn=SimpleNamespace(o_proj=proj)
            )
        )
    before = mx.rows(rows, mx_gate=True)
    tiles = mx.with_o(layers)
    assert tiles.nbytes - mx.nbytes == O_GROUP_BYTES == 84 * 2**20
    assert not mx.o_addresses
    captured = tiles.rows(rows, mx_gate=True, o_tile=True)
    assert mx.rows(rows, mx_gate=True) == before
    for i, row in enumerate(captured):
        src, dst = tiles.layers[i]["w_o"]
        assert src.address == rows[i][at("w_o")] != dst.address
        expected = before[i].copy()
        expected[at("w_o")] = dst.address
        assert row == expected
        # One 128-column chunk per wave plus four extra chunks on waves 0..3.
        # Compare raw bits including subnormals, both zeros and NaN payloads.
        physical = dst.tensor.view(torch.int16).view(448, 12, 4, 4, 16, 8)
        assert torch.equal(
            physical.permute(0, 4, 1, 2, 3, 5), raw[i].view(448, 16, 12, 4, 4, 8)
        )
    with pytest.raises(RuntimeError, match="O layout"):
        tiles.rows(rows, mx_gate=True)
    with pytest.raises(RuntimeError, match="O layout"):
        mx.rows(rows, mx_gate=True, o_tile=True)
    with pytest.raises(ValueError, match="four-layer"):
        mx.with_o(layers[::-1])
    for name in ("w_o", "bw", "skip_k1", "slot"):
        corrupt = [r.copy() for r in rows]
        corrupt[0][at(name)] += 1
        with pytest.raises(RuntimeError, match="changed"):
            tiles.rows(corrupt, mx_gate=True, o_tile=True)
    with pytest.raises(RuntimeError, match="changed"):
        tiles._replace(o_addresses=tiles.o_addresses[::-1]).rows(
            rows, mx_gate=True, o_tile=True
        )
    dst.tensor.zero_()
    with pytest.raises(RuntimeError, match="changed"):
        tiles.rows(rows, mx_gate=True, o_tile=True)
    raw.zero_()
    with pytest.raises(RuntimeError, match="changed"):
        tiles.rows(rows, mx_gate=True, o_tile=True)


def test_k2_tile_rows():
    from vllm.models.kimi_k3.amd.specialized_decode.mono import run
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.tiled import (
        K2Tiles,
        _k2_weight,
    )

    device = torch.device("cpu")
    w = torch.zeros((3584, 7168), dtype=torch.bfloat16)
    weights = {
        name: _k2_weight(name, w[:n], 7, device)
        for name, n in (("w_gate", 896), ("w_ld", 3584), ("w_sgu", 1536))
    }
    group = K2Tiles(3, device, [weights] * 4)
    assert group.nbytes == 4 * (112 + 448 + 1536) * 7168 * 2
    at = run.ROW_FIELDS.index
    rows = [list(range(run.ROW_WORDS)) for _ in range(4)]
    for i, row in enumerate(rows):
        row[at("slot")] = i + 3
        row[at("skip_k1")] = int(i == 0)
        for name, (src, _) in weights.items():
            row[at(name)] = src.address
    ordinary = [r.copy() for r in rows]
    packed = group.rows(rows)
    assert rows == ordinary
    for original, tiled in zip(rows, packed):
        expected = original.copy()
        for name, (_, dst) in weights.items():
            expected[at(name)] = dst.tensor.data_ptr()
        assert tiled == expected
    for field in ("slot", "skip_k1", "w_ld"):
        changed = [r.copy() for r in rows]
        changed[0][at(field)] += 1
        with pytest.raises(RuntimeError, match="changed"):
            group.rows(changed)
    with pytest.raises(RuntimeError, match="group"):
        group.rows(rows[1:])


def test_c1_exit_regs_guards(monkeypatch):
    from dataclasses import fields, replace

    from vllm.models.kimi_k3.amd.specialized_decode.mono import layer, run

    base = run.RunBuild(
        tokens=8, qlen=8, nblocks=4, state_len=10, kfast=3, reorder=1, dma_in=1,
        gate_norm=1, handoff=1, group_heads=1, route_wave=1, sd_pair=1,
        opt=layer.K2_OPT | layer.K2_OPT_MORE | layer.OPT_LATR4,
    )  # fmt: skip
    assert base.exit_regs == 0
    monkeypatch.setenv("VLLM_KIMI_SD_RUN_BUILD", "exit_regs=1")
    requested = replace(base, **build_overrides(f.name for f in fields(base)))
    assert requested.exit_regs == 1 and not run.use_exit_regs(requested)
    with pytest.raises(ValueError, match="exit_regs"):
        replace(base, exit_regs=4)
    monkeypatch.setenv("VLLM_KIMI_SD_RUN_BUILD", "exit_regs=-1")
    with pytest.raises(ValueError, match="exit_regs"):
        build_overrides(f.name for f in fields(base))

    offset = (layer.extra_peer_end() + 255) // 256 * 256 + 16384
    active = replace(
        requested,
        packed_input=True,
        join=2,
        inline_top="a" * 64,
        exit_pre=0.125,
        share_off=offset,
    )
    assert run.use_exit_regs(active)
    pre = run.exit_build(active)
    assert pre == run.exit_build(replace(active, exit_regs=0))
    assert pre.idx and pre.tiled and pre.pair_iq and pre.score_ctas == 256
    assert pre.iw_scale == active.exit_pre
    for args in (
        {"exit_regs": 0},
        {"sd_pair": 0},
        {"share_off": 0},
        {"exit_pre": 0},
        {"packed_input": False},
        {"join": 1},
        {"inline_top": ""},
        {"tokens": 16},
        {"qlen": 4},
        {"timeline": True},
        {"dbg": True},
    ):
        assert not run.use_exit_regs(replace(active, **args)), args


def test_c1_exit_regs_layout():
    from vllm.models.kimi_k3.amd.specialized_decode.mono.attention import dsa_pre as d

    # A lane reads eight BF16s. DPP forwards the odd fragment from lane + 8.
    for width in (d.HIDDEN, d.QL):
        per, chunks = d.gemv.chunks(width)
        assert chunks * 128 == width
        for wave in range(d.WAVES):
            for i in range(per):
                ch = wave + d.WAVES * i
                if ch >= chunks:
                    assert width == d.QL and i == 1 and wave >= 4
                    continue
                for lane in range(64):
                    for pair in range(2):
                        k = pair * 64 + (lane // 16) * 8 + (lane % 16 // 8) * 32
                        word = d.wave_word(ch, pair, lane)
                        assert word * 2 == d.kda.native_ix(ch, lane % 8, k)
                        assert 0 <= word <= 8 * width // 2 - 4

    workers = range(d.QB0, 192)
    assert sorted(map(d.shared_qb_worker, workers)) == list(workers)
    assert d.NORM_FIRST == 179
    for bid in range(d.NORM_FIRST, d.NORM_FIRST + 8):
        task = d.shared_qb_worker(bid) - d.QB0
        assert task % d.QB_SUB >= d.NOPE // d.ROWS


def test_c1_sd_pair_guards(monkeypatch):
    from dataclasses import fields, replace

    from vllm.models.kimi_k3.amd.specialized_decode.mono import layer, run

    base = run.RunBuild(
        tokens=8, qlen=8, nblocks=4, state_len=10, kfast=3, reorder=1, dma_in=1,
        gate_norm=1, handoff=1, group_heads=1, route_wave=1,
        opt=layer.K2_OPT | layer.K2_OPT_MORE | layer.OPT_LATR4,
    )  # fmt: skip
    assert base.sd_pair == 0
    monkeypatch.setenv("VLLM_KIMI_SD_RUN_BUILD", "sd_pair=1")
    requested = replace(base, **build_overrides(f.name for f in fields(base)))
    assert requested.sd_pair == 1 and not run.use_sd_pair(requested)
    with pytest.raises(ValueError, match="sd_pair"):
        replace(base, sd_pair=2)
    monkeypatch.setenv("VLLM_KIMI_SD_RUN_BUILD", "sd_pair=-1")
    with pytest.raises(ValueError, match="sd_pair"):
        build_overrides(f.name for f in fields(base))

    key = replace(requested, packed_input=True, join=2, inline_top="a" * 64)
    assert run.use_sd_pair(key)
    for args in (
        {"tokens": 16},
        {"qlen": 4},
        {"state_len": 6},
        {"tail": 1},
        {"join": 1},
        {"inline_top": ""},
        {"packed_input": False},
        {"gate_norm": 0},
        {"route_wave": 0},
        {"waits": 0},
        {"late": 1},
        {"timeline": True},
        {"dbg": True},
        {"kdr": 0},
        {"sd_pair": 0},
    ):
        assert not run.use_sd_pair(replace(key, **args)), args
    for bit in (
        layer.OPT_FIN_ONE,
        layer.OPT_SENT_FINAL,
        layer.OPT_SD_NODRAIN,
        layer.OPT_SDOWN_FIRST,
        layer.OPT_LATR4,
    ):
        assert not run.use_sd_pair(replace(key, opt=key.opt & ~bit)), bit


def test_c1_sd_pair_coverage():
    from vllm.models.kimi_k3.amd.specialized_decode.mono.stages import moe

    # Every lane polls three adjacent pairs. Each pair fits in a single
    # activation row and writes to the ordinary shared GEMV layout.
    words: set[tuple[int, int]] = set()
    for tid in range(moe.THREADS):
        for i in range(3):
            ix = 2 * (tid + moe.THREADS * i)
            row, col = divmod(ix, moe.SI // 2)
            assert col + 1 < moe.SI // 2
            words.update((row, col + j) for j in range(2))
    assert words == {(r, c) for r in range(8) for c in range(moe.SI // 2)}

    # Preserve the placement and order of the SHP jobs awaited by UP.
    for rank in range(8):
        jobs: list[int] = []
        for bid in range(moe.LN0 + 8, moe.BLOCKS):
            if bid >= moe.DOWN_TASKS:
                local = list(range(bid - moe.DOWN_TASKS, 128, 32))
                assert [k for k in local if k < moe.UP_TASKS] == list(
                    range(bid - moe.DOWN_TASKS, moe.UP_TASKS, 32)
                )
            else:
                local = [bid + 64, bid + 224]
            jobs.extend((k + rank * moe.UP_TASKS) % moe.SD_TASKS for k in local)
        assert sorted(jobs) == list(range(moe.SD_TASKS))


def test_c1_packed_input_guards():
    from dataclasses import replace

    from vllm.models.kimi_k3.amd.specialized_decode.mono import run

    key = run.RunBuild(
        tokens=8,
        qlen=8,
        nblocks=4,
        state_len=10,
        dma_in=1,
        kfast=3,
        reorder=1,
        group_heads=1,
    )
    assert run.can_pack_input(key)
    with pytest.raises(ValueError, match="pack_column"):
        replace(key, pack_column=74)
    for invalid in (-2, 128):
        with pytest.raises(ValueError, match="pack_column"):
            replace(key, packed_input=True, pack_column=invalid)
    assert not run.can_pack_input(replace(key, group_heads=0))
    for nblocks, bw in ((2, 1), (4, 1), (7, 0), (7, 1), (8, 0), (8, 1)):
        base = replace(key, nblocks=nblocks, bw=bw)
        assert not base.group_heads and not run.can_pack_input(base)
        active = replace(base, route_wave=1)
        assert run.can_pack_input(active)
        for option in (
            {"dma_in": 0},
            {"reorder": 0},
            {"kfast": 1},
            {"std": 0},
            {"cflag": 1},
            {"tail": 1},
            {"tiled": True},
            {"dbg": True},
            {"timeline": True},
            {"tokens": 16},
            {"qlen": 4},
            {"state_len": 6},
            {"nblocks": 9},
            {"nblocks": 1},
        ):
            assert not run.can_pack_input(replace(active, **option)), option


def test_c1_group_heads_guards():
    from dataclasses import replace

    from vllm.models.kimi_k3.amd.specialized_decode.mono import run

    active = run.RunBuild(
        tokens=8,
        qlen=8,
        nblocks=4,
        state_len=10,
        dma_in=1,
        kfast=3,
        reorder=1,
        group_heads=1,
    )
    assert active.group_heads == 1
    for change in (
        {"dma_in": 0},
        {"kfast": 1},
        {"reorder": 0},
        {"std": 0},
        {"cflag": 1},
        {"bw": 1},
        {"nblocks": 7},
        {"tokens": 16},
    ):
        assert replace(active, **change).group_heads == 0
    with pytest.raises(ValueError, match="group_heads"):
        replace(active, group_heads=2)


def test_join_snapshot_layout():
    prefix = torch.zeros(8, 7168, dtype=torch.bfloat16)
    out = torch.empty_like(prefix)
    entry = SimpleNamespace(key=SimpleNamespace(snapshot=1))
    marker = runs_mod.PendingFinal(3, None, entry)
    assert marker.with_snapshot(prefix, out).snapshot is out
    for bad in (prefix, out.float(), out[:7], torch.empty_like(out.T).contiguous().T):
        with pytest.raises(RuntimeError, match="layout"):
            marker.with_snapshot(prefix, bad)
    with pytest.raises(RuntimeError, match="Unexpected"):
        marker._replace(entry=None).with_snapshot(prefix, out)


def _check_dsa_join():
    """A folded producer can share a table only with the matching KDA build."""
    from dataclasses import replace

    from vllm.models.kimi_k3.amd.specialized_decode.mono import layer, run

    base = run.RunBuild(
        tokens=8,
        qlen=8,
        nblocks=4,
        state_len=10,
        bw=1,
        opt=layer.K2_OPT | layer.K2_OPT_MORE,
        handoff=1,
        dma_in=1,
    )
    for mode in (1, 2):
        key = replace(base, join=mode)
        producer = replace(run.entry_key(key), m1b_off=123456)
        assert producer.nblocks == 3 and producer.dsa_pull == (mode == 2)
        assert runs_mod.joined_key(base, producer, 3) == key
        assert runs_mod.joined_key(base, producer, 1) is None
        for change in ({"dma_in": 0}, {"bw": 0}, {"handoff": 0}):
            assert runs_mod.joined_key(replace(base, **change), producer, 2) is None
        for change in ({"dsa_fold": False}, {"reduce": True}, {"dsa_p": 32}):
            other = replace(producer, **change)
            assert runs_mod.joined_key(base, other, 2) is None
            with pytest.raises(RuntimeError, match="build changed"):
                runs_mod.DsaEntry.prepare(key, other, {})


def test_shared_exit_qkv_ownership():
    """Each complete 16-row task has one TP owner, including the short tail."""
    from vllm.models.kimi_k3.amd.specialized_decode.mono.attention import dsa_pre

    tasks = [
        dsa_pre.shared_task(cta, rank) for cta in range(56, 73) for rank in range(8)
    ]
    assert [task for task in tasks if task < dsa_pre.A_TASKS] == list(range(132))
    assert dsa_pre.SHARE_BYTES == 8 * (2112 + 128) * 4


def test_shared_exit_requires_a_replicated_projection_layout():
    """Reject non-DSA slots, transposed tiles, rank shards and wrong precision."""
    w = torch.empty((2112, 7168), device="meta", dtype=torch.bfloat16)
    for i in range(93):
        assert runs_mod._can_share(i, w, w.device) == (i in range(7, 92, 4))
    assert not runs_mod._can_share(7, w, torch.device("cpu"))
    transposed = torch.empty((7168, 2112), device="meta", dtype=w.dtype).t()
    for other in (None, transposed, w[:264], w.half()):
        assert not runs_mod._can_share(7, other, w.device)


def test_join_exit_descriptor(monkeypatch):
    from dataclasses import replace

    from vllm.models.kimi_k3.amd.specialized_decode.mono import run
    from vllm.models.kimi_k3.amd.specialized_decode.mono.attention import dsa_pre

    key = run.RunBuild(
        tokens=8,
        qlen=8,
        nblocks=7,
        state_len=10,
        join=2,
        handoff=1,
        dma_in=1,
        kfast=3,
        reorder=1,
        exit_pre=0.0125,
    )
    pre = run.exit_build(key)
    assert pre.pair_iq and pre.score_ctas == 256 and pre.delta
    assert pre.nblocks == 7 and pre.iw_scale == 0.0125
    assert "exit_pre" in runs_mod._NOT_OVERRIDABLE
    row = [0] * run.ROW_WORDS
    row[run.ROW_FIELDS.index("slot")] = 78
    scratch = torch.empty(1)
    head = SimpleNamespace(exit_key=key, exit_scratch=scratch)
    delta = torch.empty(1)
    pending = runs_mod.PendingExit(
        head,
        None,
        replace(key, exit_pre=0.0),
        [row] * 4,
        delta,
        runs_mod.PendingFinal(75, head),
    )
    calls = []
    monkeypatch.setattr(
        runs_mod.PendingExit, "issue", lambda self, k, rows: calls.append((k, rows))
    )
    fields = {name: 0 for name in dsa_pre.EXIT_FIELDS}
    fields.update(layer=79, scratch=scratch.data_ptr())
    pending.emit(pre, list(fields.values()))
    emitted, rows = calls.pop()
    assert emitted == key and len(rows) == 5 and len(rows[-1]) == run.ROW_WORDS
    assert len(pending.rows) == 4
    assert pending.materialize() is delta
    assert calls.pop() == (pending.key, pending.rows)
    for name in ("layer", "prefix", "blocks", "blk_sm", "blk_sr", "scratch"):
        other = dict(fields)
        other[name] += 1
        with pytest.raises(RuntimeError, match="changed"):
            pending.emit(pre, list(other.values()))
    for kwargs in (
        {"pair_iq": False},
        {"nblocks": 8},
        {"eps": 1e-6},
        {"iw_scale": 1.0},
    ):
        with pytest.raises(RuntimeError, match="changed"):
            pending.emit(replace(pre, **kwargs), list(fields.values()))
    assert not calls


def test_first_exit_dense_delta(monkeypatch, capturing):
    """Only the captured 1–2 run can carry the dense delta through DSA 3."""
    from dataclasses import replace

    log: list = []
    head, members, owner = _run(monkeypatch, log, layers=(1, 2))
    from vllm.models.kimi_k3.amd.specialized_decode.mono import layer, run
    from vllm.models.kimi_k3.amd.specialized_decode.runtime import dsa, layers

    runner = head.runner
    runner.world, runner.dcp, runner.num_spec, runner.first_layer = 8, 1, 7, 0
    runner.pull, runner.scratch = object(), torch.empty(1)
    dense = layers.WholeLayer(SimpleNamespace(layer_idx=0), runner, 8)
    head.first, head.packed_inputs = False, [object(), object()]
    head.key = run.RunBuild(
        tokens=8,
        qlen=8,
        nblocks=1,
        state_len=10,
        opt=layer.K2_OPT | layer.K2_OPT_MORE,
        handoff=1,
        dma_in=1,
        kfast=3,
        reorder=1,
        group_heads=1,
        packed_input=True,
        route_wave=1,
    )
    key = replace(head.key, exit_pre=0.015625)
    assert run.can_start_exit(key)
    for change in ({"nblocks": 2}, {"packed_input": False}, {"share_off": 256}):
        assert not run.can_start_exit(replace(key, **change))
    nxt = object.__new__(dsa.DsaM1Layer)
    nxt.layer = SimpleNamespace(layer_idx=3, is_block_write_layer=False)
    nxt.pre, nxt.pair_iq, nxt.front = True, True, None
    nxt.width = nxt.q = 8
    nxt.chunks = [(0, 8, 3)]
    monkeypatch.setattr(nxt, "_pre_key", lambda delta, score: run.exit_build(key))
    by = {0: dense, 1: head, 2: members[0], 3: nxt}
    compiled: list = []
    monkeypatch.setattr(runs_mod, "compile_run", lambda run, key: compiled.append(key))
    monkeypatch.setenv("K31_JOIN_EXIT", "1")
    monkeypatch.delenv("K31_FIRST_EXIT", raising=False)
    dense.dense_tail = (None, {})
    runs_mod.configure_exits(runner, by, None, ())
    monkeypatch.setenv("K31_FIRST_EXIT", "1")
    for aux in ((2,), (3,)):
        runs_mod.configure_exits(runner, by, None, aux)
    dense.dense_tail = None
    runs_mod.configure_exits(runner, by, None, ())
    assert head.exit_key is None and not compiled
    dense.dense_tail = (None, {})
    runs_mod.configure_exits(runner, by, None, ())
    assert compiled == [key] and head.exit_key == key and head.join_key is None

    prefix, blocks, delta = torch.zeros(8, 4), torch.zeros(8, 2, 4), torch.ones(8, 4)
    step = Step(8, {}, by)
    assert isinstance(head.launch(step, None, prefix, blocks, delta)[2], torch.Tensor)
    assert log[-1][0] == "run" and not owner.tables.pending
    capturing.on = True
    log.clear()
    got = head.launch(step, None, prefix, blocks, delta)
    marker = members[0].launch(step, None, *got)[2]
    assert isinstance(marker, runs_mod.PendingExit) and marker.consumer is nxt
    assert marker.incoming is delta and marker.key == head.key
    assert log == [("engaged", 8)] and not owner.tables.pending
    # A missing score row must still issue the two original KDA rows.
    assert marker.materialize() is marker.out
    assert log[-1][0] == "run" and log[-1][2] == 2
    assert len(owner.tables.pending[0][1]) == 2
    del by[3]
    assert isinstance(head.launch(step, None, prefix, blocks, delta)[2], torch.Tensor)
    assert len(owner.tables.pending) == 2


def test_dense_pair_dma_uses_bf16_prefix(monkeypatch):
    from vllm.models.kimi_k3.amd.specialized_decode.mono.dense_pair import (
        DensePairBuild,
    )

    monkeypatch.setenv("K31_K1_MXFP8", "1")
    key = DensePairBuild(1e-5, 1e-5, 1e-5, 1e-5)
    assert key.reorder and key.packed_input and not key.mx_input


def test_dense_join_rows_and_materialization(monkeypatch):
    """Redirect all block readers, retain the real bank writer and fallback."""
    from vllm.models.kimi_k3.amd.specialized_decode.mono import dense_pair, run
    from vllm.models.kimi_k3.amd.specialized_decode.mono.attention import dsa_pre

    assert "dense_first" in runs_mod._NOT_OVERRIDABLE
    x = torch.empty(8, 7168, dtype=torch.bfloat16)
    prefix, delta = torch.empty_like(x), torch.empty_like(x)
    blocks = torch.empty(8, 8, 7168, dtype=x.dtype)
    weights = dict.fromkeys(("w_o", "ares_nw", "ares_qk", "in_nw", "w_gu", "w_down"), x)
    params = dict.fromkeys(
        (
            "in_nw",
            "w_in",
            "w_fb",
            "conv_w",
            "a_log",
            "dt_bias",
            "on_w",
            "rstate",
            "st_idx",
            "num_acc",
        ),
        x,
    )
    params.update(
        prefix=x,
        blocks=blocks,
        tail_prefix=prefix,
        tail_out=delta,
        weights=weights,
        conv_state=torch.empty(1, 4, 10),
    )
    entry = runs_mod.DenseEntry(None, params)
    at = run.ROW_FIELDS.index
    rows = [[0] * run.ROW_WORDS for _ in range(2)]
    for i, row in enumerate(rows, 1):
        row[at("slot")] = i
        row[at("prefix")] = prefix.data_ptr()
        row[at("blocks")] = blocks.data_ptr()
        row[at("blk_sm")] = blocks.stride(0)
        row[at("blk_sr")] = blocks.stride(1)
    rows[0][at("delta")] = delta.data_ptr()
    rows0 = [r.copy() for r in rows]
    exit_row = [0] * run.ROW_WORDS
    first, *tail = entry.prepend(rows, exit_row)
    assert first[at("delta")] == x.data_ptr()
    assert first[at("blocks")] == blocks.data_ptr()
    assert tail[0][at("delta")] == 0
    for row, idx in zip(tail, (at, at, dsa_pre.EXIT_FIELDS.index), strict=True):
        assert row[idx("blocks")] == x.data_ptr()
        assert row[idx("blk_sm")] == row[idx("blk_sr")] == 7168
    assert rows == rows0 and not any(exit_row)
    events = []
    monkeypatch.setattr(
        dense_pair, "launch", lambda **kw: events.append(kw["tail_out"])
    )
    monkeypatch.setattr(
        runs_mod.PendingExit, "issue", lambda self, k, r: events.append(r)
    )
    pending = runs_mod.PendingExit(None, None, None, rows, prefix, entry)
    assert pending.materialize() is prefix
    assert events[0] is delta and events[1] is rows
    rows[1][at("slot")] = 3
    with pytest.raises(RuntimeError, match="dense join"):
        entry.prepend(rows, exit_row)


@pytest.mark.parametrize(
    "first,nb,shift_rank,shift",
    [
        (11, 2, None, -1),
        (23, 3, None, -1),
        (35, 4, 2, 106),
        (47, 5, None, -1),
        (59, 6, None, -1),
        (71, 7, 3, 96),
        (83, 8, 2, 122),
    ],
)
def test_mx_up_writing_reservation(first, nb, shift_rank, shift, monkeypatch):
    from dataclasses import fields, replace

    from vllm.models.kimi_k3.amd.specialized_decode.mono import run

    key = replace(
        _w2_scale_base(),
        nblocks=nb,
        snapshot=int(nb == 8),
        bw=1,
        group_heads=0,
        stream_states=True,
        k1_perm=1,
        ug_scale=1,
        w2_scale=1,
        w2_group=1,
        route_grid=1,
        mx_input=1,
        mx_gate=1,
    )
    monkeypatch.setenv("VLLM_KIMI_SD_RUN_BUILD", "write_up_at=256")
    with pytest.raises(ValueError, match="write_up_at"):
        build_overrides(f.name for f in fields(key))
    at = 848640
    buf = _aligned_bytes(at + run.PREMIX_BYTES)
    owner = SimpleNamespace(k1s=buf, premix_at=at)
    head = SimpleNamespace(owner=owner, layers=[1, 2, 3])

    def choose(k, layer=first):
        return runs_mod._mx_up_key(run, head, k, layer, buf.device)

    for rank in range(8):
        k = replace(key, pack_column=shift if rank == shift_rank else -1)
        assert run.can_mx_gate(k, first=first)
        assert not run.can_mx_gate(k, first=first + 12)
        assert not runs_mod._premix_at(run, head, k, buf.device)
        up = choose(k)
        assert up is not None and up.up_front == 2 and not up.premix_at
        assert run.can_mx_write_up(up)
        assert run.use_band_lnorm(up)
        assert run.can_write_premix(up, first=first)
        assert not run.can_write_premix(up, first=first + 12)
        options = runs_mod._mx_up_options
        assert options(run, up, first, None) == [up]
        assert options(run, up, first + 12, None, {nb}) == [up]
        assert options(run, up, first, None, {2 if nb != 2 else 3}) == [up]
        mix = replace(up, write_premix=1)
        assert run.mx_schedule(mix) == run.premix_schedule(up) == 0
        assert run.premix_schedule(mix) == 4
        assert not run.use_early_logits(up)
        assert run.use_early_logits(mix) == (first in (23, 35, 47, 59, 71, 83))
        assert options(run, up, first, None, {nb}) == [mix, up]
        assert run.entry_key(mix) == run.entry_key(up)
        assert run.exit_build(mix) == run.exit_build(up)
        assert run.premix_base(up) == 0 and run.premix_base(mix) == at
        assert run.k1s_bytes(mix) == run.k1s_bytes(up)
        reserved = run.k1s_layout(mix)
        assert reserved.pop("write_premix") == (at, up.write_up_at - at)
        assert reserved == run.k1s_layout(up)
        for change in (
            dict(lat_pair=1),
            dict(write_up_at=up.write_up_at + 256),
            dict(route_grid=0),
            dict(w2_group=0),
            dict(pack_column=106 if nb == 7 else 96),
            dict(o_tile=1),
            dict(owner_final=1),
        ):
            assert not run.use_band_lnorm(replace(up, **change)), change
            assert not run.can_write_premix(replace(up, **change)), change
            assert not run.use_early_logits(replace(mix, **change)), change
        assert not run.can_mx_up(up) and not run.can_premix(up)
        assert run.k2_key(up) == run.k2_key(k)
        assert run.exit_build(up) == run.exit_build(k)
        layout = run.k1s_layout(up)
        assert run.k1s_bytes(up) == buf.nbytes
        assert layout.pop("write_up") == (at + 7 * 262144, 262144)
        assert layout == run.k1s_layout(k)
        for bad in (1, at, at + 7 * 262144 - 1, 1 << 31):
            with pytest.raises(ValueError, match="scratch offset"):
                run.k1s_bytes(replace(up, write_up_at=bad))
        for args in (dict(bw=0), dict(premix_at=at), dict(up_front=1)):
            with pytest.raises(ValueError, match="write_up_at"):
                replace(up, **args)
    assert replace(key, group_heads=1) == key
    assert choose(key, first + 12) is None
    for args in (
        dict(mx_input=0),
        dict(mx_gate=0),
        dict(pack_column=106 if nb == 7 else 96),
        dict(snapshot=1 - key.snapshot),
        dict(final_sync=1),
        dict(ohold=1),
    ):
        assert choose(replace(key, **args)) is None, args
    owner.k1s = buf[:-1]
    assert choose(key) is None
    owner.k1s = buf
    owner.premix_at = 0
    assert choose(key) is None


def test_early_logit_scratch():
    """Each seam has disjoint scratch between its moments and INTER."""
    from vllm.models.kimi_k3.amd.specialized_decode.mono import run

    p = run.premix
    end = p.ROW_BYTES + 56 * 8 * 2 * 8
    assert end <= p.LOGIT_OFFSET
    assert p.LOGIT_OFFSET + run.AR_STRIDE <= p.INTER_OFFSET <= p.STRIDE
    assert run.AR_STRIDE == 8 * 8 * 8
    assert p.LOGIT_OFFSET % 256 == 0


def test_write_premix_selection(monkeypatch):
    from dataclasses import fields, replace

    key = _w2_scale_base()
    monkeypatch.setenv("VLLM_KIMI_SD_RUN_BUILD", "write_premix=1")
    with pytest.raises(ValueError, match="write_premix"):
        build_overrides(f.name for f in fields(key))
    for bad in (-1, True, 1, 2):
        with pytest.raises(ValueError, match="write_premix"):
            replace(key, write_premix=bad)
    monkeypatch.delenv("K31_WRITE_PREMIX", raising=False)
    assert not runs_mod._write_premix_blocks()
    for value in ("", "0", "1", "2,9", "2,,3", "3, 4", "all"):
        monkeypatch.setenv("K31_WRITE_PREMIX", value)
        assert not runs_mod._write_premix_blocks()
    monkeypatch.setenv("K31_WRITE_PREMIX", "2,3,5")
    assert runs_mod._write_premix_blocks() == {2, 3, 5}


def test_write_premix_collective_fallback(monkeypatch):
    from dataclasses import replace

    from vllm.models.kimi_k3.amd.specialized_decode.mono import run
    from vllm.models.kimi_k3.amd.specialized_decode.runtime import peer

    key = replace(
        _raw_moment_base(),
        bw=1,
        final_sync=0,
        pack_column=122,
        premix_at=0,
        up_front=2,
        write_up_at=848640 + 7 * run.premix.STRIDE,
    )
    options = runs_mod._mx_up_options
    assert options(run, key, 83, None, {8}) == [replace(key, write_premix=1), key]
    assert options(run, key, 87, None, {8}) == [key]
    # A peer disabled the option or lacks the full reservation.
    monkeypatch.setattr(peer, "tp_min", lambda level, cpu: min(level, 1))
    assert options(run, key, 83, None, {8}) == [key]
    monkeypatch.setattr(peer, "tp_min", lambda level, cpu: 0)
    assert options(run, key, 83, None, {8}) == []


def test_dense_grid_served_build(monkeypatch):
    from dataclasses import fields, replace

    from vllm.models.kimi_k3.amd.specialized_decode.mono import run

    monkeypatch.setenv(
        "VLLM_KIMI_SD_RUN_BUILD",
        "kfast=3,ugp=6,handoff=1,dma_in=1,reorder=1,group_heads=1,route_wave=1,"
        "gate_norm=1,sd_pair=1,exit_regs=1,lat_pair=2,route_vote=1,ug_issue=2,"
        "w2_fold=1,ar_coalesce=1,ug_first_row=1,k1_stream=1,tag_tree=1,"
        "early_union=1,k1_perm=1,ug_epi=1,w2_five=1,route_radix=1",
    )
    base = run._dense_entry()
    over = runs_mod.build_overrides({f.name for f in fields(run.RunBuild)})
    served = replace(base, **over)
    grid = run.dense_grid_key(served)
    assert grid is not None and grid == run.dense_grid_key(base)
    assert run.use_dense_grid(grid) and grid.lat_pair == 1
    assert run.k1s_layout(served) == run.k1s_layout(grid)
    assert run.k1_key(served) == run.k1_key(grid)
    assert run.k2_key(served) == run.k2_key(grid)
    assert run.exit_build(served) == run.exit_build(grid)
    for name in over:
        if getattr(base, name) != getattr(served, name):
            partial = replace(served, **{name: getattr(base, name)})
            assert run.dense_grid_key(partial) is None
    assert run.dense_grid_key(replace(served, exit_pre=0)) is None
    assert run.dense_grid_key(replace(served, dense_first=False)) is None


def test_dense_grid_schedule():
    from dataclasses import replace

    from vllm.models.kimi_k3.amd.specialized_decode.mono import run

    base = run._dense_entry()
    grid = run.dense_grid_key(base)
    assert grid is not None
    assert run.can_start_exit(grid)
    assert run.k1s_layout(grid) == run.k1s_layout(base)
    assert run.k1_key(grid) == run.k1_key(base)
    assert run.k2_key(grid) == run.k2_key(base)
    assert run.exit_build(grid) == run.exit_build(base)
    assert run.attn_vals_words(grid) == 4 * 896
    assert run.attn_vals_words(base) == 2048
    assert grid.lat_pair == 1 and grid.ug_issue == 2
    assert not any((grid.w2_scale, grid.ug_scale, grid.w2_group, grid.ar_ahead))
    for active in (
        run.use_dense_grid,
        run.can_route_grid,
        run.use_sd_pair,
        run.use_lat_pair,
        run.use_route_vote,
        run.use_route_radix,
        run.use_ug_issue,
        run.use_ug_first_row,
        run.use_early_union,
        run.use_ug_epi,
        run.use_w2_fold,
        run.use_w2_five,
        run.use_tag_tree,
    ):
        assert active(grid) and not active(base)
    for k in (base, grid):
        assert not run.can_pack_w13(k) and not run.can_pack_w2(k)
        assert not run.use_ug_stream(k) and not run.use_k1_stream(k)
        assert not run.use_terminal_k2(k)
    for change in (
        dict(dense_first=False),
        dict(exit_pre=0),
        dict(pack_column=2),
        dict(pre=2),
        dict(m_eps=1e-4),
        dict(group_heads=0),
    ):
        assert run.dense_grid_key(replace(base, **change)) is None
        with pytest.raises(ValueError):
            replace(grid, **change)
    for change in (
        dict(ug_issue=1),
        dict(early_union=0),
        dict(w2_fold=0),
        dict(tag_tree=0),
        dict(lat_pair=2),
        dict(route_radix=0),
    ):
        with pytest.raises(ValueError):
            replace(grid, **change)


@pytest.mark.parametrize("fallback", ["off", "mixed", "local", "remote", "none"])
def test_dense_grid_agreement(monkeypatch, fallback):
    from dataclasses import replace

    from vllm.models.kimi_k3.amd.specialized_decode.mono import run
    from vllm.models.kimi_k3.amd.specialized_decode.runtime import peer

    base = run._dense_entry()
    grid = run.dense_grid_key(base)
    pair = SimpleNamespace(
        out_eps=base.out_eps,
        onorm_eps=base.onorm_eps,
        mlp_eps=base.m_eps,
        mlp_out_eps=base.m_out_eps,
    )
    first = SimpleNamespace(paired_dense=(pair,))
    head = SimpleNamespace(exit_key=replace(base, dense_first=False))
    seen = []
    votes = []

    def agree(value, cpu):
        votes.append(value)
        if fallback == "mixed" and len(votes) == 2:
            return False
        if fallback == "remote" and len(votes) == 3:
            return False
        return value

    def compile_run(module, key):
        seen.append(key)
        if fallback == "local" and key == grid:
            raise RuntimeError("grid unavailable")

    monkeypatch.setenv("K31_DENSE_JOIN", "1")
    monkeypatch.setenv("K31_ROUTE_GRID", "0" if fallback == "off" else "1")
    monkeypatch.setattr(peer, "tp_agree", agree)
    monkeypatch.setattr(runs_mod, "compile_run", compile_run)
    runs_mod._dense_join(first, head, set(), None)
    assert first.dense_head is head
    if fallback == "none":
        assert seen == [grid] and head.dense_exit == grid
    else:
        assert seen == ([base] if fallback in ("off", "mixed") else [grid, base])
        assert head.dense_exit == base


def test_next_k1_pacing():
    from dataclasses import replace

    from vllm.models.kimi_k3.amd.specialized_decode.mono import run

    active = replace(
        _raw_moment_base(),
        nblocks=4,
        up_front=2,
        o_tile=1,
        group_heads=1,
        snapshot=0,
        early_lse=1,
    )
    assert run.use_next_k1_pacing(active)
    assert not run.use_w2_swap(active)
    assert not run.use_next_k1_pacing(
        replace(_raw_moment_base(), up_front=2, o_tile=1, early_lse=1, owner_final=1)
    )
    for change in (
        dict(early_lse=0),
        dict(nblocks=5),
        dict(bw=1),
        dict(snapshot=1),
        dict(o_tile=0),
        dict(up_front=1),
        dict(group_heads=0),
        dict(pack_column=78),
        dict(dma_in=0),
        dict(sd_pair=0),
        dict(final_sync=0),
        dict(w2_group=0),
        dict(timeline=True),
    ):
        assert not run.use_next_k1_pacing(replace(active, **change)), change


def test_early_lse_reservation(monkeypatch):
    from dataclasses import fields

    from vllm.models.kimi_k3.amd.specialized_decode.mono import run

    monkeypatch.delenv("K31_EARLY_LSE_GROUPS", raising=False)
    monkeypatch.setenv("VLLM_KIMI_SD_RUN_BUILD", "early_lse=1")
    with pytest.raises(ValueError, match="early_lse"):
        build_overrides(f.name for f in fields(run.RunBuild))
    monkeypatch.setenv("VLLM_KIMI_SD_RUN_BUILD", "")
    monkeypatch.setenv("K31_AR_PREMIX", "1")
    monkeypatch.setenv("K31_UP_MXFP8", "1")
    monkeypatch.setattr(run, "k1s_bytes", lambda k: 848640)
    end = run.EARLY_LSE_AT + run.EARLY_LSE_BYTES
    assert end == 3009536
    old = 848640 + run.PREMIX_BYTES + run.MOMENT_BYTES
    for value in ("", "0", "1", "4,5", "8,"):
        monkeypatch.setenv("K31_EARLY_LSE", value)
        assert _install(monkeypatch, 3)[0].k1s.nbytes == old
    monkeypatch.setenv("K31_EARLY_LSE", "")
    for value in ("", "0", "1", "3", "7,15", "27,39", "31,", "51,55"):
        monkeypatch.setenv("K31_EARLY_LSE_GROUPS", value)
        assert not runs_mod._lse_extra()
    for first in (15, 19):
        monkeypatch.setenv("K31_EARLY_LSE_GROUPS", str(first))
        assert runs_mod._lse_extra() == {first}
        assert _install(monkeypatch, 3)[0].k1s.nbytes == end
    monkeypatch.setenv("K31_EARLY_LSE_GROUPS", "27,31,51,63")
    assert runs_mod._lse_extra() == {27, 31, 51, 63}
    assert _install(monkeypatch, 3)[0].k1s.nbytes == end
    monkeypatch.delenv("K31_EARLY_LSE_GROUPS")
    monkeypatch.setenv("K31_EARLY_LSE", "4,8")
    assert _install(monkeypatch, 3)[0].k1s.nbytes == end
    zeros = torch.zeros

    def no_room(*args, **kwargs):
        if len(args) == 1 and isinstance(args[0], int) and args[0] == end:
            raise torch.OutOfMemoryError("optional tail")
        return zeros(*args, **kwargs)

    monkeypatch.setattr(torch, "zeros", no_room)
    assert _install(monkeypatch, 3)[0].k1s.nbytes == old


@pytest.mark.parametrize(
    "nb,first",
    [
        (4, 39),
        (8, 87),
        (3, 27),
        (3, 31),
        (5, 51),
        (6, 63),
        (6, 67),
        (2, 11),
        (2, 15),
        (2, 19),
        (3, 23),
        (5, 47),
        (6, 59),
    ],
)
def test_early_lse_vote(monkeypatch, nb, first):
    from dataclasses import replace

    from vllm.models.kimi_k3.amd.specialized_decode.mono import run
    from vllm.models.kimi_k3.amd.specialized_decode.runtime import peer

    write = int((first + 1) % 12 == 0)
    sync = int(nb in (4, 8))
    key = replace(
        _raw_moment_base(),
        up_front=2,
        o_tile=int(not write and nb != 2),
        bw=write,
        write_premix=write,
        premix_at=0 if write else 848640,
        write_up_at=848640 + 7 * run.premix.STRIDE if write else 0,
        final_sync=sync,
        nblocks=nb,
        snapshot=int(nb == 8),
        owner_final=int(nb == 8),
        group_heads=int(not write and nb <= 6),
    )
    active = replace(key, early_lse=1)
    assert run.can_early_lse(key)
    assert run.use_w2_pacing(key) == (first == 39)
    assert run.use_w2_pacing(active) == (first in (39, 63, 67))
    if first in (63, 67):
        assert run.use_inter_prefetch(active) and run.use_w2_five(active)
        assert not run.use_batched_mx_x(active) and not run.use_next_k1_pacing(active)
        for change in (
            dict(pack_column=117),
            dict(o_tile=0),
            dict(w2_five=0),
            dict(opt=key.opt & ~run.k2.OPT_DOWN_STREAM),
        ):
            assert not run.use_w2_pacing(replace(active, **change)), change
    if nb == 2 and not write:
        assert not key.o_tile and run.use_paired_pv(active)
        assert run.use_band_lnorm(active) and run.use_compact_inter(active)
        for change in (dict(snapshot=1), dict(owner_final=1), dict(inline_top="")):
            assert not run.can_early_lse(replace(key, **change)), change
    assert run.k1s_layout(active) == {
        **run.k1s_layout(key),
        "early_lse": (2996224, 1664 * 8),
    }
    assert run.entry_key(active) == run.entry_key(key)
    assert run.exit_build(active) == run.exit_build(key)
    for bad in (-1, 2, True):
        with pytest.raises(ValueError, match="early_lse"):
            replace(key, early_lse=bad)
    for change in (
        dict(write_premix=0) if write else dict(o_tile=1 - key.o_tile),
        dict(bw=1 - write, write_premix=0, write_up_at=0),
        dict(up_front=0, write_premix=0, write_up_at=0),
        dict(nblocks=1),
        dict(pack_column=78),
        dict(final_join=True),
        dict(write_up_at=848896) if write else dict(premix_at=848896),
        dict(final_sync=1 - sync),
        dict(terminal=True),
        dict(k2tile=0),
    ):
        assert not run.can_early_lse(replace(key, **change)), change
    buf = _aligned_bytes(run.k1s_bytes(active))
    owner = SimpleNamespace(k1s=buf, premix_at=848640)
    runner = SimpleNamespace(scratch=buf, early_lse_words=None)
    head = SimpleNamespace(owner=owner, layers=[1, 2, 3])
    votes = []
    calls = []

    def admit(start=first):
        return runs_mod._early_lse(
            run,
            runner,
            head,
            key,
            start,
            {4, 8},
            None,
            {first} if first in runs_mod._LSE_EXTRA else frozenset(),
        )

    def vote(ok, cpu):
        votes.append(ok)
        return False

    monkeypatch.setattr(peer, "tp_agree", vote)
    monkeypatch.setattr(runs_mod, "compile_run", lambda r, k: calls.append(k))
    if nb == 2:
        # A request for one NB2 group cannot enable a different group.
        other = {11, 15, 19} - {first}
        same = runs_mod._early_lse(run, runner, head, key, first, set(), None, other)
        assert same == key
        assert votes == [False] and not calls
        votes.clear()
    if first in runs_mod._LSE_EXTRA:
        assert runs_mod._early_lse(run, runner, head, key, first, {nb}, None) == key
        assert votes == [False] and not calls
        votes.clear()
    assert admit(43) == key
    owner.k1s = buf[:-1]
    assert admit() == key
    owner.k1s = buf
    assert admit() == key
    assert votes == [False, False, True]
    assert calls == [active] and runner.early_lse_words is None
    monkeypatch.setattr(peer, "tp_agree", lambda ok, cpu: ok)

    def fail(*args):
        raise RuntimeError("compile failed")

    monkeypatch.setattr(runs_mod, "compile_run", fail)
    assert admit() == key and runner.early_lse_words is None
    monkeypatch.setattr(runs_mod, "compile_run", lambda r, k: calls.append(k))
    assert admit() == active
    words = getattr(runner, "early_lse_words", None)
    assert isinstance(words, torch.Tensor)
    assert words.data_ptr() == buf.data_ptr() + run.EARLY_LSE_AT
    assert words.numel() == 3328 and words.dtype == torch.int32
    owner.k1s = _aligned_bytes(buf.numel())
    assert admit() == key and runner.early_lse_words is words

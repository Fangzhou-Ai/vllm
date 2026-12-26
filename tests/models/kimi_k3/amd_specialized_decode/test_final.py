# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU coverage of the optional terminal DSA join and snapshot handoff."""

from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from vllm.models.kimi_k3.amd.specialized_decode.runtime import (
    final,
    layers,
    peer,
    pull,
    runs,
)
from vllm.models.kimi_k3.amd.specialized_decode.runtime.dsa import DsaM1Layer

AUX = (76, 80, 84, 88, 92)


def _fixture(monkeypatch):
    from vllm.models.kimi_k3.amd.specialized_decode.mono import layer, run
    from vllm.models.kimi_k3.amd.specialized_decode.mono.abi import PEER_HEAD
    from vllm.models.kimi_k3.amd.specialized_decode.mono.attention import dsa_pre

    monkeypatch.setenv("VLLM_KIMI_SD_K2_OPT_BITS", "406813700")
    key = run.RunBuild(
        tokens=8,
        qlen=8,
        nblocks=8,
        state_len=10,
        stream_states=True,
        opt=layers.k2_opt(),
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
        exit_regs=1,
        inline_top="a" * 64,
        share_off=(layer.extra_peer_end() + 255) // 256 * 256 + 16384,
        exit_pre=0.0125,
        snapshot=1,
        k2tile=2,
        ar_ahead=1,
    )
    head = object.__new__(runs.KdaRun)
    head.exit_key = key
    head.exit_scratch = torch.empty(
        dsa_pre.scratch_bytes(run.exit_build(key)), dtype=torch.uint8
    )
    head.owner = SimpleNamespace(k1s=torch.empty(run.k1s_bytes(key), dtype=torch.uint8))
    total = PEER_HEAD + key.share_off + 23 * dsa_pre.SHARE_BYTES
    r = SimpleNamespace(
        world=8,
        rank=3,
        dcp=1,
        num_spec=7,
        m1c=False,
        mla_post_off=0,
        fault={},
        share_off=key.share_off,
        peers=SimpleNamespace(bytes=SimpleNamespace(numel=lambda: total)),
        scratch=torch.empty(0),
        pull=object.__new__(pull.PullRows),
    )
    r.pull.fused = True
    by: dict[int, Any] = {88: head}
    norm = SimpleNamespace(variance_epsilon=1e-5)
    for i in (91, 92):
        op = object.__new__(DsaM1Layer)
        by[i] = op
        op.runner, op.next_run, op.score_ctas = r, None, 256
        op.layer = SimpleNamespace(
            layer_idx=i,
            is_block_write_layer=False,
            prev_valid_blocks=8,
            mlp_res_norm=norm,
            post_attention_layernorm=norm,
            mlp=SimpleNamespace(routed_expert_norm=norm),
        )
        op.width = op.q = 8
        op.key = replace(layer.dsa_build(run.entry_key(key)), ibatch=3)
        op.idx = op.pre = op.pair_iq = True
        op.front = None
        op.chunks = [(0, 8, i)]
        idx = SimpleNamespace(topk_indices_buffer=object())
        op.wrapper = SimpleNamespace(
            indexer=idx, mla_attn=SimpleNamespace(impl=idx), skip_topk=False
        )
    head.exit_layer = by[91]
    by[92]._pre_key = lambda delta, score: run.exit_build(key)
    by[92].tiled_pre = {"w_qkv": torch.empty(2112, 7168, dtype=torch.bfloat16)}
    return r, by


def test_final_join_guards(monkeypatch):
    r, by = _fixture(monkeypatch)
    candidate = final._candidate(r, by, AUX)
    assert candidate is not None and candidate.key.final_join
    assert candidate.key.k2tile == candidate.key.ar_ahead == candidate.key.snapshot == 0
    assert candidate.owner is by[88].owner and candidate.consumer is by[92]
    assert final._candidate(r, by, AUX[:-1]) is None
    for obj, field, value in (
        (r, "dcp", 8),
        (r.pull, "fused", False),
        (r.peers.bytes, "numel", lambda: r.share_off + 22 * 71680),
        (by[88], "exit_key", None),
        (by[88].owner, "k1s", torch.empty(0)),
        (by[91], "next_run", object()),
        (by[92], "chunks", [(0, 8, 91)]),
        (by[92], "score_ctas", 0),
        (by[92], "tiled_pre", {}),
        (by[91].layer, "is_block_write_layer", True),
    ):
        with monkeypatch.context() as mp:
            mp.setattr(obj, field, value)
            assert final._candidate(r, by, AUX) is None, field


@pytest.mark.parametrize(
    "ug_scale,w2_scale,final_sync,route_grid,w2_group",
    [
        (1, 0, 0, 0, 0),
        (2, 0, 0, 0, 0),
        (1, 1, 0, 0, 0),
        (2, 1, 0, 0, 0),
        (1, 1, 1, 0, 0),
        (1, 1, 0, 1, 0),
        (1, 1, 1, 1, 0),
        (1, 1, 0, 0, 1),
        (1, 1, 1, 0, 1),
        (1, 1, 0, 1, 1),
        (1, 1, 1, 1, 1),
    ],
)
def test_final_join_uses_original_scales(
    monkeypatch, ug_scale, w2_scale, final_sync, route_grid, w2_group
):
    from vllm.models.kimi_k3.amd.specialized_decode.mono import run

    r, by = _fixture(monkeypatch)
    head = by[88]
    head.exit_key = replace(
        head.exit_key,
        lat_pair=2,
        route_vote=1,
        ug_issue=2,
        w2_fold=1,
        ar_coalesce=1,
        ug_first_row=1,
        k1_stream=1,
        tag_tree=1,
        early_union=1,
        k1_perm=1,
        ug_epi=1,
        w2_five=1,
        route_radix=1,
    )
    plain = final._candidate(r, by, AUX)
    assert plain is not None
    head.exit_key = replace(
        head.exit_key,
        ug_scale=ug_scale,
        w2_scale=w2_scale,
        final_sync=final_sync,
        route_grid=route_grid,
        w2_group=w2_group,
    )
    if final_sync:
        assert run.can_overlap_final(head.exit_key)
    if route_grid:
        assert run.can_route_grid(head.exit_key)
    assert run.can_pack_w13(head.exit_key)
    assert run.can_pack_w2(head.exit_key)
    packed = final._candidate(r, by, AUX)
    assert packed is not None and packed.key == plain.key
    assert packed.key.ug_scale == packed.key.w2_scale == packed.key.final_sync == 0
    assert head.exit_key.final_sync == final_sync
    assert not packed.key.route_grid
    assert head.exit_key.route_grid == route_grid
    assert packed.key.w2_group == 0
    assert head.exit_key.w2_group == w2_group
    assert (head.exit_key.ug_scale, head.exit_key.w2_scale) == (ug_scale, w2_scale)


def test_final_join_clears_premix_offset(monkeypatch):
    from vllm.models.kimi_k3.amd.specialized_decode.mono import run

    r, by = _fixture(monkeypatch)
    head = by[88]
    at = (head.owner.k1s.nbytes + 255) // 256 * 256
    head.owner.k1s = torch.empty(at + run.PREMIX_BYTES, dtype=torch.uint8)
    monkeypatch.setattr(run, "can_premix", lambda key: True)
    head.exit_key = replace(
        head.exit_key,
        premix_at=at,
        mx_input=1,
        mx_gate=1,
        up_front=2,
        owner_final=1,
        o_tile=1,
        early_lse=1,
    )
    candidate = final._candidate(r, by, AUX)
    assert candidate is not None and candidate.key.premix_at == 0
    assert head.exit_key.premix_at == at
    assert candidate.key.mx_input == 0 and head.exit_key.mx_input == 1
    assert candidate.key.mx_gate == 0 and head.exit_key.mx_gate == 1
    assert candidate.key.up_front == 0 and head.exit_key.up_front == 2
    assert candidate.key.o_tile == 0 and head.exit_key.o_tile == 1
    assert candidate.key.owner_final == 0 and head.exit_key.owner_final == 1
    assert candidate.key.early_lse == 0 and head.exit_key.early_lse == 1


def test_final_join_requires_rank_agreement(monkeypatch):
    r, by = _fixture(monkeypatch)
    monkeypatch.setenv("K31_FINAL_JOIN", "1")
    monkeypatch.setattr(runs, "compile_run", lambda *_: None)
    for admitted in (False, True):
        votes = iter([True, admitted, False])
        monkeypatch.setattr(peer, "tp_agree", lambda *_, votes=votes: next(votes))
        final.configure_final(r, by, None, AUX)
        assert (by[91].final_join is not None) == admitted


def test_final_join_materialize(monkeypatch):
    r, by = _fixture(monkeypatch)
    first = by[91]
    first.final_join = final._candidate(r, by, AUX)
    seen = []

    def finish(d, inline):
        seen.append(inline)

    def original(*args, **kwargs):
        assert not kwargs["defer_final"] and kwargs["join_key"] is None
        return torch.full_like(args[3], 2)

    monkeypatch.setattr(layers, "_k2", original)
    prefix = torch.ones(8, 7168, dtype=torch.bfloat16)
    dst = torch.empty_like(prefix)
    pending = final.FinalPending(
        first, SimpleNamespace(finish=finish), None, prefix, None, {}, {}
    )
    with pytest.raises(RuntimeError, match="consumer"):
        pending.with_context(None, SimpleNamespace(kernels={}), None, prefix, dst, [])
    pending.with_context(
        None,
        SimpleNamespace(kernels=by),
        None,
        prefix,
        dst,
        [torch.empty_like(prefix) for _ in range(4)],
    )
    assert (pending.materialize() == 2).all()
    assert (dst == 3).all() and seen == [False]


def test_final_join_emit(monkeypatch):
    from vllm.models.kimi_k3.amd.specialized_decode.mono import run
    from vllm.models.kimi_k3.amd.specialized_decode.mono.attention import dsa_pre

    r, by = _fixture(monkeypatch)
    first, last = by[91], by[92]
    first.final_join = plan = final._candidate(r, by, AUX)
    plan.owner.tables = runs.RunTables(
        torch.device("cpu"), run.MAX_LAYERS, run.ROW_WORDS
    )
    r.launch_args = r.peer_args = dict
    launched = []
    monkeypatch.setattr(
        run, "run_launch", lambda key, **kw: launched.append((key, kw["nlayers"]))
    )
    row = [0] * run.ROW_WORDS
    row[run.ROW_FIELDS.index("slot")] = 91
    prefix = torch.empty(8, 7168, dtype=torch.bfloat16)
    bank = torch.empty(8, 8, 7168, dtype=prefix.dtype)
    out = torch.empty_like(prefix)
    aux = [torch.empty_like(prefix) for _ in AUX]
    model = SimpleNamespace(
        output_attn_res_norm=SimpleNamespace(weight=torch.empty_like(prefix[0])),
        output_attn_res_proj=SimpleNamespace(weight=torch.empty_like(prefix[:1])),
    )
    action = final.FinalPending(first, None, None, prefix, bank, {}, {})
    action.with_context(
        model, SimpleNamespace(kernels=by), (out, aux), prefix, aux[-1], aux[:4]
    )

    def consume(inline):
        assert inline
        return SimpleNamespace(row=row)

    monkeypatch.setattr(action, "_consume", consume)
    pre = run.exit_build(plan.key)
    ptr = dict(
        layer=92,
        score_row=r.rank,
        scratch=plan.exit_scratch.data_ptr(),
        w_qkv=last.tiled_pre["w_qkv"].data_ptr(),
        prefix=prefix.data_ptr(),
        blocks=bank.data_ptr(),
        blk_sm=bank.stride(0),
        blk_sr=bank.stride(1),
    )
    words = [ptr.get(name, 0) for name in dsa_pre.EXIT_FIELDS]
    for name in ptr:
        bad = words.copy()
        bad[dsa_pre.EXIT_FIELDS.index(name)] += 1
        with pytest.raises(RuntimeError, match="layout"):
            action.emit(pre, bad)
    with monkeypatch.context() as mp:
        mp.setattr(action, "snapshots", (*aux[:4], prefix))
        with pytest.raises(RuntimeError, match="layout"):
            action.emit(pre, words)
    assert not plan.owner.tables.pending and not launched
    action.emit(pre, words)
    assert launched == [(plan.key, 1)]
    _, rows = plan.owner.tables.pending[0]
    assert len(rows) == 3 and all(len(x) == run.ROW_WORDS for x in rows)
    assert rows[0] == row and rows[1][: len(words)] == words
    assert rows[2][:5] == [x.data_ptr() for x in aux]
    assert rows[2][5] and rows[2][5] % 16 == 0


def _terminal_fixture(monkeypatch):
    monkeypatch.setenv("K31_FINAL_JOIN", "1")
    monkeypatch.setenv("K31_TERMINAL_PAIR4", "1")
    runner, by = _fixture(monkeypatch)
    owner = by[88].owner
    size = owner.k1s.nbytes
    raw = torch.empty(size + 255, dtype=torch.uint8)
    owner.k1s = raw.narrow(0, -raw.data_ptr() % 256, size)
    return runner, by


def _fast_schedule(head):
    head.exit_key = replace(
        head.exit_key,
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
        ug_scale=1,
        w2_scale=1,
    )


def test_terminal_expert_schedule(monkeypatch):
    from vllm.models.kimi_k3.amd.specialized_decode.mono import run

    runner, by = _terminal_fixture(monkeypatch)
    head = by[88]
    plain = final._candidate(runner, by, AUX)
    ordinary = final._terminal(plain)
    _fast_schedule(head)
    assert not run.use_terminal_k2(head.exit_key)
    assert run.use_k1_perm(head.exit_key) and run.can_pack_w2(head.exit_key)
    plan = final._candidate(runner, by, AUX)
    last = final._terminal(plan)
    for fast, slow in ((plan.key, plain.key), (last.key, ordinary.key)):
        assert run.entry_key(fast) == run.entry_key(slow)
        assert run.k1s_layout(fast) == run.k1s_layout(slow)
        for enabled in (
            run.use_terminal_k2,
            run.use_lat_pair,
            run.use_route_vote,
            run.use_route_radix,
            run.use_tag_tree,
            run.use_early_union,
            run.use_ug_first_row,
            run.use_ug_issue,
            run.use_ug_epi,
            run.use_w2_fold,
            run.use_w2_five,
        ):
            assert enabled(fast) and not enabled(slow), enabled.__name__
        for disabled in (
            run.can_ar_ahead,
            run.use_ar_coalesce,
            run.use_k1_stream,
            run.use_k1_perm,
            run.can_pack_w13,
            run.can_pack_w2,
            run.use_ug_stream,
        ):
            assert not disabled(fast), disabled.__name__
        for change in (
            dict(terminal=False, final_join=False),
            dict(terminal=True, final_join=True),
            dict(inline_top=""),
            dict(exit_regs=1 - fast.exit_regs),
            dict(nblocks=7),
            dict(snapshot=1),
            dict(bw=1),
            dict(lat_pair=1),
            dict(route_vote=0),
            dict(ug_issue=1),
            dict(tag_tree=0),
            dict(w2_fold=0),
            dict(w2_five=0),
            dict(sd_pair=0),
            dict(lean=7),
            dict(ug_scale=1),
            dict(pack_column=117),
            dict(timeline=True),
            dict(opt=fast.opt ^ run.k2.OPT_ROUTE_BOUND),
        ):
            bad = replace(fast, **change)
            assert not run.use_terminal_k2(bad), change
            assert not run.use_lat_pair(bad) and not run.use_route_vote(bad), change


def test_terminal_layout(monkeypatch):
    from vllm.models.kimi_k3.amd.specialized_decode.mono import run

    runner, by = _terminal_fixture(monkeypatch)
    plan = final._candidate(runner, by, AUX)
    pair = final._terminal(plan)
    assert pair is not None and pair.owner is plan.owner
    key = pair.key
    assert key.terminal and not (key.exit_pre or key.share_off or key.final_join)
    assert run.entry_key(key) == run.entry_key(plan.key)
    for change in (
        {"nblocks": 7},
        {"tokens": 4},
        {"inline_top": ""},
        {"join": 1},
        {"bw": 1},
        {"snapshot": 1},
        {"k2tile": 2},
        {"o_tile": 1},
        {"owner_final": 1},
        {"mx_gate": 1},
        {"ar_ahead": 1},
        {"final_join": True},
        {"exit_pre": 0.0125},
    ):
        assert not run.can_terminal(replace(key, **change)), change
    for obj, field, bad in (
        (plan.owner, "k1s", pair.owner.k1s[1:]),
        (plan.owner, "k1s", pair.owner.k1s[:128]),
        (by[92].layer, "prev_valid_blocks", 7),
    ):
        with monkeypatch.context() as mp:
            mp.setattr(obj, field, bad)
            assert final._terminal(plan) is None


@pytest.mark.parametrize("mode", ["off", "disabled_peer", "compile", "peer", "on"])
def test_terminal_rollback(monkeypatch, mode):
    runner, by = _terminal_fixture(monkeypatch)
    if mode == "off":
        monkeypatch.delenv("K31_TERMINAL_PAIR4")
    votes, builds = [], []

    def agree(ok, cpu):
        votes.append(ok)
        return ok and not (
            (len(votes) == 3 and mode == "disabled_peer")
            or (len(votes) == 4 and mode == "peer")
        )

    def compile_run(run, key):
        builds.append(key.terminal)
        if key.terminal and mode == "compile":
            raise RuntimeError("terminal only")

    monkeypatch.setattr(peer, "tp_agree", agree)
    monkeypatch.setattr(runs, "compile_run", compile_run)
    final.configure_final(runner, by, None, AUX)
    assert by[91].final_join.key.final_join
    assert (by[92].terminal_join is not None) == (mode == "on")
    assert builds == ([False] if mode in ("off", "disabled_peer") else [False, True])
    if mode == "compile":
        assert votes[-1] is False


@pytest.mark.parametrize(
    "mode", ["off", "no_mx", "plain", "veto", "compile", "peer", "on"]
)
def test_terminal_fc_admission(monkeypatch, mode):
    from vllm.models.kimi_k3.amd.specialized_decode.mono import run

    r, by = _terminal_fixture(monkeypatch)
    if mode != "plain":
        _fast_schedule(by[88])
    monkeypatch.setenv("K31_TERMINAL_FC", "0" if mode == "off" else "1")
    monkeypatch.setenv("K31_MX_CONTEXT", "0" if mode == "no_mx" else "1")
    builds, votes = [], []

    def agree(ok, group):
        votes.append(ok)
        return ok and not (
            (mode == "veto" and len(votes) == 5) or (mode == "peer" and len(votes) == 6)
        )

    def compile_run(module, key):
        builds.append(key)
        if key.local_fc and mode == "compile":
            raise RuntimeError("local FC only")

    monkeypatch.setattr(peer, "tp_agree", agree)
    monkeypatch.setattr(runs, "compile_run", compile_run)
    final.configure_final(r, by, None, AUX)
    terminal = by[92].terminal_join
    assert terminal.key == builds[1] and not terminal.key.local_fc
    assert len(builds) == (3 if mode in ("compile", "peer", "on") else 2)
    if mode == "on":
        split = terminal.fc_key
        assert split == replace(terminal.key, local_fc=True) == builds[2]
        assert run.use_terminal_k2(split)
        assert run.entry_key(split) == run.entry_key(terminal.key)
        assert run.k1s_layout(split) == run.k1s_layout(terminal.key)
        assert not run.use_terminal_k2(replace(builds[0], local_fc=True))
        monkeypatch.setenv("VLLM_KIMI_SD_RUN_BUILD", "local_fc=1")
        with pytest.raises(ValueError, match="local_fc"):
            runs.build_overrides(["local_fc"])
    else:
        assert terminal.fc_key is None


@pytest.mark.parametrize("mode", ["ordinary", "no_bank", "split"])
def test_terminal_launch(monkeypatch, mode):
    from contextlib import contextmanager

    from vllm.models.kimi_k3.amd.specialized_decode.levers import (
        context_cat,
        context_middle,
    )
    from vllm.models.kimi_k3.amd.specialized_decode.mono import run
    from vllm.models.kimi_k3.amd.specialized_decode.runtime import dsa

    r, by = _terminal_fixture(monkeypatch)
    _fast_schedule(by[88])
    terminal = final._terminal(final._candidate(r, by, AUX))
    if mode != "ordinary":
        terminal = terminal._replace(fc_key=replace(terminal.key, local_fc=True))
    last = by[92]
    last.terminal_join = terminal
    tables = runs.RunTables(torch.device("cpu"), run.MAX_LAYERS, run.ROW_WORDS)
    terminal.owner.tables = tables
    r.launch_args = r.peer_args = dict
    prefix = torch.empty(8, 7168, dtype=torch.bfloat16)
    r.pull.words = torch.zeros(17, dtype=torch.int32)
    r.pull.workspace, r.pull.local = torch.empty(1), 16
    logits, ends = torch.empty(1), torch.empty(1)
    call = pull._Call(r.pull, 12, 7, defer=True, pending=(logits, ends))
    middle = object.__new__(context_middle.Projection)
    monkeypatch.setattr(middle, "_same_fc", lambda: True)
    packed = torch.empty(1)
    middle.pending = (r.pull, 12, 7, prefix, (), packed)
    events = []

    @contextmanager
    def project(source):
        assert source is packed and call.pending is None
        events.append("fc")
        yield source
        events.append("rejoin")

    slots = (0x1000, 0x2000, 0x3000)

    @contextmanager
    def parts(weight, x):
        assert weight is middle.weight and x is packed and call.pending is None
        events.append("pack")
        yield slots, packed
        events.append("sum")

    middle.weight = object()
    middle.mx = None if mode == "no_bank" else SimpleNamespace(parts=parts)

    def entry(*args, **kw):
        x = kw["dsa_in"]["inline_pair4"]
        assert x[0] is logits and x[1] is ends and x[2] is r.pull.workspace
        assert kw["defer_final"] and kw["join_key"] == terminal.key
        row = [0] * run.ROW_WORDS
        row[run.ROW_FIELDS.index("out")] = kw["terminal_out"].data_ptr()
        return SimpleNamespace(row=row)

    def launch(key, **kw):
        assert key == (terminal.fc_key if mode == "split" else terminal.key)
        assert kw["nlayers"] == 1
        assert kw["k1s"] is terminal.owner.k1s
        assert tables.pending[0][0] is kw["table"]
        events.append("launch")

    monkeypatch.setattr(middle, "_project", project)
    monkeypatch.setattr(layers, "_k2", entry)
    monkeypatch.setattr(dsa, "verify_on", lambda: False)
    monkeypatch.setattr(run, "run_launch", launch)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    monkeypatch.setattr(
        torch.cuda, "current_stream", lambda: SimpleNamespace(cuda_stream=7)
    )
    token = context_cat._active.set(SimpleNamespace(middle=middle))
    try:
        attn = {"pending_pull": call, "pull_metadata": r.pull.words}
        out = last.post(None, prefix, None, {}, attn)
    finally:
        context_cat._active.reset(token)
    rows = tables.pending[0][1]
    if mode == "split":
        assert events == ["pack", "launch", "sum"]
        assert len(rows) == 2
        assert rows[1] == list(slots) + [0] * (run.ROW_WORDS - 3)
        assert rows[1][run.ROW_FIELDS.index("skip_k1")] == 0
    else:
        assert events == ["fc", "launch", "rejoin"]
        assert len(rows) == 1
    assert middle.completed is not None
    assert middle.completed[2] is packed and not call.published
    assert out.data_ptr() != prefix.data_ptr()
    assert len(tables.pending) == 1
    assert tables.pending[0][1][0][run.ROW_FIELDS.index("out")] == out.data_ptr()

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU checks for the optional lookup-only KDA1 and KDA2 packed projections."""

from dataclasses import replace
from types import SimpleNamespace
from typing import cast
from unittest.mock import Mock

import pytest
import torch

from vllm.models.kimi_k3.amd.specialized_decode.mono import run
from vllm.models.kimi_k3.amd.specialized_decode.runtime import (
    dense_mx,
    mx_input,
    runs,
)
from vllm.models.kimi_k3.amd.specialized_decode.runtime.bf16_pack import PackedInput


def _grid():
    return run.dense_grid_key(run._dense_entry())


@pytest.mark.parametrize("mode", [1, 2, 3])
def test_admission(mode):
    base = _grid()
    key = replace(base, dense_mx=mode)
    assert "dense_mx" in runs._NOT_OVERRIDABLE
    assert run.k1s_layout(key) == run.k1s_layout(base)
    assert run.can_start_exit(key) and run.can_route_grid(key)
    assert not key.mx_gate and not key.mx_input
    with pytest.raises(ValueError, match="lookup panel"):
        run.build(key)
    for change in (
        dict(dense_mx=4),
        dict(dense_mx=True),
        dict(dense_first=False),
        dict(route_grid=0),
        dict(pack_column=1),
        dict(xpad=0),
        dict(w2_scale=1),
        dict(timeline=True),
    ):
        with pytest.raises(ValueError):
            replace(key, **change)


def _first(monkeypatch):
    monkeypatch.setenv("COMPILE_ONLY", "0")
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(runs, "compile_run", Mock())
    key = _grid()
    layers = [
        SimpleNamespace(tiled_w_in=None, layer=SimpleNamespace(layer_idx=i))
        for i in (1, 2)
    ]
    head = SimpleNamespace(
        dense_exit=key,
        layers=layers,
        width=8,
        key=replace(run._dense_entry(), dense_first=False),
        dense_mx=None,
        packed_inputs=[PackedInput(None, 0, None, None)] * 2,
    )
    return SimpleNamespace(
        dense_head=head,
        runner=SimpleNamespace(rank=7, world=8, epoch=torch.zeros(1)),
        dense_lookup=SimpleNamespace(key=key),
    )


@pytest.mark.parametrize(
    "failure",
    [
        "off",
        "invalid",
        "mixed",
        "peer",
        "capture",
        "column",
        "slot",
        "tiled",
        "build",
        "nan",
    ],
)
def test_rollback(monkeypatch, failure):
    first = _first(monkeypatch)
    head = first.dense_head
    old = head.packed_inputs
    monkeypatch.setenv("K31_DENSE_MX", {"off": "0", "invalid": "4"}.get(failure, "2"))
    if failure == "mixed":
        monkeypatch.setattr(dense_mx, "tp_agree", lambda ok, cpu: False)
    if failure == "peer":
        monkeypatch.setattr(dense_mx, "tp_agree", Mock(side_effect=[True, False]))
    if failure == "capture":
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    if failure == "column":
        head.key = replace(head.key, pack_column=10)
    if failure == "tiled":
        head.layers[1].tiled_w_in = object()
    if failure == "slot":
        head.layers[1].layer.layer_idx = 3
    if failure == "build":
        cast(Mock, runs.compile_run).side_effect = RuntimeError("compile fault")

    def stage(k, row, rank, device, valid, mode):
        assert rank == 7 and mode == 2
        if failure == "nan":
            valid.fill_(False)
        return object(), {}

    monkeypatch.setattr(dense_mx, "_stage", stage)
    dense_mx.configure(first, None)
    assert head.packed_inputs is old and head.dense_mx is None
    assert head.dense_exit is first.dense_lookup.key
    assert cast(Mock, runs.compile_run).called == (failure in ("peer", "build", "nan"))


@pytest.mark.parametrize("failure", ["missing", "shape", "nan", "peer"])
def test_dense_zero_rollback(monkeypatch, failure):
    first = _first(monkeypatch)
    monkeypatch.setenv("K31_DENSE_MX", "3")
    monkeypatch.setattr(dense_mx, "_stage", lambda *args: (object(), {}))
    shape = (8448, 7168) if failure != "shape" else (1536, 7168)
    weight = torch.empty(shape, dtype=torch.bfloat16)
    first.dense_tail = None if failure == "missing" else (None, {"w_gu": weight})
    first.first, first.width = True, 8
    old = first.dense_head.packed_inputs
    votes = []
    packed = []

    def agree(ok, cpu):
        votes.append(ok)
        return ok and (failure != "peer" or len(votes) < 4)

    def pack(name, source, device, valid):
        packed.append(name)
        assert source.tensor is weight
        valid.fill_(failure != "nan")
        return object()

    monkeypatch.setattr(dense_mx, "tp_agree", agree)
    monkeypatch.setattr(dense_mx.tiled, "_mx_tile", pack)
    dense_mx.configure(first, None)
    assert votes == [False, False, True, failure == "peer"]
    assert packed == (["dense_gu"] if failure in ("nan", "peer") else [])
    assert first.dense_head.packed_inputs is old and first.dense_head.dense_mx is None
    if first.dense_tail is not None:
        assert first.dense_tail[1]["w_gu"] is weight


def _weight(n):
    return torch.full((n, 7168), 0.25, dtype=torch.bfloat16, device="cpu")


@pytest.mark.parametrize("mode", [1, 2, 3])
def test_lookup_rows(monkeypatch, mode):
    first = _first(monkeypatch)
    head = first.dense_head
    monkeypatch.setenv("K31_DENSE_MX", str(mode))
    weight = _weight(6288)
    exact = torch.arange(mx_input.PREFIX_BYTES // 4, dtype=torch.int32)
    old = PackedInput(weight, weight.data_ptr(), weight._version, exact)
    head.packed_inputs = [old, old]
    for layer in head.layers:
        layer.input_weight = lambda: weight
    if mode == 3:
        first.first, first.width = True, 8
        first.dense_tail = (None, {"w_gu": _weight(8448)})
    if mode >= 2:
        mlp = SimpleNamespace(
            gate=SimpleNamespace(weight=_weight(896)),
            routed_expert_down_proj=SimpleNamespace(weight=_weight(3584)),
            shared_experts=SimpleNamespace(
                gate_up_proj=SimpleNamespace(weight=_weight(1536))
            ),
        )
        for layer in head.layers:
            layer.layer.mlp = mlp
    dense_mx.configure(first, None)
    mx = head.dense_mx
    assert mx.key == replace(_grid(), dense_mx=mode)
    assert mx.base is head.dense_exit is first.dense_lookup.key
    cast(Mock, runs.compile_run).assert_called_once_with(run, mx.key, dense_lookup=True)
    rows = [[0] * run.ROW_WORDS for _ in range(4)]
    at = run.ROW_FIELDS.index
    for slot, block in enumerate(head.packed_inputs, 1):
        data = block.for_weight(weight)
        assert torch.equal(data[: exact.numel()], exact)
        assert data.nbytes == exact.nbytes + mx_input.EXTRA_BYTES
        rows[slot][at("w_in")] = data.data_ptr()
        rows[slot][at("slot")] = slot
        for name, (src, dst) in mx.tiles[slot - 1].items():
            rows[slot][at(name)] = src.address
    if mode == 3:
        src, dst = mx.gate_up
        assert src.tensor is first.dense_tail[1]["w_gu"]
        assert dst.shape == (8448, 7168 + 3712) and dst.address % 256 == 0
        assert torch.equal(
            dst.tensor.view(-1)[: src.tensor.numel()], src.tensor.view(-1)
        )
        rows[0][at("w_sgu")] = src.address
        for name in ("w_sgu", "bw", "slot", "skip_k1"):
            bad = [r.copy() for r in rows]
            bad[0][at(name)] += 1
            with pytest.raises(RuntimeError, match="layer-zero"):
                mx.redirect(head.dense_exit, bad)
    else:
        assert mx.gate_up is None
    private = [r.copy() for r in rows]
    assert mx.redirect(head.dense_exit, private) is mx.key
    expected = {"w_gate", "w_ld", "w_sgu"} if mode >= 2 else set()
    for i, row in enumerate(rows):
        changed = {f for f in run.ROW_FIELDS if row[at(f)] != private[i][at(f)]}
        if i == 0 and mode == 3:
            assert changed == {"w_sgu"}
            assert private[0][at("w_sgu")] == mx.gate_up[1].address
        else:
            assert changed == (expected if i in (1, 2) else set())
    for name in ["w_in", "slot", "skip_k1", "bw", *sorted(expected)]:
        bad = [r.copy() for r in rows]
        bad[1][at(name)] += 1
        with pytest.raises(RuntimeError, match="changed"):
            mx.redirect(head.dense_exit, bad)
    if mode == 3:
        mx.gate_up[1].tensor[0, 0] = 0
        with pytest.raises(RuntimeError, match="changed"):
            mx.redirect(head.dense_exit, [r.copy() for r in rows])
    if mode == 2:
        mx.tiles[0]["w_sgu"][1].tensor[0, 0] = 0
        with pytest.raises(RuntimeError, match="changed"):
            mx.redirect(head.dense_exit, [r.copy() for r in rows])
    weight[0, 0] = 0
    with pytest.raises(RuntimeError, match="changed"):
        mx.redirect(head.dense_exit, [r.copy() for r in rows])


@pytest.mark.parametrize("panel", [False, True])
def test_redirect_only_after_lookup(monkeypatch, panel):
    from vllm.models.kimi_k3.amd.specialized_decode.mono.attention import dsa_pre

    head = _first(monkeypatch).dense_head
    head.exit_key = head.key
    head.exit_scratch = torch.empty(1)
    activated = replace(head.dense_exit, dense_mx=2)
    redirect = Mock(return_value=activated)
    head.dense_mx = SimpleNamespace(redirect=redirect)
    issued = Mock()
    monkeypatch.setattr(runs.PendingExit, "issue", issued)
    rows = [[0] * run.ROW_WORDS for _ in range(2)]
    rows[-1][run.ROW_FIELDS.index("slot")] = 2
    private = [[0] * run.ROW_WORDS for _ in range(4)]
    monkeypatch.setattr(runs.DenseEntry, "prepend", Mock(return_value=private))
    data = torch.empty((8, 6288), dtype=torch.bfloat16)
    entry = runs.DenseEntry(head, {"prefix": data}, data if panel else None)
    pending = runs.PendingExit(head, None, head.key, rows, data, entry)
    fields = [0] * len(dsa_pre.EXIT_FIELDS)
    fields[dsa_pre.EXIT_FIELDS.index("layer")] = 3
    fields[dsa_pre.EXIT_FIELDS.index("scratch")] = head.exit_scratch.data_ptr()
    pending.emit(run.exit_build(head.exit_key), fields)
    expected = activated if panel else head.dense_exit
    issued.assert_called_once_with(expected, private, dense_lookup=panel)
    assert redirect.called == panel
    assert private[0][run.ROW_FIELDS.index("w_in")] == (data.data_ptr() if panel else 0)
    assert rows[0] == [0] * run.ROW_WORDS

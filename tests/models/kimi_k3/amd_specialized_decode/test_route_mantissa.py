# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU tests for the optional C1 grid router ranking and collective admission."""

from dataclasses import fields, replace
from typing import NamedTuple

import pytest

from vllm.models.kimi_k3.amd.specialized_decode import levers
from vllm.models.kimi_k3.amd.specialized_decode.mono import layer, run
from vllm.models.kimi_k3.amd.specialized_decode.mono.stages import moe
from vllm.models.kimi_k3.amd.specialized_decode.runtime import layers, peer, runs

_FIRST = range(4, 89, 4)


@pytest.mark.parametrize("bits", (4, 5, 6))
def test_route_code(bits):
    # Inputs are unsigned order-preserving scores after sanitization.
    width = 9 + bits
    values = {0, 1, 0x7FFFFFFF, 0x80000000, 0xBF123456, 0xFFFFFFFF}
    for b in (width, 32 - width):
        values.update((1 << b) + i for i in (-1, 0, 1))
    for key in values:
        for anchor in values:
            expected = f"{key:032b}"[:width] + f"{anchor:032b}"[: 32 - width]
            assert moe._route_code(key, anchor, bits) == int(expected, 2)
    # An anchor may change ordering inside one bucket only. Keep exact ties
    # equal for the existing lower-expert-ID tie break.
    top = 0x80000000
    last = top + (1 << (32 - width)) - 1
    code = moe._route_code
    assert code(top, 0xFFFFFFFF, bits) > code(last, 0, bits)
    assert code(top, 0xFFFFFFFF, bits) < code(last + 1, 0, bits)
    assert code(top, 0, bits) == code(last, (1 << width) - 1, bits)


def _key(first):
    # DSA3..87, including block writes, both shifted routing layouts
    # and the suffix which retains auxiliary snapshots.
    nb = first // 12 + 1
    write = int(first % 12 == 0)
    column = {44: 78, 56: 117}.get(first, -1)
    return replace(
        run._dense_experts(),
        dense_first=False,
        nblocks=nb,
        bw=write,
        group_heads=int(not write and nb <= 6),
        snapshot=int(first >= 76),
        join=2,
        inline_top="a" * 64,
        exit_regs=1,
        k2tile=2,
        ar_ahead=1,
        share_off=(layer.extra_peer_end() + 255) // 256 * 256 + 16384,
        lat_pair=2,
        ar_coalesce=1,
        k1_stream=1,
        k1_perm=1,
        ug_scale=1,
        w2_scale=1,
        w2_group=1,
        route_grid=1,
        pack_column=column,
        premix_at=0 if write else 848640,
        mx_input=1,
        mx_gate=1,
        up_front=2,
        write_up_at=848640 + 7 * run.premix.STRIDE if write else 0,
    )


def test_route_mantissa_guard(monkeypatch):
    key = _key(40)
    assert key.route_mantissa == 0
    f = {f.name: f for f in fields(key)}
    assert f["route_mantissa"].kw_only
    monkeypatch.setenv("VLLM_KIMI_SD_RUN_BUILD", "route_mantissa=5")
    with pytest.raises(ValueError, match="route_mantissa"):
        runs.build_overrides(f)
    for bad in (-1, 1, 3, 7, 23, True, 4.0):
        with pytest.raises(ValueError, match="route_mantissa"):
            replace(key, route_mantissa=bad)
    for change in (
        dict(tokens=4),
        dict(qlen=4),
        dict(exit_pre=0.0),
        dict(join=1),
        dict(route_grid=0),
        dict(mx_input=0),
        dict(w2_group=0),
    ):
        with pytest.raises(ValueError):
            replace(key, route_mantissa=5, **change)
    dense = run.dense_grid_key(run._dense_entry())
    assert dense is not None and dense.route_grid
    with pytest.raises(ValueError):
        replace(dense, route_mantissa=5)


class _Metadata(NamedTuple):
    layer_idx: int
    first_layer: int = 0


def _heads():
    owner = runs.Runs("cpu", 3, False, {})
    by = {}
    for first in _FIRST:
        group = [
            layers.WholeLayer(_Metadata(i), _Metadata(0), 8)
            for i in range(first, first + 3)
        ]
        head = runs.KdaRun(owner, group, run.RunBuild(8, 8, 1, 10))
        head.exit_key = _key(first)
        by[first] = head
    return by


@pytest.mark.parametrize(
    "bits,tilt,tag",
    (
        (4, 0, 4),
        (5, 0, 5),
        (6, 0, 6),
        (0, 12, 7),
        (0, 16, 8),
        (0, 32, 2),
        (0, 34, 3),
        (0, 36, 9),
    ),
)
def test_route_mantissa_atomic_install(monkeypatch, bits, tilt, tag):
    by = _heads()
    old = {i: h.exit_key for i, h in by.items()}
    assert len(old) == 22 and len(set(old.values())) < len(old)
    assert all(run.can_route_grid(k) for k in old.values())
    candidates = {
        i: replace(k, route_mantissa=bits, route_tilt=tilt) for i, k in old.items()
    }
    assert all(run._grid_mode(k) == 1 for k in old.values())
    assert all(run._grid_mode(k) == tag for k in candidates.values())
    for i, k in old.items():
        for layout in (run.entry_key, run.exit_build, run.k1s_layout):
            assert layout(k) == layout(candidates[i])
    builds: list[run.RunBuild] = []
    cpu = object()
    votes = []

    def check_unchanged():
        assert all(by[i].exit_key is key for i, key in old.items())

    def vote(ok, group):
        assert group is cpu
        check_unchanged()
        votes.append((ok, len(builds)))
        return ok

    def compile_run(module, key):
        assert module is run
        check_unchanged()
        builds.append(key)

    monkeypatch.setattr(levers, "is_conc1", lambda: True)
    monkeypatch.setattr(peer, "tp_min", lambda value, group: value)
    monkeypatch.setattr(peer, "tp_agree", vote)
    monkeypatch.setenv("K31_ROUTE_TILT", str(tilt))
    monkeypatch.setenv("K31_ROUTE_MANTISSA", str(bits))
    runs._configure_route_mantissa(by, cpu, compile_run)
    assert set(builds) == set(candidates.values())
    assert len(builds) == len(set(builds))
    assert votes == [(True, 0), (True, len(builds))]
    assert {i: h.exit_key for i, h in by.items()} == candidates
    assert all(h.key.route_mantissa == 0 for h in by.values())


@pytest.mark.parametrize(
    "case",
    (
        "unset",
        "off",
        "invalid",
        "other_batch",
        "mixed",
        "missing",
        "no_key",
        "unsupported",
        "local",
        "remote",
    ),
)
def test_route_mantissa_rollback(monkeypatch, case):
    monkeypatch.delenv("K31_ROUTE_TILT", raising=False)
    by = _heads()
    if case == "missing":
        del by[88]
    elif case == "no_key":
        by[88].exit_key = None
    elif case == "unsupported":
        by[88].exit_key = replace(by[88].exit_key, route_grid=0)
    old = {i: h.exit_key for i, h in by.items()}
    built = []
    cpu = object()
    votes = []

    def compile_run(module, key):
        assert module is run and key.route_mantissa == 6
        built.append(key)
        if case == "local" and len(built) == 3:
            raise RuntimeError("late compilation failure")

    def vote(ok, group):
        assert group is cpu
        assert all(by[i].exit_key is key for i, key in old.items())
        votes.append(ok)
        return ok and not (case == "remote" and built)

    monkeypatch.setattr(levers, "is_conc1", lambda: case != "other_batch")
    monkeypatch.setattr(peer, "tp_min", lambda n, group: 4 if case == "mixed" else n)
    monkeypatch.setattr(peer, "tp_agree", vote)
    if case == "unset":
        monkeypatch.delenv("K31_ROUTE_MANTISSA", raising=False)
    else:
        value = {"off": "0", "invalid": "bad"}.get(case, "6")
        monkeypatch.setenv("K31_ROUTE_MANTISSA", value)
    runs._configure_route_mantissa(by, cpu, compile_run)
    assert all(by[i].exit_key is key for i, key in old.items())
    if case in ("missing", "no_key", "unsupported", "local", "remote"):
        assert len(built) >= 3
        assert votes == [True, case == "remote"]
    else:
        assert not built


def test_route_tilt_by_depth():
    for first in _FIRST:
        key = _key(first)
        for mode in (0, 12, 16, 32, 34, 36):
            candidate = replace(key, route_tilt=mode)
            expected = 34 if mode == 36 and first < 24 else mode
            assert run._grid_tilt(candidate) == expected


def test_route_tilt_guard(monkeypatch):
    key = _key(40)
    assert key.route_tilt == 0
    f = {f.name: f for f in fields(key)}
    assert f["route_tilt"].kw_only
    monkeypatch.setenv("VLLM_KIMI_SD_RUN_BUILD", "route_tilt=12")
    with pytest.raises(ValueError, match="route_tilt"):
        runs.build_overrides(f)
    for invalid in (
        1,
        5,
        7,
        8,
        True,
        12.0,
        15,
        17,
        31,
        32.0,
        33,
        34.0,
        35,
        36.0,
        37,
        -1,
    ):
        with pytest.raises(ValueError, match="route_tilt"):
            replace(key, route_tilt=invalid)
    for tilt in (12, 16, 32, 34, 36):
        with pytest.raises(ValueError, match="cannot be combined"):
            replace(key, route_mantissa=4, route_tilt=tilt)
        with pytest.raises(ValueError, match="route_tilt"):
            replace(key, qlen=4, route_tilt=tilt)


@pytest.mark.parametrize(
    "mode,tilt,remote",
    (
        ("4", "12", 0),
        ("0", "8", 0),
        ("0", "16", 12),
        ("0", "32", 12),
        ("0", "34", 12),
        ("0", "36", 34),
        ("0", "12", 4),
        ("0", "12", 0),
    ),
)
def test_route_tilt_veto(monkeypatch, mode, tilt, remote):
    by = _heads()
    initial = {i: h.exit_key for i, h in by.items()}
    monkeypatch.setenv("K31_ROUTE_MANTISSA", mode)
    monkeypatch.setenv("K31_ROUTE_TILT", tilt)
    monkeypatch.setattr(levers, "is_conc1", lambda: True)

    def minimum(value, group):
        if mode == "4" or tilt == "8":
            assert value == 0
        return min(value, remote)

    monkeypatch.setattr(peer, "tp_min", minimum)
    monkeypatch.setattr(peer, "tp_agree", lambda ok, group: ok)

    def unexpected(*a):
        pytest.fail("Unexpected compile on unsupported configuration")

    runs._configure_route_mantissa(by, object(), unexpected)
    assert all(by[i].exit_key is k for i, k in initial.items())

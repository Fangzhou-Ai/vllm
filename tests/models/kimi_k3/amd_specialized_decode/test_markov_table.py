# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU checks for the TP8 Markov bias table and its lifetime."""

from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from vllm.models.kimi_k3.amd.specialized_decode.draft import (
    cache_read,
    runtime,
)
from vllm.models.kimi_k3.amd.specialized_decode.draft import (
    markov_table as mt,
)


def test_level(monkeypatch):
    weight = torch.empty((163840, 512), dtype=torch.bfloat16, device="meta")
    matrix = NS(weight=weight)
    head = NS(markov_w1=matrix, markov_w2=matrix)
    cache = NS(
        values=torch.empty((1, 7, 163840), dtype=torch.bfloat16), row_mapping=None
    )
    spec = NS(
        model=NS(model=NS(markov_head=head)),
        draft_logits=cache,
        max_num_reqs=1,
        num_speculative_steps=7,
    )
    # Check selection without allocating the two replicated matrices.
    monkeypatch.setattr(cache_read, "supports_weight", lambda w, d: w is weight)
    monkeypatch.setenv("K31_MARKOV_CHAIN", "1")
    monkeypatch.setenv("K31_PACK_LAST", "1")
    monkeypatch.setenv("K31_MARKOV_CACHE_READ", "1")
    for fan, table, expected in ((0, 1, 2), (1, 0, 3), (1, 1, 4)):
        monkeypatch.setenv("K31_MARKOV_FAN", str(fan))
        monkeypatch.setenv("K31_MARKOV_TABLE", str(table))
        assert runtime._markov_exchange_level(spec, cache.values.device) == expected
    monkeypatch.setenv("K31_MARKOV_CACHE_READ", "0")
    assert runtime._markov_exchange_level(spec, cache.values.device) == 1


def test_ownership():
    assert mt.TABLE_BYTES == 6710886400
    assert mt.VOCAB % mt.SLAB == mt.VOCAB % mt.AUDIT_ROWS == 0
    assert mt.SLAB * mt.LOCAL * 2 < 2**31 < 2**32 < mt.TABLE_BYTES
    assert cache_read.WORDS < mt.WORDS == 75648 < cache_read.FAN_WORDS
    final, early = set(), set()
    for reader in range(80):
        rank, stripe = divmod(reader, 10)
        base = 120 * rank
        for sender in range(8):
            final.add(sender * 120 + 40 + reader)
        for part in range(4):
            producer = 4 * stripe + part
            assert reader * 4 + part == 40 * rank + producer
            for step in range(6):
                early.add(cache_read.WORDS + 320 * step + 40 * rank + producer)
            final.add(base + producer)
    assert early == set(range(cache_read.WORDS, mt.WORDS))
    assert final == set(range(960))


def test_budget():
    gib = 1 << 30

    def fits(free=80, reserved=204, util=0.9):
        return mt.fits(free * gib, 288 * gib, 194 * gib, reserved * gib, util)

    assert fits()
    assert not fits(free=68)
    assert not fits(free=5, reserved=282)
    assert not fits(util=0.7)
    assert not fits(reserved=12)


def test_metadata():
    w1, w2 = torch.empty(1), torch.empty(1)
    values = torch.empty((mt.VOCAB, mt.LOCAL), device="meta", dtype=torch.bfloat16)
    exchange = (object(),)
    table = mt.Table(values, exchange, 7, w1, w2, (w1.data_ptr(), w2.data_ptr(), 0))
    assert table.checked(w1, w2, exchange, 7) is values
    for args in (
        (w2, w1, exchange, 7),
        (w1, w2, (object(),), 7),
        (w1, w2, exchange, 6),
    ):
        with pytest.raises(RuntimeError):
            table.checked(*args)
    replacement = torch.zeros(1)
    w1.set_(replacement)
    with pytest.raises(RuntimeError):
        table.checked(w1, w2, exchange, 7)


@pytest.mark.parametrize("route", ("ok", "memory", "peer", "oom", "bad"))
def test_collective_commit(monkeypatch, route):
    old = (object(),)
    mono = NS(key_exchange=old, markov_table=None, runner=NS(rank=3))
    head = NS(markov_w1=NS(weight=1), markov_w2=NS(weight=2))
    spec = NS(model=NS(model=NS(markov_head=head)))
    plan = NS(exchange=(object(),))
    agree = Mock(side_effect=[route != "memory", route == "ok"])
    build = Mock(return_value=plan)
    if route == "oom":
        build.side_effect = torch.cuda.OutOfMemoryError()
    if route == "bad":
        build.side_effect = ValueError("wrong bias")
    reason = "budget" if route == "memory" else None
    monkeypatch.setattr(mt, "_decline_reason", lambda *a: reason)
    monkeypatch.setattr(mt, "build", build)
    group = object()
    log = Mock()
    mt.install(spec, mono, group, agree, log)
    if route == "memory":
        assert log.warning.call_args.args[1:] == (3, "budget")
    assert agree.call_count == (1 if route == "memory" else 2)
    if route == "memory":
        build.assert_not_called()
    else:
        build.assert_called_once_with(1, 2, 3, old)
        assert agree.call_args.args == (route in ("ok", "peer"), group)
    assert mono.markov_table is (plan if route == "ok" else None)
    assert mono.key_exchange is (plan.exchange if route == "ok" else old)


@pytest.mark.parametrize(
    "free,reserved,after,tries,success",
    [
        (3, 281, 85, 1, True),
        (3, 281, 4, 1, False),
        (0, 236, 85, 0, False),
        (75, 195, 75, 0, False),
        (8, 271, 81, 0, True),
    ],
)
def test_memory_recheck(monkeypatch, free, reserved, after, tries, success):
    gib = 1 << 30
    mem = torch.accelerator
    trim = Mock()
    info = Mock(side_effect=[(free * gib, 288 * gib), (after * gib, 288 * gib)])
    pool = Mock(side_effect=[reserved * gib, (reserved + free - after) * gib])
    monkeypatch.setattr(mem, "get_memory_info", info)
    monkeypatch.setattr(mem, "memory_allocated", lambda device: 194 * gib)
    monkeypatch.setattr(mem, "memory_reserved", pool)
    monkeypatch.setattr(mem, "empty_cache", trim)
    reason = mt._memory_decline_reason(torch.device("cuda:0"), 0.9)
    assert trim.call_count == tries
    assert info.call_count == pool.call_count == 1 + tries
    if success:
        assert reason is None
    else:
        assert reason and "allocated=" in reason and "reserved=" in reason

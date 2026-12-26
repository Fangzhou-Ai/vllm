# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host-only tests for the optional DSpark projected embedding table."""

from types import SimpleNamespace as NS
from unittest.mock import Mock

import torch

from vllm.models.kimi_k3.amd.specialized_decode.draft import lookup


def _case():
    dev = NS(type="cuda")

    def value(*shape):
        return NS(
            shape=shape,
            dtype=torch.bfloat16,
            device=dev,
            data_ptr=lambda: 128,
            is_contiguous=lambda: True,
        )

    table = value(163840, 7168)
    fn = object()
    emb = NS(
        _sd_lookup=fn,
        forward=fn,
        _sd_full_weight=table,
        _forward_pre_hooks={},
        _forward_hooks={},
    )
    w = dict(in_w=value(7168), w_qn=value(64), w_kn=value(64))
    stack = NS(
        key=NS(tokens=7, inter=1792, kv_fp8=True),
        embed_fn=object(),
        tagged_qkv=True,
        advance=True,
        workspace=NS(device=dev),
        qkv=[value(1024, 7168) for _ in range(5)],
        tables={},
        captured_hosts=[],
        first_lookup=None,
    )
    spec = NS(num_speculative_steps=7, num_query_per_req=7, max_num_reqs=1)
    return spec, NS(stack=stack, m=NS(embed_tokens=emb), table=table, weights=[w])


def test_lookup_panel_coverage():
    ids = lookup._panels("cpu")
    assert ids.dtype == torch.int32 and ids.is_contiguous()
    ids = ids.tolist()
    assert len(ids) == lookup.PANELS * 7 == 23406 * 7
    assert ids == [*range(163840), 0, 1]
    assert all(len(set(ids[k : k + 7])) == 7 for k in range(0, len(ids), 7))
    assert lookup.SHAPE == (163840, 16, 64)


def test_lookup_reducer_ownership():
    # Every valid pair plus both clamped residual reads belong to the CTA
    # that copied it. No dependent CTA can race the register copy.
    writers = {}
    readers = {}
    for reducer in range(32):
        for tid in range(196):
            row, vec = divmod(tid, 28)
            offset = row * 3584 + reducer * 112 + vec * 4
            for j in range(4):
                assert offset + j not in writers
                writers[offset + j] = reducer
        for tid in range(512):
            item = 2 * tid
            task, row, pair = item // 64, item // 8 % 8, item % 8
            idx = min(row, 6) * 3584 + reducer * 112 + min(task, 13) * 8 + pair
            for j in range(2):
                assert writers[idx + j] == reducer
                if task < 14 and row < 7:
                    assert idx + j not in readers
                    readers[idx + j] = reducer
    assert writers == readers and len(readers) == 7 * 3584
    assert 64 * 448 == 256 * 7 * 16
    assert 32 * 7 == 224


def test_lookup_gate():
    spec, mono = _case()
    assert lookup.eligible(spec, mono)
    st, emb = mono.stack, mono.m.embed_tokens
    for obj, attr, value in (
        (spec, "num_speculative_steps", 6),
        (spec, "num_query_per_req", 8),
        (spec, "max_num_reqs", 2),
        (st, "tagged_qkv", False),
        (st, "advance", False),
        (st, "embed_fn", None),
        (st.key, "kv_fp8", False),
        (st.key, "tokens", 8),
        (st, "tables", {"active": True}),
        (st, "captured_hosts", [1]),
        (st, "first_lookup", object()),
        (mono, "table", None),
        (emb, "_sd_full_weight", object()),
        (emb, "_sd_lookup", object()),
        (emb, "_forward_hooks", {0: object()}),
        (mono.table, "shape", (163839, 7168)),
        (mono.table, "device", NS(type="cpu")),
        (st.qkv[0], "is_contiguous", lambda: False),
        (mono.weights[0]["w_kn"], "dtype", object()),
        (mono.weights[0]["in_w"], "data_ptr", lambda: 4),
    ):
        old = getattr(obj, attr)
        setattr(obj, attr, value)
        assert not lookup.eligible(spec, mono), attr
        setattr(obj, attr, old)
    mono.m.has_separate_mask_embedding = True
    assert not lookup.eligible(spec, mono)
    mono.m.has_separate_mask_embedding = False
    spec.vllm_config = NS(lora_config=object())
    assert not lookup.eligible(spec, mono)


def test_lookup_source_identity():
    _, m = _case()
    w = m.weights[0]
    table, norm, packed = m.table, w["in_w"], m.stack.qkv[0]
    bank = lookup.Lookup(object(), object(), table, norm, w["w_qn"], w["w_kn"], packed)
    assert bank.matches(table, norm, w, packed)
    assert not bank.matches(object(), norm, w, packed)
    assert not bank.matches(table, object(), w, packed)
    assert not bank.matches(table, norm, dict(w, w_qn=object()), packed)
    assert not bank.matches(table, norm, dict(w, w_kn=object()), packed)
    assert not bank.matches(table, norm, w, object())


def test_lookup_all_rank_fallback(monkeypatch):
    spec, mono = _case()
    original = mono.stack.embed_fn
    build = Mock()
    monkeypatch.setattr(lookup, "build", build)

    def attempt(reject=0):
        votes = []

        def agree(value, group):
            votes.append(value)
            return value and len(votes) != reject

        lookup.install(spec, mono, object(), agree, Mock())
        assert mono.stack.embed_fn is original
        return votes

    monkeypatch.delenv("K31_DRAFT_LOOKUP", raising=False)
    assert attempt() == [False]
    monkeypatch.setenv("K31_DRAFT_LOOKUP", "1")
    assert attempt(1) == [True]
    mono.table = None
    assert attempt() == [True, False]
    build.assert_not_called()
    mono.table = mono.m.embed_tokens._sd_full_weight
    build.side_effect = RuntimeError("primer timeout")
    assert attempt() == [True, False]
    build.side_effect = None
    assert attempt(2) == [True, True]
    assert mono.stack.first_lookup is None
    assert attempt() == [True, True]
    assert mono.stack.first_lookup is build.return_value

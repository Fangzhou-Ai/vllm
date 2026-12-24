# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The shared context stream must follow the same replay back to main."""

from contextlib import contextmanager
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import torch


def test_shared_context_order(monkeypatch):
    from vllm.v1.worker.gpu.spec_decode.dflash import speculator

    from vllm.models.kimi_k3.amd.specialized_decode.levers import sidectx

    events = []
    main = object()
    prep = Mock()
    current = main

    @contextmanager
    def stream(s):
        nonlocal current
        previous, current = current, s
        try:
            yield
        finally:
            current = previous

    def record(name):
        return lambda *a, **k: events.append((name, current))

    side = Mock(stream=object(), ctx_pos=torch.zeros(8), ctx_slots=torch.zeros(1, 8))
    side.done.record.side_effect = record("done")
    src = torch.zeros(8, 1)
    spec = Mock(
        _sd_side=side,
        num_speculative_steps=7,
        num_query_per_req=7,
        max_num_reqs=1,
        dp_size=1,
        draft_kv_cache_group_ids=[0],
        block_tables=Mock(input_block_tables=[None], block_sizes=[1280]),
        attn_groups={0: []},
        _aux_staging=src.clone(),
        hidden_states=src.clone(),
        _layer_group_idx=None,
        _num_rejected=None,
    )
    spec._num_graph_context_tokens.return_value = 8
    spec.model.precompute_and_store_context_kv.side_effect = record("store")
    batch = NS(num_tokens=8, num_reqs=1, num_scheduled_tokens=[8])
    state = NS(
        input_batch=batch, aux_hidden_states=[src], num_spec_tokens_to_schedule=7
    )
    p = NS(
        stream=prep, kept=state, forward=main, active=False, rejoin=True, on_main=True
    )
    r = Mock(_sd_prep=p, speculator=spec, execute_model_state=state)

    monkeypatch.setattr(torch.cuda, "current_stream", lambda: current)
    monkeypatch.setattr(torch.cuda, "stream", stream)
    monkeypatch.setattr(sidectx, "_fc", lambda s, x: x)
    monkeypatch.setattr(speculator, "prepare_dflash_inputs", record("inputs"))
    monkeypatch.setenv("K31_SHARED_PREP_STREAM", "1")
    sidectx.launch(r)
    prep.wait_stream.assert_called_once_with(main)
    side.done.record.assert_called_once_with(prep)
    assert events == [("inputs", prep), ("store", prep), ("done", prep)]
    assert current is main and side.ready
    for obj, key, value in [
        (r, "_sd_prep", None),
        (p, "rejoin", False),
        (p, "active", True),
        (p, "on_main", False),
        (p, "kept", object()),
        (p, "stream", main),
        (p, "forward", object()),
        (state, "num_spec_tokens_to_schedule", 0),
        (spec, "dp_size", 2),
        (spec, "max_num_reqs", 2),
    ]:
        with patch.object(obj, key, value):
            assert sidectx._context_stream(r, side, main) is side.stream
    monkeypatch.delenv("K31_SHARED_PREP_STREAM")
    assert sidectx._context_stream(r, side, main) is side.stream

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Stream ordering in the one-request DSpark side-prep lever."""

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch


@pytest.mark.parametrize(
    "mode",
    ["enabled", "disabled", "other_graph", "no_combine", "raises", "not_pure"],
)
def test_draft_rejoin(monkeypatch, mode):
    from vllm.models.kimi_k3.amd.specialized_decode.levers import sideprep as sp

    calls = []

    class Stream:
        def __init__(self, name):
            self.name = name

        def wait_stream(self, other):
            calls.append((self.name, "wait", other.name))

        def wait_event(self, event):
            calls.append((self.name, "wait", event.name))

    class Event:
        def __init__(self, name):
            self.name = name

        def record(self, stream):
            calls.append((stream.name, "record", self.name))

    main = Stream("main")
    side = Stream("side")
    current = main

    def set_stream(stream):
        nonlocal current
        current = stream

    @contextmanager
    def stream_context(stream):
        previous = current
        set_stream(stream)
        try:
            yield
        finally:
            set_stream(previous)

    monkeypatch.setattr(torch.cuda, "stream", stream_context)
    monkeypatch.setattr(torch.cuda, "set_stream", set_stream)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: current)
    monkeypatch.setattr(sp, "lever_on", lambda lever: True)
    monkeypatch.setattr(sp, "_PROBE", False)
    monkeypatch.setattr(sp, "_RUNNER", None)
    p = SimpleNamespace(
        have_ready=True,
        ready_reqs=("one",),
        stream=side,
        ready=Event("ready"),
        done=Event("done"),
        rejoin=mode != "disabled",
        active=False,
    )
    runner = SimpleNamespace(
        _sd_prep=p,
        speculator=SimpleNamespace(num_speculative_steps=7),
        cudagraph_manager=object(),
    )
    schedule = SimpleNamespace(
        scheduled_new_reqs=[],
        scheduled_cached_reqs=None,
        finished_req_ids=set(),
        preempted_req_ids=set(),
        scheduled_encoder_inputs=[],
        kv_connector_metadata=None,
        total_num_scheduled_tokens=8,
        num_scheduled_tokens={"other" if mode == "not_pure" else "one": 8},
        scheduled_spec_decode_tokens={"one": [0] * 7},
    )

    def combine():
        calls.append((current.name, "combine"))

    def run(self, desc):
        calls.append((current.name, "replay"))
        if mode == "raises":
            raise RuntimeError("test replay")
        return 19

    replay = sp._wrap_run_fullgraph(run)

    def execute(self, so):
        calls.append((current.name, "prepare"))
        if p.active and mode != "no_combine":
            p.pending = combine
        graph = object() if mode == "other_graph" else self.cudagraph_manager
        result = replay(graph, None)
        calls.append((current.name, "post"))
        return result

    invoke = sp._wrap_execute_model(execute)
    if mode == "raises":
        with pytest.raises(RuntimeError, match="test replay"):
            invoke(runner, schedule)
    else:
        assert invoke(runner, schedule) == 19
    assert current is main and not p.active
    if mode == "not_pure":
        assert calls == [("main", "prepare"), ("main", "replay"), ("main", "post")]
        return
    if mode == "disabled":
        assert calls.pop(0) == ("main", "record", "done")
    assert calls[:2] == [("side", "wait", "ready"), ("side", "prepare")]
    calls = calls[2:]
    if mode in ("enabled", "raises"):
        expected = [
            ("main", "wait", "side"),
            ("main", "combine"),
            ("main", "replay"),
        ]
        if mode != "raises":
            expected.append(("main", "post"))
        assert calls == expected
    else:
        if mode != "disabled":
            assert calls.pop(0) == ("main", "record", "done")
        assert calls.pop(0) == ("side", "wait", "done")
        if mode != "no_combine":
            assert calls.pop(0) == ("side", "combine")
        assert calls == [
            ("side", "replay"),
            ("side", "post"),
            ("main", "wait", "side"),
        ]


@pytest.mark.parametrize(
    "case",
    [
        "normal",
        "high",
        "disabled",
        "no_rejoin",
        "no_share",
        "batch",
        "dp",
        "width",
        "steps",
        "unavailable",
    ],
)
def test_prep_priority(monkeypatch, case):
    from vllm.models.kimi_k3.amd.specialized_decode.levers import sideprep as sp

    spec = SimpleNamespace(
        max_num_reqs=2 if case == "batch" else 1,
        dp_size=2 if case == "dp" else 1,
        num_query_per_req=6 if case == "width" else 7,
        num_speculative_steps=6 if case == "steps" else 7,
    )
    runner = SimpleNamespace(device=object(), speculator=spec)
    for name, off in [
        ("K31_PREP_PRIORITY", "disabled"),
        ("K31_DRAFT_REJOIN", "no_rejoin"),
        ("K31_SHARED_PREP_STREAM", "no_share"),
    ]:
        monkeypatch.setenv(name, "0" if case == off else "1")

    calls = []

    def current_stream(device):
        assert device is runner.device
        calls.append("main")
        return SimpleNamespace(priority=-1 if case == "high" else 0)

    def allocate(device, priority=None):
        assert device is runner.device
        calls.append(priority)
        if case == "unavailable" and priority == -1:
            raise RuntimeError("unsupported priority")
        return SimpleNamespace(priority=priority or 0)

    monkeypatch.setattr(torch.cuda, "current_stream", current_stream)
    monkeypatch.setattr(torch.cuda, "Stream", allocate)
    stream = sp._prep_stream(runner)
    assert stream.priority == (-1 if case == "normal" else 0)
    assert calls == {
        "normal": ["main", -1],
        "high": ["main", 0],
        "unavailable": ["main", -1, None],
    }.get(case, [None])


@pytest.mark.parametrize(
    "case",
    [
        "normal",
        "high",
        "disabled",
        "no_prep_priority",
        "no_share",
        "no_rejoin",
        "no_context",
        "no_side",
        "sharded",
        "adaptive",
        "target_dp",
        "old_device",
        "context_alias",
        "non_hip",
        "tp",
        "pp",
        "dcp",
        "batch",
        "draft_batch",
        "dp",
        "width",
        "steps",
        "no_spec",
        "not_dspark",
        "capturing",
        "other_main",
        "prep_fallback",
        "old_priority",
        "unavailable",
        "clamped",
        "alias",
    ],
)
def test_output_priority(monkeypatch, case):
    from vllm.models.kimi_k3.amd.specialized_decode.levers import sideprep as sp

    calls = []
    main_priority = -1 if case == "high" else 0
    desired = -1 if main_priority == 0 else 0

    class Stream:
        def __init__(self, priority):
            self.priority = priority
            self.device = "gpu"

        def wait_stream(self, other):
            assert runner.output_copy_stream is old
            calls.append((self, other))

    main = Stream(main_priority)
    old = Stream(desired if case == "old_priority" else main_priority)
    side = Stream(main_priority if case == "prep_fallback" else desired)
    prep = SimpleNamespace(rejoin=case != "no_rejoin", stream=side)
    out = Stream(main_priority if case == "clamped" else desired)
    if case == "old_device":
        old.device = "other"
    context = SimpleNamespace(stream=out if case == "context_alias" else Stream(0))
    runner = SimpleNamespace(
        device=object(),
        output_copy_stream=old,
        batch_sharder=object() if case == "sharded" else None,
        adaptive_verification=object() if case == "adaptive" else None,
        parallel_config=SimpleNamespace(
            data_parallel_size=2 if case == "target_dp" else 1,
            tensor_parallel_size=4 if case == "tp" else 8,
            pipeline_parallel_size=2 if case == "pp" else 1,
        ),
        dcp_size=2 if case == "dcp" else 1,
        max_num_reqs=2 if case == "batch" else 1,
        speculator=SimpleNamespace(
            _sd_side=None if case == "no_side" else context,
            max_num_reqs=2 if case == "draft_batch" else 1,
            dp_size=2 if case == "dp" else 1,
            num_query_per_req=6 if case == "width" else 7,
            num_speculative_steps=6 if case == "steps" else 7,
        ),
        speculative_config=(
            None
            if case == "no_spec"
            else SimpleNamespace(use_dspark=lambda: case != "not_dspark")
        ),
    )
    if case == "other_main":
        runner.main_stream = Stream(main_priority)

    def allocate(device, priority):
        assert device is runner.device
        calls.append(priority)
        if case == "unavailable":
            raise RuntimeError("priority unavailable")
        return side if case == "alias" else out

    cuda = SimpleNamespace(
        current_stream=lambda device: main,
        Stream=allocate,
        is_current_stream_capturing=lambda: case == "capturing",
    )
    version = SimpleNamespace(hip=None if case == "non_hip" else "rocm")
    monkeypatch.setattr(sp, "torch", SimpleNamespace(cuda=cuda, version=version))
    monkeypatch.setattr(sp, "lever_on", lambda lever: case != "no_context")
    for key, off in [
        ("K31_OUTPUT_COPY_PRIORITY", "disabled"),
        ("K31_PREP_PRIORITY", "no_prep_priority"),
        ("K31_SHARED_PREP_STREAM", "no_share"),
    ]:
        monkeypatch.setenv(key, "0" if case == off else "1")
    sp._output_priority(runner, prep)
    if case in ("normal", "high"):
        assert runner.output_copy_stream is out
        assert calls == [desired, (out, old)]
        assert prep.stream is side
    else:
        assert runner.output_copy_stream is old
        assert calls == (
            [desired]
            if case in ("unavailable", "clamped", "alias", "context_alias")
            else []
        )

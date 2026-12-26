# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host-only ownership and eligibility checks, no accelerator calls."""

import gc
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

from vllm.models.kimi_k3.amd.specialized_decode.levers import mapped_output as mo


class _Output(NS):
    pass


@pytest.fixture
def case(monkeypatch):
    stream = NS(device="gpu")
    cuda = NS(
        Event=Mock(side_effect=Mock),
        current_stream=lambda: stream,
        is_current_stream_capturing=lambda: False,
    )
    monkeypatch.setattr(mo, "torch", NS(cuda=cuda, int32="i32", int64="i64"))
    monkeypatch.setattr(mo, "_banks", {})
    monkeypatch.setattr(mo, "_installed", True)
    hip = Mock()
    hip.hipHostFree.return_value = 0
    slot = mo._Slot(("ids", "count"), ("host ids", "host count"))
    bank = mo._Bank([slot], hip, 1)
    runner = NS(main_stream=stream, parallel_config=NS(tensor_parallel_size=8))
    monkeypatch.setattr(mo, "_allocate", lambda _: bank)
    return runner, bank, cuda


def _new(runner):
    a = NS(dtype="i64", shape=(1, 8), device="gpu", is_contiguous=lambda: True)
    n = NS(dtype="i32", shape=(1,), device="gpu", is_contiguous=lambda: True)
    r = NS(_sd_query_batch=object())
    o = _Output()
    o.num_sampled_tokens = n
    o.sampler_output = NS(
        sampled_token_ids=a,
        num_sampled=n,
        num_rejected=r,
        logprobs_tensors=None,
        num_nans=None,
        sampling_mask_tensors=None,
    )
    o.model_runner_output = NS(
        prompt_logprobs_dict={}, prompt_token_id_logprobs_dict={}
    )
    o._deferred_streams = (runner.main_stream, object())
    o.pending_aux_output = None
    o.copy_event = Mock()
    o.copy_event.query.return_value = False
    mo._link(lambda x: None)(o)
    return o, (runner, (138, 65), a, n, r)


def _submit(runner):
    o, args = _new(runner)
    owner, row = mo.reserve(*args)
    assert owner is o
    assert mo.reserve(*args) is None
    o._sd_host_row = row
    return o


def test_guarded_warmup(case):
    runner, bank, cuda = case
    kernel = Mock()
    for shape in ((73, 65), (30, 22), (138, 0)):
        mo.warmup(runner, shape, kernel, (), {})
    runner.parallel_config.tensor_parallel_size = 4
    mo.warmup(runner, (138, 65), kernel, (), {})
    runner.parallel_config.tensor_parallel_size = 8
    cuda.is_current_stream_capturing = lambda: True
    mo.warmup(runner, (138, 65), kernel, (), {})
    assert not hasattr(runner, "_sd_host_output")
    kernel.warmup.assert_not_called()
    cuda.is_current_stream_capturing = lambda: False
    mo.warmup(runner, (138, 65), kernel, (17,), {})
    kernel.warmup.assert_called_once_with("ids", "count", 17, grid=(1, 138, 17))
    assert runner._sd_host_output == (bank, (138, 65))


def test_unavailable(case, monkeypatch):
    runner, bank, _ = case
    kernel = Mock()
    kernel.warmup.side_effect = RuntimeError
    mo.warmup(runner, (138, 65), kernel, (), {})
    bank.hip.hipHostFree.assert_called_once_with(1)
    monkeypatch.setattr(mo, "_allocate", Mock(side_effect=OSError))
    mo.warmup(runner, (138, 65), kernel, (), {})
    assert not mo._banks and not hasattr(runner, "_sd_host_output")


def test_ownership(case):
    runner, bank, cuda = case
    mo.warmup(runner, (138, 65), Mock(), (), {})
    stock = Mock()
    client = _submit(runner)
    deliver = mo._deliver(stock)
    deliver(client)
    event = client.copy_event
    event.record.assert_called_once_with(runner.main_stream)
    prep = client.sampler_output.num_rejected._draft_output_recorded
    assert prep is not event
    prep.record.assert_called_once_with(runner.main_stream)
    cuda.Event.assert_called_once_with()
    assert (client.sampled_token_ids, client.num_sampled_tokens_np) == bank.slots[
        0
    ].host
    assert client._deferred_streams is None
    stock.assert_not_called()
    event.query.return_value = True
    other, args = _new(runner)
    assert mo.reserve(*args) is None
    event.query.assert_not_called()
    event.query.return_value = False
    del client
    gc.collect()
    current, args = _new(runner)
    assert mo.reserve(*args) is None
    event.query.assert_called_once()
    event.query.return_value = True
    again = _submit(runner)
    deliver(again)
    assert bank.slots[0].event is again.copy_event is not event
    second = again.sampler_output.num_rejected._draft_output_recorded
    assert second is not prep and second is not again.copy_event
    assert cuda.Event.call_count == 2
    assert other._deferred_streams is not None and current._deferred_streams is not None


def test_prep_before_output(case):
    runner, bank, cuda = case
    mo.warmup(runner, (138, 65), Mock(), (), {})
    client = _submit(runner)
    prep = Mock()
    calls = []
    cuda.Event.side_effect = lambda: prep
    prep.record.side_effect = lambda stream: calls.append(("prep", stream))
    client.copy_event.record.side_effect = lambda stream: calls.append(("out", stream))
    mo._deliver(Mock())(client)
    assert calls == [("prep", runner.main_stream), ("out", runner.main_stream)]
    assert bank.slots[0].event is client.copy_event
    assert client.sampler_output.num_rejected._draft_output_recorded is prep


def test_failed_prep_event_keeps_lease(case):
    runner, bank, cuda = case
    mo.warmup(runner, (138, 65), Mock(), (), {})
    client = _submit(runner)
    prep = Mock()
    prep.record.side_effect = RuntimeError
    cuda.Event.side_effect = lambda: prep
    with pytest.raises(RuntimeError):
        mo._deliver(Mock())(client)
    client.copy_event.record.assert_not_called()
    assert not hasattr(client.sampler_output.num_rejected, "_draft_output_recorded")
    del client
    gc.collect()
    assert not bank.slots[0].available()


@pytest.mark.parametrize("kind", ["lost", "decline", "interrupt", "record"])
def test_quarantine(case, kind):
    runner, bank, cuda = case
    mo.warmup(runner, (138, 65), Mock(), (), {})
    client = _submit(runner)
    stock = []
    deliver = mo._deliver(lambda o: stock.append(True))
    if kind == "decline":
        cuda.current_stream = lambda: object()
        deliver(client)
        assert stock == [True]
    if kind == "interrupt":
        client.copy_event = Mock()
        deliver(client)
        assert stock == [True]
    if kind == "record":
        client.copy_event.record.side_effect = RuntimeError
        with pytest.raises(RuntimeError):
            deliver(client)
        client.copy_event.record.side_effect = None
    del client
    gc.collect()
    slot = bank.slots[0]
    assert slot.event is None and not slot.available()


def test_shutdown(case):
    runner, bank, _ = case
    mo.warmup(runner, (138, 65), Mock(), (), {})
    live = _submit(runner)
    mo._deliver(lambda _: None)(live)

    def shutdown(obj):
        assert bank.stopped and not bank.retired

    mo._shutdown(shutdown)(runner)
    bank.hip.hipHostFree.assert_not_called()
    assert not hasattr(runner, "_sd_host_output") and bank.retired
    assert not bank.release()
    del live
    gc.collect()
    assert bank.release()
    bank.hip.hipHostFree.assert_called_once_with(1)
    assert not bank.release()


def test_failed_shutdown(case):
    runner, bank, _ = case
    mo.warmup(runner, (138, 65), Mock(), (), {})
    with pytest.raises(RuntimeError):
        mo._shutdown(Mock(side_effect=RuntimeError))(runner)
    assert bank.stopped and not bank.release()
    assert bank.reserve(None) is None
    bank.hip.hipHostFree.assert_not_called()


def test_eligibility(case):
    runner, _, cuda = case
    mo.warmup(runner, (138, 65), Mock(), (), {})
    o, args = _new(runner)
    assert mo.reserve(runner, (100, 65), *args[2:]) is None
    check = mo._eligible
    base = (*args[2:], runner.main_stream)
    assert check(o, *base)
    for obj, attr, value in (
        (o, "pending_aux_output", object()),
        (o, "_deferred_streams", None),
        (o.model_runner_output, "prompt_token_id_logprobs_dict", {"x": 1}),
        (o.model_runner_output, "prompt_logprobs_dict", {"x": 1}),
        (o.sampler_output, "logprobs_tensors", object()),
        (o.sampler_output, "num_nans", object()),
        (o.sampler_output, "sampling_mask_tensors", object()),
        (o.sampler_output, "num_rejected", object()),
        (args[2], "shape", (1, 7)),
        (args[2], "dtype", "i32"),
        (args[3], "shape", (2,)),
        (args[3], "dtype", "i64"),
        (args[2], "device", "cpu"),
        (args[2], "is_contiguous", lambda: False),
        (cuda, "is_current_stream_capturing", lambda: True),
    ):
        old = getattr(obj, attr)
        setattr(obj, attr, value)
        assert not check(o, *base)
        setattr(obj, attr, old)

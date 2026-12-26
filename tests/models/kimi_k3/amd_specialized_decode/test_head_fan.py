# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU checks for the target-only TP8 vocabulary push."""

from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from vllm.models.kimi_k3.amd.specialized_decode.levers import target_head
from vllm.models.kimi_k3.amd.specialized_decode.levers.mx_head import (
    HEAD_BYTES,
    Head,
    _stamp,
)
from vllm.models.kimi_k3.amd.specialized_decode.runtime import head_fan as fan


def test_wave_coverage_and_rearm():
    assert fan.TP == fan.ROWS == 8
    assert fan.P == 256 and fan.TILE == 40
    assert fan.DONE * 4 % 256 == 0 and fan.DONE + fan.TP * fan.P <= fan.DATA
    assert fan.DATA + fan.ROWS * fan.TP * (fan.N // 2) == fan.WORDS
    # One wave emits its tile to exactly one peer. Four adjacent words
    # cannot cross a token stripe. The fifth may land in another token.
    seen: list[int] = []
    for lane in range(64):
        start = 4 * lane
        assert start // fan.TILE == (start + 3) // fan.TILE
        seen.extend(range(start, start + 4))
        seen.append(256 + lane)
    assert sorted(seen) == list(range(fan.TILE * fan.ROWS))
    cursor = fan.DATA
    for t in range(fan.ROWS):
        for r in range(fan.TP):
            for block in range(fan.P):
                assert cursor == (
                    fan.DATA + (t * fan.TP + r) * (fan.N // 2) + block * fan.TILE
                )
                cursor += fan.TILE
    assert cursor == fan.WORDS
    # Every source has four collectors of 64 generation words. Older
    # values must fail even for tag 0 after a successful last generation.
    assert [b * 64 + lane for b in range(4) for lane in range(64)] == list(range(fan.P))
    for previous in (0, fan.MASK - 1, fan.MASK):
        expected = (previous + 1) & fan.MASK
        arrived = [previous] * fan.P
        for block in reversed(range(fan.P)):
            assert not all(x == expected for x in arrived)
            arrived[block] = expected
        assert all(x == expected for x in arrived)


def _fixture(monkeypatch):
    monkeypatch.setenv("K31_HEAD_FAN", "1")
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    compile_fan = Mock()
    monkeypatch.setattr(fan, "_warm", compile_fan)
    rank = 5
    offset = 8192
    total = offset + 4 * fan.WORDS
    buf = torch.empty(total + 255, dtype=torch.uint8)
    data = buf.narrow(0, -buf.data_ptr() % 256, total)
    addresses = torch.arange(fan.TP, dtype=torch.int64) * (4 << 20)
    addresses += data.data_ptr() - rank * (4 << 20)
    runner = NS(
        world=8,
        rank=rank,
        dcp=1,
        head_offset=offset,
        head_peers=addresses + offset,
        epoch=torch.empty(1),
        peers=NS(local=data.data_ptr(), bytes=data, addresses=addresses, rank=rank),
    )
    w = torch.empty((fan.N, fan.K), dtype=torch.bfloat16)
    bank = torch.empty(HEAD_BYTES, dtype=torch.uint8)
    lm = NS(
        tp_rank=rank,
        tp_size=fan.TP,
        num_embeddings_padded=fan.TP * fan.N,
        org_vocab_size=fan.TP * fan.N,
        weight=w,
        shard_indices=NS(
            org_vocab_start_index=rank * fan.N, org_vocab_end_index=(rank + 1) * fan.N
        ),
    )
    mx = Head(w, bank, _stamp(w), _stamp(bank), rank)
    linear = NS(lm_head=lm, _k31_mx_head=mx, specialized_decode=NS(runner=runner))
    return linear, NS(rank_in_group=rank, cpu_group=None), runner, compile_fan


@pytest.mark.parametrize(
    "case",
    [
        "off",
        "absent",
        "offset",
        "truncated",
        "shape",
        "moved",
        "rank",
        "dcp",
        "bank",
        "lm",
        "capture",
        "build",
        "peer",
        "active",
        "alias",
        "misaligned",
        "wrong_self",
        "wrong_owner",
        "null",
        "table",
    ],
)
def test_tp_vote(monkeypatch, case):
    linear, tp, runner, build = _fixture(monkeypatch)
    mx = linear._k31_mx_head
    if case == "off":
        monkeypatch.delenv("K31_HEAD_FAN")
    elif case == "absent":
        del linear._k31_mx_head
    elif case == "offset":
        monkeypatch.setattr(fan, "tp_min", lambda offset, group: offset - 256)
    elif case == "truncated":
        runner.peers.bytes = runner.peers.bytes[:-4]
    elif case == "shape":
        runner.peers.addresses = runner.peers.addresses[:7]
    elif case == "alias":
        runner.peers.addresses[3] = runner.peers.addresses[0] + 256
    elif case == "misaligned":
        runner.peers.addresses[0] += 4
    elif case == "wrong_self":
        runner.peers.addresses[runner.rank] += 256
    elif case == "wrong_owner":
        runner.peers.rank += 1
    elif case == "null":
        runner.peers.addresses[2] = 0
    elif case == "table":
        runner.head_peers[-1] += 256
    elif case == "moved":
        runner.peers.local += 256
    elif case == "rank":
        tp.rank_in_group = 4
    elif case == "dcp":
        runner.dcp = 8
    elif case == "bank":
        mx.bank[0] = 0
    elif case == "lm":
        linear.lm_head.shard_indices.org_vocab_start_index += 1
    elif case == "capture":
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    elif case == "build":
        build.side_effect = RuntimeError("compiler failure")
    elif case == "peer":
        monkeypatch.setattr(fan, "tp_agree", Mock(side_effect=[True, False]))
    if case in ("null", "alias", "misaligned", "wrong_self"):
        runner.head_peers = runner.peers.addresses + runner.head_offset
    ready = fan.setup(linear, tp)
    assert build.called == (case in ("build", "peer", "active"))
    if case != "absent":
        assert linear._k31_mx_head is mx
    if case != "active":
        assert ready is None
        return
    assert ready is not None and ready.mx is mx
    assert ready.peer is runner.peers and ready.addresses is runner.head_peers
    assert torch.equal(ready.addresses, runner.peers.addresses + runner.head_offset)
    assert ready.local == runner.peers.local + runner.head_offset
    assert ready.logits.data_ptr() == ready.local + 4 * fan.DATA
    assert ready.logits.is_contiguous() and ready.logits.dtype == torch.bfloat16
    assert ready.logits.shape == (fan.ROWS, fan.TP * fan.N)


def test_graph_hook(monkeypatch):
    linear, tp, _, _ = _fixture(monkeypatch)
    ready = fan.setup(linear, tp)
    assert ready is not None
    model = torch.nn.Identity()
    hidden = torch.empty(8, fan.K, dtype=torch.bfloat16)
    desc = object()
    manager = NS(hidden_states=hidden, graphs={desc: object()})
    linear._project_target_logits = Mock(return_value=ready.logits)
    with target_head._append(manager, model, linear, desc, ready):
        model((hidden, []))
        linear._project_target_logits.assert_called_once_with(hidden, mx_head=ready.mx)
        linear._project_target_logits.reset_mock()
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
        model((hidden, []))
    assert manager._sd_target_head.logits is ready.logits
    assert manager._sd_target_head.fan is ready
    model((hidden, []))
    linear._project_target_logits.assert_called_once_with(
        hidden, mx_head=ready.mx, fan=ready
    )


def test_prebind_has_no_peer_dependencies(monkeypatch):
    with monkeypatch.context() as scoped:
        linear, _, runner, _ = _fixture(scoped)
    # Exercise the dry run with ordinary local tensors only.
    mx = linear._k31_mx_head
    stream = Mock()
    monkeypatch.setattr(torch.cuda, "current_stream", lambda dev: stream)
    launch = Mock()
    monkeypatch.setattr(fan, "_launch", launch)
    original = torch.ones
    allocated = []

    def ones(*args, **kwargs):
        allocated.append(original(*args, **kwargs))
        return allocated[-1]

    monkeypatch.setattr(torch, "ones", ones)
    hidden = linear.lm_head.weight[:8]
    fan._warm(mx, hidden)
    launch.assert_called_once()
    dummy, local = launch.call_args.args[2:]
    (flags,) = allocated
    assert flags.numel() == fan.DONE + fan.TP * fan.P and (flags == 1).all()
    assert flags.data_ptr() == local != runner.peers.local
    assert dummy.numel() == fan.TP
    assert torch.all(dummy.diff() == fan.WORDS * 4)
    assert all(abs(addr - local) >= flags.numel() * 4 for addr in dummy.tolist())
    stream.synchronize.assert_called_once()

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Verify the local DSpark context panel independently of kernel execution."""

from types import SimpleNamespace

import pytest
import torch

from vllm.models.kimi_k3.amd.specialized_decode.levers.mx_context import (
    ContextBank,
    K,
    N,
    _pack,
    _stamp,
    prepare,
)


def test_mx_context_layout():
    weight = torch.zeros((N, K), dtype=torch.bfloat16)
    rows = [0, 15, 16, 759, 895]
    weight[rows] = torch.randn((len(rows), K)).bfloat16()
    bank = _pack(weight)
    assert bank.numel() == N * K + 7 * N * 256
    payload = bank[: N * K].view(5, 7, 56, 8, 2, 4, 16, 16)
    code = bank[N * K :].view(2, 7, 56, 8, 4, 16, 4)
    assert (code[1, ..., 1:] == 127).all()
    assert (payload[:, :, 0, :, :, :, 1] == 0).all()
    for row in rows:
        r, lane = divmod(row, 16)
        src = weight[row].float().view(7, 5, 8, 4, 32)
        exp = (src.abs().amax(-1) / 448).log2().ceil().clamp(-126, 126)
        values = (src / exp.exp2()[..., None]).to(torch.float8_e4m3fn)
        got = payload[:, :, r, :, :, :, lane].transpose(0, 1).reshape_as(src)
        assert torch.equal(values.view(torch.uint8), got)
        scales = code[:, :, r, :, :, lane, :].permute(1, 0, 4, 2, 3).reshape(7, 8, 8, 4)
        assert torch.equal(scales[:, :5], (exp + 127).byte())
    packed = ContextBank(weight, bank, _stamp(weight), _stamp(bank))
    assert packed.valid(weight)
    assert not packed.valid(weight.view_as(weight))
    weight[0].zero_()
    assert not packed.valid(weight)


def test_mx_context_reject_invalid_sources():
    w = torch.empty((N, K), dtype=torch.bfloat16, device="meta")
    for bad in (w.float(), w[:, :-1], w.T.contiguous().T, w.requires_grad_()):
        with pytest.raises(ValueError):
            _pack(bad)
    assert prepare(SimpleNamespace(weight=w)) is None

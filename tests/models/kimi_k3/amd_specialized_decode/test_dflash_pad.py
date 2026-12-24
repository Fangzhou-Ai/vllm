# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The C1 DFlash padding layout, including the original kernel's masked rows."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from vllm.v1.worker.gpu.input_batch import InputBuffers
from vllm.v1.worker.gpu.spec_decode.dflash.speculator import prepare_dflash_inputs

from vllm.models.kimi_k3.amd.specialized_decode.levers import dflash_pad


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton on GPU")
@pytest.mark.parametrize("capacity", [1031, 16384])
def test_dflash_pad(monkeypatch, capacity):
    dev = torch.device("cuda")

    def filled(n, dtype=torch.int64):
        return torch.full((n,), -33, dtype=dtype, device=dev)

    def outputs():
        ib = InputBuffers(1, capacity + 4, dev)
        ib.positions.fill_(-33)
        ib.input_ids.fill_(-33)
        return (
            ib,
            filled(capacity + 4),
            filled(12),
            filled(12),
            filled(10),
            filled(10),
            filled(10),
            filled(2, torch.float32),
            filled(2),
        )

    def values(out):
        ib = out[0]
        return (
            ib.positions,
            ib.input_ids,
            ib.is_padding,
            ib.query_start_loc,
            ib.seq_lens,
            *out[1:],
        )

    def tensor(values, dtype=torch.int32):
        return torch.tensor(values, dtype=dtype, device=dev)

    def unexpected(*args):
        raise AssertionError("unexpected fallback")

    ref, got = outputs(), outputs()
    batch = SimpleNamespace(
        num_reqs=1,
        num_tokens=8,
        num_scheduled_tokens=np.array([8]),
        query_start_loc=tensor([0, 8]),
        idx_mapping=tensor([0], torch.int64),
    )
    monkeypatch.setattr(dflash_pad, "is_active", lambda: True)
    monkeypatch.setenv("K31_DFLASH_PAD", "1")
    run = dflash_pad.wrap_prepare(unexpected)
    for rejected in range(8):
        start = (59, 88, 176, 12, 30, 110, 123, 155)[rejected]
        batch.positions = torch.arange(start, start + 8, device=dev)
        inputs = (
            batch,
            tensor([8 - rejected]), tensor([rejected]), tensor([83], torch.int64),
            tensor([11]), tensor([0.875], torch.float32), tensor([114512], torch.int64),
            tensor([[9, 0, 73, 19, 0, 3]]), 32, 0, 1, 1, 307, 7, 7, 1,
            capacity, 192, True, 1,
        )  # fmt: skip
        prepare_dflash_inputs(*ref, *inputs)
        run(*got, *inputs)
        for a, b in zip(values(ref), values(got)):
            assert torch.equal(a, b)

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check the small replicated lookup and the original conversion path."""

import pytest
import torch

from vllm.models.kimi_k3.amd.specialized_decode.levers.draftio import _lookup_rows


@pytest.mark.parametrize("n", [7, 8, 9])
@pytest.mark.parametrize("dtype", [torch.int16, torch.int32, torch.int64])
def test_replicated_lookup(monkeypatch, n, dtype):
    table = torch.randn(19, 7168, dtype=torch.bfloat16)
    ids = torch.tensor([0, 18] + [3] * (n - 2), dtype=dtype)
    embedding = torch.nn.functional.embedding
    expected = embedding(ids.long(), table)
    seen = []

    def lookup(rows, weight):
        seen.append(rows.dtype)
        return embedding(rows, weight)

    monkeypatch.setattr(torch.nn.functional, "embedding", lookup)
    assert torch.equal(_lookup_rows(ids, table), expected)
    assert seen == [torch.int32 if dtype == torch.int32 and n <= 8 else torch.int64]

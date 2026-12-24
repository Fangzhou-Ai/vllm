# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch


def test_metadata_replay_only(monkeypatch):
    from vllm.models.kimi_k3.amd.specialized_decode import model_state as ms
    from vllm.models.kimi_k3.amd.specialized_decode.levers import c1_metadata as md
    from vllm.models.kimi_k3.amd.specialized_decode.levers import runner

    groups: list[list[object]] = [[] for _ in range(5)]
    cfg = NS(num_speculative_tokens=7)
    state = NS(
        vllm_config=cfg,
        _sd_metadata_key=(480,),
        num_accepted_tokens_gpu=None,
        max_model_len=1048576,
        _target_groups=(None, groups),
        recoverssm=None,
        _align_mode=False,
    )
    batch = NS(
        num_reqs=1,
        num_reqs_after_padding=1,
        num_tokens=8,
        num_tokens_after_padding=8,
        query_start_loc_np=np.array([0, 8]),
        query_start_loc=None,
        seq_lens=None,
        max_query_len=8,
        seq_lens_cpu_upper_bound=torch.tensor([1288]),
        is_prefilling_np=np.array([False]),
        prefill_runs_as_decode_np=None,
        num_draft_tokens_per_req=np.array([7]),
        num_scheduled_tokens=np.array([8]),
        dcp_local_seq_lens=None,
        idx_mapping=None,
        positions=None,
        prompt_lens=None,
    )

    def call(mode=ms.CUDAGraphMode.FULL, capture=False):
        return ms.KimiK3ModelState._prepare_attn_eagerprep(
            state,
            batch,
            mode,
            (),
            None,
            groups,
            NS(kv_cache_groups=groups),
            capture,
            0,
            None,
        )

    monkeypatch.setattr(ms, "build_attn_metadata", Mock(return_value="stock"))
    monkeypatch.setattr(ms, "gather_num_accepted", Mock())
    monkeypatch.setattr(ms, "preparation_on", lambda _: True)
    prepare = Mock(return_value="fused")
    monkeypatch.setattr(md, "prepare", prepare)
    monkeypatch.setenv("K31_C1_METADATA", "1")
    assert call() == "stock"
    with runner.target_step():
        assert call(capture=True) == call(ms.CUDAGraphMode.NONE) == "stock"
        with patch.object(state, "_sd_metadata_key", None):
            assert call() == "stock"
        with patch.object(state, "_target_groups", None):
            assert call() == "stock"
        assert call() == "fused"
        monkeypatch.delenv("K31_C1_METADATA")
        assert call() == "stock"
    prepare.assert_called_once()


def _buf(*shape, dtype=torch.int32):
    return torch.full(shape, -57, dtype=dtype, device="cpu")


def test_metadata_input_guards():
    from vllm.models.kimi_k3.amd.specialized_decode.levers import c1_metadata as md

    state = NS(num_accepted_tokens_gpu=_buf(1))
    batch = NS(
        idx_mapping=_buf(1, dtype=torch.int64),
        seq_lens=_buf(1),
        query_start_loc=_buf(2),
    )
    args = state, batch, (_buf(1, 820),) * 5
    slots = _buf(5, 16384, dtype=torch.int64)[:, :8]
    # A valid input reaches group inspection. Malformed descriptors return
    # before reading even the first builder or staging anything.
    groups = Mock()
    groups.__iter__ = Mock(return_value=iter(()))
    md._layout(*args, slots, groups)
    groups.__iter__.assert_called_once()
    groups.__iter__.reset_mock()
    for bad in (slots[:, :7], slots.int(), slots[:, ::2], slots.t().contiguous().t()):
        assert md._layout(*args, bad, groups) is None
    for name, bad in (
        ("seq_lens", _buf(2)),
        ("query_start_loc", _buf(2, dtype=torch.int64)),
        ("idx_mapping", _buf(1)),
        ("idx_mapping", _buf(2, dtype=torch.int64)[1:]),
    ):
        with patch.object(batch, name, bad):
            assert md._layout(*args, slots, groups) is None
    groups.__iter__.assert_not_called()


def test_metadata_cpu_interpreter(monkeypatch):
    """Run the actual two Triton functions on CPU with changing live rows."""
    from vllm.models.kimi_k3.amd.specialized_decode.levers import c1_metadata as md

    interpreter = pytest.importorskip("triton.runtime.interpreter")
    if not hasattr(md._c1_target_metadata, "fn"):
        pytest.skip("requires Triton JIT functions")
    for name in ("cumsum", "sum"):
        fn = getattr(md.tl, name)
        monkeypatch.setattr(md.tl, name, interpreter.InterpretedFunction(fn.fn))
    for name in ("_stage_kda", "_c1_target_metadata"):
        fn = getattr(md, name)
        monkeypatch.setattr(md, name, interpreter.InterpretedFunction(fn.fn))
    table = torch.arange(820, dtype=torch.int32).flip(0).view(1, -1)
    slots = torch.tensor([10, -1, 12, 13, 0, 15, -1, 17])
    batch = NS(
        idx_mapping=torch.tensor([-1]),
        seq_lens=_buf(1),
        query_start_loc=torch.tensor([0, 8], dtype=torch.int32),
    )
    accepted = _buf(1)
    kdas = [
        (
            torch.arange(828, dtype=torch.int32) + i * 1000,
            NS(
                kv_cache_spec=NS(block_size=1280),
                spec_state_indices_tensor=_buf(8, 8),
                spec_sequence_masks=torch.zeros(8, dtype=torch.bool),
                spec_token_indx=_buf(64),
                spec_query_start_loc=_buf(9),
                num_accepted_tokens=_buf(8),
            ),
        )
        for i in range(3)
    ]
    group = NS(
        kernel_block_offsets=torch.arange(20, dtype=torch.int32),
        kernel_block_stride=480,
        kernel_block_table=_buf(1, 1, 16400),
    )
    idx = NS(
        expanded_block_table_buffer=_buf(8, 16400),
        slot_mapping_buffer=_buf(16384, dtype=torch.int64),
        decode_lens_buffer=_buf(16384),
        per_req_decode_lens_buffer=_buf(16384),
        decode_seq_lens_buffer=_buf(16384),
    )
    sparse = NS(req_id_per_token_buffer=_buf(16384), paged_kv_indptr=_buf(16385))
    for n, seq in enumerate((1283, 2050, 1048576, 8), 1):
        accepted.fill_(n)
        batch.seq_lens.fill_(seq)
        table.add_(3)
        md.dispatch(accepted, batch, kdas, (table, slots, group, idx), sparse)
        row = (table.T * 480 + group.kernel_block_offsets).flatten()
        pos = torch.arange(seq - 8, seq)
        mapped = row[pos // 64].long() * 64 + pos % 64
        assert torch.equal(group.kernel_block_table.flatten(), row)
        assert torch.equal(idx.expanded_block_table_buffer, row.expand(8, -1))
        assert torch.equal(
            idx.slot_mapping_buffer[:8], torch.where(slots == -1, -1, mapped)
        )
        assert (idx.slot_mapping_buffer[8:] == -1).all()
        assert torch.equal(idx.decode_seq_lens_buffer[:8], pos + 1)
        assert (idx.decode_seq_lens_buffer[8:] == 0).all()
        assert (
            idx.decode_lens_buffer[:8] == 1
        ).all() and idx.per_req_decode_lens_buffer[0] == 8
        assert (sparse.req_id_per_token_buffer[:8] == 0).all()
        expected = (pos + 1).clamp(max=2048).cumsum(0)
        assert torch.equal(sparse.paged_kv_indptr[1:9], expected)
        assert (sparse.paged_kv_indptr[9:] == expected[-1]).all()
        for bt, b in kdas:
            start = (seq - 1) // 1280
            assert torch.equal(b.spec_state_indices_tensor[0], bt[start : start + 8])
            assert b.spec_sequence_masks[0] and b.num_accepted_tokens[0] == n
            assert torch.equal(b.spec_query_start_loc[:2], batch.query_start_loc)
            assert torch.equal(b.spec_token_indx[:8], torch.arange(8))

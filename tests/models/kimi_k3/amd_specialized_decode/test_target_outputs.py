# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Target output ownership and replay coverage for K31_TARGET_OUTPUTS."""

from types import SimpleNamespace

import pytest
import torch
from vllm.config.compilation import CUDAGraphMode

from vllm.forward_context import override_forward_context
from vllm.models.kimi_k3.amd.ops.attn_res import attn_res
from vllm.models.kimi_k3.amd.specialized_decode.levers import runner


def _manager(device):
    d = SimpleNamespace(
        num_tokens=8,
        num_reqs=1,
        uniform_token_count=8,
        num_active_loras=0,
        num_ubatches=1,
    )

    def alloc():
        return torch.full((16, 7168), -23.0, dtype=torch.bfloat16, device=device)

    return SimpleNamespace(
        _capture_descs={CUDAGraphMode.FULL: [d]},
        _capture_mem_samples=None,
        max_num_reqs=1,
        is_last_pp_rank=True,
        use_aux_hidden_state_outputs=True,
        vllm_config=SimpleNamespace(
            parallel_config=SimpleNamespace(pipeline_parallel_size=1)
        ),
        hidden_states=alloc(),
        aux_hidden_states=[alloc() for _ in range(5)],
    )


def test_output_buffers_scope(monkeypatch):
    manager = _manager("cpu")
    prefix = torch.empty(8, 7168, dtype=torch.bfloat16)
    context = SimpleNamespace(cudagraph_runtime_mode=CUDAGraphMode.NONE)
    monkeypatch.setattr(runner, "is_active", lambda: True)
    monkeypatch.setenv("K31_TARGET_OUTPUTS", "1")
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)

    @runner._wrap_target_capture
    def capture(self):
        return runner.target_output_buffers(prefix, 5)

    with override_forward_context(context):
        buf = capture(manager)
        assert buf is not None
        assert buf[0].data_ptr() == manager.hidden_states.data_ptr()
        assert [x.data_ptr() for x in buf[1]] == [
            x.data_ptr() for x in manager.aux_hidden_states
        ]
        assert runner.target_output_buffers(prefix, 5) is None
        context.cudagraph_runtime_mode = CUDAGraphMode.PIECEWISE
        assert capture(manager) is None
        context.cudagraph_runtime_mode = CUDAGraphMode.NONE
        manager._capture_mem_samples = []
        assert capture(manager) is None
        manager._capture_mem_samples = None
        descs = manager._capture_descs[CUDAGraphMode.FULL]
        descs.append(descs[0])
        assert capture(manager) is None
        descs.pop()
        monkeypatch.setenv("K31_TARGET_OUTPUTS", "0")
        assert capture(manager) is None
        monkeypatch.setenv("K31_TARGET_OUTPUTS", "1")
        monkeypatch.setattr(runner, "is_active", lambda: False)
        assert capture(manager) is None


def _target_step(manager, prefix, deltas, bank, norm, qk, direct):
    outputs = runner.target_output_buffers(prefix, 5) if direct else None
    if direct:
        assert outputs is not None
    aux = [
        torch.add(prefix, d, out=outputs[1][i]) if outputs else prefix + d
        for i, d in enumerate(deltas[:5])
    ]
    last = attn_res(
        prefix,
        deltas[-1],
        bank,
        norm,
        qk,
        None,
        8,
        -1,
        1e-6,
        0.0,
        out=outputs[0] if outputs else None,
    )
    # ModelCudaGraphManager.store_capture_output always runs these assignments.
    manager.hidden_states[:8] = last
    for i, x in enumerate(aux):
        manager.aux_hidden_states[i][:8] = x


@torch.inference_mode()
def _replay_target_outputs(monkeypatch, checks=16):
    ref, got = _manager("cuda"), _manager("cuda")
    monkeypatch.setattr(runner, "is_active", lambda: True)
    monkeypatch.setenv("K31_TARGET_OUTPUTS", "1")
    context = SimpleNamespace(cudagraph_runtime_mode=CUDAGraphMode.NONE)
    rng = torch.Generator(device="cuda").manual_seed(37)

    def rand(*shape):
        return torch.randn(*shape, generator=rng, dtype=torch.bfloat16, device="cuda")

    prefix = rand(8, 7168)
    # Both AttnRes kernels update prefix in place, so graph replays need
    # independent inputs with identical pre-step values.
    direct_prefix = prefix.clone()
    bank = rand(8, 8, 7168)
    deltas = [rand(8, 7168) for _ in range(6)]
    args = (deltas, bank, rand(7168), rand(7168))

    @runner._wrap_target_capture
    def capture(self):
        assert runner.target_output_buffers(prefix, 5) is None
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            _target_step(
                self,
                direct_prefix if self is got else prefix,
                *args,
                direct=self is got,
            )
        return g

    with override_forward_context(context):
        _target_step(ref, prefix, *args, direct=False)
        baseline = capture(ref)
        candidate = capture(got)
    for _ in range(checks):
        prefix.normal_(generator=rng)
        direct_prefix.copy_(prefix)
        bank.normal_(generator=rng)
        baseline.replay()
        candidate.replay()
        assert torch.equal(prefix.view(torch.int16), direct_prefix.view(torch.int16))
        for a, b in zip(
            [ref.hidden_states, *ref.aux_hidden_states],
            [got.hidden_states, *got.aux_hidden_states],
        ):
            assert torch.equal(a.view(torch.int16), b.view(torch.int16))
            assert (b[8:] == -23).all()
    return baseline, candidate, ref, got, prefix, direct_prefix, args


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU graph replay")
def test_target_output_replay(monkeypatch):
    _replay_target_outputs(monkeypatch)

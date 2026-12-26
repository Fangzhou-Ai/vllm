# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Capture the C1 target vocabulary head as part of the target FULL graph."""

from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

import torch

from vllm.logger import init_logger
from vllm.models.kimi_k3.amd.specialized_decode.levers import context_cat, context_fc

logger = init_logger(__name__)


@dataclass
class TargetHead:
    model: Any
    linear: Any
    desc: Any
    hidden: torch.Tensor
    logits: torch.Tensor
    target_graph: torch.cuda.CUDAGraph
    token: object = field(default_factory=object)
    context: context_fc.LocalContext | None = None
    # Also retain the owning peer allocation, address table and shared bank.
    fan: Any = None

    def run(self, model, hidden: torch.Tensor) -> torch.Tensor:
        # The target graph already projected its own final hidden states.
        # Keep the eager health check before consuming this step's logits.
        if (
            model is not self.model
            or hidden.shape != self.hidden.shape
            or hidden.dtype != self.hidden.dtype
            or hidden.device != self.hidden.device
            or hidden.stride() != self.hidden.stride()
            or hidden.data_ptr() != self.hidden.data_ptr()
        ):
            raise RuntimeError("Kimi target replay lost its persistent input")
        self.linear.after_specialized_decode_step()
        return self.logits


def _linear(model):
    from vllm.models.kimi_k3.amd.linear import KimiLinearForCausalLM
    from vllm.models.kimi_k3.amd.model import KimiK3ForConditionalGeneration

    if type(model) is KimiK3ForConditionalGeneration:
        model = model.language_model
    if type(model) is KimiLinearForCausalLM:
        return model
    return None


@contextmanager
def _append(manager, model, linear, desc, fan=None):
    captured = None
    context = None
    fc = getattr(manager, "_sd_context_fc", None)

    def project(module, args, output):
        nonlocal captured, context
        # Both the FULL warmup and capture use the same module forward.
        # Do not replace its outputs, which include the drafter's aux rows.
        hidden = output[0]
        assert hidden.shape == (8, 7168) and hidden.dtype == torch.bfloat16
        local = context_fc.project(fc, output) if fc is not None else None
        mx = getattr(linear, "_k31_mx_head", None)
        capturing = torch.cuda.is_current_stream_capturing()
        if capturing and fan is not None and fan.mx is not mx:
            raise RuntimeError("Kimi target vocabulary owner changed")
        if mx is None:
            logits = linear._project_target_logits(hidden)
        else:
            # A rank can be arbitrarily late during eager warmup, for
            # example while binding a JIT launcher on its host thread.
            if capturing and fan is not None:
                logits = linear._project_target_logits(hidden, mx_head=mx, fan=fan)
            else:
                logits = linear._project_target_logits(hidden, mx_head=mx)
            logger.info_once("K31_HEAD_MXFP8 attached the target vocabulary shard")
        if capturing:
            assert captured is None and logits.shape == (8, 163840)
            captured = logits
            context = local

    # The hook also compiles the projection during warmup. It exists only
    # during the one target capture, never on dynamic, draft, or eager calls.
    with context_cat.capture(fc, model, linear), model.register_forward_hook(project):
        yield
    if captured is None:
        logger.info("Kimi target head hook did not capture a projection")
        return
    # Retain the output, so later graphs sharing the pool cannot reuse its
    # allocation. Sampling consumes it before the next target graph replay.
    manager._sd_target_head = TargetHead(
        model,
        linear,
        desc,
        manager.hidden_states[:8],
        captured,
        manager.graphs[desc],
        context=context,
        fan=fan,
    )
    if context is not None:
        logger.info("K31_CONTEXT_FC captured the local DSpark projection")
    logger.info("Kimi target graph includes the TP8 vocabulary head")


@contextmanager
def capture(manager, model, has_lora: bool, has_aux: bool):
    from vllm.config.compilation import CUDAGraphMode
    from vllm.distributed.parallel_state import get_tp_group
    from vllm.models.kimi_k3.amd.specialized_decode.levers import LOGITSAG, lever_on
    from vllm.models.kimi_k3.amd.specialized_decode.levers.tpgather import (
        _tp_aiter_comm,
    )
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.peer import tp_agree

    linear = _linear(model)
    comm = _tp_aiter_comm()
    tp = get_tp_group()
    parallel = manager.vllm_config.parallel_config
    (desc,) = manager._capture_descs[CUDAGraphMode.FULL]
    eligible = (
        not has_lora
        and has_aux
        and not manager._capture_descs.get(CUDAGraphMode.PIECEWISE)
        and parallel.data_parallel_size == 1
        and parallel.decode_context_parallel_size == 1
        and tp.world_size == 8
        and lever_on(LOGITSAG)
        and comm is not None
        and comm.registers_graph_buffers
        and linear is not None
        and "compute_logits" not in vars(model)
        and "compute_logits" not in vars(linear)
        and not getattr(linear, "_akr_lmhead", False)
        and linear.logits_processor.use_all_gather
        and linear.logits_processor.org_vocab_size == 163840
        and linear.lm_head.tp_size == 8
        and linear.lm_head.weight.shape == (20480, 7168)
        and linear.lm_head.weight.dtype == torch.bfloat16
    )
    if not tp_agree(eligible, tp.cpu_group):
        logger.info("Kimi target head graph skipped for unsupported layout")
        yield
        return
    from vllm.models.kimi_k3.amd.specialized_decode.runtime import head_fan

    fan = head_fan.setup(linear, tp)
    with _append(manager, model, linear, desc, fan):
        yield


def select(manager, batch, desc):
    head = getattr(manager, "_sd_target_head", None)
    if (
        head is not None
        and desc == head.desc
        and manager.graphs.get(desc) is head.target_graph
        and batch.num_tokens == 8
        and batch.num_reqs == 1
        and batch.num_draft_tokens == 7
        and batch.logits_indices.shape == (8,)
    ):
        # The batch can outlive manager.release_graphs(). Keep only a tag,
        # never a graph, its IPC registration or its model weights.
        return head.token
    return None


def for_batch(manager, batch):
    head = getattr(manager, "_sd_target_head", None)
    if (
        head is not None
        and getattr(batch, "_sd_head_token", None) is head.token
        and manager.graphs.get(head.desc) is head.target_graph
    ):
        return head
    return None

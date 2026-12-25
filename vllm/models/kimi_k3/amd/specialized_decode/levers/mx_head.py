# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Optional shared TP8 vocabulary panel for the two C1 decode graphs."""

import os
from dataclasses import dataclass

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

N = 20480
K = 7168
P = 256
GROUPS = 5
ACT_WORDS = 8 * K // 4
X_WORDS = ACT_WORDS * 2 + 224 * 8
HEAD_BYTES = N * (K + 256)


def _tile(weight):
    """Pack groups of 80 consecutive vocabulary rows for consecutive CTAs."""
    rows, k = weight.shape
    if (
        k != K
        or rows % 80
        or weight.dtype != torch.bfloat16
        or not weight.is_contiguous()
    ):
        raise ValueError("Expected a contiguous BF16 matrix of 80-row groups")
    p = rows // 80
    x = weight.detach().view(p, GROUPS, 16, 7, 8, 4, 32).float()
    exp = (x.abs().amax(-1) / 448.0).log2().ceil().clamp_(-126, 126)
    x.div_(exp.exp2().unsqueeze(-1)).clamp_(-448.0, 448.0)
    raw = x.to(torch.float8_e4m3fn).view(torch.uint8)
    # The two fragments contributed by lane group d start at K offsets
    # 16*d and 64+16*d. The scale supplied by d spans 32*d .. 32*d+31.
    pay = raw.view(p, GROUPS, 16, 7, 8, 2, 4, 16).permute(3, 1, 0, 4, 5, 6, 2, 7)
    codes = torch.full(
        (p, GROUPS, 16, 8, 8, 4), 127, dtype=torch.uint8, device=weight.device
    )
    codes[:, :, :, :7] = (exp + 127).to(torch.uint8)
    return pay, codes.view(p, GROUPS, 16, 2, 4, 8, 4).permute(3, 1, 0, 5, 6, 2, 4)


def _pack(weight):
    if weight.shape != (N, K):
        raise ValueError("Unexpected TP8 head shape")
    # A single allocation. Bound transient FP32 conversion to 640 rows.
    bank = torch.empty(HEAD_BYTES, dtype=torch.uint8, device=weight.device)
    pay = bank[: N * K].view(7, GROUPS, P, 8, 2, 4, 16, 16)
    codes = bank[N * K :].view(2, GROUPS, P, 8, 4, 16, 4)
    for start in range(0, P, 8):
        a, b = _tile(weight[start * 80 : (start + 8) * 80])
        pay[:, :, start : start + 8].copy_(a)
        codes[:, :, start : start + 8].copy_(b)
        del a, b
    return bank


def _partition(rank, start, end):
    return 0 <= rank < 8 and start == rank * N and end == (rank + 1) * N


def _layout(lm, rank, device):
    si = lm.shard_indices
    w = lm.weight
    return (
        lm.tp_rank == rank
        and lm.tp_size == 8
        and lm.num_embeddings_padded == lm.org_vocab_size == 8 * N
        and _partition(rank, si.org_vocab_start_index, si.org_vocab_end_index)
        and w.device == device
        and w.dtype == torch.bfloat16
        and w.shape == (N, K)
        and w.is_contiguous()
        and not w.requires_grad
        and w.data_ptr() % 16 == 0
        and getattr(lm, "bias", None) is None
    )


def _stamp(t):
    return (t.data_ptr(), None if t.is_inference() else t._version)


@dataclass(frozen=True)
class Head:
    """Both graph owners retain the same immutable bank and original weight."""

    source: torch.Tensor
    bank: torch.Tensor
    source_stamp: tuple
    bank_stamp: tuple
    rank: int

    @classmethod
    def prepare(cls, weight, rank):
        bank = _pack(weight)
        return cls(weight, bank, _stamp(weight), _stamp(bank), rank)

    def _check(self, weight, x, rows):
        if not (
            rows in (7, 8)
            and weight is self.source
            and weight.shape == (N, K)
            and weight.dtype == torch.bfloat16
            and weight.is_contiguous()
            and _stamp(weight) == self.source_stamp
            and self.bank.device == weight.device
            and self.bank.dtype == torch.uint8
            and self.bank.shape == (HEAD_BYTES,)
            and self.bank.is_contiguous()
            and self.bank.data_ptr() % 16 == 0
            and _stamp(self.bank) == self.bank_stamp
            and x.shape == (rows, K)
            and x.device == weight.device
            and x.dtype == torch.bfloat16
            and x.is_contiguous()
            and x.data_ptr() % 8 == 0
        ):
            raise RuntimeError("Kimi MXFP8 vocabulary graph lost its static layout")

    def project(self, lm, hidden, rows):
        import flydsl.expr as fx
        from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

        from vllm.models.kimi_k3.amd.specialized_decode.draft.mx_head import (
            packer,
            projection,
        )

        self._check(lm.weight, hidden, rows)
        if not hidden.is_cuda or not _layout(lm, self.rank, hidden.device):
            raise RuntimeError("Kimi MXFP8 vocabulary shard changed")
        # Work buffers belong to the current graph, never shared across the
        # target and draft streams. Both launches use the allocation stream.
        x = torch.empty(X_WORDS, device=hidden.device, dtype=torch.int32)
        out = torch.empty((rows, N), device=hidden.device, dtype=torch.bfloat16)
        stream = fx.Stream(torch.cuda.current_stream(hidden.device))
        _run_compiled(packer(rows), hidden.data_ptr(), x.data_ptr(), stream)
        _run_compiled(
            projection(rows),
            x.data_ptr(),
            self.bank.data_ptr(),
            self.bank.data_ptr() + N * K,
            out.data_ptr(),
            stream,
        )
        return out


def _eligible(spec, linear, rank):
    from vllm import envs
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.model_executor.layers.logits_processor import LogitsProcessor
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        ParallelLMHead,
        UnquantizedEmbeddingMethod,
    )
    from vllm.model_executor.models.qwen3_dspark import Qwen3DSparkForCausalLM
    from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator

    if linear is None:
        return False
    lm = linear.lm_head
    draft = spec.model
    cfg = spec.vllm_config
    mono = spec._draft_mono
    return (
        type(spec) is DSparkSpeculator
        and type(draft) is Qwen3DSparkForCausalLM
        and spec.num_speculative_steps == spec.num_query_per_req == 7
        and spec.max_num_reqs == spec.dp_size == 1
        and spec.sample_from_anchor
        and not spec.use_confidence_head
        and spec.pcp_manager is None
        and cfg.parallel_config.decode_context_parallel_size == 1
        and not cfg.model_config.enable_sleep_mode
        and cfg.lora_config is None
        and not envs.VLLM_BATCH_INVARIANT
        and os.getenv("K31_TARGET_HEAD_INLINE") == "1"
        and mono.stack is not None
        and mono.key_exchange is not None
        and not getattr(linear, "_akr_lmhead", False)
        and not getattr(draft, "_akr_lmhead", False)
        and "compute_logits" not in vars(linear)
        and "compute_draft_logits" not in vars(draft)
        and draft.draft_id_to_target_id is None
        and draft.lm_head is lm
        and type(lm) is ParallelLMHead
        and type(lm.quant_method)
        in (UnquantizedEmbeddingMethod, UnquantizedLinearMethod)
        and _layout(lm, rank, mono.runner.epoch.device)
        and lm.weight.is_cuda
        and all(
            type(lp) is LogitsProcessor
            and lp.org_vocab_size == lp.vocab_size == 8 * N
            and lp.scale == 1.0
            and lp.soft_cap is None
            and lp.use_all_gather
            and not lp.logits_as_input
            and lp.head_dtype in (None, torch.bfloat16)
            and "forward" not in vars(lp)
            and "_apply_head" not in vars(lp)
            and "_get_logits" not in vars(lp)
            and not lp._forward_hooks
            and not lp._forward_pre_hooks
            for lp in (linear.logits_processor, draft.logits_processor)
        )
    )


def setup(spec, target):
    """Called at collective direct Markov setup after DSpark weight sharing."""
    from vllm.distributed import get_tp_group
    from vllm.models.kimi_k3.amd.specialized_decode.levers.target_head import _linear
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.peer import tp_agree

    tp = get_tp_group()
    group = tp.cpu_group
    if not tp_agree(os.getenv("K31_HEAD_MXFP8") == "1", group):
        return
    try:
        linear = _linear(target)
        ready = _eligible(spec, linear, tp.rank_in_group)
    except (AttributeError, ValueError, ImportError, RuntimeError) as err:
        logger.warning("K31_HEAD_MXFP8 layout check failed (%s)", err)
        ready = False
    if not tp_agree(ready, group):
        logger.info("K31_HEAD_MXFP8 skipped for unsupported vocabulary layout")
        return
    bank = None
    try:
        lm = linear.lm_head
        candidate = Head.prepare(lm.weight, tp.rank_in_group)
        # Warm on the load stream before either graph captures.
        for rows in (7, 8):
            candidate.project(lm, lm.weight.new_zeros((rows, K)), rows)
        torch.cuda.current_stream(lm.weight.device).synchronize()
        bank = candidate
    except Exception as err:
        logger.warning("K31_HEAD_MXFP8 preparation failed (%s)", err)
    if not tp_agree(bank is not None, group):
        logger.info("K31_HEAD_MXFP8 disabled across TP")
        return
    linear._k31_mx_head = bank
    spec._draft_mono.mx_head = bank
    logger.info(
        "K31_HEAD_MXFP8 ready for shared TP8 target and draft (%d bytes per rank)",
        HEAD_BYTES,
    )

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Optional E4M3 storage for just the stacked DSpark FFN weights.

The source is the BF16 stack's native tiles, including its existing interleaved
gate/up rows. Prepare once with fixed weights, before any table or graph exists.
The separate fallback launches always use the original model weights.
"""

import os
from copy import copy

import torch

_SHAPES = {"w_gu": (3584, 7168), "w_d": (7168, 1792)}


def pack(weight: torch.Tensor) -> torch.Tensor:
    """Pack BF16 MFMA tiles with a power-of-two scale per row and 32 columns.

    Each 16x128 tile has four 32-column MFMAs, with the 32 columns
    split across four groups of 16 lanes. Pair adjacent MFMAs so each
    lane can fetch two E4M3 packets in one 16-byte read. Append the
    four scale codes per row as one dword, shared by all four groups.
    """
    if (
        weight.ndim != 2
        or not weight.numel()
        or weight.shape[0] % 16
        or weight.shape[1] % 128
        or weight.dtype != torch.bfloat16
        or not weight.is_contiguous()
    ):
        raise ValueError("Expected contiguous 16x128 BF16 draft tiles")
    size = weight.numel()
    packed = weight.new_empty(size + size // 32, dtype=torch.uint8)
    payload = packed[:size].view(-1, 2, 64, 2, 8)
    codes = packed[size:].view(-1, 16, 4)
    valid = torch.ones((), device=weight.device, dtype=torch.bool)
    # The ordinary packed stack stays alive until every rank succeeds.
    # Bound temporary FP32 tensors to at most 4 MiB each.
    tiles = weight.detach().view(-1, 4, 4, 16, 8)
    for i in range(0, len(tiles), 512):
        x = tiles[i : i + 512].float()
        peak = x.abs().amax((2, 4))
        exp = torch.where(peak == 0, 0.0, torch.ceil(torch.log2(peak * (1.0 / 448.0))))
        # 2^-9 * 2^-117 is normal BF16 and 448 * 2^119 is finite.
        valid &= ((exp >= -117) & (exp <= 119)).all()
        x.div_(torch.exp2(exp)[:, :, None, :, None]).clamp_(-448.0, 448.0)
        values = x.to(torch.float8_e4m3fn).view(torch.uint8)
        payload[i : i + 512].copy_(values.view(-1, 2, 2, 64, 8).transpose(2, 3))
        codes[i : i + 512].copy_((exp + 127).transpose(1, 2))
    if not valid.item():
        raise ValueError("Draft FFN weights outside the safe MXFP8 range")
    return packed


def prepare(stack):
    """Build a replacement without mutating any live signature or descriptor."""
    from vllm.models.kimi_k3.amd.specialized_decode.draft.stack import build_stack

    dev = stack.workspace.device
    if (
        not stack.advance
        or not stack.tagged_qkv
        or not stack.key.kv_fp8
        or stack.key.tokens != 7
        or stack.key.inter != 1792
        or len(stack.weights) != 5
        or stack.tables
        or stack.captured_hosts
        or dev.type != "cuda"
        or torch.cuda.current_stream().device != dev
        or torch.cuda.is_current_stream_capturing()
        or any(
            row[name].device != dev or row[name].shape != shape
            for row in stack.weights
            for name, shape in _SHAPES.items()
        )
    ):
        raise ValueError("Expected the uncaptured tagged TP8 DSpark stack")

    def build(gather: bool, first: str = "stock"):
        return build_stack(
            stack.key, gather, True, tagged_qkv=True, first=first, mx_ffn=True
        )

    # Retain all buffers, epoch counter and any first-layer projection table.
    # Replace *every* function which can see these packed weight addresses.
    new = copy(stack)
    new.fn = build(False)
    if stack.embed_fn is not None:
        new.embed_fn = build(True)
    if stack.first_lookup is not None:
        new.first_lookup = stack.first_lookup._replace(fn=build(True, "lookup"))
    new.compile()
    new.weights = [
        dict(row, w_gu=pack(row["w_gu"]), w_d=pack(row["w_d"])) for row in stack.weights
    ]
    return new


def install(spec, mono, group, agree, logger) -> None:
    """Use one precision on all ranks, including when one cannot pack or compile."""
    requested = os.environ.get("K31_DRAFT_MX_FFN", "0") == "1"
    if not agree(requested, group):
        if requested:
            logger.warning("DSpark MXFP8 FFN was not requested on all ranks")
        return
    new = None
    try:
        if (
            mono.stack is not None
            and group is not None
            and group.size() == 8
            and group.rank() == mono.runner.rank
            and spec.max_num_reqs == 1
            and spec.num_speculative_steps == 7
            and spec.num_query_per_req == 7
            and spec.dp_size == spec.dcp_size == 1
            and spec.pcp_manager is None
            and not spec.vllm_config.model_config.enable_sleep_mode
            and getattr(spec.vllm_config, "weight_transfer_config", None) is None
            and getattr(spec.vllm_config, "lora_config", None) is None
        ):
            new = prepare(mono.stack)
    except Exception as exc:
        logger.warning("DSpark MXFP8 FFN setup failed locally (%s)", exc)
    if agree(new is not None, group):
        mono.stack = new
        logger.info("K31_DRAFT_MX_FFN=1 ready for five DSpark layers")
    else:
        logger.warning("DSpark MXFP8 FFN disabled on all ranks")

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Immutable DSpark layer-zero Q/K (post RMS) and V (projected), before RoPE.

Setup runs after the replicated embedding and packed local weights are final.
Like the existing packed stack this assumes fixed weights for the runner's
entire lifetime. Recreate it on reload. No projected rows are shared across
ranks. Only the ordinary gathered seven-token route can use this table.
"""

import os
from typing import NamedTuple

import torch

VOCAB = 163840
S = 7
PANELS = (VOCAB + S - 1) // S
SHAPE = (VOCAB, 16, 64)


class Lookup(NamedTuple):
    fn: object
    values: torch.Tensor
    embedding: torch.Tensor
    norm: torch.Tensor
    q_norm: torch.Tensor
    k_norm: torch.Tensor
    packed: torch.Tensor

    def matches(self, table, norm, head, packed) -> bool:
        return (
            table is self.embedding
            and norm is self.norm
            and head["w_qn"] is self.q_norm
            and head["w_kn"] is self.k_norm
            and packed is self.packed
        )


def eligible(spec, mono) -> bool:
    stack = mono.stack
    emb = mono.m.embed_tokens
    if (
        spec.max_num_reqs != 1
        or spec.num_speculative_steps != S
        or spec.num_query_per_req != S
        or getattr(getattr(spec, "vllm_config", None), "lora_config", None) is not None
        or getattr(mono.m, "has_separate_mask_embedding", False)
        or stack is None
        or stack.first_lookup is not None
        or not stack.tagged_qkv
        or not stack.advance
        or stack.embed_fn is None
        or stack.key.tokens != S
        or stack.key.inter != 1792
        or not stack.key.kv_fp8
        or len(stack.qkv) != 5
        or stack.tables
        or stack.captured_hosts
        or mono.table is None
        or mono.table is not getattr(emb, "_sd_full_weight", None)
        or getattr(emb, "_sd_lookup", None) is not emb.forward
        or emb._forward_pre_hooks
        or emb._forward_hooks
    ):
        return False
    device = stack.workspace.device
    w = mono.weights[0]
    return device.type == "cuda" and all(
        t.device == device
        and t.shape == shape
        and t.dtype == torch.bfloat16
        and t.is_contiguous()
        and t.data_ptr() % 16 == 0
        for t, shape in (
            (mono.table, (VOCAB, 7168)),
            (w["in_w"], (7168,)),
            (w["w_qn"], (64,)),
            (w["w_kn"], (64,)),
            (stack.qkv[0], (1024, 7168)),
        )
    )


def _panels(device):
    # Last panel ends in 0, 1. Their only other writers are in panel zero,
    # separated by ordered launches. Each launch has seven distinct rows.
    return torch.arange(PANELS * S, dtype=torch.int32, device=device).remainder_(VOCAB)


def build(mono) -> Lookup:
    from vllm.models.kimi_k3.amd.specialized_decode.draft import stack as ds
    from vllm.v1.attention.ops.flydsl_kernels import _run_compiled

    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Draft lookup preparation requires an eager stream")
    st = mono.stack
    dev = st.workspace.device
    stream = torch.cuda.current_stream()
    if stream.device != dev:
        raise RuntimeError("Wrong draft lookup device")
    old = os.environ.get("COMPILE_ONLY")
    if old == "1":
        raise RuntimeError("Draft lookup preparation must execute its launches")
    try:
        os.environ["COMPILE_ONLY"] = "1"
        prime, cached = (
            ds.build_stack(
                st.key, gather=True, advance=True, tagged_qkv=True, first=mode
            )
            for mode in ("prime", "lookup")
        )
        for fn in (prime, cached):
            fn(*[0] * 8, stream=stream)
    finally:
        if old is None:
            del os.environ["COMPILE_ONLY"]
        else:
            os.environ["COMPILE_ONLY"] = old

    # No live descriptor, graph, peer region, epoch or KV is written. The
    # prologue copies six rows to LDS. Only row zero executes, so the five
    # unused rows can overlap the following panels. Keep five extra rows
    # to make that read valid even for the last panel.
    values = torch.full(SHAPE, float("nan"), dtype=torch.bfloat16, device=dev)
    ids = _panels(dev)
    rows = mono.table.new_empty((S, 7168))
    w = mono.weights[0]
    row = dict.fromkeys(ds.STACK_COLS, 0)
    row.update(
        res_in=mono.table.data_ptr(),
        res_out=rows.data_ptr(),
        w_nn=w["in_w"].data_ptr(),
        w_qkv=st.qkv[0].data_ptr(),
        w_qn=w["w_qn"].data_ptr(),
        w_kn=w["w_kn"].data_ptr(),
        q_out=values.data_ptr(),
    )
    descriptors = torch.tensor(tuple(row.values()), device=dev, dtype=torch.int64)
    descriptors = descriptors.expand(PANELS + 5, -1).clone()
    descriptors[:PANELS, ds.COLUMN["attn"]] = ids.data_ptr() + torch.arange(
        PANELS, device=dev, dtype=torch.int64
    ) * (4 * S)
    stride = descriptors.stride(0) * 8
    ws = torch.zeros(2 * ds.STACK_STRIDE, device=dev, dtype=torch.uint8)
    epoch = torch.zeros_like(st.runner.epoch)
    health = torch.zeros_like(st.runner.health)
    alarm = torch.zeros_like(epoch)
    args = (
        ws.data_ptr(),
        st.runner.peer_table.data_ptr(),
        st.runner.rank,
        epoch.data_ptr(),
        health.data_ptr(),
        alarm.data_ptr(),
        0,
        stream,
    )
    start = descriptors.data_ptr()
    for panel in range(PANELS):
        _run_compiled(prime, start + panel * stride, *args)
    offsets = ws[ds.EPOCH_BYTES_OFFSET : ds.EPOCH_BYTES_OFFSET + 1024].view(torch.int32)
    ok = (epoch == PANELS).all() & (offsets == PANELS).all()
    ok = ok & ~alarm.any() & ~health.any()
    # Check NaN poison on every coordinate without a table-sized temporary.
    for chunk in values.split(1024):
        ok = ok & torch.isfinite(chunk).all()
    if not ok.item():
        raise RuntimeError("Incomplete DSpark draft lookup or primer deadline")
    return Lookup(
        cached, values, mono.table, w["in_w"], w["w_qn"], w["w_kn"], st.qkv[0]
    )


def install(spec, mono, group, agree, logger) -> None:
    """Run on every tagged-stack rank before any capture, with local fallback."""
    requested = os.environ.get("K31_DRAFT_LOOKUP", "0") == "1"
    if not agree(requested, group):
        if requested:
            logger.warning("DSpark draft lookup was not requested on all ranks")
        return
    result = None
    try:
        if eligible(spec, mono):
            result = build(mono)
    except Exception as exc:
        logger.warning("DSpark draft lookup setup failed locally (%s)", exc)
    if agree(result is not None, group):
        mono.stack.first_lookup = result
        logger.info("DSpark draft lookup ready, 163840 rows, 320 MiB per rank")
    else:
        logger.warning("DSpark draft lookup disabled on all ranks")

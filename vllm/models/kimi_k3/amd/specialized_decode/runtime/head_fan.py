# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Target-only TP8 push gather for the single FULL graph."""

import os
from dataclasses import dataclass

import torch

from vllm.logger import init_logger
from vllm.models.kimi_k3.amd.specialized_decode.levers.mx_head import (
    GROUPS,
    X_WORDS,
    Head,
    K,
    N,
    P,
    _layout,
)
from vllm.models.kimi_k3.amd.specialized_decode.runtime.peer import (
    PeerBuffer,
    tp_agree,
    tp_min,
)

logger = init_logger(__name__)

TP, ROWS, TILE = 8, 8, 40
MASK = (1 << 30) - 1
READY = 0
DONE = 64
DATA = 4352
WORDS = DATA + ROWS * TP * (N // 2)
assert TP * P + DONE <= DATA and DATA % 64 == 0
assert (K, P, GROUPS) == (7168, 256, 5) and N == 2 * P * TILE


def kernels():
    from vllm.models.kimi_k3.amd.specialized_decode.draft.head_fan import (
        fanout,
        rearm,
    )

    return rearm(), fanout()


def _launch(mx, hidden, addresses, local):
    import flydsl.expr as fx
    from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

    x = torch.empty(X_WORDS, device=hidden.device, dtype=torch.int32)
    stream = fx.Stream(torch.cuda.current_stream(hidden.device))
    pack, project = kernels()
    args = (addresses.data_ptr(), local, mx.rank, stream)
    _run_compiled(pack, hidden.data_ptr(), x.data_ptr(), *args)
    w = mx.bank.data_ptr()
    _run_compiled(project, x.data_ptr(), w, w + N * K, *args)


def _warm(mx, hidden):
    """Bind both host launchers before voting. Compile-only skips that step."""
    # No IPC and no cross-CTA dependency. The receive side reads private,
    # already satisfied flags. Each transmit wave writes a distinct target.
    device = hidden.device
    dummy = torch.empty((TP, WORDS), dtype=torch.int32, device=device)
    table = torch.tensor(
        [dummy[i].data_ptr() for i in range(TP)], dtype=torch.int64, device=device
    )
    flags = torch.ones(DONE + TP * P, device=device, dtype=torch.int32)
    _launch(mx, hidden, table, flags.data_ptr())
    torch.cuda.current_stream(device).synchronize()


@dataclass(frozen=True)
class Fan:
    """The model owns the peer allocation. Its table survives graph recapture."""

    mx: Head
    addresses: torch.Tensor
    local: int
    logits: torch.Tensor
    peer: PeerBuffer

    def project(self, lm, hidden):
        self.mx._check(lm.weight, hidden, ROWS)
        if (
            not hidden.is_cuda
            or not torch.cuda.is_current_stream_capturing()
            or not _layout(lm, self.mx.rank, hidden.device)
            or not self.peer.local
        ):
            raise RuntimeError("Kimi TP8 target graph lost its static layout")
        _launch(self.mx, hidden, self.addresses, self.local)
        return self.logits


def _prepare(mx, lm, runner, rank, offset):
    device = runner.epoch.device
    peer = runner.peers
    addresses = peer.addresses
    if (
        type(mx) is not Head
        or rank != runner.rank
        or rank != mx.rank
        or not 0 <= rank < TP
        or runner.world != TP
        or runner.dcp != 1
        or offset <= 0
        or offset != runner.head_offset
        or offset % 256
        or not peer.local
        or peer.local % 256
        or peer.bytes.device != device
        or peer.bytes.dtype != torch.uint8
        or peer.bytes.data_ptr() != peer.local
        or peer.bytes.shape != (offset + 4 * WORDS,)
        or not peer.bytes.is_contiguous()
        or peer.rank != rank
        or addresses.device != device
        or addresses.dtype != torch.int64
        or addresses.shape != (TP,)
        or not addresses.is_contiguous()
        or not _layout(lm, rank, device)
        or torch.cuda.is_current_stream_capturing()
    ):
        raise ValueError("Expected the admitted TP8 MX target and peer tail")
    mx._check(lm.weight, lm.weight[:ROWS], ROWS)
    table = runner.head_peers
    if (
        table is None
        or table.shape != addresses.shape
        or table.device != device
        or table.dtype != torch.int64
        or not table.is_contiguous()
        or table.data_ptr() % 8
        or not torch.equal(table, addresses + offset)
    ):
        raise ValueError("Kimi target address table changed")
    targets = table.tolist()
    ordered = sorted(targets)
    if (
        targets[rank] != peer.local + offset
        or any(addr <= offset or addr % 256 for addr in targets)
        or any(y - x < WORDS * 4 for x, y in zip(ordered, ordered[1:]))
    ):
        raise ValueError("Invalid TP8 target addresses")
    _warm(mx, lm.weight[:ROWS])
    data = peer.bytes[offset + 4 * DATA :].view(torch.bfloat16).view(ROWS, TP * N)
    return Fan(mx, table, peer.local + offset, data, peer)


def setup(linear, tp):
    """Called before entering the one FULL capture. Never use on eager."""
    group = tp.cpu_group
    if not tp_agree(os.getenv("K31_HEAD_FAN") == "1", group):
        return None
    runner = getattr(getattr(linear, "specialized_decode", None), "runner", None)
    offset = tp_min(getattr(runner, "head_offset", 0), group)
    candidate = None
    try:
        candidate = _prepare(
            linear._k31_mx_head, linear.lm_head, runner, tp.rank_in_group, offset
        )
    except Exception as err:
        logger.warning("K31_HEAD_FAN unavailable on this rank (%s)", err)
    if not tp_agree(candidate is not None, group):
        logger.info("K31_HEAD_FAN disabled across TP")
        return None
    assert candidate is not None
    logger.info("K31_HEAD_FAN=1 ready for TP8 target")
    return candidate

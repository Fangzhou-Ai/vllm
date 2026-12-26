# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Optional MXFP8 local DSpark context projection on the terminal branch."""

from contextlib import contextmanager
from dataclasses import dataclass

import torch

from vllm.models.kimi_k3.amd.specialized_decode.levers.mx_head import _stamp

N, K, PARTS = 896, 35840, 7
ACT = 8 * K // 4
_CODES = PARTS * N * 8 * 8 * 4
_STEPS = 35 // PARTS


def _pack(weight):
    """Split K seven ways. Each MFMA uses two 16-element fragments."""
    if (
        weight.shape != (N, K)
        or weight.dtype != torch.bfloat16
        or weight.requires_grad
        or weight.is_neg()
        or not weight.is_contiguous()
    ):
        raise ValueError("Expected static contiguous BF16 DSpark context weights")
    x = weight.view(56, 16, PARTS, _STEPS, 8, 4, 32).float()
    exp = (x.abs().amax(-1) / 448.0).log2().ceil().clamp_(-126, 126)
    x.div_(exp.exp2().unsqueeze(-1)).clamp_(-448.0, 448.0)
    raw = x.to(torch.float8_e4m3fn).view(torch.uint8)
    values = raw.view(56, 16, PARTS, _STEPS, 8, 2, 4, 16).permute(
        3, 2, 0, 4, 5, 6, 1, 7
    )
    codes = torch.full(
        (56, 16, PARTS, 8, 8, 4), 127, dtype=torch.uint8, device=weight.device
    )
    codes[:, :, :, :_STEPS] = (exp + 127).to(torch.uint8)
    scales = codes.view(56, 16, PARTS, 2, 4, 8, 4).permute(3, 2, 0, 5, 6, 1, 4)
    return torch.cat([values.reshape(-1), scales.reshape(-1)])


@dataclass(frozen=True)
class ContextBank:
    source: torch.Tensor
    bank: torch.Tensor
    source_stamp: tuple
    bank_stamp: tuple

    def valid(self, weight):
        return (
            self.source is weight
            and weight.shape == (N, K)
            and weight.is_contiguous()
            and weight.dtype == torch.bfloat16
            and not weight.requires_grad
            and not weight.is_neg()
            and _stamp(weight) == self.source_stamp
            and self.bank.device == weight.device
            and self.bank.dtype == torch.uint8
            and self.bank.shape == (N * K + _CODES,)
            and self.bank.is_contiguous()
            and self.bank.data_ptr() % 16 == 0
            and _stamp(self.bank) == self.bank_stamp
        )

    @contextmanager
    def parts(self, weight, x):
        """Keep the operands live from pack through the ordered FP32 sum."""
        import flydsl.expr as fx
        from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

        from vllm.models.kimi_k3.amd.specialized_decode.draft.mx_context import kernels

        if not (
            self.valid(weight)
            and x.shape == (8, K)
            and x.dtype == torch.bfloat16
            and x.is_contiguous()
            and not x.is_neg()
            and x.data_ptr() % 8 == 0
            and x.is_cuda
            and x.device == weight.device
            and x.device.index == torch.accelerator.current_device_index()
        ):
            raise RuntimeError("DSpark context projection lost its static layout")
        pack, _, combine = kernels()
        stream = fx.Stream(torch.cuda.current_stream())
        work = x.new_empty((ACT + 8 * K // 32,), dtype=torch.int32)
        partial = x.new_empty((PARTS, 8, N), dtype=torch.float32)
        out = x.new_empty((8, N))
        _run_compiled(pack, x.data_ptr(), work.data_ptr(), stream)
        yield (work.data_ptr(), self.bank.data_ptr(), partial.data_ptr()), out
        _run_compiled(combine, partial.data_ptr(), out.data_ptr(), stream)

    def project(self, weight, x):
        import flydsl.expr as fx
        from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

        from vllm.models.kimi_k3.amd.specialized_decode.draft.mx_context import kernels

        with self.parts(weight, x) as ((work, bank, partial), out):
            _, project, _ = kernels()
            stream = fx.Stream(torch.cuda.current_stream())
            _run_compiled(project, work, bank, bank + N * K, partial, stream)
        return out


def prepare(fc):
    # The capture helper is temporary. Keep the bank alive on the same
    # module as the immutable source weight for the whole graph lifetime.
    weight = fc.weight
    if (
        not weight.is_cuda
        or torch.cuda.is_current_stream_capturing()
        or weight.device.index != torch.accelerator.current_device_index()
        or torch.cuda.get_device_properties(weight.device).gcnArchName.split(":")[0]
        != "gfx950"
    ):
        return None
    cached = getattr(fc, "_sd_mx_context", None)
    if cached is not None:
        if isinstance(cached, ContextBank) and cached.valid(weight):
            return cached
        return None
    bank = _pack(weight)
    cached = ContextBank(weight, bank, _stamp(weight), _stamp(bank))
    fc._sd_mx_context = cached
    return cached

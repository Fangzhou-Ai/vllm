# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exact gfx950 KDA projection test including DMA and scale-byte selection."""

from types import SimpleNamespace

import pytest
import torch


def _projection_probe():
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from aiter.ops.flydsl.kernels import buffer_ops as bo
    from flydsl.expr import gpu
    from flydsl.expr.typing import Int64

    from vllm.models.kimi_k3.amd.specialized_decode.mono import run
    from vllm.models.kimi_k3.amd.specialized_decode.mono.attention import kda
    from vllm.models.kimi_k3.amd.specialized_decode.mono.common.ops import rsrc

    key = SimpleNamespace(mx_input=1, reorder=0)

    @fx.struct
    class Tile:
        dma: fx.Array[fx.Int32, 16384, 16]

    @flyc.kernel(name="k31_test_pack_mx_x", known_block_size=[256, 1, 1])
    def encode(x: Int64, dst: Int64):
        task = fx.block_idx.x
        tid = fx.thread_idx.x
        t, cc = tid // 32, tid % 32 * 4
        at = t * 7168 + task * 128 + cc
        y = [kda.ld_f32(x, at + j) for j in range(4)]
        kda.store_mx_x(dst, task, t, cc, y)

    @flyc.kernel(name="k31_test_mx_input", known_block_size=[512, 1, 1])
    def project(x: Int64, w: Int64, out: Int64):
        tid = fx.thread_idx.x
        lane, wave = tid % 64, tid // 64
        alloc = fx.SharedAllocator()
        dma = alloc.allocate(Tile).peek().dma.ptr
        c = {
            "lane": lane,
            "wave": wave,
            "bid": fx.block_idx.x + run.NA,
            "dma": dma,
            "xbuf": x,
            "args": {"w_in": w},
        }
        run.dma_prime(c, key, w, dma)
        a = run.mx_input_weight(c, fx.Int32(0))
        b = run.mx_input_weight(c, fx.Int32(1))
        gpu.barrier()
        u, v = run.mx_input_gemv(c, run.mx_x(c), a, b)
        bo.buffer_store(u, rsrc(out), tid * 4)
        bo.buffer_store(v, rsrc(out), tid * 4 + 2048)

    @flyc.jit
    def launch(x: Int64, scratch: Int64, w: Int64, out: Int64, stream: fx.Stream):
        encode(x, scratch).launch(grid=(56,), block=(256,), stream=stream)
        project(scratch, w, out).launch(grid=(1,), block=(512,), stream=stream)

    return launch


def test_k1_mx_projection_gfx950():
    if not torch.version.hip or not torch.cuda.is_available():
        pytest.skip("requires gfx950")
    if torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx950":
        pytest.skip("requires gfx950")

    import flydsl.expr as fx
    from vllm.v1.attention.ops.flydsl_kernels import _run_compiled

    from vllm.models.kimi_k3.amd.specialized_decode.runtime import mx_input as mx

    # All products and partial sums are exactly representable. Each token
    # selects one K chunk per wave. Test all scale bytes including the two
    # chunks that arrive in LDS, with distinct scales in adjacent groups.
    rng = torch.Generator().manual_seed(391)
    w = torch.randint(-2, 3, (32, 56, 4, 32), generator=rng)
    w = (w * torch.tensor([1, 4, 2, 8])[:, None]).float()
    x = torch.zeros(8, 7, 8, 8, 16)
    t = torch.arange(8)
    x[t, t % 7, :, :, 0] = torch.tensor([1.0, -1.0, 2.0, -2.0, 4.0, -4.0, 8.0, -8.0])
    x = x.reshape(8, 7168)
    expected = x @ w.reshape(32, 7168).T

    buf = torch.empty(
        mx.PREFIX_BYTES + mx.EXTRA_BYTES, dtype=torch.uint8, device="cuda"
    )
    payload = buf[mx.PREFIX_BYTES : mx.PREFIX_BYTES + mx.PAYLOAD_BYTES]
    codes = buf[mx.PREFIX_BYTES + mx.PAYLOAD_BYTES :]
    assert mx._pack_part(
        w.bfloat16().cuda().view(2, 16, 7168),
        payload.view(-1, 7, 8, 2, 4, 16, 16)[:2],
        codes.view(-1, 2, 8, 4, 16, 4)[:2],
    )
    x = x.cuda()
    scratch = torch.empty(16128, dtype=torch.int32, device="cuda")
    out = torch.empty(2, 8, 4, 16, 4, dtype=torch.float32, device="cuda")
    _run_compiled(
        _projection_probe(),
        x.data_ptr(),
        scratch.data_ptr(),
        buf.data_ptr(),
        out.data_ptr(),
        fx.Stream(torch.cuda.current_stream()),
    )
    result = out.cpu().sum(1).permute(2, 0, 1, 3).reshape(16, 32)
    assert torch.equal(result, expected.repeat(2, 1))

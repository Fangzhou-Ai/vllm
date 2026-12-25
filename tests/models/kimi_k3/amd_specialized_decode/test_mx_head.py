# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU validation of the gfx950 output projection's physical panel."""

import pytest
import torch

from vllm.models.kimi_k3.amd.specialized_decode.levers.mx_head import (
    HEAD_BYTES,
    X_WORDS,
    Head,
    K,
    N,
    _partition,
    _stamp,
    _tile,
)


def test_mx_vocabulary_partition():
    assert HEAD_BYTES == 145 * (1 << 20)
    assert X_WORDS * 4 == 119 * 1024
    for rank in range(8):
        base = rank * N
        assert _partition(rank, base, base + N)
        assert not _partition(rank, base - 1, base + N)
        assert not _partition(rank, base, base + N - 1)
        assert not _partition(rank, base + N, base + 2 * N)
    assert not _partition(-1, -N, 0)
    assert not _partition(8, 8 * N, 9 * N)


def test_mx_vocabulary_physical_words():
    # Distinct scale per 32 consecutive columns. Cover the two tile
    # endpoints, every lane group and the scale-word byte boundary.
    w = torch.arange(160 * K).view(160, K)
    src = (((w % 17) - 8).float() * (2.0 ** ((w // 32) % 4))).bfloat16()
    src[0].zero_()
    pay, codes = _tile(src)
    assert pay.shape == (7, 5, 2, 8, 2, 4, 16, 16)
    assert codes.shape == (2, 5, 2, 8, 4, 16, 4)
    assert (codes[1, ..., 3] == 127).all()
    assert (pay[:, :, 0, :, :, :, 0, :][0, 0] == 0).all()
    for step in (0, 3, 4, 6):
        for tile, g, wave in ((0, 0, 0), (1, 4, 7)):
            ix = (step * 8 + wave) * 128
            orig = src[
                tile * 80 + g * 16 : tile * 80 + g * 16 + 16, ix : ix + 128
            ].float()
            ex = (
                (orig.view(16, 4, 32).abs().amax(-1) / 448)
                .log2()
                .ceil()
                .clamp(-126, 126)
            )
            code = codes[step // 4, g, tile, wave, :, :, step % 4]
            assert torch.equal(code.T, (ex + 127).byte())
            for half in (0, 1):
                for d in range(4):
                    off = half * 64 + d * 16
                    scale = ex[:, off // 32].exp2()
                    actual = pay[step, g, tile, wave, half, d]
                    ref = (orig[:, off : off + 16] / scale[:, None]).to(
                        torch.float8_e4m3fn
                    )
                    assert torch.equal(actual, ref.view(torch.uint8))
    for bad in (src[:79], src[:, :-1], src.float(), src.T):
        with pytest.raises(ValueError):
            _tile(bad)


def test_mx_vocabulary_owner():
    w = torch.empty((N, K), dtype=torch.bfloat16)
    hold = torch.empty(HEAD_BYTES, dtype=torch.uint8)
    x = torch.zeros((8, K), dtype=torch.bfloat16)
    head = Head(w, hold, _stamp(w), _stamp(hold), 0)
    head._check(w, x, 8)
    head._check(w, x[:7], 7)
    for bad in (x.float(), x[:, :-1], x.T.contiguous().T, x[:6], x[:7]):
        with pytest.raises(RuntimeError):
            head._check(w, bad, 8)
    with pytest.raises(RuntimeError):
        head._check(w.view_as(w), x, 8)
    with pytest.raises(RuntimeError):
        head._check(w, x[:6], 6)
    hold[0].zero_()
    with pytest.raises(RuntimeError):
        head._check(w, x, 8)
    head = Head(w, hold, _stamp(w), _stamp(hold), 0)
    w[0, 0].zero_()
    with pytest.raises(RuntimeError):
        head._check(w, x, 8)

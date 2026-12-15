# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Which decode steps belong to the mono decode kernel (`--monokernel`), the one
place the mono runtime and the `amd_kernels` routes read it from. Plain Python
(no FlyDSL), so the routes can import it without building anything.

- `mono_max_rows()`: the widest step the mono launch is built for
  (`VLLM_ERGO_MONO_MAX_ROWS`, default `MAX_ROWS`, at most the launch's
  `layout.MAX_TOKENS`).
- `akr_mono_rows()`: the route gate. Steps of at most this many rows are left
  to the mono kernel and the routes serve the larger ones: the mono max rows
  with `kernel_config.monokernel`, 0 (the routes serve every size) without it.
  `VLLM_ERGO_AKR_MONO_ROWS` overrides it (experiments only).
"""

import os

from . import layout as L

# Every width the launch is built for by default: with the attention front
# and the KV insert it beats the stock path at 9-16 rows too (CI image,
# AgentX c8: 16 rows +2.6 % throughput / +7.9 % P90 interactivity).
MAX_ROWS = 16

_monokernel: bool | None = None
_akr_rows: int | None = None


def configure(vllm_config) -> None:
    """Fix the gate from the model's config (the model's `__init__`, before any
    route reads it)."""
    global _monokernel, _akr_rows
    _monokernel = bool(vllm_config.kernel_config.monokernel)
    _akr_rows = _resolve(_monokernel)


def monokernel() -> bool:
    """`kernel_config.monokernel` of the configured (or current) vLLM config."""
    if _monokernel is not None:
        return _monokernel
    from vllm.config import get_current_vllm_config_or_none

    cfg = get_current_vllm_config_or_none()
    return cfg is not None and bool(cfg.kernel_config.monokernel)


def mono_max_rows() -> int:
    return max(
        0, min(int(os.environ.get("VLLM_ERGO_MONO_MAX_ROWS", MAX_ROWS)), L.MAX_TOKENS)
    )


def _resolve(mono: bool) -> int:
    env = os.environ.get("VLLM_ERGO_AKR_MONO_ROWS")
    if env is not None and env != "":
        return int(env)
    return mono_max_rows() if mono else 0


def akr_mono_rows() -> int:
    """The `amd_kernels` routes' gate: decode steps of at most this many rows
    are the mono kernel's."""
    if _akr_rows is not None:
        return _akr_rows
    return _resolve(monokernel())

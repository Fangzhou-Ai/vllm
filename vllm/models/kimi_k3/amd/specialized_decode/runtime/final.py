# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Optional K3.1 DSA 91 K2 plus DSA 92 scored projection at C1."""

import os
from dataclasses import replace
from typing import Any, NamedTuple

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)


class FinalJoin(NamedTuple):
    owner: Any
    consumer: Any
    key: Any
    exit_scratch: torch.Tensor


def _candidate(runner, by, aux):
    from vllm.models.kimi_k3.amd.specialized_decode.mono import run
    from vllm.models.kimi_k3.amd.specialized_decode.mono.abi import PEER_HEAD
    from vllm.models.kimi_k3.amd.specialized_decode.mono.attention import dsa_pre
    from vllm.models.kimi_k3.amd.specialized_decode.runtime import pull
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.dsa import DsaM1Layer
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.layers import _k2_key
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.runs import (
        KdaRun,
        _can_share,
    )

    head, first, last = by.get(88), by.get(91), by.get(92)
    if not (
        sorted(aux) == [76, 80, 84, 88, 92]
        and isinstance(head, KdaRun)
        and head.exit_key is not None
        and run.use_exit_regs(head.exit_key)
        and head.exit_layer is first
        and head.exit_key.share_off == runner.share_off
        and head.owner.k1s is not None
        and type(runner.pull) is pull.PullRows
        and runner.pull.fused
        and runner.peers.bytes.numel()
        >= PEER_HEAD
        + runner.share_off
        + (len(dsa_pre.SHARE_LAYERS) + 1) * dsa_pre.SHARE_BYTES
        and all(
            type(op) is DsaM1Layer
            and op.runner is runner
            and op.next_run is None
            and op.chunks == [(0, 8, i)]
            and op.layer.layer_idx == i
            and not op.layer.is_block_write_layer
            and op.pair_iq
            and op.score_ctas == 256
            and pull.supports(op, runner)
            for i, op in ((91, first), (92, last))
        )
        and last.tiled_pre is not None
        and _can_share(
            92, last.tiled_pre.get("w_qkv"), runner.scratch.device, final=True
        )
    ):
        return None
    pre = last._pre_key(True, score=True)
    key = replace(
        head.exit_key,
        final_join=True,
        exit_pre=pre.iw_scale,
        snapshot=0,
        k2tile=0,
        ar_ahead=0,
        # This one-row launch reads DSA 91's original weight descriptors.
        # The preceding group's packed scales belong to layers 87–90.
        ug_scale=0,
        w2_scale=0,
        o_tile=0,
        owner_final=0,
        final_sync=0,
        route_grid=0,
        route_mantissa=0,
        route_tilt=0,
        w2_group=0,
        premix_at=0,
        early_lse=0,
        mx_input=0,
        mx_gate=0,
        up_front=0,
    )
    entry = _k2_key(first.layer, runner, 8, False, True, first.key, uv_bf16=True)
    if (
        key.nblocks != 8
        or key.bw
        or pre.iw_scale <= 0
        or run.exit_build(key) != pre
        or run.entry_key(key) != replace(entry, m1b_off=0, reduce=False, dsa_pull=True)
        or head.owner.k1s.nbytes < run.k1s_bytes(key)
        or head.exit_scratch.nbytes < dsa_pre.scratch_bytes(pre)
    ):
        return None
    return FinalJoin(head.owner, last, key, head.exit_scratch)


class TerminalJoin(NamedTuple):
    """DSA 92 owns a private descriptor and reuses the previous launch's scratch."""

    owner: Any
    key: Any
    fc_key: Any = None

    def launch(self, op, call, core, prefix, bank, m1b, attn):
        from vllm.models.kimi_k3.amd.specialized_decode.levers import context_cat
        from vllm.models.kimi_k3.amd.specialized_decode.mono import run
        from vllm.models.kimi_k3.amd.specialized_decode.runtime.layers import _k2

        # The call owns both score tensors until this stream consumes them.
        call.finish(attn, inline=True)
        runner = op.runner
        out = torch.empty_like(prefix)
        entry = _k2(
            op.layer,
            runner,
            core,
            prefix,
            bank,
            m1b_in=m1b,
            dsa=op.key,
            dsa_in=attn,
            defer_final=True,
            join_key=self.key,
            terminal_out=out,
        )
        table = self.owner.tables.take()
        # Use the ordinary terminal key unless capture has supplied a
        # validated local projection. The K2 row and TP protocol are identical.
        with context_cat.overlap(
            call, terminal=True, split=self.fc_key is not None
        ) as slots:
            key = self.key
            rows = [entry.row]
            if slots is not None:
                assert self.fc_key is not None and len(slots) == 3
                rows.append([*slots, *([0] * (run.ROW_WORDS - 3))])
                key = self.fc_key
            self.owner.tables.defer(table, rows)
            run.run_launch(
                key,
                table=table,
                nlayers=1,
                k1s=self.owner.k1s,
                **runner.launch_args(),
                **runner.peer_args(),
            )
        return out


def _terminal(final):
    from vllm.models.kimi_k3.amd.specialized_decode.mono import run
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.layers import _k2_key

    last, scratch = final.consumer, final.owner.k1s
    runner = last.runner
    key = replace(
        final.key,
        final_join=False,
        terminal=True,
        exit_pre=0.0,
        exit_regs=0,
        share_off=0,
    )
    entry = _k2_key(last.layer, runner, 8, False, True, last.key, uv_bf16=True)
    if (
        not run.can_terminal(key)
        or getattr(runner, "k2_tl", None) is not None
        or run.entry_key(key) != replace(entry, m1b_off=0, reduce=False, dsa_pull=True)
        or scratch.dtype != torch.uint8
        or scratch.device != runner.scratch.device
        or not scratch.is_contiguous()
        or scratch.data_ptr() % 256
        or scratch.nbytes < run.k1s_bytes(key)
    ):
        return None
    return TerminalJoin(final.owner, key)


def configure_final(runner, by, cpu, aux):
    """Only after successful admission of the preceding shared TP8 exit."""
    from vllm.models.kimi_k3.amd.specialized_decode.mono import run
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.peer import tp_agree
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.runs import compile_run

    if not tp_agree(os.getenv("K31_FINAL_JOIN") == "1", cpu):
        return
    try:
        final = _candidate(runner, by, aux)
        if final is not None:
            compile_run(run, final.key)
    except Exception as exc:
        logger.warning("K31_FINAL_JOIN setup failed (%s)", exc)
        final = None
    if tp_agree(final is not None, cpu):
        by[91].final_join = final
        logger.info("K31_FINAL_JOIN compiled DSA 91 through DSA 92 scoring")
        if not tp_agree(os.getenv("K31_TERMINAL_PAIR4") == "1", cpu):
            return
        try:
            terminal = _terminal(final)
            if terminal is not None:
                compile_run(run, terminal.key)
        except Exception as exc:
            logger.warning("K31_TERMINAL_PAIR4 setup failed (%s)", exc)
            terminal = None
        if tp_agree(terminal is not None, cpu):
            by[92].terminal_join = terminal
            logger.info("K31_TERMINAL_PAIR4 compiled DSA 92 selector and K2")
            assert terminal is not None
            if not tp_agree(
                os.getenv("K31_TERMINAL_FC") == "1"
                and os.getenv("K31_MX_CONTEXT") == "1"
                and run.use_terminal_k2(terminal.key),
                cpu,
            ):
                return
            try:
                fc_key = replace(terminal.key, local_fc=True)
                compile_run(run, fc_key)
            except Exception as exc:
                logger.warning("K31_TERMINAL_FC setup failed (%s)", exc)
                fc_key = None
            if tp_agree(fc_key is not None, cpu):
                by[92].terminal_join = terminal._replace(fc_key=fc_key)
                logger.info("K31_TERMINAL_FC compiled DSA 92 with local context")


class FinalPending:
    """Retain both entry and snapshot owners until DSA 92 has allocated
    its outputs. Consume the deferred selector exactly once, even when the
    next step needs the original K2 and separate projection.
    """

    def __init__(self, producer, call, core, prefix, bank, m1b, attn):
        self.head = producer.final_join
        self.consumer = self.head.consumer
        self.producer = producer
        self.call = call
        self.inputs = (core, prefix, bank)
        self.m1b = m1b
        self.attn = attn
        self.snapshots: tuple[torch.Tensor, ...] = ()
        # D1a validates its delta argument. The joined build instead
        # consumes FINAL inside the launch and writes snapshot five.
        self.out = torch.empty_like(prefix)

    def with_context(self, model, step, outputs, prefix, dest, prior):
        if (
            len(prior) != 4
            or self.inputs[1] is not prefix
            or step.kernels.get(92) is not self.consumer
        ):
            raise RuntimeError("Kimi final DSA consumer changed during capture")
        self.snapshots = (*prior, dest)
        self.context = model, step, outputs
        return self

    def _consume(self, inline):
        from vllm.models.kimi_k3.amd.specialized_decode.runtime.layers import _k2

        self.call.finish(self.attn, inline=inline)
        return _k2(
            self.producer.layer,
            self.producer.runner,
            *self.inputs,
            m1b_in=self.m1b,
            dsa=self.producer.key,
            dsa_in=self.attn,
            defer_final=inline,
            join_key=self.head.key if inline else None,
        )

    def materialize(self):
        delta = self._consume(False)
        torch.add(self.inputs[1], delta, out=self.snapshots[-1])
        return delta

    def emit(self, pre, fields):
        from vllm.models.kimi_k3.amd.specialized_decode.levers import context_cat
        from vllm.models.kimi_k3.amd.specialized_decode.mono import run
        from vllm.models.kimi_k3.amd.specialized_decode.mono.attention import dsa_pre

        owner, consumer, key, scratch = self.head
        runner = consumer.runner
        params = dict(zip(dsa_pre.EXIT_FIELDS, fields, strict=True))
        _, prefix, bank = self.inputs
        model, step, outputs = self.context
        if (
            pre != run.exit_build(key)
            or params["layer"] != 92
            or params["score_row"] != runner.rank
            or params["scratch"] != scratch.data_ptr()
            or params["w_qkv"] != consumer.tiled_pre["w_qkv"].data_ptr()
            or key.share_off != runner.share_off
            or params["prefix"] != prefix.data_ptr()
            or params["blocks"] != bank.data_ptr()
            or params["blk_sm"] != bank.stride(0)
            or params["blk_sr"] != bank.stride(1)
            or not context_cat._layout(
                prefix,
                self.out,
                bank,
                model.output_attn_res_norm.weight,
                model.output_attn_res_proj.weight.squeeze(0),
                outputs[0] if outputs is not None else torch.empty_like(prefix),
                self.snapshots,
            )
        ):
            raise RuntimeError("Kimi final DSA layout changed during capture")
        entry = self._consume(True)
        if entry.row[run.ROW_FIELDS.index("slot")] != 91:
            raise RuntimeError("Kimi final DSA requires the layer 91 entry")
        packed = prefix.new_empty((8, 35840))
        row = fields + [0] * (run.ROW_WORDS - len(fields))
        snap = [x.data_ptr() for x in (*self.snapshots, packed)]
        table = owner.tables.take()
        owner.tables.defer(table, [entry.row, row, snap + [0] * (run.ROW_WORDS - 6)])
        run.run_launch(
            key,
            table=table,
            nlayers=1,
            k1s=owner.k1s,
            **runner.launch_args(),
            **runner.peer_args(),
        )
        # FC overlap is optional and local. A declined branch cannot change
        # the TP launch order or the contents of any of the five outputs.
        ctx = context_cat._active.get()
        if (
            outputs is not None
            and ctx is not None
            and ctx.middle is not None
            and self.snapshots[4] is outputs[1][4]
        ):
            ctx.middle.arm(
                model,
                step,
                outputs,
                prefix,
                self.out,
                bank,
                self.snapshots[:4],
                packed=packed,
            )

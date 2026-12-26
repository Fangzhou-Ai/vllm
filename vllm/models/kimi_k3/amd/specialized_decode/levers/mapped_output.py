# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Optional eager TP8 C1 delivery to coherent host storage.

Each AsyncOutput owns its row through its last CPU read. The submitter can
reuse that row only after the client is gone AND its recorded event completed.
No host pointer is captured, no destructor calls HIP and no rank waits on a
peer to acquire a row.
"""

import ctypes as C
import functools
import os
import threading
import weakref

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)
_ROWS = 8
_BYTES = 128
_FLAGS = 2 | 0x40000000  # hipHostMallocMapped | hipHostMallocCoherent
_LOCK = threading.Lock()
_banks: dict[torch.device, "_Bank"] = {}
_installed = False


def _check(status):
    if status:
        raise RuntimeError(f"HIP mapped output status {status}")


def _allocate(device):
    from vllm.utils.system_utils import find_loaded_libraries
    from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor

    # Use only the unique runtime that is already loaded by this worker.
    (path,) = find_loaded_libraries("libamdhip64")
    hip = C.CDLL(path, mode=os.RTLD_NOLOAD)
    ptr, alias, flags = C.c_void_p(), C.c_void_p(), C.c_uint()
    size = _ROWS * _BYTES
    _check(hip.hipHostMalloc(C.byref(ptr), C.c_size_t(size), C.c_uint(_FLAGS)))
    try:
        _check(hip.hipHostGetFlags(C.byref(flags), ptr))
        _check(hip.hipHostGetDevicePointer(C.byref(alias), ptr, C.c_uint(0)))
        if flags.value != _FLAGS or not ptr.value or ptr.value % 16:
            raise RuntimeError("Expected aligned coherent mapped memory")
        data = (C.c_ubyte * size).from_address(ptr.value)
        cpu = torch.frombuffer(data, dtype=torch.uint8).view(_ROWS, _BYTES)
        gpu = get_accelerator_view_from_cpu_tensor(cpu)
        if (
            not cpu.is_pinned()
            or gpu.device != device
            or gpu.data_ptr() != alias.value
            or gpu.data_ptr() % 16
            or gpu.dtype != cpu.dtype
            or gpu.shape != cpu.shape
            or not gpu.is_contiguous()
        ):
            raise RuntimeError("Invalid device mapping")
        arrays = cpu.numpy()
        slots = [
            _Slot(
                (row[:64].view(torch.int64), row[64:68].view(torch.int32)),
                (a[:64].view("int64").reshape(1, 8), a[64:68].view("int32")),
            )
            for row, a in zip(gpu, arrays, strict=True)
        ]
        return _Bank(slots, hip, ptr)
    except BaseException:
        _check(hip.hipHostFree(ptr))
        raise


class _Slot:
    def __init__(self, device, host):
        self.device = device
        self.host = host
        self.owner = self.event = None

    def available(self):
        # An unrecorded event can report success. Do not query it.
        return self.owner is None or (
            self.owner() is None and self.event is not None and self.event.query()
        )


class _Bank:
    def __init__(self, slots, hip, ptr):
        self.slots, self.hip, self.ptr = slots, hip, ptr
        self.index = 0
        self.stopped = self.retired = False

    def reserve(self, owner):
        if self.stopped or self.retired:
            return None
        for _ in self.slots:
            slot = self.slots[self.index]
            self.index = (self.index + 1) % len(self.slots)
            if slot.available():
                slot.event = None
                slot.owner = owner
                return slot
        return None

    def release(self):
        # Retirement follows the stock worker's successful device drain.
        # A queued reader can outlive that drain, even for a cancelled request.
        if not self.retired or any(
            s.owner is not None and s.owner() is not None for s in self.slots
        ):
            return False
        self.retired = False  # Never retry an ambiguous driver failure.
        self.slots.clear()
        _check(self.hip.hipHostFree(self.ptr))
        return True


def warmup(runner, shape, kernel, args, options):
    """Admission is rank-local. Never allocate or compile in the measured path."""
    device = runner.main_stream.device
    if (
        not _installed
        or shape[1] < 1
        or shape[0] < shape[1] + 9
        or runner.parallel_config.tensor_parallel_size != 8
        or torch.cuda.is_current_stream_capturing()
    ):
        return
    with _LOCK:
        previous = _banks.get(device)
        if previous is not None:
            if not previous.release():
                return
            del _banks[device]
        try:
            bank = _allocate(device)
        except (RuntimeError, AttributeError, ValueError, OSError) as exc:
            logger.warning("K31_MAPPED_OUTPUT unavailable: %s", exc)
            return
        try:
            kernel.warmup(
                *bank.slots[0].device, *args, **options, grid=(1, shape[0], 17)
            )
        except Exception:
            # warmup never launches or captures the destination.
            bank.retired = True
            bank.release()
            logger.warning("K31_MAPPED_OUTPUT warmup failed", exc_info=True)
            return
        _banks[device] = bank
        runner._sd_host_output = (bank, shape)
        logger.info("K31_MAPPED_OUTPUT ready, 8 coherent rows")


def _eligible(output, sampled, count, rejected, main):
    streams = output._deferred_streams
    sampler = output.sampler_output
    return (
        streams is not None
        and streams[0] == main
        and sampler.sampled_token_ids is sampled
        and sampler.num_sampled is count is output.num_sampled_tokens
        and sampler.num_rejected is rejected
        and sampled.shape == (1, 8)
        and sampled.dtype == torch.int64
        and count.shape == (1,)
        and count.dtype == torch.int32
        and sampled.device == count.device == main.device
        and sampled.is_contiguous()
        and count.is_contiguous()
        and sampler.logprobs_tensors is None
        and sampler.num_nans is None
        and sampler.sampling_mask_tensors is None
        and output.pending_aux_output is None
        and not output.model_runner_output.prompt_logprobs_dict
        and not output.model_runner_output.prompt_token_id_logprobs_dict
        and torch.cuda.current_stream() == main
        and not torch.cuda.is_current_stream_capturing()
    )


def reserve(runner, shape, sampled, count, rejected):
    owner = getattr(rejected, "_sd_host_reader", None)
    if owner is None:
        return None
    del rejected._sd_host_reader
    output = owner()
    bank, expected = runner._sd_host_output
    main = runner.main_stream
    if (
        output is None
        or shape != expected
        or not _eligible(output, sampled, count, rejected, main)
    ):
        return None
    with _LOCK:
        slot = bank.reserve(owner)
    if slot is None:
        return None
    return output, (slot, sampled, count, rejected, main, output.copy_event)


def _link(stock):
    @functools.wraps(stock)
    def init(output, *args, **kwargs):
        stock(output, *args, **kwargs)
        if output._deferred_streams is not None:
            rejected = output.sampler_output.num_rejected
            if hasattr(rejected, "_sd_query_batch"):
                rejected._sd_host_reader = weakref.ref(output)

    return init


def _deliver(stock):
    @functools.wraps(stock)
    def on_draft_prepared(output):
        row = getattr(output, "_sd_host_row", None)
        if row is None:
            return stock(output)
        del output._sd_host_row
        slot, sampled, count, rejected, main, event = row
        if (
            slot.owner() is not output
            or slot.event is not None
            or output.copy_event is not event
            or not _eligible(output, sampled, count, rejected, main)
        ):
            # A different stream or changed operands cannot certify completion.
            # Keep the reserved bytes quarantined until shutdown.
            return stock(output)
        # The CPU reader can already be inside hipEventSynchronize when
        # the prep stream enqueues its wait. On ROCm, sharing the event
        # can then block the submitting thread until the read finishes.
        # Keep both markers on main, immediately after the mapped write.
        prep_ready = torch.cuda.Event()
        prep_ready.record(main)
        event.record(main)
        slot.event = event
        output.sampled_token_ids, output.num_sampled_tokens_np = slot.host
        output.logprobs_tensors = output.num_nans = output.sampling_mask_tensors = None
        output.prompt_logprobs_dict = {}
        output.prompt_token_id_logprobs_dict = {}
        rejected._draft_output_recorded = prep_ready
        output._deferred_streams = None
        logger.info_once("K31_MAPPED_OUTPUT published on the main stream")

    return on_draft_prepared


def _shutdown(stock):
    @functools.wraps(stock)
    def shutdown(runner):
        binding = getattr(runner, "_sd_host_output", None)
        if binding is None:
            return stock(runner)
        bank, _ = binding
        device = runner.main_stream.device
        with _LOCK:
            bank.stopped = True
        # GPUModelRunner.shutdown drains all streams before teardown.
        # Any error leaves the bank pinned and unusable.
        result = stock(runner)
        with _LOCK:
            del runner._sd_host_output
            bank.retired = True
            if bank.release():
                del _banks[device]
        return result

    return shutdown


def install(cls):
    from vllm.models.kimi_k3.amd.specialized_decode.levers import wrap
    from vllm.v1.worker.gpu.async_utils import AsyncOutput

    global _installed
    wrap(AsyncOutput, "__init__", _link)
    wrap(AsyncOutput, "on_draft_prepared", _deliver)
    wrap(cls, "shutdown", _shutdown)
    _installed = True

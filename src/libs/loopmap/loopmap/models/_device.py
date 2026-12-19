# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Cross-architecture PyTorch device capability and runtime helpers.

Supports NVIDIA CUDA, AMD ROCm (HIP), Intel XPU, Apple Silicon MPS, and CPU
without introducing hot-path overhead on NVIDIA SM80+ CUDA.
"""

from __future__ import annotations

import contextlib
import platform
from collections.abc import Iterator
from functools import lru_cache

import torch
import torch.nn.functional as F


def is_xpu_available() -> bool:
    """Return whether Intel XPU is compiled and has at least one device."""
    xpu = getattr(torch, "xpu", None)
    return bool(xpu is not None and xpu.is_available())


def is_mps_available() -> bool:
    """Return whether Apple Silicon MPS is available."""
    mps = getattr(torch.backends, "mps", None)
    return bool(mps is not None and mps.is_available())


def default_device() -> str:
    """Pick the best available PyTorch device string."""
    if torch.cuda.is_available():
        return "cuda"
    if is_xpu_available():
        return "xpu"
    if is_mps_available():
        return "mps"
    return "cpu"


def is_rocm_device(device: torch.device | None) -> bool:
    """Return whether ``device`` is an AMD ROCm (HIP) GPU."""
    return (
        device is not None
        and device.type == "cuda"
        and getattr(torch.version, "hip", None) is not None
    )


def is_nvidia_cuda_device(device: torch.device | None) -> bool:
    """Return whether ``device`` is an NVIDIA CUDA GPU."""
    return (
        device is not None
        and device.type == "cuda"
        and torch.cuda.is_available()
        and getattr(torch.version, "hip", None) is None
    )


def is_xpu_device(device: torch.device | None) -> bool:
    """Return whether ``device`` is an Intel XPU GPU."""
    return device is not None and device.type == "xpu" and is_xpu_available()


def is_mps_device(device: torch.device | None) -> bool:
    """Return whether ``device`` is an Apple Silicon MPS GPU."""
    return device is not None and device.type == "mps" and is_mps_available()


def is_accelerator_device(device: torch.device | None) -> bool:
    """Return whether ``device`` is a GPU/ML accelerator (CUDA/ROCm/XPU/MPS)."""
    return device is not None and device.type in ("cuda", "xpu", "mps")


def is_unified_memory_device(device: torch.device | None) -> bool:
    """Return whether host/device share unified physical RAM (Apple MPS)."""
    return device is not None and device.type == "mps"


def device_is_available(device_type: str) -> bool:
    """Return whether ``device_type`` has at least one usable device."""
    if device_type == "cuda":
        return bool(torch.cuda.is_available())
    if device_type == "xpu":
        return is_xpu_available()
    if device_type == "mps":
        return is_mps_available()
    return device_type == "cpu"


def device_count(device_type: str) -> int:
    """Return the visible device count for ``device_type``."""
    if device_type == "cuda":
        return (
            int(torch.cuda.device_count()) if torch.cuda.is_available() else 0
        )
    if device_type == "xpu":
        return int(torch.xpu.device_count()) if is_xpu_available() else 0
    if device_type == "mps":
        return 1 if is_mps_available() else 0
    return 1 if device_type == "cpu" else 0


def normalize_device(device: torch.device) -> torch.device:
    """Normalize an unindexed ``cuda``/``xpu`` device to its active index."""
    if device.type == "cuda" and device.index is None:
        if torch.cuda.is_available():
            return torch.device("cuda", torch.cuda.current_device())
        return torch.device("cuda", 0)
    if device.type == "xpu" and device.index is None:
        if is_xpu_available():
            return torch.device("xpu", torch.xpu.current_device())
        return torch.device("xpu", 0)
    return device


@contextlib.contextmanager
def device_context(device: torch.device) -> Iterator[None]:
    """Select ``device`` as the active accelerator context when supported."""
    if device.type == "cuda" and torch.cuda.is_available():
        with torch.cuda.device(device):
            yield
        return
    if device.type == "xpu" and is_xpu_available():
        with torch.xpu.device(device):
            yield
        return
    yield


def set_device(device: torch.device) -> None:
    """Set the current active device for ``cuda`` or ``xpu``."""
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.set_device(device)
    elif device.type == "xpu" and is_xpu_available():
        torch.xpu.set_device(device)


@lru_cache(maxsize=1)
def _probe_mps_bf16() -> bool:
    """Verify Apple Silicon MPS supports BF16 matmul and autocast."""
    if not is_mps_available():
        return False
    try:
        if not torch.amp.autocast_mode.is_autocast_available("mps"):
            return False
        x = torch.zeros(2, 4, device="mps", dtype=torch.bfloat16)
        w = torch.zeros(4, 4, device="mps", dtype=torch.bfloat16)
        y = F.linear(x, w)
        return y.dtype == torch.bfloat16
    except Exception:
        return False


def device_supports_bf16(device: torch.device | None) -> bool:
    """Return whether ``device`` natively supports BF16 compute & autocast."""
    if device is None:
        return False
    if device.type == "cuda":
        if not torch.cuda.is_available():
            return False
        if getattr(torch.version, "hip", None) is not None:
            return bool(torch.cuda.is_bf16_supported())
        idx = (
            torch.cuda.current_device()
            if device.index is None
            else device.index
        )
        major, _ = torch.cuda.get_device_capability(idx)
        return major >= 8
    if device.type == "xpu":
        if not is_xpu_available():
            return False
        fn = getattr(torch.xpu, "is_bf16_supported", None)
        return bool(fn()) if fn is not None else True
    if device.type == "mps":
        return _probe_mps_bf16()
    return False


def device_supports_fp16(device: torch.device | None) -> bool:
    """Return whether ``device`` supports fast FP16 compute & autocast."""
    if device is None:
        return False
    if device.type == "cuda":
        if not torch.cuda.is_available():
            return False
        if getattr(torch.version, "hip", None) is not None:
            return True
        idx = (
            torch.cuda.current_device()
            if device.index is None
            else device.index
        )
        major, _ = torch.cuda.get_device_capability(idx)
        return major >= 7
    if device.type == "xpu":
        return is_xpu_available()
    if device.type == "mps":
        return is_mps_available()
    return False


def device_compute_dtype(device: torch.device | None) -> torch.dtype | None:
    """Return the preferred low-precision compute dtype for ``device``."""
    if device_supports_bf16(device):
        return torch.bfloat16
    if device_supports_fp16(device):
        return torch.float16
    return None


def device_supports_fp64(device: torch.device | None) -> bool:
    """Return whether ``device`` supports native IEEE float64 ops."""
    if device is None:
        return True
    if device.type == "mps":
        return False
    if device.type == "xpu" and is_xpu_available():
        idx = (
            torch.xpu.current_device() if device.index is None else device.index
        )
        props = torch.xpu.get_device_properties(idx)
        return bool(getattr(props, "has_fp64", False))
    return True


def device_free_memory_bytes(
    device: torch.device, *, safety_margin_bytes: int
) -> int:
    """Estimate usable free accelerator memory in bytes after safety margin."""
    if device.type == "cuda" and torch.cuda.is_available():
        norm_dev = normalize_device(device)
        free_driver, _ = torch.cuda.mem_get_info(norm_dev)
        free_cached = int(torch.cuda.memory_reserved(norm_dev)) - int(
            torch.cuda.memory_allocated(norm_dev)
        )
        return int(free_driver) + max(0, free_cached) - safety_margin_bytes
    if device.type == "xpu" and is_xpu_available():
        norm_dev = normalize_device(device)
        mem_info = getattr(torch.xpu, "mem_get_info", None)
        if mem_info is not None:
            free_driver, _ = mem_info(norm_dev)
            free_cached = int(torch.xpu.memory_reserved(norm_dev)) - int(
                torch.xpu.memory_allocated(norm_dev)
            )
            return int(free_driver) + max(0, free_cached) - safety_margin_bytes
        props = torch.xpu.get_device_properties(norm_dev)
        total = int(getattr(props, "total_memory", 16 * 1024**3))
        used = int(torch.xpu.memory_allocated(norm_dev))
        return total - used - safety_margin_bytes
    if device.type == "mps" and is_mps_available():
        rec = int(torch.mps.recommended_max_memory())
        used = int(torch.mps.current_allocated_memory())
        return rec - used - safety_margin_bytes
    return 1 << 40


def device_synchronize(device: torch.device | None = None) -> None:
    """Wait for queued accelerator kernels on ``device`` to finish."""
    if device is None:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elif is_xpu_available():
            torch.xpu.synchronize()
        elif is_mps_available():
            torch.mps.synchronize()
        return
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)
    elif device.type == "xpu" and is_xpu_available():
        torch.xpu.synchronize(device)
    elif device.type == "mps" and is_mps_available():
        torch.mps.synchronize()


def device_empty_cache(device: torch.device | None = None) -> None:
    """Release unused cached accelerator blocks."""
    dev_type = None if device is None else device.type
    if dev_type in (None, "cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()
    if dev_type in (None, "xpu") and is_xpu_available():
        torch.xpu.empty_cache()
    if dev_type in (None, "mps") and is_mps_available():
        torch.mps.empty_cache()


def device_memory_allocated(device: torch.device) -> int:
    """Return currently allocated accelerator bytes on ``device``."""
    if device.type == "cuda" and torch.cuda.is_available():
        return int(
            torch.cuda.memory_allocated()
            if device.index is None
            else torch.cuda.memory_allocated(device)
        )
    if device.type == "xpu" and is_xpu_available():
        return int(
            torch.xpu.memory_allocated()
            if device.index is None
            else torch.xpu.memory_allocated(device)
        )
    if device.type == "mps" and is_mps_available():
        return int(torch.mps.current_allocated_memory())
    return 0


def device_max_memory_allocated(device: torch.device) -> int:
    """Return peak allocated accelerator bytes on ``device``."""
    if device.type == "cuda" and torch.cuda.is_available():
        return int(
            torch.cuda.max_memory_allocated()
            if device.index is None
            else torch.cuda.max_memory_allocated(device)
        )
    if device.type == "xpu" and is_xpu_available():
        return int(
            torch.xpu.max_memory_allocated()
            if device.index is None
            else torch.xpu.max_memory_allocated(device)
        )
    if device.type == "mps" and is_mps_available():
        return int(torch.mps.driver_allocated_memory())
    return 0


def device_memory_reserved(device: torch.device) -> int:
    """Return peak reserved accelerator bytes on ``device``."""
    if device.type == "cuda" and torch.cuda.is_available():
        return int(
            torch.cuda.max_memory_reserved()
            if device.index is None
            else torch.cuda.max_memory_reserved(device)
        )
    if device.type == "xpu" and is_xpu_available():
        return int(
            torch.xpu.max_memory_reserved()
            if device.index is None
            else torch.xpu.max_memory_reserved(device)
        )
    if device.type == "mps" and is_mps_available():
        return int(torch.mps.driver_allocated_memory())
    return 0


def device_reset_peak_memory_stats(device: torch.device) -> None:
    """Reset peak memory counters on ``device`` when supported."""
    if device.type == "cuda" and torch.cuda.is_available():
        if device.index is None:
            torch.cuda.reset_peak_memory_stats()
        else:
            torch.cuda.reset_peak_memory_stats(device)
    elif device.type == "xpu" and is_xpu_available():
        if device.index is None:
            torch.xpu.reset_peak_memory_stats()
        else:
            torch.xpu.reset_peak_memory_stats(device)


def device_name(device: torch.device) -> str:
    """Return a human-readable hardware name for ``device``."""
    if device.type == "cuda" and torch.cuda.is_available():
        idx = 0 if device.index is None else device.index
        return str(torch.cuda.get_device_name(idx))
    if device.type == "xpu" and is_xpu_available():
        idx = 0 if device.index is None else device.index
        return str(torch.xpu.get_device_name(idx))
    if device.type == "mps":
        return f"Apple Silicon MPS ({platform.machine()})"
    return f"CPU ({platform.processor() or platform.machine()})"


def device_multiprocessor_count(device: torch.device) -> int:
    """Return SM / CU / Xe-core count for Triton grid split sizing."""
    if device.type == "cuda" and torch.cuda.is_available():
        idx = (
            torch.cuda.current_device()
            if device.index is None
            else device.index
        )
        return int(torch.cuda.get_device_properties(idx).multi_processor_count)
    if device.type == "xpu" and is_xpu_available():
        idx = (
            torch.xpu.current_device() if device.index is None else device.index
        )
        props = torch.xpu.get_device_properties(idx)
        return int(getattr(props, "max_compute_units", 32))
    return 32


def distributed_backend_for_device(device_type: str) -> str:
    """Choose the ``torch.distributed`` backend for ``device_type``."""
    if device_type == "cuda":
        return "nccl"  # NVIDIA NCCL and AMD ROCm RCCL both use backend="nccl".
    if device_type == "xpu":
        return "xccl"
    return "gloo"


def oom_error_types() -> tuple[type[BaseException], ...]:
    """Return the tuple of PyTorch OOM exception classes to catch."""
    types: list[type[BaseException]] = [torch.OutOfMemoryError]
    cuda_oom = getattr(torch.cuda, "OutOfMemoryError", None)
    if cuda_oom is not None and cuda_oom not in types:
        types.append(cuda_oom)
    return tuple(types)

# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Configuration and preset resolution for accelerated LoopMap inference."""

from __future__ import annotations

import importlib.util
import math
from collections.abc import Mapping
from dataclasses import dataclass, fields, replace
from functools import lru_cache
from typing import Any, Literal

import torch
from torch import nn

from loopmap.models._device import (
    device_compute_dtype,
    device_context,
    device_supports_bf16,
    is_accelerator_device,
    is_nvidia_cuda_device,
    is_rocm_device,
    is_xpu_available,
)

AcceleratePreset = Literal["auto", "balanced", "sparse", "low_vram", "off"]
ActivePreset = Literal["balanced", "sparse", "low_vram"]
AccelerateBackend = Literal["auto", "triton", "pytorch"]
ResolvedBackend = Literal["triton", "pytorch"]

ACCELERATE_PRESETS: tuple[AcceleratePreset, ...] = (
    "auto",
    "balanced",
    "sparse",
    "low_vram",
    "off",
)
ACCELERATE_BACKENDS: tuple[AccelerateBackend, ...] = (
    "auto",
    "triton",
    "pytorch",
)


def triton_is_available() -> bool:
    """Return whether Triton is importable in the current Python environment."""
    return importlib.util.find_spec("triton") is not None


@lru_cache(maxsize=16)
def _probe_triton_device(device_type: str, device_index: int) -> bool:
    """Verify Triton can compile and launch a minimal kernel on ``device``."""
    try:
        import triton
        import triton.language as tl

        @triton.jit
        def _probe_kernel(OUT):
            tl.store(OUT, 1)

        dev = torch.device(device_type, device_index)
        with device_context(dev):
            probe = torch.zeros(1, device=dev, dtype=torch.int32)
            _probe_kernel[(1,)](probe)
        return True
    except Exception:
        return False


def triton_is_usable(device: torch.device | None = None) -> bool:
    """Return whether Triton is installed and launchable on ``device``."""
    if not triton_is_available():
        return False
    if device is None:
        return True
    if device.type == "cuda":
        if not torch.cuda.is_available():
            return False
        idx = (
            torch.cuda.current_device()
            if device.index is None
            else device.index
        )
        return _probe_triton_device("cuda", int(idx))
    if device.type == "xpu":
        if not is_xpu_available():
            return False
        idx = (
            torch.xpu.current_device() if device.index is None else device.index
        )
        return _probe_triton_device("xpu", int(idx))
    return False


def device_supports_bf16_autocast(device: torch.device | None) -> bool:
    """Return whether ``device`` natively supports BF16 autocast."""
    return device_supports_bf16(device)


def _is_power_of_two(value: int) -> bool:
    return value > 0 and (value & (value - 1)) == 0


def _cuda_device_capability_and_name(
    device: torch.device | None,
) -> tuple[tuple[int, int], str] | None:
    if device is None or device.type != "cuda" or not torch.cuda.is_available():
        return None
    idx = torch.cuda.current_device() if device.index is None else device.index
    return torch.cuda.get_device_capability(idx), torch.cuda.get_device_name(
        idx
    )


def cuda_supports_native_bf16(device: torch.device | None) -> bool:
    """Return whether ``device`` is an SM80+ NVIDIA CUDA GPU supporting BF16."""
    if not is_nvidia_cuda_device(device):
        return False
    info = _cuda_device_capability_and_name(device)
    if info is None:
        return False
    (major, _minor), _name = info
    return major >= 8


def _device_supports_triton_backend(device: torch.device | None) -> bool:
    """Return whether ``device`` can execute the Triton acceleration kernels."""
    if device is None:
        return False
    if device.type == "cuda":
        if not torch.cuda.is_available():
            return False
        if is_rocm_device(device):
            return device_compute_dtype(device) is not None
        # NVIDIA SM70+ (FP16 on SM70/75, BF16 on SM80+).
        info = _cuda_device_capability_and_name(device)
        return info is not None and info[0][0] >= 7
    if device.type == "xpu":
        return is_xpu_available() and device_compute_dtype(device) is not None
    return False


def _model_dimension_issue(model: nn.Module) -> str | None:
    embed_dim = getattr(model, "embed_dim", None)
    aggregator = getattr(model, "aggregator", None)
    if not isinstance(embed_dim, int) or aggregator is None:
        return "model does not expose integer embed_dim and aggregator"
    if not _is_power_of_two(embed_dim) or embed_dim < 32 or embed_dim > 4096:
        return f"model embed_dim={embed_dim} is outside power-of-two [32, 4096]"
    blocks = getattr(aggregator, "inter_frame_blocks", ())
    if not blocks:
        return "model aggregator has no inter_frame_blocks"
    for blk in blocks:
        num_heads = getattr(blk.attn, "num_heads", 0)
        if num_heads <= 0 or embed_dim % num_heads != 0:
            return (
                f"invalid attention num_heads={num_heads} "
                f"for embed_dim={embed_dim}"
            )
        head_dim = embed_dim // num_heads
        if not (_is_power_of_two(head_dim) and 16 <= head_dim <= 128):
            return (
                f"attention head_dim={head_dim} "
                "is outside power-of-two [16, 128]"
            )
    return None


def _model_basic_issue(model: nn.Module) -> str | None:
    """Validate minimum model attributes needed by the PyTorch backend."""
    embed_dim = getattr(model, "embed_dim", None)
    aggregator = getattr(model, "aggregator", None)
    if not isinstance(embed_dim, int) or embed_dim <= 0 or aggregator is None:
        return "model does not expose positive integer embed_dim and aggregator"
    blocks = getattr(aggregator, "inter_frame_blocks", ())
    if not blocks:
        return "model aggregator has no inter_frame_blocks"
    for blk in blocks:
        num_heads = getattr(blk.attn, "num_heads", 0)
        if num_heads <= 0 or embed_dim % num_heads != 0:
            return (
                f"invalid attention num_heads={num_heads} "
                f"for embed_dim={embed_dim}"
            )
    return None


def model_supports_accelerated_kernels(
    model: nn.Module, device: torch.device | None = None
) -> bool:
    """Check whether ``model`` and ``device`` support the Triton kernels."""
    if device is not None and not _device_supports_triton_backend(device):
        return False
    return _model_dimension_issue(model) is None


def encoder_supports_fused_kernels(image_encoder: nn.Module) -> bool:
    """Check whether ``image_encoder`` uses dimensions supported by Triton."""
    vit = getattr(image_encoder, "patch_embed", None)
    vit_blocks = getattr(vit, "blocks", ())
    if vit is None or not vit_blocks:
        return False
    vit_dim = getattr(vit, "embed_dim", 0)
    if (
        not isinstance(vit_dim, int)
        or not _is_power_of_two(vit_dim)
        or vit_dim < 32
        or vit_dim > 4096
    ):
        return False
    for blk in vit_blocks:
        vit_heads = getattr(blk.attn, "num_heads", 0)
        if vit_heads <= 0 or vit_dim % vit_heads != 0:
            return False
        vit_hd = vit_dim // vit_heads
        if not (_is_power_of_two(vit_hd) and 16 <= vit_hd <= 128):
            return False
    return True


def encoder_supports_pytorch_fast_path(image_encoder: nn.Module) -> bool:
    """Check whether ``image_encoder`` exposes ViT blocks for fast execution."""
    vit = getattr(image_encoder, "patch_embed", None)
    return vit is not None and bool(getattr(vit, "blocks", ()))


@dataclass(frozen=True)
class AcceleratedInference:
    """Fused kernels and ASAP3R-style hybrid sparse global attention.

    Global cross-view blocks run dense attention up to ``dense_token_threshold``
    tokens across all views, and cluster-guided importance-sampled attention
    with Horvitz-Thompson ratio tail correction above that threshold (building
    on ASAP3R, https://asap3r.github.io/). Memory chunking and host offload are
    configured separately via :class:`loopmap.MemoryEfficientInference`.

    Attributes:
        preset: Active preset name (``"balanced"``, ``"sparse"``, or
            ``"low_vram"``).
        budget: Fraction of candidate patch keys sampled per query cluster in
            ``(0, 1]``.
        dense_token_threshold: Maximum global token count (``F * T``) that uses
            dense global attention before switching to sampled global attention.
            Set to ``0`` to sample at every sequence length.
        min_sampled_keys: Minimum sampled patch keys per ``(head, cluster)``
            when running sampled global attention.
        warm_start_kmeans: Reuse previous refinement pass query centroids on
            passes ``>= 2`` with fewer Lloyd iterations (``4 -> 2 -> 1``).
        fused_encoder: Run the DINOv3 ViT-L image encoder with fused blocks.
        precache_bf16_weights: Cache contiguous compute-dtype copies of linear
            weights for inference (defaults to ``False`` in ``"low_vram"``).
        seed: Base random seed for reproducible per-layer key sampling.
        backend: Execution backend (``"auto"``, ``"triton"``, or ``"pytorch"``).
            ``"auto"`` picks ``"triton"`` on CUDA (NVIDIA SM70+ / AMD ROCm) and
            Intel XPU when Triton is usable, and ``"pytorch"`` on Apple Silicon
            MPS, CPU, or accelerators without Triton.
    """

    preset: ActivePreset = "balanced"
    budget: float = 0.01
    dense_token_threshold: int = 53_248
    min_sampled_keys: int = 2_560
    warm_start_kmeans: bool = True
    fused_encoder: bool = True
    precache_bf16_weights: bool = True
    seed: int = 31
    backend: AccelerateBackend = "auto"

    def __post_init__(self) -> None:
        if self.preset not in ("balanced", "sparse", "low_vram"):
            raise ValueError(
                "accelerate.preset must be 'balanced', 'sparse', or "
                f"'low_vram', got {self.preset!r}."
            )
        if self.backend not in ACCELERATE_BACKENDS:
            raise ValueError(
                "accelerate.backend must be one of "
                f"{list(ACCELERATE_BACKENDS)}, got {self.backend!r}."
            )
        if (
            isinstance(self.budget, bool)
            or not isinstance(self.budget, (int, float))
            or not math.isfinite(self.budget)
            or not (0.0 < float(self.budget) <= 1.0)
        ):
            raise ValueError(
                "accelerate.budget must be a finite float in (0, 1], "
                f"got {self.budget!r}."
            )
        object.__setattr__(self, "budget", float(self.budget))
        if (
            isinstance(self.dense_token_threshold, bool)
            or not isinstance(self.dense_token_threshold, int)
            or self.dense_token_threshold < 0
        ):
            raise ValueError(
                "accelerate.dense_token_threshold must be an integer >= 0, "
                f"got {self.dense_token_threshold!r}."
            )
        if (
            isinstance(self.min_sampled_keys, bool)
            or not isinstance(self.min_sampled_keys, int)
            or self.min_sampled_keys < 2
        ):
            raise ValueError(
                "accelerate.min_sampled_keys must be an integer >= 2, "
                f"got {self.min_sampled_keys!r}."
            )
        for name in (
            "warm_start_kmeans",
            "fused_encoder",
            "precache_bf16_weights",
        ):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"accelerate.{name} must be a bool.")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise ValueError(
                f"accelerate.seed must be an integer, got {self.seed!r}."
            )

    @classmethod
    def from_preset(cls, preset: str) -> AcceleratedInference | None:
        """Construct an :class:`AcceleratedInference` from a preset name."""
        if preset == "off":
            return None
        if preset == "balanced":
            return cls(
                preset="balanced",
                budget=0.01,
                dense_token_threshold=53_248,
                min_sampled_keys=2_560,
                warm_start_kmeans=True,
                fused_encoder=True,
                precache_bf16_weights=True,
            )
        if preset == "sparse":
            return cls(
                preset="sparse",
                budget=0.01,
                dense_token_threshold=0,
                min_sampled_keys=2,
                warm_start_kmeans=True,
                fused_encoder=True,
                precache_bf16_weights=True,
            )
        if preset == "low_vram":
            return cls(
                preset="low_vram",
                budget=0.01,
                dense_token_threshold=32_768,
                min_sampled_keys=1_536,
                warm_start_kmeans=True,
                fused_encoder=True,
                precache_bf16_weights=False,
            )
        raise ValueError(
            f"Unknown accelerate preset {preset!r}; "
            f"expected one of {list(ACCELERATE_PRESETS)}."
        )

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> AcceleratedInference:
        """Construct an :class:`AcceleratedInference` from a field mapping."""
        known = {field.name for field in fields(cls)}
        unknown = set(values) - known
        if unknown:
            raise ValueError(
                f"Unknown accelerate options {sorted(unknown)}; "
                f"expected {sorted(known)}."
            )
        base_preset = values.get("preset", "balanced")
        base = cls.from_preset(base_preset)
        if base is None:
            raise ValueError("accelerate mapping preset cannot be 'off'.")
        merged = {
            field.name: getattr(base, field.name) for field in fields(cls)
        }
        merged.update(values)
        return cls(**merged)


AccelerateOptions = (
    AcceleratedInference | AcceleratePreset | Mapping[str, Any] | bool
)


def select_accelerated_backend(
    config: AcceleratedInference,
    *,
    model: nn.Module | None,
    device: torch.device,
) -> ResolvedBackend:
    """Resolve ``config.backend`` to ``"triton"`` or ``"pytorch"``."""
    if config.backend == "pytorch":
        return "pytorch"
    can_triton = (
        _device_supports_triton_backend(device)
        and triton_is_usable(device)
        and (model is None or _model_dimension_issue(model) is None)
    )
    if config.backend == "triton":
        if not can_triton:
            raise RuntimeError(
                f"accelerate backend='triton' is not supported on {device!r}."
            )
        return "triton"
    return "triton" if can_triton else "pytorch"


def resolve_accelerated(
    options: AccelerateOptions,
    *,
    model: nn.Module,
    device: torch.device,
    sequence_parallel: bool = False,
) -> AcceleratedInference | None:
    """Resolve user-facing ``accelerate`` options for ``model``/``device``."""
    if options is False or options == "off":
        return None
    if options == "auto":
        if not is_accelerator_device(device):
            return None
        if device.type == "cuda" and not torch.cuda.is_available():
            return None
        if device.type == "xpu" and not is_xpu_available():
            return None
        if (
            _device_supports_triton_backend(device)
            and triton_is_usable(device)
            and _model_dimension_issue(model) is None
        ):
            return replace(
                AcceleratedInference.from_preset("balanced"),  # type: ignore[arg-type]
                backend="triton",
            )
        if _model_basic_issue(model) is not None:
            return None
        return replace(
            AcceleratedInference.from_preset("balanced"),  # type: ignore[arg-type]
            backend="pytorch",
        )

    if isinstance(options, AcceleratedInference):
        resolved = options
    elif options is True:
        resolved = AcceleratedInference.from_preset("balanced")
    elif isinstance(options, str):
        resolved = AcceleratedInference.from_preset(options)
    elif isinstance(options, Mapping):
        resolved = AcceleratedInference.from_mapping(options)
    else:
        raise ValueError(
            "accelerate must be an AcceleratedInference, preset name, "
            f"mapping, or bool, got {type(options).__name__}."
        )

    if resolved is None:
        return None
    preset_label = f"accelerate={resolved.preset!r}"

    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            f"{preset_label} requested device {str(device)!r}, but no CUDA "
            "GPU is available. Use accelerate='auto' or accelerate='off' "
            "(CLI: --accelerate off)."
        )
    if device.type == "xpu" and not is_xpu_available():
        raise RuntimeError(
            f"{preset_label} requested device {str(device)!r}, but no Intel "
            "XPU GPU is available."
        )

    basic_issue = _model_basic_issue(model)
    if basic_issue is not None:
        raise ValueError(
            f"{preset_label} does not support this model architecture "
            f"({basic_issue}). Use accelerate='auto' or accelerate='off' "
            "(CLI: --accelerate off)."
        )

    if resolved.backend == "triton":
        if not _device_supports_triton_backend(device):
            if device.type == "cuda":
                info = _cuda_device_capability_and_name(device)
                gpu_desc = (
                    f"{info[1]!r} (compute capability "
                    f"{info[0][0]}.{info[0][1]})"
                    if info is not None
                    else str(device)
                )
                raise ValueError(
                    f"{preset_label} with backend='triton' requires an SM 7.0+ "
                    f"CUDA, ROCm, or XPU GPU, but {device} is {gpu_desc}. "
                    "Use backend='pytorch' or accelerate='auto'."
                )
            raise RuntimeError(
                f"{preset_label} with backend='triton' requires a CUDA, ROCm, "
                f"or XPU GPU, but device is {str(device)!r}. "
                "Use backend='pytorch' or accelerate='auto'."
            )
        if not triton_is_usable(device):
            raise RuntimeError(
                f"{preset_label} with backend='triton' requires a working "
                f"Triton toolchain on {device}, but Triton is missing or "
                "could not compile/launch. Use backend='pytorch' or "
                "accelerate='auto'."
            )
        dim_issue = _model_dimension_issue(model)
        if dim_issue is not None:
            raise ValueError(
                f"{preset_label} with backend='triton' does not support this "
                f"model architecture ({dim_issue}). Use backend='pytorch' or "
                "accelerate='off' (CLI: --accelerate off)."
            )
        return resolved

    chosen = select_accelerated_backend(resolved, model=model, device=device)
    if resolved.backend == "auto":
        return replace(resolved, backend=chosen)
    return resolved

# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Accelerated single-GPU inference for LoopMap."""

from .config import (
    ACCELERATE_PRESETS,
    AcceleratedInference,
    AccelerateOptions,
    AcceleratePreset,
    model_supports_accelerated_kernels,
    resolve_accelerated,
    triton_is_available,
)

__all__ = [
    "ACCELERATE_PRESETS",
    "AccelerateOptions",
    "AcceleratePreset",
    "AcceleratedInference",
    "model_supports_accelerated_kernels",
    "resolve_accelerated",
    "triton_is_available",
]

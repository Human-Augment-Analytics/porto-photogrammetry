# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""LoopMap's adaptive stopping rule: stop the refinement loop once the latent
tokens settle.

The rule (``latent_token_rmse``) compares consecutive latent states. A token's
change is the RMSE over its channels of ``z_k - z_{k-1}``; the signal of pass
``k`` is the camera tokens' mean change plus the image-patch tokens' mean change
(register tokens excluded). ``K_stop`` is the first pass whose signal stays
below ``cutoff`` for ``patience`` consecutive transitions, else ``max_steps``.
``LoopMap.forward`` runs the loop with this rule.
"""

from __future__ import annotations

import math
import operator
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

from .sequence_parallel_inference import SequenceParallelInference

LATENT_TOKEN_RMSE_CRITERION = "latent_token_rmse"
LATENT_TOKEN_RMSE_DEFAULT_CUTOFF = 0.2
# The default rule: latent-token RMSE < 0.2, patience 1, at most 32 passes.
DEFAULT_ADAPTIVE_STOPPING = {
    "criterion": LATENT_TOKEN_RMSE_CRITERION,
    "cutoff": LATENT_TOKEN_RMSE_DEFAULT_CUTOFF,
    "patience": 1,
    "max_steps": 32,
}
# Latent tokens (batch x frames x tokens) reduced per chunk by
# `latent_token_rmse_terms`: bounds its FP32 temporaries (~128 MiB each at 1024
# channels) at any context length.
LATENT_TOKEN_RMSE_CHUNK_TOKENS = 32768


def positive_int(value: int, name: str) -> int:
    """Validate an integer option without silently truncating floats."""
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a positive integer.")
    try:
        value = operator.index(value)
    except TypeError as error:
        raise ValueError(f"{name} must be a positive integer.") from error
    if value < 1:
        raise ValueError(f"{name} must be at least 1.")
    return value


def validated_decode_steps(
    steps: Sequence[int], max_steps: int, *, first_step: int = 1
) -> tuple[int, ...]:
    decoded = tuple(
        sorted({positive_int(step, "decode_steps") for step in steps})
    )
    if decoded and (decoded[0] < first_step or decoded[-1] > max_steps):
        raise ValueError(
            f"decode_steps must lie in [{first_step}, max_steps={max_steps}], "
            f"got {decoded}."
        )
    return decoded


@dataclass(frozen=True)
class AdaptiveStoppingConfig:
    """The latent-token RMSE rule: stop at the first pass whose signal is below
    ``cutoff`` for ``patience`` transitions."""

    criterion: str = LATENT_TOKEN_RMSE_CRITERION
    cutoff: float = LATENT_TOKEN_RMSE_DEFAULT_CUTOFF
    max_steps: int = 32
    patience: int = 1

    def __post_init__(self) -> None:
        if self.criterion != LATENT_TOKEN_RMSE_CRITERION:
            raise ValueError(
                f"LoopMap supports the {LATENT_TOKEN_RMSE_CRITERION!r} "
                f"stopping rule only, got {self.criterion!r}."
            )
        cutoff = float(self.cutoff)
        if not math.isfinite(cutoff) or cutoff < 0.0:
            raise ValueError("cutoff must be finite and non-negative.")
        object.__setattr__(self, "cutoff", cutoff)
        object.__setattr__(
            self, "max_steps", positive_int(self.max_steps, "max_steps")
        )
        object.__setattr__(
            self, "patience", positive_int(self.patience, "patience")
        )

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> AdaptiveStoppingConfig:
        unknown = set(values) - {
            "criterion",
            "cutoff",
            "max_steps",
            "patience",
            "comparison",
        }
        if unknown:
            raise ValueError(
                f"Unknown adaptive stopping options: {sorted(unknown)}"
            )
        if values.get("comparison", "<") != "<":
            raise ValueError(
                "The latent-token RMSE rule fires below its cutoff "
                "(comparison '<')."
            )
        return cls(
            **{
                key: value
                for key, value in values.items()
                if key != "comparison"
            }
        )

    def as_dict(self) -> dict[str, int | float | str]:
        return {
            "criterion": self.criterion,
            "cutoff": self.cutoff,
            "comparison": "<",
            "patience": self.patience,
            "max_steps": self.max_steps,
        }


def latent_frame_chunks(
    latent_shape: Sequence[int],
    chunk_tokens: int = LATENT_TOKEN_RMSE_CHUNK_TOKENS,
) -> list[slice]:
    """Slices of whole frames of a `[batch, frames, tokens, channels]` latent
    state, about `chunk_tokens` tokens each."""

    batch_size, num_frames, tokens_per_frame = latent_shape[:3]
    frames_per_chunk = max(1, chunk_tokens // (batch_size * tokens_per_frame))
    return [
        slice(start, min(start + frames_per_chunk, num_frames))
        for start in range(0, num_frames, frames_per_chunk)
    ]


def latent_token_rmse_terms(
    previous_latent: Tensor,
    current_latent: Tensor,
    patch_token_start: int,
    *,
    compute_device: torch.device | None = None,
    sequence_parallel: SequenceParallelInference | None = None,
    accelerated: bool = False,
) -> tuple[Tensor, Tensor]:
    """The rule's camera and patch terms of one transition, `(B,)` FP32 each.

    A token's RMSE is sqrt(channel-mean of (current - previous)^2) of its latent
    change from step s - 1 to step s. The camera term averages the camera
    tokens' RMSE over frames; the patch term averages the image-patch tokens'
    RMSE over every patch of every frame. Register tokens (1 ..
    patch_token_start - 1) are excluded.

    Args:
        previous_latent, current_latent: `[batch, frames, tokens, channels]`
            latent states (any float dtype; token 0 is the camera token, tokens
            from `patch_token_start` image patches), possibly in host memory.
        compute_device: Where chunks of whole frames (`latent_frame_chunks`) are
            reduced, default the states' device. The per-token RMSE does not
            depend on the chunking and each mean reduces its complete per-token
            vector, so the result depends only on the states; the FP32
            temporaries stay bounded at any context length.
    """

    if (
        previous_latent.shape != current_latent.shape
        or previous_latent.ndim != 4
    ):
        raise ValueError(
            "Latent states must share shape [batch, frames, tokens, channels]."
        )
    if not 0 < patch_token_start < previous_latent.shape[2]:
        raise ValueError(
            "patch_token_start must separate camera and patch tokens."
        )

    device = current_latent.device if compute_device is None else compute_device
    if accelerated and device.type in ("cuda", "xpu"):
        from .accelerated.config import triton_is_usable

        if triton_is_usable(device):
            from .accelerated.fused_ops import compute_latent_token_rmse_fast

            fast_terms = compute_latent_token_rmse_fast(
                previous_latent,
                current_latent,
                patch_token_start,
                device,
                sequence_parallel=sequence_parallel,
            )
            if fast_terms is not None:
                return fast_terms
    camera_token_rmse = []
    patch_token_rmse = []
    for frames in latent_frame_chunks(previous_latent.shape):
        change = (
            current_latent[:, frames].detach().to(device).float()
            - previous_latent[:, frames].detach().to(device).float()
        )
        token_rmse = change.square_().mean(dim=-1).sqrt_()
        camera_token_rmse.append(token_rmse[:, :, 0])
        patch_token_rmse.append(token_rmse[:, :, patch_token_start:].flatten(1))
    camera_rmses = torch.cat(camera_token_rmse, dim=1)
    patch_rmses = (
        torch.cat(patch_token_rmse, dim=1)
        .unflatten(1, (previous_latent.shape[1], -1))
        .mean(dim=2)
    )
    if sequence_parallel is not None:
        camera_rmses = sequence_parallel.gather_views(camera_rmses)
        patch_rmses = sequence_parallel.gather_views(patch_rmses)
    camera_term = camera_rmses.mean(dim=1)
    patch_term = patch_rmses.mean(dim=1)
    return camera_term, patch_term


def latent_stopping_signal(
    previous_latent: Tensor,
    current_latent: Tensor,
    patch_token_start: int,
    *,
    compute_device: torch.device | None = None,
    sequence_parallel: SequenceParallelInference | None = None,
    accelerated: bool = False,
) -> Tensor:
    """The rule's `(B,)` FP32 signal for the transition from `previous_latent`
    to `current_latent`: camera + patch term.

    A transition whose signal is strictly below `AdaptiveStoppingConfig.cutoff`
    counts towards its `patience`.
    """

    camera_term, patch_term = latent_token_rmse_terms(
        previous_latent,
        current_latent,
        patch_token_start,
        compute_device=compute_device,
        sequence_parallel=sequence_parallel,
        accelerated=accelerated,
    )
    return camera_term + patch_term


class AdaptiveStopping:
    """The state of the stopping rule over one refinement loop of a batch of
    ``batch_size`` samples.

    Per pass, ``update`` applies the rule to the transition from the previous
    pass's latent state and says whether some sample takes this pass as its
    endpoint; the caller then decodes the pass and hands it to ``select``, which
    keeps it for exactly those samples. After the loop, ``endpoint`` holds each
    sample's endpoint at ``stop_steps``.
    """

    def __init__(
        self,
        config: AdaptiveStoppingConfig,
        batch_size: int,
        device: torch.device,
    ) -> None:
        self.config = config
        # Per sample: signals in a row below the cutoff, whether the rule has
        # fired, and the pass at which it fired (max_steps until then).
        self.consecutive_hits = torch.zeros(
            batch_size, dtype=torch.int64, device=device
        )
        self.stopped = torch.zeros(batch_size, dtype=torch.bool, device=device)
        self.stop_steps = torch.full(
            (batch_size,), config.max_steps, dtype=torch.int64, device=device
        )
        # One (B,) FP32 signal per evaluated transition.
        self.signals: list[Tensor] = []
        # Every sample has stopped: no more signals are computed.
        self.all_stopped = False
        self.previous_latent: Tensor | None = None
        # The samples whose endpoint is the current pass, and each sample's
        # selected endpoint (e.g. pose, depth).
        self.takes_endpoint = torch.zeros_like(self.stopped)
        self.endpoint: tuple[Tensor, ...] | None = None

    def update(
        self,
        latent: Tensor,
        patch_token_start: int,
        step: int,
        *,
        sequence_parallel: SequenceParallelInference | None = None,
        accelerated: bool = False,
    ) -> bool:
        """Apply the rule to the transition into pass ``step`` (latent state
        ``latent``); returns whether some sample's endpoint is this pass.

        The signal (`latent_stopping_signal`, FP32) is computed while some
        sample is undecided and a previous latent state exists (pass 2 on). A
        sample stops at the first pass with ``patience`` consecutive signals
        below ``cutoff``; at ``max_steps`` every sample that never stopped takes
        that pass. One device-to-host synchronization (intended: the caller
        decides from it whether to decode and when to exit).
        """
        newly_stopped = torch.zeros_like(self.stopped)
        if self.previous_latent is not None and not self.all_stopped:
            signal = latent_stopping_signal(
                self.previous_latent,
                latent,
                patch_token_start,
                compute_device=self.stopped.device,
                sequence_parallel=sequence_parallel,
                accelerated=accelerated,
            )
            if sequence_parallel is not None:
                import torch.distributed as dist

                dist.broadcast(
                    signal,
                    src=sequence_parallel._group_src(0),
                    group=sequence_parallel.group,
                )
            self.signals.append(signal)
            self.consecutive_hits = torch.where(
                signal < self.config.cutoff,
                self.consecutive_hits + 1,
                torch.zeros_like(self.consecutive_hits),
            )
            newly_stopped = (
                self.consecutive_hits >= self.config.patience
            ) & ~self.stopped
            self.stopped |= newly_stopped
            self.stop_steps = torch.where(
                newly_stopped,
                torch.full_like(self.stop_steps, step),
                self.stop_steps,
            )
        self.previous_latent = latent
        self.takes_endpoint = newly_stopped | (
            ~self.stopped
            if step == self.config.max_steps
            else torch.zeros_like(self.stopped)
        )
        any_takes_endpoint, self.all_stopped = (
            bool(flag)
            for flag in torch.stack(
                [self.takes_endpoint.any(), self.stopped.all()]
            ).tolist()
        )
        if sequence_parallel is not None:
            any_takes_endpoint, self.all_stopped = (
                sequence_parallel.broadcast_flags(
                    (any_takes_endpoint, self.all_stopped),
                    self.stopped.device,
                )
            )
        return any_takes_endpoint

    def select(self, endpoint: tuple[Tensor, ...]) -> None:
        """Keep this pass's decoded ``endpoint`` (tensors with a leading batch
        dimension) for the samples that take it."""
        if self.endpoint is None:
            self.endpoint = tuple(
                torch.zeros_like(tensor) for tensor in endpoint
            )
        for target, tensor in zip(self.endpoint, endpoint, strict=True):
            target.copy_(
                torch.where(
                    self.takes_endpoint.view((-1,) + (1,) * (tensor.ndim - 1)),
                    tensor,
                    target,
                )
            )

    def can_be_endpoint(self, step: int, max_steps: int) -> bool:
        """Whether pass ``step`` could be selected as an endpoint."""
        if self.all_stopped:
            return False
        if step == max_steps:
            return True
        return (
            step >= 2
            and self.config.cutoff > 0.0
            and (
                self.config.patience == 1
                or int(self.consecutive_hits.max()) + 1 >= self.config.patience
            )
        )

    def signal_history(self) -> Tensor:
        """The evaluated signals, ``(transitions, B)`` FP32 (pass 2 on, while
        some sample was undecided)."""
        if not self.signals:
            return torch.zeros(
                (0, self.stopped.shape[0]),
                dtype=torch.float32,
                device=self.stopped.device,
            )
        return torch.stack(self.signals)

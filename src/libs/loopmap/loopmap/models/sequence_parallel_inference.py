# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Sequence-parallel (SP) inference for LoopMap's memory-efficient schedule.

One sequence's views are split into contiguous per-rank ranges over the ``P``
ranks of a ``torch.distributed`` process group: rank ``r`` owns views
``[sum(view_counts[:r]), sum(view_counts[:r + 1]))``, so concatenating the
ranks' views in rank order matches the ``P = 1`` order and view 0 (the
first-frame camera and register tokens) always lives on rank 0.

Every per-view operation (DINOv3 patch encoding, frame-attention blocks,
latent-state fusion, every block's MLP half, and dense depth decoding) runs on
the views a rank owns. Ranks synchronize only where views mix:

- global-attention blocks: each rank projects the normalized keys and values of
  its own tokens, the ranks exchange them into the full ``P = 1`` key/value
  tensors, and each rank attends its own query chunks over all keys (no split
  over heads, so ``P`` need not divide ``num_heads``);
- register-attention blocks and the camera head's trunk: the camera and
  register tokens of every view are gathered and run on the whole sequence;
- dense decoding: each rank decodes its own views' depth in
  parallel and gathers only the decoded ``(B, F, H, W)`` maps (never the four
  intermediate dense feature layers);
- adaptive stopping (``latent_token_rmse``): per-token RMSEs are gathered so
  every rank computes the exact ``P = 1`` means, and rank 0's stop flag is
  broadcast to keep collectives in lockstep.
"""

from __future__ import annotations

import operator
from dataclasses import dataclass

import torch
import torch.distributed as dist


def _exact_int(value: int, name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer.")
    try:
        return operator.index(value)
    except TypeError as error:
        raise ValueError(f"{name} must be an integer.") from error


def split_views(num_views: int, size: int) -> tuple[int, ...]:
    """Contiguous per-rank view counts of ``num_views`` over ``size`` ranks.

    Earlier ranks take the remainder so every rank owns at least one view.
    """
    num_views = _exact_int(num_views, "num_views")
    size = _exact_int(size, "size")
    if size < 2:
        raise ValueError(
            f"sequence parallelism needs at least 2 ranks, got {size}."
        )
    if num_views < size:
        raise ValueError(
            f"sequence parallelism over {size} ranks needs at least "
            f"{size} views, got {num_views}."
        )
    base, remainder = divmod(num_views, size)
    return tuple(base + (rank < remainder) for rank in range(size))


@dataclass(frozen=True)
class SequenceParallelInference:
    """This rank's slice of one sequence's view split across a process group."""

    rank: int
    view_counts: tuple[int, ...]
    group: dist.ProcessGroup | None = None

    def __post_init__(self) -> None:
        counts = tuple(
            _exact_int(count, "view_counts") for count in self.view_counts
        )
        if len(counts) < 2 or any(count < 1 for count in counts):
            raise ValueError(
                "view_counts must contain at least 2 positive integers."
            )
        rank = _exact_int(self.rank, "rank")
        if not 0 <= rank < len(counts):
            raise ValueError(
                f"rank must lie in [0, {len(counts) - 1}], got {rank}."
            )
        object.__setattr__(self, "rank", rank)
        object.__setattr__(self, "view_counts", counts)

    @classmethod
    def from_process_group(
        cls,
        num_views: int,
        group: dist.ProcessGroup | None = None,
    ) -> SequenceParallelInference:
        """Build this rank's split from an initialized distributed group."""
        if not dist.is_available() or not dist.is_initialized():
            raise RuntimeError(
                "torch.distributed must be initialized for sequence-parallel "
                "inference."
            )
        world_size = dist.get_world_size(group=group)
        rank = dist.get_rank(group=group)
        return cls(
            rank=rank,
            view_counts=split_views(num_views, world_size),
            group=group,
        )

    @property
    def size(self) -> int:
        return len(self.view_counts)

    @property
    def local_view_count(self) -> int:
        return self.view_counts[self.rank]

    @property
    def global_view_count(self) -> int:
        return sum(self.view_counts)

    @property
    def view_offset(self) -> int:
        """Global index of this rank's first view."""
        return sum(self.view_counts[: self.rank])

    @property
    def local_slice(self) -> slice:
        """Slice selecting this rank's views along the global view axis."""
        return slice(self.view_offset, self.view_offset + self.local_view_count)

    def _group_src(self, owner: int) -> int:
        if self.group is None:
            return owner
        return dist.get_global_rank(self.group, owner)

    def fill_from_owners(
        self, full: torch.Tensor, dim: int, units_per_view: int
    ) -> None:
        """Fill every other rank's range of ``full`` along ``dim`` in place.

        ``full`` holds ``global_view_count * units_per_view`` entries along
        ``dim``; this rank's range must already contain its own values.
        """
        expected = self.global_view_count * units_per_view
        if full.shape[dim] != expected:
            raise ValueError(
                f"expected length {expected} along dim {dim}, "
                f"got {full.shape[dim]}."
            )
        start = 0
        for owner, count in enumerate(self.view_counts):
            owner_range = full.narrow(dim, start, count * units_per_view)
            start += count * units_per_view
            src = self._group_src(owner)
            if owner_range.is_contiguous():
                dist.broadcast(owner_range, src=src, group=self.group)
                continue
            buffer = (
                owner_range.contiguous()
                if owner == self.rank
                else torch.empty_like(
                    owner_range, memory_format=torch.contiguous_format
                )
            )
            dist.broadcast(buffer, src=src, group=self.group)
            if owner != self.rank:
                owner_range.copy_(buffer)

    def gather_views(self, local: torch.Tensor) -> torch.Tensor:
        """``(B, local_views, ...) -> (B, global_views, ...)`` on all ranks."""
        if local.ndim < 2 or local.shape[1] != self.local_view_count:
            raise ValueError(
                f"expected {self.local_view_count} local views on dim 1, "
                f"got shape {tuple(local.shape)}."
            )
        full = local.new_empty(
            (local.shape[0], self.global_view_count, *local.shape[2:])
        )
        full[:, self.local_slice] = local
        self.fill_from_owners(full, dim=1, units_per_view=1)
        return full

    def broadcast_flags(
        self, flags: tuple[bool, ...], device: torch.device
    ) -> tuple[bool, ...]:
        """Broadcast rank 0's boolean control-flow flags to every rank."""
        values = torch.tensor(
            [int(flag) for flag in flags], dtype=torch.int32, device=device
        )
        dist.broadcast(values, src=self._group_src(0), group=self.group)
        return tuple(bool(value) for value in values.tolist())

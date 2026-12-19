# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Clustered importance-sampled global attention (building on ASAP3R,
https://asap3r.github.io/)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import torch
from torch import Tensor

from loopmap.models._device import (
    device_multiprocessor_count,
    is_nvidia_cuda_device,
)

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - CPU/macOS/Windows without Triton
    from types import SimpleNamespace

    triton = SimpleNamespace(  # type: ignore[assignment]
        jit=lambda fn=None, **_kw: fn if fn is not None else (lambda f: f),
        cdiv=lambda a, b: (a + b - 1) // b,
    )
    tl = SimpleNamespace(constexpr=lambda x=None: x)  # type: ignore[assignment]

LOG2E = 1.4426950408889634
MIN_DIVISOR = 1e-30
MASKED_MAX = -1e30

QUERIES_PER_CLUSTER = 164
MAX_CLUSTERS = 800
MIN_CLUSTER_SIZE = 2
MIN_BUDGET = 2
KMEANS_ITERATIONS = 4
SEEDING_ROUNDS = 4
SEEDING_POOL_PER_CLUSTER = 64
SUBSAMPLE_SIZE = 4096
START_MARGIN = 1e-6
GUMBEL_MARGIN = 1e-6
PROBABILITY_BITS = 24
SAFETY_SLOTS = 2
MIN_REMAINING_BUDGET = 1.0
MAX_STEP_SCALE = 2.0**60
PROGRAMS_PER_SM = 4
MIN_BUDGET_PER_SPLIT = 2

ROW_BLOCK = 64
MEASURE_KEY_BLOCK = 128
SAMPLE_KEY_BLOCK = 32
EXACT_QUERY_BLOCK = 128
EXACT_KEY_BLOCK = 64
EXACT_STAGES = 4
SAMPLED_KEY_ALIGN = 128
NUM_WARPS = 4

KERNEL_LOG2E = tl.constexpr(LOG2E)
KERNEL_MASKED_MAX = tl.constexpr(MASKED_MAX)
KERNEL_PROBABILITY_BITS = tl.constexpr(PROBABILITY_BITS)
KERNEL_PROBABILITY_ONE = tl.constexpr(float(2**PROBABILITY_BITS))
KERNEL_FRACTION_MASK = tl.constexpr(2**PROBABILITY_BITS - 1)


@dataclass(frozen=True)
class SamplingLayout:
    """Planner layout across ``(head, cluster)`` rows and key splits."""

    num_heads: int
    num_clusters: int
    num_keys: int
    num_splits: int
    split_keys: int
    budget: int

    @property
    def num_rows(self) -> int:
        return self.num_heads * self.num_clusters

    @property
    def grid(self) -> tuple[int, int, int]:
        return (
            self.num_heads,
            triton.cdiv(self.num_clusters, ROW_BLOCK),
            self.num_splits,
        )


@dataclass(frozen=True)
class TailRatioCorrection:
    """Realized Horvitz-Thompson / Hajek tail correction terms per cluster."""

    mass_gap: Tensor
    value_gap: Tensor
    sample_mass: Tensor


@dataclass(frozen=True)
class SparseAttentionPlan:
    """Sampled key indices, log2 weights, query assignments, and tail terms."""

    key_index: Tensor
    log_weight: Tensor
    key_count: Tensor
    correction: TailRatioCorrection
    assignment: Tensor
    num_clusters: int
    max_keys: int


def order_candidate_and_special_keys(
    num_tokens: int,
    tokens_per_view: int,
    num_special: int,
    device: torch.device,
) -> tuple[Tensor, int]:
    """Map token indices so candidate patch keys precede special tokens."""
    token_ids = torch.arange(num_tokens, device=device)
    is_special = (token_ids % tokens_per_view) < num_special
    order = torch.cat([token_ids[~is_special], token_ids[is_special]])
    position = torch.empty(num_tokens, device=device, dtype=torch.int32)
    position[order] = torch.arange(num_tokens, device=device, dtype=torch.int32)
    return position, int((~is_special).sum())


@lru_cache(maxsize=8)
def _multiprocessor_count(device_type: str, device_index: int) -> int:
    return device_multiprocessor_count(torch.device(device_type, device_index))


@lru_cache(maxsize=8)
def _is_low_bandwidth_gpu(device_index: int) -> bool:
    name = torch.cuda.get_device_properties(device_index).name.upper()
    if any(tag in name for tag in ("L4", "T4", "A2", "RTX 4060", "RTX 3060")):
        return "L40" not in name
    return False


@lru_cache(maxsize=8)
def _is_sm100_or_newer(device_index: int) -> bool:
    return torch.cuda.get_device_capability(device_index)[0] >= 10


def _triton_stages(device: torch.device, nvidia_stages: int) -> int:
    """Keep NVIDIA software-pipelining stages verbatim; cap on ROCm/XPU."""
    if is_nvidia_cuda_device(device):
        return nvidia_stages
    return min(nvidia_stages, 2)


def _assign_cluster_block(
    num_queries: int, num_clusters: int, device: torch.device
) -> int:
    if (
        device.type == "cuda"
        and getattr(torch.version, "hip", None) is None
        and _is_sm100_or_newer(0 if device.index is None else device.index)
    ):
        return 64
    return 128 if (num_queries >= 262_144 and num_clusters >= 128) else 64


def count_query_clusters(num_queries: int) -> int:
    """Choose the cluster count per head for ``num_queries`` tokens."""
    return max(
        1,
        min(
            MAX_CLUSTERS,
            round(num_queries / QUERIES_PER_CLUSTER),
            num_queries // MIN_CLUSTER_SIZE,
        ),
    )


@triton.jit
def _assign_clusters_kernel(
    Q,
    CENTROIDS,
    HALF_NORMS,
    ASSIGNMENT,
    BEST,
    SUMS,
    SIZES,
    stride_qh,
    stride_qn,
    N,
    G,
    BLOCK_QUERIES: tl.constexpr,
    BLOCK_CLUSTERS: tl.constexpr,
    D: tl.constexpr,
    HAS_SUMS: tl.constexpr,
    STORE_ASSIGNMENT: tl.constexpr,
    STORE_BEST: tl.constexpr,
):
    query_ids = tl.program_id(0) * BLOCK_QUERIES + tl.arange(0, BLOCK_QUERIES)
    h = tl.program_id(1)
    is_query = query_ids < N
    dims = tl.arange(0, D)
    q = tl.load(
        Q
        + h.to(tl.int64) * stride_qh
        + query_ids[:, None].to(tl.int64) * stride_qn
        + dims[None, :],
        mask=is_query[:, None],
        other=0.0,
    )
    best = tl.full([BLOCK_QUERIES], float("-inf"), tl.float32)
    best_cluster = tl.zeros([BLOCK_QUERIES], tl.int32)
    for first_cluster in range(0, G, BLOCK_CLUSTERS):
        cluster_ids = first_cluster + tl.arange(0, BLOCK_CLUSTERS)
        is_cluster = cluster_ids < G
        c = tl.load(
            CENTROIDS + (h * G + cluster_ids)[:, None] * D + dims[None, :],
            mask=is_cluster[:, None],
            other=0.0,
        )
        half_norm = tl.load(
            HALF_NORMS + h * G + cluster_ids,
            mask=is_cluster,
            other=float("inf"),
        )
        scores = tl.dot(q, tl.trans(c)) - half_norm[None, :]
        block_best, block_idx = tl.max(scores, 1, return_indices=True)
        block_cluster = block_idx.to(tl.int32) + first_cluster
        is_better = block_best > best
        best = tl.where(is_better, block_best, best)
        best_cluster = tl.where(is_better, block_cluster, best_cluster)

    if STORE_ASSIGNMENT:
        tl.store(
            ASSIGNMENT + h.to(tl.int64) * N + query_ids.to(tl.int64),
            best_cluster,
            mask=is_query,
        )
    if STORE_BEST:
        tl.store(
            BEST + h.to(tl.int64) * N + query_ids.to(tl.int64),
            best,
            mask=is_query,
        )
    if HAS_SUMS:
        dest = (h * G + best_cluster).to(tl.int64)
        tl.atomic_add(
            SUMS + dest[:, None] * D + dims[None, :],
            q.to(tl.float32),
            mask=is_query[:, None],
            sem="relaxed",
        )
        tl.atomic_add(
            SIZES + dest,
            tl.full([BLOCK_QUERIES], 1.0, tl.float32),
            mask=is_query,
            sem="relaxed",
        )


def _assign_to_centroids(
    queries: Tensor,
    centroids: Tensor,
    *,
    has_sums: bool,
    need_assignment: bool,
    need_best: bool,
) -> tuple[Tensor | None, Tensor | None, Tensor | None, Tensor | None]:
    num_heads, num_queries, head_dim = queries.shape
    num_clusters = centroids.shape[1]
    dummy = queries
    assignment = (
        torch.empty(
            num_heads, num_queries, device=queries.device, dtype=torch.int32
        )
        if need_assignment
        else None
    )
    best = (
        torch.empty(
            num_heads, num_queries, device=queries.device, dtype=torch.float32
        )
        if need_best
        else None
    )
    sums = (
        torch.zeros(
            num_heads * num_clusters,
            head_dim,
            device=queries.device,
            dtype=torch.float32,
        )
        if has_sums
        else None
    )
    sizes = (
        torch.zeros(
            num_heads * num_clusters,
            device=queries.device,
            dtype=torch.float32,
        )
        if has_sums
        else None
    )
    rounded = (
        centroids.to(queries.dtype)
        .reshape(num_heads * num_clusters, head_dim)
        .contiguous()
    )
    half_norms = (0.5 * (rounded.float() ** 2).sum(-1)).contiguous()
    block_clusters = _assign_cluster_block(
        num_queries, num_clusters, queries.device
    )
    _assign_clusters_kernel[(triton.cdiv(num_queries, 128), num_heads)](
        queries,
        rounded,
        half_norms,
        assignment if assignment is not None else dummy,
        best if best is not None else dummy,
        sums if sums is not None else dummy,
        sizes if sizes is not None else dummy,
        queries.stride(0),
        queries.stride(1),
        num_queries,
        num_clusters,
        BLOCK_QUERIES=128,
        BLOCK_CLUSTERS=block_clusters,
        D=head_dim,
        HAS_SUMS=has_sums,
        STORE_ASSIGNMENT=need_assignment,
        STORE_BEST=need_best,
        num_warps=NUM_WARPS,
        num_stages=2,
    )
    return assignment, best, sums, sizes


def _seed_centroids_d2(
    queries: Tensor, num_clusters: int, generator: torch.Generator
) -> Tensor:
    num_heads, num_queries, head_dim = queries.shape
    pool_size = min(num_queries, SEEDING_POOL_PER_CLUSTER * num_clusters)
    pool_idx = torch.randperm(
        num_queries, device=queries.device, generator=generator
    )
    pool = queries.index_select(1, pool_idx[:pool_size])
    rounds = min(SEEDING_ROUNDS, num_clusters)
    batch_sizes = [
        num_clusters // rounds + (idx < num_clusters % rounds)
        for idx in range(rounds)
    ]
    seeds = pool[:, : batch_sizes[0]].float()
    sq_norm = pool.float().pow(2).sum(-1)
    for batch_size in batch_sizes[1:]:
        _, best, _, _ = _assign_to_centroids(
            pool,
            seeds,
            has_sums=False,
            need_assignment=False,
            need_best=True,
        )
        assert best is not None
        sq_dist = (sq_norm - 2 * best).clamp_min(MIN_DIVISOR)
        uniform = torch.rand(
            num_heads, pool_size, device=queries.device, generator=generator
        ).clamp_(MIN_DIVISOR, 1.0 - GUMBEL_MARGIN)
        drawn = (
            (sq_dist.log() - torch.log(-torch.log(uniform)))
            .topk(batch_size, -1)
            .indices
        )
        seeds = torch.cat(
            [
                seeds,
                pool.gather(
                    1, drawn[..., None].expand(-1, -1, head_dim)
                ).float(),
            ],
            dim=1,
        )
    return seeds


def cluster_queries(
    queries: Tensor,
    generator: torch.Generator,
    *,
    init_centroids: Tensor | None = None,
    num_iters: int = KMEANS_ITERATIONS,
) -> tuple[Tensor, Tensor, Tensor]:
    """Cluster queries per head and return ``(assignment, c_bf16, c_fp32)``."""
    num_heads, num_queries, head_dim = queries.shape
    target_g = count_query_clusters(num_queries)
    if init_centroids is not None and init_centroids.shape == (
        num_heads,
        target_g,
        head_dim,
    ):
        centroids = init_centroids
    else:
        centroids = _seed_centroids_d2(queries, target_g, generator)

    assignment: Tensor | None = None
    iters = max(1, num_iters)
    for step_idx in range(iters):
        assignment, _, sums, sizes = _assign_to_centroids(
            queries,
            centroids,
            has_sums=True,
            need_assignment=(step_idx == iters - 1),
            need_best=False,
        )
        assert sums is not None and sizes is not None
        is_filled = sizes[:, None] > 0
        centroids = torch.where(
            is_filled,
            sums / sizes.clamp_min(1)[:, None],
            centroids.reshape(-1, head_dim),
        ).view(num_heads, -1, head_dim)
    assert assignment is not None
    centroids_bf16 = (
        centroids.to(queries.dtype).reshape(-1, head_dim).contiguous()
    )
    return assignment, centroids_bf16, centroids


def _estimate_waterfill_threshold(
    centroids: Tensor, keys_subsample: Tensor, layout: SamplingLayout
) -> Tensor:
    """Estimate initial water-filling log-thresholds on a key subsample."""
    num_heads = layout.num_heads
    num_clusters = layout.num_clusters
    head_dim = centroids.shape[-1]
    scores = (
        torch.bmm(
            centroids.view(num_heads, num_clusters, head_dim),
            keys_subsample.transpose(1, 2),
        )
        .float()
        .mul_(head_dim**-0.5)
        .flatten(0, 1)
    )
    sampled_budget = layout.budget * scores.shape[1] / layout.num_keys
    certain = torch.arange(int(math.ceil(sampled_budget)), device=scores.device)
    top, top_index = scores.topk(len(certain), -1)
    log_rest = torch.logsumexp(
        scores.scatter(1, top_index, float("-inf")), -1, keepdim=True
    )
    log_top_suffix = torch.logcumsumexp(top.flip(-1), -1).flip(-1)
    log_tail = torch.logaddexp(log_rest, log_top_suffix)
    thresholds = log_tail - torch.log(sampled_budget - certain)
    is_fitting = top < thresholds
    is_fitting[:, -1] = True
    first_fit = is_fitting.float().argmax(-1, keepdim=True)
    return thresholds.gather(1, first_fit)[:, 0].contiguous()


@triton.jit
def _measure_keys_kernel(
    CENTROIDS,
    K,
    THRESHOLD,
    CERTAIN,
    TAIL,
    stride_kh,
    stride_kn,
    clusters_per_head,
    num_keys,
    scale,
    split_keys,
    num_rows,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_KEYS: tl.constexpr,
    D: tl.constexpr,
):
    h = tl.program_id(0)
    split = tl.program_id(2)
    clusters = tl.program_id(1) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    is_row = clusters < clusters_per_head
    rows = h * clusters_per_head + tl.where(is_row, clusters, 0)
    dims = tl.arange(0, D)
    c = tl.load(CENTROIDS + rows[:, None] * D + dims[None, :])
    threshold = tl.load(THRESHOLD + rows)
    key_base = K + h.to(tl.int64) * stride_kh
    certain = tl.zeros([BLOCK_ROWS], tl.float32)
    tail = tl.zeros([BLOCK_ROWS], tl.float32)
    key_end = tl.minimum(num_keys, (split + 1) * split_keys)
    for start in range(split * split_keys, key_end, BLOCK_KEYS):
        key_ids = start + tl.arange(0, BLOCK_KEYS)
        is_key = key_ids < key_end
        k = tl.load(
            key_base
            + key_ids[:, None].to(tl.int64) * stride_kn
            + dims[None, :],
            mask=is_key[:, None],
            other=0.0,
        )
        pi = tl.where(
            is_key[None, :],
            tl.minimum(
                tl.exp2(
                    (tl.dot(c, tl.trans(k)) * scale - threshold[:, None])
                    * KERNEL_LOG2E
                ),
                1.0,
            ),
            0.0,
        )
        certain += tl.sum((pi >= 1.0).to(tl.float32), 1)
        tail += tl.sum(tl.where(pi < 1.0, pi, 0.0), 1)
    dest = split * num_rows + rows
    tl.store(CERTAIN + dest, certain, mask=is_row)
    tl.store(TAIL + dest, tail, mask=is_row)


@triton.jit
def _sample_keys_kernel(
    CENTROIDS,
    K,
    V,
    THRESHOLD,
    START_OFFSET,
    KEY_INDEX,
    LOG_WEIGHT,
    REGION_START,
    REGION_END,
    MASS_GAP,
    VALUE_GAP,
    SAMPLE_MASS,
    stride_kh,
    stride_kn,
    stride_vh,
    stride_vn,
    clusters_per_head,
    num_keys,
    max_keys,
    scale,
    split_keys,
    num_rows,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_KEYS: tl.constexpr,
    D: tl.constexpr,
):
    h = tl.program_id(0)
    split = tl.program_id(2)
    clusters = tl.program_id(1) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    is_row = clusters < clusters_per_head
    rows = h * clusters_per_head + tl.where(is_row, clusters, 0)
    dims = tl.arange(0, D)
    c = tl.load(CENTROIDS + rows[:, None] * D + dims[None, :])
    threshold = tl.load(THRESHOLD + rows)
    start_fixed = (tl.load(START_OFFSET + rows) * KERNEL_PROBABILITY_ONE).to(
        tl.int32
    )
    carry = tl.load(REGION_START + split * num_rows + rows).to(tl.int32)
    fraction = tl.zeros([BLOCK_ROWS], tl.int32)
    region_end = tl.load(REGION_END + split * num_rows + rows)
    key_base = K + h.to(tl.int64) * stride_kh
    value_base = V + h.to(tl.int64) * stride_vh
    slot_base = rows.to(tl.int64) * max_keys
    key_end = tl.minimum(num_keys, (split + 1) * split_keys)
    mass_gap = tl.zeros([BLOCK_ROWS], tl.float32)
    value_gap = tl.zeros([BLOCK_ROWS, D], tl.float32)
    sample_mass = tl.zeros([BLOCK_ROWS], tl.float32)
    for start in range(split * split_keys, key_end, BLOCK_KEYS):
        key_ids = start + tl.arange(0, BLOCK_KEYS)
        is_key = key_ids < key_end
        k = tl.load(
            key_base
            + key_ids[:, None].to(tl.int64) * stride_kn
            + dims[None, :],
            mask=is_key[:, None],
            other=0.0,
        )
        pi = tl.where(
            is_key[None, :],
            tl.minimum(
                tl.exp2(
                    (tl.dot(c, tl.trans(k)) * scale - threshold[:, None])
                    * KERNEL_LOG2E
                ),
                1.0,
            ),
            0.0,
        )
        pi_fixed = (pi * KERNEL_PROBABILITY_ONE + 0.5).to(tl.int32)
        shifted = (
            fraction[:, None] + tl.cumsum(pi_fixed, 1) - start_fixed[:, None]
        )
        hits_through = shifted >> KERNEL_PROBABILITY_BITS
        hits_before = (shifted - pi_fixed) >> KERNEL_PROBABILITY_BITS
        slot = carry[:, None] + hits_through
        is_hit = (
            (hits_through > hits_before)
            & (pi > 0)
            & (slot < region_end[:, None])
            & (slot < max_keys)
            & (slot >= 0)
            & is_row[:, None]
        )
        tl.store(
            KEY_INDEX + slot_base[:, None] + slot,
            key_ids[None, :].to(tl.int32)
            + tl.zeros([BLOCK_ROWS, BLOCK_KEYS], tl.int32),
            mask=is_hit,
        )
        tl.store(LOG_WEIGHT + slot_base[:, None] + slot, pi, mask=is_hit)
        block_sum = fraction + tl.sum(pi_fixed, 1)
        carry = carry + (block_sum >> KERNEL_PROBABILITY_BITS)
        fraction = block_sum & KERNEL_FRACTION_MASK
        is_tail = (pi < 1.0) & is_key[None, :] & is_row[:, None]
        gap = tl.where(is_tail, pi - is_hit.to(tl.float32), 0.0)
        mass_gap += tl.sum(gap, 1)
        sample_mass += tl.sum((is_tail & is_hit).to(tl.float32), 1)
        values = tl.load(
            value_base
            + key_ids[:, None].to(tl.int64) * stride_vn
            + dims[None, :],
            mask=is_key[:, None],
            other=0.0,
        )
        gap_high = gap.to(values.dtype)
        block_v_gap = tl.dot(gap_high, values)
        value_gap += tl.dot(
            (gap - gap_high.to(tl.float32)).to(values.dtype),
            values,
            block_v_gap,
        )
    dest = split * num_rows + rows
    tl.store(MASS_GAP + dest, mass_gap, mask=is_row)
    tl.store(
        VALUE_GAP + dest[:, None] * D + dims[None, :],
        value_gap,
        mask=is_row[:, None],
    )
    tl.store(SAMPLE_MASS + dest, sample_mass, mask=is_row)


@triton.jit
def _compact_slots_kernel(
    RAW_KEY_INDEX,
    RAW_PI,
    RAW_KEY_COUNT,
    OUT_KEY_INDEX,
    OUT_LOG_WEIGHT,
    OUT_KEY_COUNT,
    max_keys,
    BLOCK_SLOTS: tl.constexpr,
):
    row = tl.program_id(0)
    raw_end = tl.load(RAW_KEY_COUNT + row)
    base = row.to(tl.int64) * max_keys
    write_pos = 0
    cols = tl.arange(0, BLOCK_SLOTS)

    for start in range(0, raw_end, BLOCK_SLOTS):
        slots = start + cols
        in_range = slots < raw_end
        pi = tl.load(RAW_PI + base + slots, mask=in_range, other=float("inf"))
        valid = in_range & (pi < float("inf"))
        ki = tl.load(RAW_KEY_INDEX + base + slots, mask=valid, other=0)
        v_int = valid.to(tl.int32)
        dst_offset = write_pos + tl.cumsum(v_int, 0) - v_int
        tl.store(OUT_KEY_INDEX + base + dst_offset, ki, mask=valid)
        tl.store(OUT_LOG_WEIGHT + base + dst_offset, -tl.log2(pi), mask=valid)
        write_pos += tl.sum(v_int, 0)

    tl.store(OUT_KEY_COUNT + row, write_pos)
    for start in range(
        (write_pos // BLOCK_SLOTS) * BLOCK_SLOTS, max_keys, BLOCK_SLOTS
    ):
        slots = start + cols
        need_pad = (slots >= write_pos) & (slots < max_keys)
        tl.store(OUT_KEY_INDEX + base + slots, 0, mask=need_pad)
        tl.store(OUT_LOG_WEIGHT + base + slots, float("-inf"), mask=need_pad)


def build_sparse_plan(
    queries: Tensor,
    keys: Tensor,
    values: Tensor,
    budget_fraction: float,
    num_candidates: int,
    generator: torch.Generator,
    *,
    init_centroids: Tensor | None = None,
    kmeans_iters: int = KMEANS_ITERATIONS,
    min_sampled_keys: int = MIN_BUDGET,
) -> tuple[SparseAttentionPlan, Tensor]:
    """Create a sampled-key plan and return ``(plan, centroids_fp32)``."""
    assignment, centroids_bf16, centroids_fp32 = cluster_queries(
        queries,
        generator,
        init_centroids=init_centroids,
        num_iters=kmeans_iters,
    )
    num_heads = keys.shape[0]
    head_dim = keys.shape[-1]
    num_clusters = centroids_bf16.shape[0] // num_heads

    budget = min(
        num_candidates,
        max(
            MIN_BUDGET,
            min_sampled_keys,
            int(round(budget_fraction * num_candidates)),
        ),
    )
    blocks = triton.cdiv(num_candidates, MEASURE_KEY_BLOCK)
    programs = PROGRAMS_PER_SM * _multiprocessor_count(
        keys.device.type, keys.device.index or 0
    )
    programs_per_split = num_heads * triton.cdiv(num_clusters, ROW_BLOCK)
    splits = max(
        1,
        min(
            blocks,
            triton.cdiv(programs, programs_per_split),
            budget // MIN_BUDGET_PER_SPLIT,
        ),
    )
    split_keys = triton.cdiv(blocks, splits) * MEASURE_KEY_BLOCK
    layout = SamplingLayout(
        num_heads=num_heads,
        num_clusters=num_clusters,
        num_keys=num_candidates,
        num_splits=triton.cdiv(num_candidates, split_keys),
        split_keys=split_keys,
        budget=budget,
    )

    sub_size = min(layout.num_keys, SUBSAMPLE_SIZE)
    sub_idx = torch.randperm(
        layout.num_keys, device=keys.device, generator=generator
    )[:sub_size]
    start_tau = _estimate_waterfill_threshold(
        centroids_bf16, keys.index_select(1, sub_idx), layout
    )

    certain = torch.empty(
        layout.num_splits,
        layout.num_rows,
        device=keys.device,
        dtype=torch.float32,
    )
    tail = torch.empty_like(certain)
    _measure_keys_kernel[layout.grid](
        centroids_bf16,
        keys,
        start_tau,
        certain,
        tail,
        keys.stride(0),
        keys.stride(1),
        layout.num_clusters,
        layout.num_keys,
        head_dim**-0.5,
        layout.split_keys,
        layout.num_rows,
        BLOCK_ROWS=ROW_BLOCK,
        BLOCK_KEYS=MEASURE_KEY_BLOCK,
        D=head_dim,
        num_warps=NUM_WARPS,
        num_stages=_triton_stages(keys.device, 3),
    )

    scale = (
        (layout.budget - certain.sum(0)).clamp_min(MIN_REMAINING_BUDGET)
        / tail.sum(0).clamp_min(MIN_DIVISOR)
    ).clamp_max(MAX_STEP_SCALE)
    region_sizes = torch.floor(certain + scale[None] * tail) + SAFETY_SLOTS
    region_end = region_sizes.cumsum(0).contiguous()
    region_start = (region_end - region_sizes).contiguous()
    threshold = (start_tau - scale.log()).contiguous()
    max_keys = (
        int(math.ceil(float(region_end[-1].max()) / SAMPLED_KEY_ALIGN))
        * SAMPLED_KEY_ALIGN
    )

    rows = layout.num_rows
    raw_key_index = torch.zeros(
        rows, max_keys, device=keys.device, dtype=torch.int32
    )
    raw_pi = torch.full(
        (rows, max_keys), float("inf"), device=keys.device, dtype=torch.float32
    )
    raw_key_count = region_end[-1].clamp(0, max_keys).to(torch.int32)
    start_offset = torch.rand(
        rows, device=keys.device, generator=generator
    ).clamp_(START_MARGIN, 1.0 - START_MARGIN)
    mass_gap = torch.zeros(
        layout.num_splits, rows, device=keys.device, dtype=torch.float32
    )
    sample_mass = torch.zeros_like(mass_gap)
    value_gap = torch.zeros(
        layout.num_splits,
        rows,
        head_dim,
        device=keys.device,
        dtype=torch.float32,
    )

    _sample_keys_kernel[layout.grid](
        centroids_bf16,
        keys,
        values,
        threshold,
        start_offset,
        raw_key_index,
        raw_pi,
        region_start,
        region_end,
        mass_gap,
        value_gap,
        sample_mass,
        keys.stride(0),
        keys.stride(1),
        values.stride(0),
        values.stride(1),
        layout.num_clusters,
        layout.num_keys,
        max_keys,
        head_dim**-0.5,
        layout.split_keys,
        rows,
        BLOCK_ROWS=ROW_BLOCK,
        BLOCK_KEYS=SAMPLE_KEY_BLOCK,
        D=head_dim,
        num_warps=NUM_WARPS,
        num_stages=2,
    )

    key_index = torch.empty_like(raw_key_index)
    log_weight = torch.empty_like(raw_pi)
    key_count = torch.empty_like(raw_key_count)
    _compact_slots_kernel[(rows,)](
        raw_key_index,
        raw_pi,
        raw_key_count,
        key_index,
        log_weight,
        key_count,
        max_keys,
        BLOCK_SLOTS=128,
        num_warps=2,
    )
    correction = TailRatioCorrection(
        mass_gap=mass_gap.sum(0),
        value_gap=value_gap.sum(0).contiguous(),
        sample_mass=sample_mass.sum(0),
    )
    plan = SparseAttentionPlan(
        key_index=key_index,
        log_weight=log_weight,
        key_count=key_count,
        correction=correction,
        assignment=assignment,
        num_clusters=layout.num_clusters,
        max_keys=max_keys,
    )
    return plan, centroids_fp32


@triton.jit
def _build_tiles_kernel(
    ORDER,
    SIZES,
    QUERY_OFFSETS,
    TILE_OFFSETS,
    TILE_ROW,
    TILE_QUERIES,
    M,
    rows,
    total_queries,
    QUERY_TILE: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= rows:
        return
    sz = tl.load(SIZES + row)
    if sz <= 0:
        return
    q_off = tl.load(QUERY_OFFSETS + row)
    t_start = tl.load(TILE_OFFSETS + row)
    t_end = tl.load(TILE_OFFSETS + row + 1)
    cols = tl.arange(0, QUERY_TILE)
    for t in range(0, t_end - t_start):
        tile_idx = t_start + t
        tl.store(TILE_ROW + tile_idx, row)
        rank = tl.minimum(t * QUERY_TILE + cols, sz - 1)
        flat_idx = tl.minimum(q_off + rank, total_queries - 1)
        q_id = tl.load(ORDER + flat_idx) % M
        tl.store(
            TILE_QUERIES + tile_idx.to(tl.int64) * QUERY_TILE + cols,
            q_id.to(tl.int32),
        )


def _tile_queries(
    assignment: Tensor, num_clusters: int, query_tile: int
) -> tuple[Tensor, Tensor, Tensor, int]:
    num_heads, num_queries = assignment.shape
    rows = num_heads * num_clusters
    device = assignment.device
    row_of_query = (
        assignment.to(torch.int32)
        + (
            torch.arange(num_heads, device=device, dtype=torch.int32)
            * num_clusters
        )[:, None]
    ).reshape(-1)
    order = torch.argsort(row_of_query, stable=True)
    sizes = torch.zeros(rows, dtype=torch.int32, device=device)
    sizes.scatter_add_(0, row_of_query.long(), torch.ones_like(row_of_query))
    zero = torch.zeros(1, dtype=torch.int32, device=device)
    query_offsets = torch.cat([zero, sizes.cumsum(0, dtype=torch.int32)])
    tile_offsets = torch.cat(
        [
            zero,
            ((sizes + query_tile - 1) // query_tile).cumsum(
                0, dtype=torch.int32
            ),
        ]
    )
    max_tiles = num_heads * triton.cdiv(num_queries, query_tile) + rows
    tile_row = torch.empty(max_tiles, dtype=torch.int32, device=device)
    tile_queries = torch.empty(
        max_tiles * query_tile, dtype=torch.int32, device=device
    )
    _build_tiles_kernel[(rows,)](
        order,
        sizes,
        query_offsets,
        tile_offsets,
        tile_row,
        tile_queries,
        num_queries,
        rows,
        num_heads * num_queries,
        QUERY_TILE=query_tile,
        num_warps=2,
    )
    return tile_row, tile_queries, tile_offsets[-1:], max_tiles


@triton.jit
def _attend_exact_kernel(
    Q,
    K,
    V,
    OUT,
    LOG_SUM,
    stride_qh,
    stride_qn,
    stride_kh,
    stride_kn,
    stride_vh,
    stride_vn,
    M,
    scale_log2,
    exact_start,
    exact_end,
    BLOCK_QUERIES: tl.constexpr,
    BLOCK_KEYS: tl.constexpr,
    D: tl.constexpr,
):
    h = tl.program_id(1).to(tl.int64)
    query_ids = tl.program_id(0) * BLOCK_QUERIES + tl.arange(0, BLOCK_QUERIES)
    is_query = query_ids < M
    dims = tl.arange(0, D)
    q = tl.load(
        Q
        + h * stride_qh
        + query_ids[:, None].to(tl.int64) * stride_qn
        + dims[None, :],
        mask=is_query[:, None],
        other=0.0,
    )
    scaled_q = (q.to(tl.float32) * scale_log2).to(q.dtype)
    running_max = tl.full([BLOCK_QUERIES], KERNEL_MASKED_MAX, tl.float32)
    running_sum = tl.zeros([BLOCK_QUERIES], tl.float32)
    accumulator = tl.zeros([BLOCK_QUERIES, D], tl.float32)
    for start in range(exact_start, exact_end, BLOCK_KEYS):
        key_ids = start + tl.arange(0, BLOCK_KEYS)
        is_key = key_ids < exact_end
        k = tl.load(
            K
            + h * stride_kh
            + key_ids[:, None].to(tl.int64) * stride_kn
            + dims[None, :],
            mask=is_key[:, None],
            other=0.0,
        )
        scores = tl.where(
            is_key[None, :], tl.dot(scaled_q, tl.trans(k)), float("-inf")
        )
        v = tl.load(
            V
            + h * stride_vh
            + key_ids[:, None].to(tl.int64) * stride_vn
            + dims[None, :],
            mask=is_key[:, None],
            other=0.0,
        )
        new_max = tl.maximum(running_max, tl.max(scores, 1))
        rescale = tl.exp2(running_max - new_max)
        probs = tl.exp2(scores - new_max[:, None])
        running_sum = running_sum * rescale + tl.sum(probs, 1)
        accumulator = tl.dot(
            probs.to(v.dtype), v, accumulator * rescale[:, None]
        )
        running_max = new_max
    has_mass = running_sum > 0
    out = accumulator / tl.where(has_mass, running_sum, 1.0)[:, None]
    log_sum = tl.where(
        has_mass,
        running_max + tl.log2(tl.where(has_mass, running_sum, 1.0)),
        float("-inf"),
    )
    tl.store(
        OUT + h * M * D + query_ids[:, None].to(tl.int64) * D + dims[None, :],
        out,
        mask=is_query[:, None],
    )
    tl.store(LOG_SUM + h * M + query_ids.to(tl.int64), log_sum, mask=is_query)


@triton.jit
def _attend_sampled_kernel(
    Q,
    K,
    V,
    OUT,
    KEY_INDEX,
    LOG_WEIGHT,
    KEY_COUNT,
    TILE_ROW,
    TILE_QUERIES,
    NUM_TILES,
    EXACT_OUT,
    EXACT_LOG_SUM,
    MASS_GAP,
    VALUE_GAP,
    SAMPLE_MASS,
    stride_qh,
    stride_qn,
    stride_kh,
    stride_kn,
    stride_vh,
    stride_vn,
    stride_eo_h,
    stride_eo_n,
    stride_oh,
    stride_on,
    M,
    G,
    max_keys,
    scale_log2,
    USE_COMPACT_KV_OFF: tl.constexpr,
    BLOCK_QUERIES: tl.constexpr,
    BLOCK_KEYS: tl.constexpr,
    D: tl.constexpr,
):
    tile = tl.program_id(0)
    if tile >= tl.load(NUM_TILES):
        return
    row = tl.load(TILE_ROW + tile)
    h = (row // G).to(tl.int64)
    dims = tl.max_contiguous(tl.multiple_of(tl.arange(0, D), D), D)
    q_ids = tl.load(
        TILE_QUERIES
        + tile.to(tl.int64) * BLOCK_QUERIES
        + tl.arange(0, BLOCK_QUERIES)
    ).to(tl.int64)
    q = tl.load(Q + h * stride_qh + q_ids[:, None] * stride_qn + dims[None, :])
    scaled_q = (q.to(tl.float32) * scale_log2).to(q.dtype)

    running_max = tl.load(EXACT_LOG_SUM + h * M + q_ids)
    running_sum = tl.full([BLOCK_QUERIES], 1.0, tl.float32)
    accumulator = tl.load(
        EXACT_OUT
        + h * stride_eo_h
        + q_ids[:, None] * stride_eo_n
        + dims[None, :]
    ).to(tl.float32)
    tail_mass = tl.zeros([BLOCK_QUERIES], tl.float32)

    key_base = K + h * stride_kh
    value_base = V + h * stride_vh
    slot_base = row.to(tl.int64) * max_keys
    key_cnt = tl.load(KEY_COUNT + row)

    for start in range(0, key_cnt, BLOCK_KEYS):
        slots = start + tl.arange(0, BLOCK_KEYS)
        if USE_COMPACT_KV_OFF:
            key_ids = tl.load(KEY_INDEX + slot_base + slots).to(tl.int64)
            kv_off = key_ids[:, None] * D + dims[None, :]
            k = tl.load(key_base + kv_off)
            v_ptr = value_base + kv_off
        else:
            key_ids64 = tl.load(KEY_INDEX + slot_base + slots).to(tl.int64)
            k = tl.load(
                key_base + key_ids64[:, None] * stride_kn + dims[None, :]
            )
            v_ptr = value_base + key_ids64[:, None] * stride_vn + dims[None, :]
        log_w = tl.load(LOG_WEIGHT + slot_base + slots)
        scores = tl.dot(scaled_q, tl.trans(k)) + log_w[None, :]
        v = tl.load(v_ptr)
        new_max = tl.maximum(running_max, tl.max(scores, 1))
        new_max = tl.where(new_max == float("-inf"), KERNEL_MASKED_MAX, new_max)
        rescale = tl.exp2(running_max - new_max)
        accumulator = accumulator * rescale[:, None]
        running_sum = running_sum * rescale
        running_max = new_max
        probs = tl.exp2(scores - running_max[:, None])
        running_sum = running_sum + tl.sum(probs, 1)
        tail_mass = tail_mass * rescale + tl.sum(
            tl.where(log_w[None, :] > 0.0, probs, 0.0), 1
        )
        accumulator = tl.dot(probs.to(v.dtype), v, accumulator)

    ep_tile = tl.program_id(0)
    ep_row = tl.load(TILE_ROW + ep_tile)
    ep_h = (ep_row // G).to(tl.int64)
    ep_q_ids = tl.load(
        TILE_QUERIES
        + ep_tile.to(tl.int64) * BLOCK_QUERIES
        + tl.arange(0, BLOCK_QUERIES)
    ).to(tl.int64)

    sample_mass = tl.load(SAMPLE_MASS + ep_row)
    ratio = tl.where(sample_mass > 0, tail_mass / sample_mass, 0.0)
    accumulator += (
        ratio[:, None]
        * tl.load(VALUE_GAP + ep_row.to(tl.int64) * D + dims)[None, :]
    )
    running_sum += ratio * tl.load(MASS_GAP + ep_row)
    out = accumulator / tl.where(running_sum > 0, running_sum, 1.0)[:, None]
    tl.store(
        OUT + ep_h * stride_oh + ep_q_ids[:, None] * stride_on + dims[None, :],
        out.to(OUT.dtype.element_ty),
    )


def _select_sampled_tiling(
    m_queries: int, num_clusters: int, device: torch.device
) -> tuple[int, int, int, int]:
    avg_queries = m_queries / max(1, num_clusters)
    if avg_queries < 80.0:
        return 64, 128, 4, _triton_stages(device, 2)
    if (
        is_nvidia_cuda_device(device)
        and avg_queries >= 220.0
        and _is_low_bandwidth_gpu(0 if device.index is None else device.index)
    ):
        return 256, 64, 8, 3
    return 128, 64, 4, _triton_stages(device, 3)


def attend_with_plan(
    queries: Tensor,
    keys: Tensor,
    values: Tensor,
    plan: SparseAttentionPlan,
    first_query: int,
    exact_start: int,
    exact_end: int,
) -> Tensor:
    """Combine exact special-token and sampled patch-key attention."""
    num_heads, m_len, head_dim = queries.shape
    scale_log2 = head_dim**-0.5 * LOG2E
    exact_out = torch.empty(
        num_heads, m_len, head_dim, device=queries.device, dtype=torch.float32
    )
    exact_log_sum = torch.empty(
        num_heads, m_len, device=queries.device, dtype=torch.float32
    )
    _attend_exact_kernel[(triton.cdiv(m_len, EXACT_QUERY_BLOCK), num_heads)](
        queries,
        keys,
        values,
        exact_out,
        exact_log_sum,
        queries.stride(0),
        queries.stride(1),
        keys.stride(0),
        keys.stride(1),
        values.stride(0),
        values.stride(1),
        m_len,
        scale_log2,
        exact_start,
        exact_end,
        BLOCK_QUERIES=EXACT_QUERY_BLOCK,
        BLOCK_KEYS=EXACT_KEY_BLOCK,
        D=head_dim,
        num_warps=NUM_WARPS,
        num_stages=_triton_stages(queries.device, EXACT_STAGES),
    )

    q_tile, bk, warps, stages = _select_sampled_tiling(
        m_len, plan.num_clusters, queries.device
    )
    tile_row, tile_queries, num_tiles, max_tiles = _tile_queries(
        plan.assignment[:, first_query : first_query + m_len],
        plan.num_clusters,
        q_tile,
    )
    out = torch.empty(
        m_len, num_heads, head_dim, device=queries.device, dtype=queries.dtype
    )
    head_major_out = out.permute(1, 0, 2)
    corr = plan.correction
    compact_kv = (
        keys.stride(1) == head_dim
        and values.stride(1) == head_dim
        and keys.stride(2) == 1
        and values.stride(2) == 1
        and keys.shape[1] * head_dim < (1 << 31) - 1024
    )
    _attend_sampled_kernel[(max_tiles,)](
        queries,
        keys,
        values,
        head_major_out,
        plan.key_index,
        plan.log_weight,
        plan.key_count,
        tile_row,
        tile_queries,
        num_tiles,
        exact_out,
        exact_log_sum,
        corr.mass_gap,
        corr.value_gap,
        corr.sample_mass,
        queries.stride(0),
        queries.stride(1),
        keys.stride(0),
        keys.stride(1),
        values.stride(0),
        values.stride(1),
        exact_out.stride(0),
        exact_out.stride(1),
        head_major_out.stride(0),
        head_major_out.stride(1),
        m_len,
        plan.num_clusters,
        plan.max_keys,
        scale_log2,
        USE_COMPACT_KV_OFF=compact_kv,
        BLOCK_QUERIES=q_tile,
        BLOCK_KEYS=bk,
        D=head_dim,
        num_warps=warps,
        num_stages=stages,
    )
    return out

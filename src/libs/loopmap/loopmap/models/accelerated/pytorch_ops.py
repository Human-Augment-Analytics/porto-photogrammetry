# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Portable vectorized PyTorch kernels for accelerated LoopMap inference.

Implements the exact same arithmetic as the Triton kernels in ``fused_ops.py``
and ``sparse_ops.py``—including ASAP3R-style clustered importance-sampled
global attention with Horvitz-Thompson ratio tail correction—using pure
PyTorch ops so accelerated inference runs on Apple Silicon MPS, CPU, and
AMD/Intel/NVIDIA GPUs without Triton.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from loopmap.models._device import device_compute_dtype
from loopmap.models.layers.attention import rope_apply
from loopmap.models.memory_efficient_inference import (
    MemoryEfficientInference,
    _frame_tiles,
)
from loopmap.models.weight_quantization import W8A16Linear, masked_linear_bias

from .sparse_ops import (
    GUMBEL_MARGIN,
    KMEANS_ITERATIONS,
    LOG2E,
    MASKED_MAX,
    MAX_STEP_SCALE,
    MIN_BUDGET,
    MIN_DIVISOR,
    MIN_REMAINING_BUDGET,
    PROBABILITY_BITS,
    SAFETY_SLOTS,
    SAMPLED_KEY_ALIGN,
    SEEDING_POOL_PER_CLUSTER,
    SEEDING_ROUNDS,
    START_MARGIN,
    SUBSAMPLE_SIZE,
    SparseAttentionPlan,
    TailRatioCorrection,
    _estimate_waterfill_threshold,
    count_query_clusters,
)

CACHED_W_ATTR = "_loopmap_acc_w_compute"
CACHED_B_ATTR = "_loopmap_acc_b_compute"
CACHED_QW_ATTR = "_loopmap_acc_qw_compute"
CACHED_QB_ATTR = "_loopmap_acc_qb_compute"
CACHED_SIG_ATTR = "_loopmap_acc_cache_sig_compute"

_PROBABILITY_ONE = float(1 << PROBABILITY_BITS)
_FRACTION_MASK = (1 << PROBABILITY_BITS) - 1
_SCORE_BUDGET_ELEMS = 32_000_000
_ATTEND_SCORE_BUDGET_BYTES = 128 * 1024 * 1024


def compute_dtype_for_device(device: torch.device) -> torch.dtype:
    """Return the active compute dtype for ``device`` (BF16, FP16, or FP32)."""
    dtype = device_compute_dtype(device)
    return torch.float32 if dtype is None else dtype


def _linear_cache_signature(
    linear: nn.Linear, dtype: torch.dtype
) -> tuple[object, ...]:
    weight = linear.weight
    bias = linear.bias
    mask = getattr(linear, "bias_mask", None)
    w_ver = None if weight.is_inference() else weight._version
    b_ver = None if bias is None or bias.is_inference() else bias._version
    m_ver = None if mask is None or mask.is_inference() else mask._version
    return (
        dtype,
        weight.data_ptr(),
        w_ver,
        weight.device,
        None if bias is None else (bias.data_ptr(), b_ver),
        None if mask is None else (mask.data_ptr(), m_ver),
    )


def _refresh_linear_compute(linear: nn.Linear, dtype: torch.dtype) -> None:
    sig = _linear_cache_signature(linear, dtype)
    cached_w = getattr(linear, CACHED_W_ATTR, None)
    if (
        cached_w is not None
        and getattr(linear, CACHED_SIG_ATTR, None) == sig
        and cached_w.device == linear.weight.device
    ):
        return
    with torch.no_grad():
        w_cast = linear.weight.to(dtype).contiguous()
        bias = masked_linear_bias(linear)
        b_cast = None if bias is None else bias.to(dtype).contiguous()
        linear.register_buffer(CACHED_W_ATTR, w_cast, persistent=False)
        linear.register_buffer(CACHED_B_ATTR, b_cast, persistent=False)
        if linear.out_features == 3 * linear.in_features:
            dim = linear.in_features
            linear.register_buffer(
                CACHED_QW_ATTR, w_cast[:dim].contiguous(), persistent=False
            )
            linear.register_buffer(
                CACHED_QB_ATTR,
                None if b_cast is None else b_cast[:dim].contiguous(),
                persistent=False,
            )
        setattr(linear, CACHED_SIG_ATTR, sig)


def ensure_compute_linear_cache(
    module: nn.Module, *, enabled: bool, dtype: torch.dtype
) -> None:
    """Populate or clear cached compute-dtype linear weights."""
    if not enabled or dtype == torch.float32:
        clear_compute_linear_cache(module)
        return
    for sub in module.modules():
        if (
            isinstance(sub, nn.Linear)
            and not isinstance(sub, W8A16Linear)
            and sub.weight.numel() > 0
            and sub.weight.device.type != "cpu"
        ):
            _refresh_linear_compute(sub, dtype)


def clear_compute_linear_cache(module: nn.Module) -> None:
    """Remove cached compute-dtype linear weights from ``module``."""
    for sub in module.modules():
        if isinstance(sub, nn.Linear):
            for attr in (
                CACHED_W_ATTR,
                CACHED_B_ATTR,
                CACHED_QW_ATTR,
                CACHED_QB_ATTR,
            ):
                sub._buffers.pop(attr, None)
                sub.__dict__.pop(attr, None)
            sub.__dict__.pop(CACHED_SIG_ATTR, None)


def linear_compute(x: Tensor, linear: nn.Linear) -> Tensor:
    """Apply ``linear`` in ``x.dtype`` using W8A16 or validated cache."""
    if isinstance(linear, W8A16Linear):
        w = linear.dequantize_weight(x.dtype)
        b = linear.cached_bias(x.dtype)
        return F.linear(x, w, b)
    if CACHED_W_ATTR in linear._buffers:
        if getattr(linear, CACHED_SIG_ATTR, None) != _linear_cache_signature(
            linear, x.dtype
        ):
            _refresh_linear_compute(linear, x.dtype)
        weight = linear._buffers.get(CACHED_W_ATTR)
        if weight is not None and weight.device == x.device:
            return F.linear(x, weight, linear._buffers.get(CACHED_B_ATTR))
    bias = masked_linear_bias(linear)
    return F.linear(
        x,
        linear.weight.to(x.dtype),
        None if bias is None else bias.to(x.dtype),
    )


def q_linear_compute(x: Tensor, qkv: nn.Linear, channels: int) -> Tensor:
    """Project only the query rows ``[:channels]`` of ``qkv`` in ``x.dtype``."""
    if isinstance(qkv, W8A16Linear):
        w = qkv.dequantize_weight(x.dtype, out_rows=channels)
        b = qkv.cached_bias(x.dtype, out_rows=channels)
        return F.linear(x, w, b)
    if CACHED_QW_ATTR in qkv._buffers:
        if getattr(qkv, CACHED_SIG_ATTR, None) != _linear_cache_signature(
            qkv, x.dtype
        ):
            _refresh_linear_compute(qkv, x.dtype)
        q_weight = qkv._buffers.get(CACHED_QW_ATTR)
        if q_weight is not None and q_weight.device == x.device:
            return F.linear(x, q_weight, qkv._buffers.get(CACHED_QB_ATTR))
    bias = masked_linear_bias(qkv)
    return F.linear(
        x,
        qkv.weight[:channels].to(x.dtype),
        None if bias is None else bias[:channels].to(x.dtype),
    )


def layer_norm_to_compute(
    x: Tensor, norm: nn.LayerNorm, compute_dtype: torch.dtype
) -> Tensor:
    """Compute FP32 LayerNorm on ``x`` and cast to ``compute_dtype``."""
    out = F.layer_norm(
        x.float(),
        norm.normalized_shape,
        None if norm.weight is None else norm.weight.float(),
        None if norm.bias is None else norm.bias.float(),
        norm.eps,
    )
    return out.to(compute_dtype)


def _apply_qk_norm_and_rope(
    q: Tensor,
    k: Tensor | None,
    attention: nn.Module,
    rope: tuple[Tensor, Tensor] | None,
    compute_dtype: torch.dtype,
) -> tuple[Tensor, Tensor | None]:
    """Apply optional FP32 Q/K LayerNorm and 2D RoPE on ``(B, H, T, D)``."""
    if getattr(attention, "use_qk_norm", False):
        q = F.layer_norm(
            q.float(),
            attention.q_norm.normalized_shape,
            attention.q_norm.weight.float(),
            attention.q_norm.bias.float(),
            attention.q_norm.eps,
        )
        if k is not None:
            k = F.layer_norm(
                k.float(),
                attention.k_norm.normalized_shape,
                attention.k_norm.weight.float(),
                attention.k_norm.bias.float(),
                attention.k_norm.eps,
            )
    if rope is not None:
        sin, cos = rope
        sin_f = sin.float()
        cos_f = cos.float()
        seq_len = q.shape[-2]
        prefix = seq_len - sin_f.shape[-2]
        q_f = q.float()
        q_patch = rope_apply(q_f[:, :, prefix:, :], sin_f, cos_f)
        q = torch.cat((q_f[:, :, :prefix, :], q_patch), dim=-2)
        if k is not None:
            k_f = k.float()
            k_patch = rope_apply(k_f[:, :, prefix:, :], sin_f, cos_f)
            k = torch.cat((k_f[:, :, :prefix, :], k_patch), dim=-2)
    return q.to(compute_dtype), None if k is None else k.to(compute_dtype)


def finish_block_inplace(
    block: nn.Module,
    x: Tensor,
    attended: Tensor,
    compute_dtype: torch.dtype,
) -> None:
    """Output proj, LayerScale, norm2, GELU MLP, and LayerScale in place."""
    proj_out = linear_compute(attended, block.attn.proj)
    x.add_(proj_out.float() * block.ls1.gamma.float())
    norm2_c = layer_norm_to_compute(x, block.norm2, compute_dtype)
    h = linear_compute(norm2_c, block.mlp.fc1)
    h = F.gelu(h.float()).to(compute_dtype)
    mlp_out = linear_compute(h, block.mlp.fc2)
    x.add_(mlp_out.float() * block.ls2.gamma.float())


def run_dense_block_inplace(
    block: nn.Module,
    tokens_3d: Tensor,
    rope: tuple[Tensor, Tensor] | None,
    compute_dtype: torch.dtype,
) -> None:
    """Run a dense ``SelfAttentionBlock`` in place on ``(B_frames, T, C)``."""
    b_frames, seq_len, channels = tokens_3d.shape
    num_heads = block.attn.num_heads
    head_dim = channels // num_heads
    flat_tokens = tokens_3d.view(-1, channels)

    norm1_c = layer_norm_to_compute(flat_tokens, block.norm1, compute_dtype)
    qkv = linear_compute(norm1_c, block.attn.qkv).view(
        b_frames, seq_len, 3, num_heads, head_dim
    )
    del norm1_c
    q, k, v = (t.transpose(1, 2) for t in torch.unbind(qkv, dim=2))
    del qkv
    q, k = _apply_qk_norm_and_rope(q, k, block.attn, rope, compute_dtype)
    assert k is not None
    attended = F.scaled_dot_product_attention(q, k, v)
    del q, k, v
    attended = attended.transpose(1, 2).reshape(-1, channels)
    finish_block_inplace(block, flat_tokens, attended, compute_dtype)


def run_dense_global_block_inplace(
    block: nn.Module,
    tokens: Tensor,
    chunks: list[slice],
    *,
    free_vram_bytes: int,
    compute_dtype: torch.dtype,
) -> None:
    """Run exact dense global attention in place on ``(N, C)`` FP32 tokens."""
    num_tokens, channels = tokens.shape
    num_heads = block.attn.num_heads
    head_dim = channels // num_heads
    elem_bytes = torch.empty((), dtype=compute_dtype).element_size()

    if free_vram_bytes >= int(8.25 * elem_bytes * num_tokens * channels):
        q = torch.empty(
            (1, num_heads, num_tokens, head_dim),
            device=tokens.device,
            dtype=compute_dtype,
        )
        k = torch.empty_like(q)
        v = torch.empty_like(q)
        for chunk in chunks:
            c_len = chunk.stop - chunk.start
            norm1_c = layer_norm_to_compute(
                tokens[chunk], block.norm1, compute_dtype
            )
            qkv = linear_compute(norm1_c, block.attn.qkv).view(
                1, c_len, 3, num_heads, head_dim
            )
            del norm1_c
            qc, kc, vc = (t.transpose(1, 2) for t in torch.unbind(qkv, dim=2))
            del qkv
            qc, kc = _apply_qk_norm_and_rope(
                qc, kc, block.attn, None, compute_dtype
            )
            assert kc is not None
            q[:, :, chunk] = qc
            k[:, :, chunk] = kc
            v[:, :, chunk] = vc
            del qc, kc, vc
        attended_all = (
            F.scaled_dot_product_attention(q, k, v)
            .transpose(1, 2)
            .reshape(num_tokens, channels)
        )
        del q, k, v
        for chunk in chunks:
            finish_block_inplace(
                block, tokens[chunk], attended_all[chunk], compute_dtype
            )
        del attended_all
        return

    k = torch.empty(
        (1, num_heads, num_tokens, head_dim),
        device=tokens.device,
        dtype=compute_dtype,
    )
    v = torch.empty_like(k)
    for chunk in chunks:
        c_len = chunk.stop - chunk.start
        norm1_c = layer_norm_to_compute(
            tokens[chunk], block.norm1, compute_dtype
        )
        qkv = linear_compute(norm1_c, block.attn.qkv).view(
            1, c_len, 3, num_heads, head_dim
        )
        del norm1_c
        _, kc, vc = (t.transpose(1, 2) for t in torch.unbind(qkv, dim=2))
        del qkv
        if getattr(block.attn, "use_qk_norm", False):
            kc = F.layer_norm(
                kc.float(),
                block.attn.k_norm.normalized_shape,
                block.attn.k_norm.weight.float(),
                block.attn.k_norm.bias.float(),
                block.attn.k_norm.eps,
            ).to(compute_dtype)
        k[:, :, chunk] = kc
        v[:, :, chunk] = vc
        del kc, vc

    for chunk in chunks:
        c_len = chunk.stop - chunk.start
        norm1_c = layer_norm_to_compute(
            tokens[chunk], block.norm1, compute_dtype
        )
        q_chunk = (
            q_linear_compute(norm1_c, block.attn.qkv, channels)
            .view(1, c_len, num_heads, head_dim)
            .transpose(1, 2)
        )
        del norm1_c
        q_chunk, _ = _apply_qk_norm_and_rope(
            q_chunk, None, block.attn, None, compute_dtype
        )
        attended = (
            F.scaled_dot_product_attention(q_chunk, k, v)
            .transpose(1, 2)
            .reshape(c_len, channels)
        )
        del q_chunk
        finish_block_inplace(block, tokens[chunk], attended, compute_dtype)
        del attended


def run_dense_global_block_sp_inplace(
    block: nn.Module,
    tokens: Tensor,
    chunks: list[slice],
    sequence_parallel: object,
    tokens_per_frame: int,
    compute_dtype: torch.dtype,
) -> None:
    """Run exact dense global attention across sequence-parallel ranks."""
    _, channels = tokens.shape
    num_heads = block.attn.num_heads
    head_dim = channels // num_heads
    global_tokens = sequence_parallel.global_view_count * tokens_per_frame
    token_offset = sequence_parallel.view_offset * tokens_per_frame

    k = torch.empty(
        (1, num_heads, global_tokens, head_dim),
        device=tokens.device,
        dtype=compute_dtype,
    )
    v = torch.empty_like(k)
    for chunk in chunks:
        c_len = chunk.stop - chunk.start
        norm1_c = layer_norm_to_compute(
            tokens[chunk], block.norm1, compute_dtype
        )
        qkv = linear_compute(norm1_c, block.attn.qkv).view(
            1, c_len, 3, num_heads, head_dim
        )
        del norm1_c
        _, kc, vc = (t.transpose(1, 2) for t in torch.unbind(qkv, dim=2))
        del qkv
        if getattr(block.attn, "use_qk_norm", False):
            kc = F.layer_norm(
                kc.float(),
                block.attn.k_norm.normalized_shape,
                block.attn.k_norm.weight.float(),
                block.attn.k_norm.bias.float(),
                block.attn.k_norm.eps,
            ).to(compute_dtype)
        dst = slice(token_offset + chunk.start, token_offset + chunk.stop)
        k[:, :, dst] = kc
        v[:, :, dst] = vc
        del kc, vc

    sequence_parallel.fill_from_owners(
        k, dim=2, units_per_view=tokens_per_frame
    )
    sequence_parallel.fill_from_owners(
        v, dim=2, units_per_view=tokens_per_frame
    )

    for chunk in chunks:
        c_len = chunk.stop - chunk.start
        norm1_c = layer_norm_to_compute(
            tokens[chunk], block.norm1, compute_dtype
        )
        q_chunk = (
            q_linear_compute(norm1_c, block.attn.qkv, channels)
            .view(1, c_len, num_heads, head_dim)
            .transpose(1, 2)
        )
        del norm1_c
        q_chunk, _ = _apply_qk_norm_and_rope(
            q_chunk, None, block.attn, None, compute_dtype
        )
        attended = (
            F.scaled_dot_product_attention(q_chunk, k, v)
            .transpose(1, 2)
            .reshape(c_len, channels)
        )
        del q_chunk
        finish_block_inplace(block, tokens[chunk], attended, compute_dtype)
        del attended


def encode_vit_images_pytorch(
    image_encoder: nn.Module, images: Tensor, compute_dtype: torch.dtype
) -> Tensor:
    """Run DINOv3 ViT-L patch encoding with portable in-place blocks."""
    batch_size, num_frames, num_channels, height, width = images.shape
    patch_size = image_encoder.patch_size
    if num_channels != 3:
        raise ValueError(f"Expected 3 input channels, got {num_channels}")
    if height <= 0 or width <= 0 or height % patch_size or width % patch_size:
        raise ValueError(
            f"Image size {height}x{width} must be positive and a multiple of "
            f"the patch size {patch_size}; resize the images first "
            "(e.g. loopmap.inference.load_images)."
        )
    normalized = (images - image_encoder._image_mean) / image_encoder._image_std
    normalized = normalized.reshape(
        batch_size * num_frames, num_channels, height, width
    )
    vit = image_encoder.patch_embed
    use_autocast = compute_dtype != torch.float32
    with torch.autocast(
        device_type=images.device.type,
        dtype=compute_dtype,
        enabled=use_autocast,
        cache_enabled=False,
    ):
        x, (h_grid, w_grid) = vit.prepare_tokens_with_masks(normalized, None)
    x = x.float().contiguous()
    rope = (
        vit.rope_embed(H=h_grid, W=w_grid)
        if vit.rope_embed is not None
        else None
    )
    for blk in vit.blocks:
        run_dense_block_inplace(blk, x, rope, compute_dtype)
    n_prefix = vit.n_storage_tokens + 1
    patch_x = x[:, n_prefix:].contiguous()
    return F.layer_norm(
        patch_x,
        (vit.embed_dim,),
        vit.norm.weight.float(),
        vit.norm.bias.float(),
        vit.norm.eps,
    )


def project_qkv_for_sparse(
    block: nn.Module,
    tokens_2d: Tensor,
    chunks: list[slice],
    compute_dtype: torch.dtype,
    *,
    key_position: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Project and normalize Q, K, V into ``(H, N, D)`` in ``compute_dtype``."""
    num_tokens, channels = tokens_2d.shape
    num_heads = block.attn.num_heads
    head_dim = channels // num_heads
    shape = (num_heads, num_tokens, head_dim)
    queries = torch.empty(shape, device=tokens_2d.device, dtype=compute_dtype)
    keys = torch.empty_like(queries)
    values = torch.empty_like(queries)
    for chunk in chunks:
        c_len = chunk.stop - chunk.start
        norm1_c = layer_norm_to_compute(
            tokens_2d[chunk], block.norm1, compute_dtype
        )
        qkv = linear_compute(norm1_c, block.attn.qkv).view(
            1, c_len, 3, num_heads, head_dim
        )
        del norm1_c
        qc, kc, vc = (t.transpose(1, 2) for t in torch.unbind(qkv, dim=2))
        del qkv
        qc, kc = _apply_qk_norm_and_rope(
            qc, kc, block.attn, None, compute_dtype
        )
        assert kc is not None
        queries[:, chunk] = qc[0]
        if key_position is None:
            keys[:, chunk] = kc[0]
            values[:, chunk] = vc[0]
        else:
            dst_idx = key_position[chunk].long()
            keys[:, dst_idx] = kc[0]
            values[:, dst_idx] = vc[0]
        del qc, kc, vc
    return queries, keys, values


def project_q_slice_for_sparse(
    block: nn.Module,
    tokens_slice: Tensor,
    compute_dtype: torch.dtype,
) -> Tensor:
    """Project and normalize Q slice ``(H, S, D)`` in ``compute_dtype``."""
    s_len, channels = tokens_slice.shape
    num_heads = block.attn.num_heads
    head_dim = channels // num_heads
    norm1_c = layer_norm_to_compute(tokens_slice, block.norm1, compute_dtype)
    qc = (
        q_linear_compute(norm1_c, block.attn.qkv, channels)
        .view(1, s_len, num_heads, head_dim)
        .transpose(1, 2)
    )
    del norm1_c
    qc, _ = _apply_qk_norm_and_rope(qc, None, block.attn, None, compute_dtype)
    return qc[0]


def build_aggregator_input_pytorch(
    token_fusion: nn.Linear,
    original_tokens: Tensor,
    latent_state: Tensor | None,
    config: MemoryEfficientInference,
    device: torch.device,
) -> Tensor:
    """Assemble FP32 aggregator input ``(B, F, T, C)`` without ``torch.cat``."""
    batch_size, num_frames, tokens_per_frame, embed_dim = original_tokens.shape
    if latent_state is None and original_tokens.device == device:
        return original_tokens.float().clone()

    tokens = torch.empty(
        (batch_size, num_frames, tokens_per_frame, embed_dim),
        dtype=torch.float32,
        device=device,
    )
    weight = token_fusion.weight.float()
    w0_t = weight[:, :embed_dim].t()
    w1_t = weight[:, embed_dim:].t()
    bias = token_fusion.bias.float()

    for batches, frames in _frame_tiles(
        batch_size, num_frames, config.frames_per_chunk(tokens_per_frame)
    ):
        x0 = original_tokens[batches, frames].to(
            device=device, dtype=torch.float32
        )
        dst = tokens[batches, frames]
        if latent_state is None:
            dst.copy_(x0)
        else:
            z = latent_state[batches, frames].to(
                device=device, dtype=torch.float32
            )
            dst_2d = dst.view(-1, embed_dim)
            torch.addmm(bias, x0.reshape(-1, embed_dim), w0_t, out=dst_2d)
            dst_2d.addmm_(z.reshape(-1, embed_dim), w1_t)
    return tokens


# ---------------------------------------------------------------------------
# Portable vectorized PyTorch ASAP3R sparse attention
# ---------------------------------------------------------------------------


def _safe_randperm(
    n: int, device: torch.device, generator: torch.Generator
) -> Tensor:
    try:
        return torch.randperm(n, device=device, generator=generator)
    except (RuntimeError, NotImplementedError):
        cpu_gen = torch.Generator(device="cpu").manual_seed(
            generator.initial_seed()
        )
        cpu_perm = torch.randperm(n, device="cpu", generator=cpu_gen)
        return cpu_perm.to(device)


def _safe_rand(
    shape: tuple[int, ...], device: torch.device, generator: torch.Generator
) -> Tensor:
    try:
        return torch.rand(shape, device=device, generator=generator)
    except (RuntimeError, NotImplementedError):
        cpu_gen = torch.Generator(device="cpu").manual_seed(
            generator.initial_seed()
        )
        cpu_rand = torch.rand(shape, device="cpu", generator=cpu_gen)
        return cpu_rand.to(device)


def _assign_to_centroids_pytorch(
    queries: Tensor,
    centroids: Tensor,
    *,
    has_sums: bool,
    need_assignment: bool,
    need_best: bool,
) -> tuple[Tensor | None, Tensor | None, Tensor | None, Tensor | None]:
    """Chunked GEMM centroid assignment matching ``_assign_clusters_kernel``."""
    num_heads, num_queries, head_dim = queries.shape
    num_clusters = centroids.shape[1]
    device = queries.device
    compute_dtype = queries.dtype

    c_cast = centroids.to(compute_dtype)
    c_t = c_cast.transpose(1, 2).contiguous()  # (H, D, G)
    half_norms = 0.5 * c_cast.float().square().sum(dim=-1)  # (H, G)

    assignment = (
        torch.empty((num_heads, num_queries), device=device, dtype=torch.int32)
        if need_assignment
        else None
    )
    best = (
        torch.empty(
            (num_heads, num_queries), device=device, dtype=torch.float32
        )
        if need_best
        else None
    )
    sums = (
        torch.zeros(
            (num_heads * num_clusters, head_dim),
            device=device,
            dtype=torch.float32,
        )
        if has_sums
        else None
    )
    sizes = (
        torch.zeros(
            (num_heads * num_clusters,), device=device, dtype=torch.float32
        )
        if has_sums
        else None
    )

    q_chunk = max(
        256,
        min(4096, _SCORE_BUDGET_ELEMS // max(1, num_heads * num_clusters)),
    )
    head_offsets = (
        torch.arange(num_heads, device=device, dtype=torch.long) * num_clusters
    )[:, None]

    for start in range(0, num_queries, q_chunk):
        stop = min(start + q_chunk, num_queries)
        q_blk = queries[:, start:stop]  # (H, Q_c, D)
        scores = (
            torch.bmm(q_blk, c_t).float() - half_norms[:, None, :]
        )  # (H, Q_c, G)
        blk_best, blk_idx = scores.max(dim=-1)  # (H, Q_c)
        if assignment is not None:
            assignment[:, start:stop] = blk_idx.to(torch.int32)
        if best is not None:
            best[:, start:stop] = blk_best
        if has_sums:
            assert sums is not None and sizes is not None
            flat_dest = (head_offsets + blk_idx).reshape(-1)
            sums.index_add_(0, flat_dest, q_blk.reshape(-1, head_dim).float())
            sizes.index_add_(
                0,
                flat_dest,
                torch.ones(
                    flat_dest.shape[0], device=device, dtype=torch.float32
                ),
            )

    return assignment, best, sums, sizes


def _seed_centroids_d2_pytorch(
    queries: Tensor, num_clusters: int, generator: torch.Generator
) -> Tensor:
    num_heads, num_queries, head_dim = queries.shape
    pool_size = min(num_queries, SEEDING_POOL_PER_CLUSTER * num_clusters)
    pool_idx = _safe_randperm(num_queries, queries.device, generator)
    pool = queries.index_select(1, pool_idx[:pool_size])
    rounds = min(SEEDING_ROUNDS, num_clusters)
    batch_sizes = [
        num_clusters // rounds + (idx < num_clusters % rounds)
        for idx in range(rounds)
    ]
    seeds = pool[:, : batch_sizes[0]].float()
    sq_norm = pool.float().pow(2).sum(-1)
    for batch_size in batch_sizes[1:]:
        _, best, _, _ = _assign_to_centroids_pytorch(
            pool,
            seeds,
            has_sums=False,
            need_assignment=False,
            need_best=True,
        )
        assert best is not None
        sq_dist = (sq_norm - 2 * best).clamp_min(MIN_DIVISOR)
        uniform = _safe_rand(
            (num_heads, pool_size), queries.device, generator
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


def cluster_queries_pytorch(
    queries: Tensor,
    generator: torch.Generator,
    *,
    init_centroids: Tensor | None = None,
    num_iters: int = KMEANS_ITERATIONS,
) -> tuple[Tensor, Tensor, Tensor]:
    """Cluster queries per head and return ``(assignment, c_cast, c_fp32)``."""
    num_heads, num_queries, head_dim = queries.shape
    target_g = count_query_clusters(num_queries)
    if init_centroids is not None and init_centroids.shape == (
        num_heads,
        target_g,
        head_dim,
    ):
        centroids = init_centroids
    else:
        centroids = _seed_centroids_d2_pytorch(queries, target_g, generator)

    assignment: Tensor | None = None
    iters = max(1, num_iters)
    for step_idx in range(iters):
        assignment, _, sums, sizes = _assign_to_centroids_pytorch(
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
    centroids_cast = (
        centroids.to(queries.dtype).reshape(-1, head_dim).contiguous()
    )
    return assignment, centroids_cast, centroids


def build_sparse_plan_pytorch(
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
    """Create a sampled-key plan via chunked PyTorch GEMMs (no Triton)."""
    from .sparse_ops import SamplingLayout

    assignment, centroids_cast, centroids_fp32 = cluster_queries_pytorch(
        queries,
        generator,
        init_centroids=init_centroids,
        num_iters=kmeans_iters,
    )
    num_heads = keys.shape[0]
    head_dim = keys.shape[-1]
    num_clusters = centroids_cast.shape[0] // num_heads
    rows = num_heads * num_clusters
    device = keys.device
    scale = head_dim**-0.5

    budget = min(
        num_candidates,
        max(
            MIN_BUDGET,
            min_sampled_keys,
            int(round(budget_fraction * num_candidates)),
        ),
    )
    layout = SamplingLayout(
        num_heads=num_heads,
        num_clusters=num_clusters,
        num_keys=num_candidates,
        num_splits=1,
        split_keys=num_candidates,
        budget=budget,
    )

    sub_size = min(num_candidates, SUBSAMPLE_SIZE)
    sub_idx = _safe_randperm(num_candidates, device, generator)[:sub_size]
    start_tau = _estimate_waterfill_threshold(
        centroids_cast, keys.index_select(1, sub_idx), layout
    )

    c_3d = centroids_cast.view(num_heads, num_clusters, head_dim)
    start_tau_3d = start_tau.view(num_heads, num_clusters, 1)
    k_chunk = max(
        256,
        min(4096, _SCORE_BUDGET_ELEMS // max(1, num_heads * num_clusters)),
    )

    # Pass 1: measure exact certain count & tail mass over candidate keys.
    certain = torch.zeros(
        (num_heads, num_clusters), device=device, dtype=torch.float32
    )
    tail = torch.zeros_like(certain)
    for start in range(0, num_candidates, k_chunk):
        stop = min(start + k_chunk, num_candidates)
        k_blk = keys[:, start:stop]  # (H, K_c, D)
        scores = torch.bmm(c_3d, k_blk.transpose(1, 2)).float() * scale
        pi = torch.exp(scores - start_tau_3d).clamp_max(1.0)
        certain += (pi >= 1.0).to(torch.float32).sum(dim=-1)
        tail += torch.where(pi < 1.0, pi, 0.0).sum(dim=-1)

    certain_flat = certain.reshape(rows)
    tail_flat = tail.reshape(rows)
    step_scale = (
        (budget - certain_flat).clamp_min(MIN_REMAINING_BUDGET)
        / tail_flat.clamp_min(MIN_DIVISOR)
    ).clamp_max(MAX_STEP_SCALE)
    threshold = (start_tau - step_scale.log()).contiguous()
    threshold_3d = threshold.view(num_heads, num_clusters, 1)

    expected_sizes = torch.floor(certain_flat + step_scale * tail_flat) + (
        SAFETY_SLOTS + 4
    )
    max_keys = max(
        SAMPLED_KEY_ALIGN,
        int(math.ceil(float(expected_sizes.max()) / SAMPLED_KEY_ALIGN))
        * SAMPLED_KEY_ALIGN,
    )

    # Pass 2: systematic sampling + Horvitz-Thompson tail gap accumulation.
    start_offset = _safe_rand((rows,), device, generator).clamp_(
        START_MARGIN, 1.0 - START_MARGIN
    )
    start_fixed = (start_offset * _PROBABILITY_ONE).to(torch.int64)
    fraction = torch.zeros((rows,), device=device, dtype=torch.int64)
    write_pos = torch.zeros((rows,), device=device, dtype=torch.int64)

    key_index = torch.zeros((rows, max_keys), device=device, dtype=torch.int32)
    log_weight = torch.full(
        (rows, max_keys), float("-inf"), device=device, dtype=torch.float32
    )
    mass_gap = torch.zeros((rows,), device=device, dtype=torch.float32)
    sample_mass = torch.zeros((rows,), device=device, dtype=torch.float32)
    value_gap = torch.zeros(
        (num_heads, num_clusters, head_dim), device=device, dtype=torch.float32
    )

    for start in range(0, num_candidates, k_chunk):
        stop = min(start + k_chunk, num_candidates)
        k_len = stop - start
        k_blk = keys[:, start:stop]
        v_blk = values[:, start:stop]
        scores = torch.bmm(c_3d, k_blk.transpose(1, 2)).float() * scale
        pi_3d = torch.exp(scores - threshold_3d).clamp_max(1.0)
        pi_2d = pi_3d.reshape(rows, k_len)

        pi_fixed = (pi_2d * _PROBABILITY_ONE + 0.5).to(torch.int64)
        shifted = (
            fraction[:, None] + pi_fixed.cumsum(dim=1) - start_fixed[:, None]
        )
        hits_through = shifted >> PROBABILITY_BITS
        hits_before = (shifted - pi_fixed) >> PROBABILITY_BITS
        is_hit_raw = (hits_through > hits_before) & (pi_2d > 0.0)

        local_slot = (
            write_pos[:, None] + is_hit_raw.to(torch.int64).cumsum(dim=1) - 1
        )
        is_hit = is_hit_raw & (local_slot >= 0) & (local_slot < max_keys)

        hit_rows, hit_cols = torch.nonzero(is_hit, as_tuple=True)
        if hit_rows.numel() > 0:
            hit_slots = local_slot[hit_rows, hit_cols]
            key_index[hit_rows, hit_slots] = hit_cols.to(torch.int32) + start
            log_weight[hit_rows, hit_slots] = -torch.log2(
                pi_2d[hit_rows, hit_cols].clamp_min(MIN_DIVISOR)
            )

        write_pos = (write_pos + is_hit.sum(dim=1)).clamp_max(max_keys)
        block_sum = fraction + pi_fixed.sum(dim=1)
        fraction = block_sum & _FRACTION_MASK

        is_tail = pi_2d < 1.0
        gap_2d = torch.where(is_tail, pi_2d - is_hit.to(torch.float32), 0.0)
        mass_gap += gap_2d.sum(dim=1)
        sample_mass += (is_tail & is_hit).to(torch.float32).sum(dim=1)
        gap_3d = gap_2d.view(num_heads, num_clusters, k_len)
        gap_hi = gap_3d.to(v_blk.dtype)
        value_gap += torch.bmm(gap_hi, v_blk).float()

    correction = TailRatioCorrection(
        mass_gap=mass_gap,
        value_gap=value_gap.reshape(rows, head_dim).contiguous(),
        sample_mass=sample_mass,
    )
    plan = SparseAttentionPlan(
        key_index=key_index,
        log_weight=log_weight,
        key_count=write_pos.to(torch.int32),
        correction=correction,
        assignment=assignment,
        num_clusters=num_clusters,
        max_keys=max_keys,
    )
    return plan, centroids_fp32


def _attend_exact_pytorch(
    queries: Tensor,
    keys: Tensor,
    values: Tensor,
    exact_start: int,
    exact_end: int,
) -> tuple[Tensor, Tensor]:
    """Exact log2-scale attention over special tokens."""
    num_heads, m_len, head_dim = queries.shape
    device = queries.device
    scale_log2 = head_dim**-0.5 * LOG2E

    exact_out = torch.zeros(
        (num_heads, m_len, head_dim), device=device, dtype=torch.float32
    )
    exact_log_sum = torch.full(
        (num_heads, m_len), float("-inf"), device=device, dtype=torch.float32
    )
    if exact_end <= exact_start:
        return exact_out, exact_log_sum

    k_spec = keys[:, exact_start:exact_end]  # (H, S_spec, D)
    v_spec = values[:, exact_start:exact_end]  # (H, S_spec, D)
    num_spec = exact_end - exact_start

    k_chunk = min(num_spec, 2048)
    q_chunk = max(
        128, min(2048, _SCORE_BUDGET_ELEMS // max(1, num_heads * k_chunk))
    )

    for q_start in range(0, m_len, q_chunk):
        q_stop = min(q_start + q_chunk, m_len)
        q_blk = queries[:, q_start:q_stop]
        scaled_q = (q_blk.float() * scale_log2).to(q_blk.dtype)
        running_max = torch.full(
            (num_heads, q_stop - q_start),
            MASKED_MAX,
            device=device,
            dtype=torch.float32,
        )
        running_sum = torch.zeros(
            (num_heads, q_stop - q_start), device=device, dtype=torch.float32
        )
        acc = torch.zeros(
            (num_heads, q_stop - q_start, head_dim),
            device=device,
            dtype=torch.float32,
        )
        for k_start in range(0, num_spec, k_chunk):
            k_stop = min(k_start + k_chunk, num_spec)
            k_blk = k_spec[:, k_start:k_stop]
            v_blk = v_spec[:, k_start:k_stop]
            scores = torch.bmm(scaled_q, k_blk.transpose(1, 2)).float()
            new_max = torch.maximum(running_max, scores.max(dim=-1).values)
            rescale = torch.exp2(running_max - new_max)
            probs = torch.exp2(scores - new_max[:, :, None])
            running_sum = running_sum * rescale + probs.sum(dim=-1)
            acc = (
                acc * rescale[:, :, None]
                + torch.bmm(probs.to(v_blk.dtype), v_blk).float()
            )
            running_max = new_max

        has_mass = running_sum > 0.0
        safe_sum = torch.where(has_mass, running_sum, 1.0)
        exact_out[:, q_start:q_stop] = acc / safe_sum[:, :, None]
        exact_log_sum[:, q_start:q_stop] = torch.where(
            has_mass,
            running_max + torch.log2(safe_sum),
            float("-inf"),
        )
    return exact_out, exact_log_sum


def _tile_queries_pytorch(
    assignment: Tensor, num_clusters: int, query_tile: int
) -> tuple[Tensor, Tensor, Tensor]:
    """Pack queries by ``(head, cluster)`` into padded tiles (pure PyTorch).

    Returns ``(tile_row, tile_queries, tile_valid)`` of shapes
    ``(T,)``, ``(T, query_tile)``, ``(T, query_tile)``.
    """
    num_heads, num_queries = assignment.shape
    rows = num_heads * num_clusters
    device = assignment.device

    row_of_query = (
        assignment.to(torch.long)
        + (
            torch.arange(num_heads, device=device, dtype=torch.long)
            * num_clusters
        )[:, None]
    ).reshape(-1)
    order = torch.argsort(row_of_query, stable=True)
    sizes = torch.zeros(rows, dtype=torch.long, device=device)
    sizes.scatter_add_(
        0, row_of_query, torch.ones_like(row_of_query, dtype=torch.long)
    )
    zero = torch.zeros(1, dtype=torch.long, device=device)
    query_offsets = torch.cat([zero, sizes.cumsum(0)])
    tiles_per_row = (sizes + query_tile - 1) // query_tile
    total_tiles = int(tiles_per_row.sum().item())
    if total_tiles == 0:
        empty_i = torch.empty((0,), dtype=torch.long, device=device)
        empty_q = torch.empty((0, query_tile), dtype=torch.long, device=device)
        empty_v = torch.empty((0, query_tile), dtype=torch.bool, device=device)
        return empty_i, empty_q, empty_v

    tile_row = torch.repeat_interleave(
        torch.arange(rows, device=device, dtype=torch.long), tiles_per_row
    )
    tile_starts = torch.cat([zero, tiles_per_row.cumsum(0)[:-1]])
    local_tile_idx = (
        torch.arange(total_tiles, device=device, dtype=torch.long)
        - tile_starts[tile_row]
    )
    cols = torch.arange(query_tile, device=device, dtype=torch.long)[None, :]
    ranks = local_tile_idx[:, None] * query_tile + cols
    row_sizes = sizes[tile_row][:, None]
    tile_valid = ranks < row_sizes
    safe_ranks = torch.minimum(ranks, (row_sizes - 1).clamp_min(0))
    flat_idx = query_offsets[tile_row][:, None] + safe_ranks
    tile_queries = order[flat_idx] % num_queries
    return tile_row, tile_queries, tile_valid


def attend_with_plan_pytorch(
    queries: Tensor,
    keys: Tensor,
    values: Tensor,
    plan: SparseAttentionPlan,
    first_query: int,
    exact_start: int,
    exact_end: int,
) -> Tensor:
    """Combine exact special-token and sampled patch-key attention (PyTorch)."""
    num_heads, m_len, head_dim = queries.shape
    num_keys_total = keys.shape[1]
    device = queries.device
    compute_dtype = queries.dtype
    scale_log2 = head_dim**-0.5 * LOG2E

    exact_out, exact_log_sum = _attend_exact_pytorch(
        queries, keys, values, exact_start, exact_end
    )

    avg_q = m_len / max(1, plan.num_clusters)
    if avg_q < 64.0:
        q_tile = 64
    elif avg_q <= 192.0:
        q_tile = 192
    else:
        q_tile = 128

    tile_row, tile_queries, tile_valid = _tile_queries_pytorch(
        plan.assignment[:, first_query : first_query + m_len],
        plan.num_clusters,
        q_tile,
    )
    num_tiles = tile_row.shape[0]
    if num_tiles == 0:
        return torch.empty(
            (m_len, num_heads, head_dim), device=device, dtype=compute_dtype
        )

    q_flat = queries.reshape(num_heads * m_len, head_dim)
    k_flat = keys.reshape(num_heads * num_keys_total, head_dim)
    v_flat = values.reshape(num_heads * num_keys_total, head_dim)
    eo_flat = exact_out.reshape(num_heads * m_len, head_dim)
    els_flat = exact_log_sum.reshape(num_heads * m_len)
    total_q = num_heads * m_len
    out_hm_ext = torch.empty(
        (total_q + 1, head_dim), device=device, dtype=compute_dtype
    )

    corr = plan.correction
    k_tile = min(plan.max_keys, 1024)
    batch_tiles = max(
        1,
        min(
            256,
            _ATTEND_SCORE_BUDGET_BYTES // max(1, q_tile * k_tile * 4),
        ),
    )

    for t_start in range(0, num_tiles, batch_tiles):
        t_stop = min(t_start + batch_tiles, num_tiles)
        rows_b = tile_row[t_start:t_stop]  # (B_t,)
        heads_b = rows_b // plan.num_clusters  # (B_t,)
        q_ids_b = tile_queries[t_start:t_stop]  # (B_t, Q_T)
        valid_b = tile_valid[t_start:t_stop]  # (B_t, Q_T)
        flat_q_b = heads_b[:, None] * m_len + q_ids_b

        q_b = q_flat[flat_q_b]  # (B_t, Q_T, D)
        scaled_q = (q_b.float() * scale_log2).to(compute_dtype)

        running_max = els_flat[flat_q_b].clone()  # (B_t, Q_T)
        running_sum = torch.ones_like(running_max)
        acc = eo_flat[flat_q_b].clone()  # (B_t, Q_T, D)
        tail_mass = torch.zeros_like(running_max)

        for k_start in range(0, plan.max_keys, k_tile):
            k_stop = min(k_start + k_tile, plan.max_keys)
            k_idx_b = plan.key_index[rows_b, k_start:k_stop].to(torch.long)
            log_w_b = plan.log_weight[rows_b, k_start:k_stop]  # (B_t, K_c)
            flat_k_b = heads_b[:, None] * num_keys_total + k_idx_b
            k_b = k_flat[flat_k_b]  # (B_t, K_c, D)
            v_b = v_flat[flat_k_b]  # (B_t, K_c, D)

            scores = (
                torch.bmm(scaled_q, k_b.transpose(1, 2)).float()
                + log_w_b[:, None, :]
            )
            new_max = torch.maximum(running_max, scores.max(dim=-1).values)
            new_max = torch.where(new_max == float("-inf"), MASKED_MAX, new_max)
            rescale = torch.exp2(running_max - new_max)
            acc = acc * rescale[:, :, None]
            running_sum = running_sum * rescale
            running_max = new_max
            probs = torch.exp2(scores - running_max[:, :, None])
            running_sum = running_sum + probs.sum(dim=-1)
            tail_mass = tail_mass * rescale + torch.where(
                log_w_b[:, None, :] > 0.0, probs, 0.0
            ).sum(dim=-1)
            acc = acc + torch.bmm(probs.to(v_b.dtype), v_b).float()

        s_mass = corr.sample_mass[rows_b][:, None]
        ratio = torch.where(
            s_mass > 0.0, tail_mass / s_mass.clamp_min(1e-30), 0.0
        )
        acc = acc + ratio[:, :, None] * corr.value_gap[rows_b][:, None, :]
        running_sum = running_sum + ratio * corr.mass_gap[rows_b][:, None]
        tile_out = (
            acc / torch.where(running_sum > 0.0, running_sum, 1.0)[:, :, None]
        ).to(compute_dtype)

        safe_q = torch.where(valid_b, flat_q_b, total_q).reshape(-1)
        out_hm_ext.index_copy_(0, safe_q, tile_out.reshape(-1, head_dim))

    return (
        out_hm_ext[:total_q]
        .view(num_heads, m_len, head_dim)
        .permute(1, 0, 2)
        .contiguous()
    )

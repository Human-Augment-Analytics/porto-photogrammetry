# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Execution schedule for accelerated LoopMap inference (1 or P devices)."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
from torch import Tensor, nn

from loopmap.models._device import (
    device_compute_dtype,
    device_context,
    device_free_memory_bytes,
    is_unified_memory_device,
    normalize_device,
)
from loopmap.models.memory_efficient_inference import (
    DEFAULT_OFFLOAD_ABOVE_PATCHES,
    LOW_VRAM_CHUNK_TOKENS,
    LOW_VRAM_OFFLOAD_ABOVE_PATCHES,
    MIN_CHUNK_TOKENS,
    MemoryEfficientInference,
    RetainedOutputs,
    check_memory_efficient_support,
    encode_images_memory_efficient,
)
from loopmap.models.sequence_parallel_inference import SequenceParallelInference
from loopmap.models.weight_quantization import has_w8a16_weights

from .config import (
    AcceleratedInference,
    encoder_supports_fused_kernels,
    encoder_supports_pytorch_fast_path,
    select_accelerated_backend,
)

GIB_BYTES = 1024**3
SAFETY_VRAM_MARGIN_BYTES = 2 * GIB_BYTES
LOW_VRAM_SAFETY_MARGIN_BYTES = int(1.25 * GIB_BYTES)


@dataclass
class AcceleratedSession:
    """Mutable per-trajectory state (pass counter and warm-start centroids)."""

    step: int = 0
    centroids: dict[int, Tensor] = field(default_factory=dict)
    sample_sessions: dict[int, AcceleratedSession] = field(default_factory=dict)

    def reset(self) -> None:
        self.step = 0
        self.centroids.clear()
        self.sample_sessions.clear()


def default_memory_for_accelerated(
    accel: AcceleratedInference,
    device: torch.device | None = None,
) -> MemoryEfficientInference:
    """Default chunking and offload paired with ``accel`` when ``auto``."""
    unified = is_unified_memory_device(device)
    if accel.preset == "low_vram":
        return MemoryEfficientInference(
            chunk_tokens=LOW_VRAM_CHUNK_TOKENS,
            host_offload_above_patches=(
                None if unified else LOW_VRAM_OFFLOAD_ABOVE_PATCHES
            ),
        )
    return MemoryEfficientInference(
        chunk_tokens=65_536,
        host_offload_above_patches=(
            None if unified else DEFAULT_OFFLOAD_ABOVE_PATCHES
        ),
    )


def unchunked_memory_for_tokens(num_tokens: int) -> MemoryEfficientInference:
    """Single-tile schedule used when ``memory_efficient='off'``."""
    return MemoryEfficientInference(
        chunk_tokens=max(MIN_CHUNK_TOKENS, num_tokens),
        host_offload_above_patches=None,
        quantize_weights=False,
    )


def _normalize_cuda_device(device: torch.device) -> torch.device:
    return normalize_device(device)


def _free_vram_bytes(device: torch.device, accel: AcceleratedInference) -> int:
    margin = (
        LOW_VRAM_SAFETY_MARGIN_BYTES
        if accel.preset == "low_vram"
        else SAFETY_VRAM_MARGIN_BYTES
    )
    return device_free_memory_bytes(device, safety_margin_bytes=margin)


def _choose_attend_slice(
    num_tokens: int,
    channels: int,
    chunk_tokens: int,
    device: torch.device,
    accel: AcceleratedInference,
) -> tuple[int, bool]:
    # K and V are already live in device memory when this runs; evaluate
    # remaining free bytes for retaining Q (2 * N_local * C) plus attended +
    # MLP buffers.
    free_bytes = _free_vram_bytes(device, accel)
    if free_bytes >= int(8.5 * num_tokens * channels):
        return num_tokens, True
    num_chunks = (num_tokens + chunk_tokens - 1) // chunk_tokens
    half_chunks = max(1, (num_chunks + 1) // 2)
    half_tokens = min(num_tokens, half_chunks * chunk_tokens)
    if free_bytes >= int(
        2.0 * num_tokens * channels + 6.5 * half_tokens * channels
    ):
        return half_tokens, True
    slice_tokens = chunk_tokens * 2
    keep_q = free_bytes >= int(
        2.0 * num_tokens * channels + 6.5 * slice_tokens * channels
    )
    return slice_tokens, keep_q


def encode_images_accelerated(
    image_encoder: nn.Module,
    images: Tensor,
    prefix_tokens: Tensor,
    patch_size: int,
    memory_config: MemoryEfficientInference | None,
    accel_config: AcceleratedInference,
    device: torch.device | None = None,
    *,
    sequence_parallel: SequenceParallelInference | None = None,
) -> Tensor:
    """Encode ``images`` into ``x_0`` using Triton or portable fast blocks."""
    if getattr(image_encoder, "training", False):
        raise RuntimeError("Accelerated LoopMap inference requires eval mode.")
    exec_device = normalize_device(
        next(image_encoder.parameters()).device if device is None else device
    )
    patches_per_frame = (images.shape[-2] // patch_size) * (
        images.shape[-1] // patch_size
    )
    tokens_per_frame = prefix_tokens.shape[2] + patches_per_frame
    eff_mem = memory_config or unchunked_memory_for_tokens(
        images.shape[0] * images.shape[1] * tokens_per_frame
    )
    backend = select_accelerated_backend(
        accel_config, model=None, device=exec_device
    )
    compute_dtype = device_compute_dtype(exec_device) or torch.float32

    with device_context(exec_device):
        if backend == "triton":
            from . import fused_ops

            triton_dtype = (
                compute_dtype
                if compute_dtype in (torch.bfloat16, torch.float16)
                else torch.bfloat16
            )
            use_fused_enc = (
                accel_config.fused_encoder
                and encoder_supports_fused_kernels(image_encoder)
            )
            fused_ops.ensure_bf16_linear_cache(
                image_encoder,
                enabled=(
                    accel_config.precache_bf16_weights
                    and use_fused_enc
                    and not has_w8a16_weights(image_encoder)
                ),
                dtype=triton_dtype,
            )
            encoder_fn = (
                (
                    lambda chunk: fused_ops.encode_vit_images_fused(
                        image_encoder, chunk, triton_dtype
                    )
                )
                if use_fused_enc
                else image_encoder
            )
        else:
            from . import pytorch_ops

            use_fast_enc = (
                accel_config.fused_encoder
                and encoder_supports_pytorch_fast_path(image_encoder)
            )
            pytorch_ops.ensure_compute_linear_cache(
                image_encoder,
                enabled=(
                    accel_config.precache_bf16_weights
                    and use_fast_enc
                    and not has_w8a16_weights(image_encoder)
                ),
                dtype=compute_dtype,
            )
            encoder_fn = (
                (
                    lambda chunk: pytorch_ops.encode_vit_images_pytorch(
                        image_encoder, chunk, compute_dtype
                    )
                )
                if use_fast_enc
                else image_encoder
            )
        return encode_images_memory_efficient(
            encoder_fn,
            images,
            prefix_tokens,
            patch_size,
            eff_mem,
            sequence_parallel=sequence_parallel,
        )


def _gather_sparse_qkv_sp(
    block: nn.Module,
    tokens_2d: Tensor,
    chunks: list[slice],
    tokens_per_frame: int,
    patch_token_start: int,
    sequence_parallel: SequenceParallelInference,
    *,
    use_triton: bool = True,
    compute_dtype: torch.dtype = torch.bfloat16,
) -> tuple[Tensor, Tensor, Tensor, int, int]:
    """Project local Q and exchange global K, V directly in ordered layout."""
    local_tokens, channels = tokens_2d.shape
    num_heads = block.attn.num_heads
    head_dim = channels // num_heads
    local_views = sequence_parallel.local_view_count
    global_views = sequence_parallel.global_view_count
    global_tokens = global_views * tokens_per_frame
    patches_per_frame = tokens_per_frame - patch_token_start
    num_candidates = global_views * patches_per_frame
    num_special_total = global_views * patch_token_start

    if use_triton:
        from . import fused_ops

        queries = torch.empty(
            (num_heads, local_tokens, head_dim),
            device=tokens_2d.device,
            dtype=compute_dtype,
        )
        k_local = torch.empty_like(queries)
        v_local = torch.empty_like(queries)

        for chunk in chunks:
            c_len = chunk.stop - chunk.start
            norm1_bf16 = (
                fused_ops.layer_norm_to_bf16(tokens_2d[chunk], block.norm1)
                if compute_dtype == torch.bfloat16
                else fused_ops.layer_norm_to_bf16(
                    tokens_2d[chunk], block.norm1, compute_dtype
                )
            )
            proj = fused_ops.linear_bf16(norm1_bf16, block.attn.qkv)
            q_c = torch.empty(
                (num_heads, c_len, head_dim),
                device=tokens_2d.device,
                dtype=compute_dtype,
            )
            k_c = torch.empty_like(q_c)
            v_c = torch.empty_like(q_c)
            fused_ops.normalize_heads(
                proj,
                block.attn,
                (q_c, k_c, v_c),
                (0, c_len * head_dim, head_dim),
            )
            queries[:, chunk] = q_c
            k_local[:, chunk] = k_c
            v_local[:, chunk] = v_c
            del proj, norm1_bf16, q_c, k_c, v_c
    else:
        from . import pytorch_ops

        queries, k_local, v_local = pytorch_ops.project_qkv_for_sparse(
            block, tokens_2d, chunks, compute_dtype, key_position=None
        )

    keys = torch.empty(
        (num_heads, global_tokens, head_dim),
        device=tokens_2d.device,
        dtype=compute_dtype,
    )
    patch_start = sequence_parallel.view_offset * patches_per_frame
    patch_end = patch_start + local_views * patches_per_frame
    spec_start = (
        num_candidates + sequence_parallel.view_offset * patch_token_start
    )
    spec_end = spec_start + local_views * patch_token_start

    kl4 = k_local.view(num_heads, local_views, tokens_per_frame, head_dim)
    keys[:, patch_start:patch_end] = kl4[:, :, patch_token_start:].reshape(
        num_heads, -1, head_dim
    )
    keys[:, spec_start:spec_end] = kl4[:, :, :patch_token_start].reshape(
        num_heads, -1, head_dim
    )
    del k_local, kl4

    values = torch.empty_like(keys)
    vl4 = v_local.view(num_heads, local_views, tokens_per_frame, head_dim)
    values[:, patch_start:patch_end] = vl4[:, :, patch_token_start:].reshape(
        num_heads, -1, head_dim
    )
    values[:, spec_start:spec_end] = vl4[:, :, :patch_token_start].reshape(
        num_heads, -1, head_dim
    )
    del v_local, vl4

    for tensor in (keys, values):
        sequence_parallel.fill_from_owners(
            tensor.narrow(1, 0, num_candidates),
            dim=1,
            units_per_view=patches_per_frame,
        )
        sequence_parallel.fill_from_owners(
            tensor.narrow(1, num_candidates, num_special_total),
            dim=1,
            units_per_view=patch_token_start,
        )
    return queries, keys, values, num_candidates, global_tokens


def _make_generator(device: torch.device, seed: int) -> torch.Generator:
    try:
        return torch.Generator(device=device).manual_seed(seed)
    except (RuntimeError, NotImplementedError):
        return torch.Generator(device="cpu").manual_seed(seed)


def _run_global_block_accelerated(
    block: nn.Module,
    tokens_2d: Tensor,
    chunk_tokens: int,
    tokens_per_frame: int,
    patch_token_start: int,
    layer_index: int,
    accel_config: AcceleratedInference,
    session: AcceleratedSession,
    *,
    use_triton: bool = True,
    compute_dtype: torch.dtype = torch.bfloat16,
    sequence_parallel: SequenceParallelInference | None = None,
) -> None:
    from . import sparse_ops

    local_tokens, channels = tokens_2d.shape
    num_heads = block.attn.num_heads
    head_dim = channels // num_heads
    chunks = [
        slice(start, min(start + chunk_tokens, local_tokens))
        for start in range(0, local_tokens, chunk_tokens)
    ]

    global_tokens = (
        sequence_parallel.global_view_count * tokens_per_frame
        if sequence_parallel is not None
        else local_tokens
    )
    free_bytes = _free_vram_bytes(tokens_2d.device, accel_config)
    if sequence_parallel is not None:
        import torch.distributed as dist

        free_tensor = torch.tensor(
            [free_bytes], dtype=torch.int64, device=tokens_2d.device
        )
        dist.all_reduce(
            free_tensor, op=dist.ReduceOp.MIN, group=sequence_parallel.group
        )
        free_bytes = int(free_tensor.item())
    use_dense = (
        accel_config.dense_token_threshold > 0
        and global_tokens <= accel_config.dense_token_threshold
        and free_bytes >= int(6.0 * global_tokens * channels)
    )

    patches_per_frame = tokens_per_frame - patch_token_start
    if use_dense or patches_per_frame <= 0:
        if use_triton:
            from . import fused_ops

            if sequence_parallel is not None:
                fused_ops.run_dense_global_block_sp_inplace(
                    block,
                    tokens_2d,
                    chunks,
                    sequence_parallel,
                    tokens_per_frame,
                    compute_dtype,
                )
            else:
                fused_ops.run_dense_global_block_inplace(
                    block,
                    tokens_2d,
                    chunks,
                    free_vram_bytes=free_bytes,
                    compute_dtype=compute_dtype,
                )
        else:
            from . import pytorch_ops

            if sequence_parallel is not None:
                pytorch_ops.run_dense_global_block_sp_inplace(
                    block,
                    tokens_2d,
                    chunks,
                    sequence_parallel,
                    tokens_per_frame,
                    compute_dtype,
                )
            else:
                pytorch_ops.run_dense_global_block_inplace(
                    block,
                    tokens_2d,
                    chunks,
                    free_vram_bytes=free_bytes,
                    compute_dtype=compute_dtype,
                )
        return

    if sequence_parallel is not None:
        queries, keys, values, num_candidates, exact_end = (
            _gather_sparse_qkv_sp(
                block,
                tokens_2d,
                chunks,
                tokens_per_frame,
                patch_token_start,
                sequence_parallel,
                use_triton=use_triton,
                compute_dtype=compute_dtype,
            )
        )
        rank_seed = (
            accel_config.seed + layer_index + 1009 * sequence_parallel.rank
        )
    else:
        key_pos, num_candidates = sparse_ops.order_candidate_and_special_keys(
            local_tokens, tokens_per_frame, patch_token_start, tokens_2d.device
        )
        exact_end = local_tokens
        if use_triton:
            from . import fused_ops

            shape = (num_heads, local_tokens, head_dim)
            queries = torch.empty(
                shape, device=tokens_2d.device, dtype=compute_dtype
            )
            keys = torch.empty_like(queries)
            values = torch.empty_like(queries)
            strides = (0, local_tokens * head_dim, head_dim)
            for chunk in chunks:
                norm1_bf16 = fused_ops.layer_norm_to_bf16(
                    tokens_2d[chunk], block.norm1, compute_dtype
                )
                proj = fused_ops.linear_bf16(norm1_bf16, block.attn.qkv)
                fused_ops.normalize_heads(
                    proj,
                    block.attn,
                    (queries, keys, values),
                    strides,
                    key_position=key_pos,
                    first_row=chunk.start,
                )
                del proj, norm1_bf16
        else:
            from . import pytorch_ops

            queries, keys, values = pytorch_ops.project_qkv_for_sparse(
                block,
                tokens_2d,
                chunks,
                compute_dtype,
                key_position=key_pos,
            )
        rank_seed = accel_config.seed + layer_index

    eff_budget = accel_config.budget * exact_end / num_candidates
    generator = _make_generator(tokens_2d.device, rank_seed)

    init_cents = None
    km_iters = sparse_ops.KMEANS_ITERATIONS
    if (
        accel_config.warm_start_kmeans
        and session.step >= 2
        and layer_index in session.centroids
    ):
        init_cents = session.centroids[layer_index]
        km_iters = 2 if session.step == 2 else 1

    if use_triton:
        from . import fused_ops

        plan, cents_fp32 = sparse_ops.build_sparse_plan(
            queries,
            keys,
            values,
            eff_budget,
            num_candidates,
            generator,
            init_centroids=init_cents,
            kmeans_iters=km_iters,
            min_sampled_keys=accel_config.min_sampled_keys,
        )
    else:
        from . import pytorch_ops

        plan, cents_fp32 = pytorch_ops.build_sparse_plan_pytorch(
            queries,
            keys,
            values,
            eff_budget,
            num_candidates,
            generator,
            init_centroids=init_cents,
            kmeans_iters=km_iters,
            min_sampled_keys=accel_config.min_sampled_keys,
        )

    if accel_config.warm_start_kmeans:
        session.centroids[layer_index] = cents_fp32

    attend_tokens, retain_q = _choose_attend_slice(
        local_tokens, channels, chunk_tokens, tokens_2d.device, accel_config
    )
    if retain_q and attend_tokens >= local_tokens:
        if use_triton:
            attended_all = sparse_ops.attend_with_plan(
                queries, keys, values, plan, 0, num_candidates, exact_end
            ).flatten(1)
        else:
            attended_all = pytorch_ops.attend_with_plan_pytorch(
                queries, keys, values, plan, 0, num_candidates, exact_end
            ).flatten(1)
        del queries, keys, values, plan
        for chunk in chunks:
            if use_triton:
                fused_ops.finish_block_inplace(
                    block, tokens_2d[chunk], attended_all[chunk], compute_dtype
                )
            else:
                pytorch_ops.finish_block_inplace(
                    block, tokens_2d[chunk], attended_all[chunk], compute_dtype
                )
        del attended_all
        return

    queries_opt: Tensor | None = queries if retain_q else None
    if not retain_q:
        del queries

    for a_start in range(0, local_tokens, attend_tokens):
        a_stop = min(a_start + attend_tokens, local_tokens)
        if queries_opt is not None:
            q_slice = queries_opt[:, a_start:a_stop]
        elif use_triton:
            s_len = a_stop - a_start
            norm1_bf16 = fused_ops.layer_norm_to_bf16(
                tokens_2d[a_start:a_stop], block.norm1, compute_dtype
            )
            q_proj = fused_ops.q_linear_bf16(
                norm1_bf16, block.attn.qkv, channels
            )
            q_slice = torch.empty(
                num_heads,
                s_len,
                head_dim,
                device=tokens_2d.device,
                dtype=compute_dtype,
            )
            fused_ops.normalize_heads(
                q_proj, block.attn, (q_slice,), (0, s_len * head_dim, head_dim)
            )
            del q_proj, norm1_bf16
        else:
            q_slice = pytorch_ops.project_q_slice_for_sparse(
                block, tokens_2d[a_start:a_stop], compute_dtype
            )

        if use_triton:
            attended = sparse_ops.attend_with_plan(
                q_slice, keys, values, plan, a_start, num_candidates, exact_end
            ).flatten(1)
        else:
            attended = pytorch_ops.attend_with_plan_pytorch(
                q_slice, keys, values, plan, a_start, num_candidates, exact_end
            ).flatten(1)
        del q_slice
        c_first = a_start // chunk_tokens
        c_stop = (a_stop + chunk_tokens - 1) // chunk_tokens
        for chunk in chunks[c_first:c_stop]:
            if use_triton:
                fused_ops.finish_block_inplace(
                    block,
                    tokens_2d[chunk],
                    attended[chunk.start - a_start : chunk.stop - a_start],
                    compute_dtype,
                )
            else:
                pytorch_ops.finish_block_inplace(
                    block,
                    tokens_2d[chunk],
                    attended[chunk.start - a_start : chunk.stop - a_start],
                    compute_dtype,
                )
        del attended


def _refine_single_sample_accelerated(
    aggregator: nn.Module,
    token_fusion: nn.Linear,
    original_tokens: Tensor,
    latent_state: Tensor | None,
    patch_grid_hw: tuple[int, int],
    eff_mem: MemoryEfficientInference,
    accel_config: AcceleratedInference,
    retained_outputs: RetainedOutputs,
    exec_device: torch.device,
    session: AcceleratedSession,
    *,
    use_triton: bool,
    compute_dtype: torch.dtype,
    sequence_parallel: SequenceParallelInference | None = None,
) -> tuple[list[Tensor | None], Tensor]:
    if use_triton:
        from . import fused_ops as ops
    else:
        from . import pytorch_ops as ops

    tokens = (
        ops.build_aggregator_input(
            token_fusion, original_tokens, latent_state, eff_mem, exec_device
        )
        if use_triton
        else ops.build_aggregator_input_pytorch(
            token_fusion, original_tokens, latent_state, eff_mem, exec_device
        )
    )
    _, num_frames, num_tokens, embed_dim = tokens.shape
    patch_token_start = aggregator.patch_token_start
    frames_per_chunk = eff_mem.frames_per_chunk(num_tokens)
    frame_rope = aggregator.patch_rope(patch_grid_hw, exec_device)
    output_device = original_tokens.device
    final_layer = aggregator.depth - 1
    outputs: list[Tensor | None] = [None] * aggregator.depth

    autocast_enabled = compute_dtype != torch.float32
    with torch.autocast(
        device_type=exec_device.type,
        dtype=compute_dtype if autocast_enabled else torch.bfloat16,
        enabled=autocast_enabled,
        cache_enabled=False,
    ):
        for layer_idx in range(aggregator.depth):
            frame_view = tokens.view(num_frames, num_tokens, embed_dim)
            for start in range(0, frame_view.shape[0], frames_per_chunk):
                ops.run_dense_block_inplace(
                    aggregator.frame_blocks[layer_idx],
                    frame_view[start : start + frames_per_chunk],
                    frame_rope,
                    compute_dtype,
                )

            retained = None
            if layer_idx in aggregator.cached_layer_indices:
                if retained_outputs == "dense":
                    retained = tokens.new_empty(
                        (1, num_frames, num_tokens, 2 * embed_dim),
                        device=output_device,
                    )
                elif retained_outputs == "camera" and layer_idx == final_layer:
                    retained = tokens.new_empty(
                        (1, num_frames, patch_token_start, 2 * embed_dim)
                    )
            if retained is not None:
                retained[..., :embed_dim] = tokens[:, :, : retained.shape[2]]

            if aggregator.inter_frame_attention_types[layer_idx] == "global":
                _run_global_block_accelerated(
                    aggregator.inter_frame_blocks[layer_idx],
                    tokens.view(num_frames * num_tokens, embed_dim),
                    eff_mem.chunk_tokens,
                    num_tokens,
                    patch_token_start,
                    layer_idx,
                    accel_config,
                    session,
                    use_triton=use_triton,
                    compute_dtype=compute_dtype,
                    sequence_parallel=sequence_parallel,
                )
            elif sequence_parallel is not None:
                all_special = (
                    sequence_parallel.gather_views(
                        tokens[:, :, :patch_token_start].contiguous()
                    )
                    .contiguous()
                    .view(
                        1,
                        sequence_parallel.global_view_count * patch_token_start,
                        embed_dim,
                    )
                )
                ops.run_dense_block_inplace(
                    aggregator.inter_frame_blocks[layer_idx],
                    all_special,
                    None,
                    compute_dtype,
                )
                tokens[:, :, :patch_token_start] = all_special.view(
                    1,
                    sequence_parallel.global_view_count,
                    patch_token_start,
                    embed_dim,
                )[:, sequence_parallel.local_slice]
            else:
                special_slice = tokens[:, :, :patch_token_start]
                in_place = special_slice.is_contiguous()
                special = (
                    special_slice if in_place else special_slice.contiguous()
                ).view(1, num_frames * patch_token_start, embed_dim)
                ops.run_dense_block_inplace(
                    aggregator.inter_frame_blocks[layer_idx],
                    special,
                    None,
                    compute_dtype,
                )
                if not in_place:
                    tokens[:, :, :patch_token_start] = special.view(
                        1, num_frames, patch_token_start, embed_dim
                    )

            if retained is not None:
                retained[..., embed_dim:] = tokens[:, :, : retained.shape[2]]
                if (
                    sequence_parallel is not None
                    and retained_outputs == "camera"
                ):
                    outputs[layer_idx] = sequence_parallel.gather_views(
                        retained
                    )
                else:
                    outputs[layer_idx] = retained

    return outputs, tokens.to(output_device)


def refine_latent_accelerated(
    aggregator: nn.Module,
    token_fusion: nn.Linear,
    original_tokens: Tensor,
    latent_state: Tensor | None,
    patch_grid_hw: tuple[int, int],
    memory_config: MemoryEfficientInference | None,
    accel_config: AcceleratedInference,
    retained_outputs: RetainedOutputs,
    device: torch.device,
    session: AcceleratedSession,
    *,
    sequence_parallel: SequenceParallelInference | None = None,
) -> tuple[list[Tensor | None], Tensor]:
    """Run one accelerated fusion + aggregator pass on one or more devices."""
    check_memory_efficient_support()
    if aggregator.training:
        raise RuntimeError("Accelerated LoopMap inference requires eval mode.")
    if latent_state is not None and latent_state.shape != original_tokens.shape:
        raise ValueError("latent state shape must match raw input tokens.")

    batch_size, num_frames, num_tokens, _ = original_tokens.shape
    exec_device = normalize_device(device)
    eff_mem = memory_config or unchunked_memory_for_tokens(
        num_frames * num_tokens
    )
    backend = select_accelerated_backend(
        accel_config, model=None, device=exec_device
    )
    use_triton = backend == "triton"
    raw_dtype = device_compute_dtype(exec_device)
    if use_triton:
        compute_dtype = (
            raw_dtype
            if raw_dtype in (torch.bfloat16, torch.float16)
            else torch.bfloat16
        )
    else:
        compute_dtype = torch.float32 if raw_dtype is None else raw_dtype

    if latent_state is None:
        session.reset()
        session.step = 1
    else:
        session.step += 1

    with device_context(exec_device):
        if use_triton:
            from . import fused_ops

            fused_ops.ensure_bf16_linear_cache(
                aggregator,
                enabled=(
                    accel_config.precache_bf16_weights
                    and not has_w8a16_weights(aggregator)
                ),
                dtype=compute_dtype,
            )
        else:
            from . import pytorch_ops

            pytorch_ops.ensure_compute_linear_cache(
                aggregator,
                enabled=(
                    accel_config.precache_bf16_weights
                    and not has_w8a16_weights(aggregator)
                ),
                dtype=compute_dtype,
            )

        if batch_size == 1:
            return _refine_single_sample_accelerated(
                aggregator,
                token_fusion,
                original_tokens,
                latent_state,
                patch_grid_hw,
                eff_mem,
                accel_config,
                retained_outputs,
                exec_device,
                session,
                use_triton=use_triton,
                compute_dtype=compute_dtype,
                sequence_parallel=sequence_parallel,
            )

        per_sample_outputs: list[list[Tensor | None]] = []
        per_sample_latents: list[Tensor] = []
        for b_idx in range(batch_size):
            sample_session = session.sample_sessions.setdefault(
                b_idx, AcceleratedSession()
            )
            sample_session.step = session.step
            s_out, s_lat = _refine_single_sample_accelerated(
                aggregator,
                token_fusion,
                original_tokens[b_idx : b_idx + 1],
                None
                if latent_state is None
                else latent_state[b_idx : b_idx + 1],
                patch_grid_hw,
                eff_mem,
                accel_config,
                retained_outputs,
                exec_device,
                sample_session,
                use_triton=use_triton,
                compute_dtype=compute_dtype,
                sequence_parallel=sequence_parallel,
            )
            per_sample_outputs.append(s_out)
            per_sample_latents.append(s_lat)

        merged_outputs: list[Tensor | None] = [
            None
            if per_sample_outputs[0][idx] is None
            else torch.cat([s[idx] for s in per_sample_outputs], dim=0)
            for idx in range(aggregator.depth)
        ]
        return merged_outputs, torch.cat(per_sample_latents, dim=0)

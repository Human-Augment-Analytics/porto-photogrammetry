# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Memory-efficient inference schedule for LoopMap (opt-in, inference only).

Plain LoopMap inference runs every aggregator block on all frames x tokens at
once and keeps four cached layers of both attention streams for the heads:
~90-110 KiB of device memory per token at 1M tokens, so whole long-context
windows, full scenes and SLAM sequences above ~1M patches run out of memory on
96 GB.

`MemoryEfficientInference` runs the same arithmetic in a different schedule:

- image encoding, latent-state fusion and frame-attention blocks run over
  chunks of whole frames, targeting `chunk_tokens` tokens across the batch;
- a global-attention block first projects and normalizes all keys and values
  (stored in the attention's input dtype, bf16 under the aggregator's
  autocast), then processes at most `chunk_tokens` queries **per sample** at a
  time, including attention, the MLP and in-place residual updates; register
  attention still processes all camera/register tokens together;
- a trajectory step keeps only the cached layers its caller decodes
  (`retained_outputs`): all four for the dense head, the final layer's camera
  and register tokens for the camera head, or none;
- above `host_offload_above_patches`, the image tokens, the latent state and the
  dense head's cached layers live in host memory and move to the device one
  chunk at a time (callers may keep decoded predictions there too).

Chunking preserves the mathematical operations, not necessarily their rounding.
The 8,192-token minimum targets kernels that agreed at the production widths
(1024 dims, 64-dim heads) in A100 measurements; whole-frame rounding and the
final chunk can still produce fewer rows. Exact equality is not guaranteed
across chunk shapes, attention backends, hardware or precision settings. Host
offload only moves exact copies; the active residual stream and global K/V
still scale with the total token count on the inference device.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, fields
from typing import Any, Literal

import torch
import torch.nn.functional as F
from torch import nn

from loopmap.models._device import (
    device_compute_dtype,
    is_accelerator_device,
    is_unified_memory_device,
)

from .sequence_parallel_inference import SequenceParallelInference

# Which cached aggregator layers a trajectory step keeps for its caller: all of
# them (dense head), the final layer's camera and register tokens (camera head),
# or none (the step only advances the latent state).
RetainedOutputs = Literal["dense", "camera", "none"]
MemoryPreset = Literal["auto", "on", "offload", "low_vram", "off"]
MEMORY_EFFICIENT_PRESETS: tuple[MemoryPreset, ...] = (
    "auto",
    "on",
    "offload",
    "low_vram",
    "off",
)

# Below this many rows per chunk, GEMM and flash-attention heuristics may pick
# other kernels than for the unchunked call (see the module docstring), so
# chunked results could differ in the last bits.
MIN_CHUNK_TOKENS = 8192
DEFAULT_OFFLOAD_ABOVE_PATCHES = 1_000_000
LOW_VRAM_CHUNK_TOKENS = 16_384
LOW_VRAM_OFFLOAD_ABOVE_PATCHES = 250_000


@dataclass(frozen=True)
class MemoryEfficientInference:
    """Chunk sizes and host offload of LoopMap's memory-efficient inference
    (module docstring).

    Attributes:
        chunk_tokens: Target token rows across the batch for encoding, fusion,
            and frame blocks (whole frames; one frame can exceed the target).
            For global blocks, this is a query limit **per sample**, not an
            aggregate limit across the batch. At least `MIN_CHUNK_TOKENS`.
        host_offload_above_patches: Total patches across the batch above which
            image tokens, latent state, cached dense-head layers and decoded
            predictions live in host memory; None keeps them on the device.
        quantize_weights: Request per-channel ``int8`` trunk weight storage
            (W8A16) when loading or wrapping a CUDA model via ``LoopMapper`` /
            ``ParallelLoopMapper`` (cutting resident model weights from
            4.27 GiB to 1.81 GiB). Setting ``MemoryEfficientInference`` directly
            on a ``LoopMap`` module leaves its weights unchanged unless
            ``ensure_w8a16_trunk_weights`` is called explicitly.
    """

    chunk_tokens: int = 65536
    host_offload_above_patches: int | None = None
    quantize_weights: bool = True

    def __post_init__(self) -> None:
        if (
            isinstance(self.chunk_tokens, bool)
            or not isinstance(self.chunk_tokens, int)
            or self.chunk_tokens < MIN_CHUNK_TOKENS
        ):
            raise ValueError(
                "memory_efficient.chunk_tokens must be an integer >= "
                f"{MIN_CHUNK_TOKENS}, got {self.chunk_tokens!r}."
            )
        offload = self.host_offload_above_patches
        if offload is not None and (
            isinstance(offload, bool)
            or not isinstance(offload, int)
            or offload < 0
        ):
            raise ValueError(
                "memory_efficient.host_offload_above_patches must be a "
                f"non-negative integer or null, got {offload!r}."
            )
        if not isinstance(self.quantize_weights, bool):
            raise ValueError(
                "memory_efficient.quantize_weights must be a bool, "
                f"got {self.quantize_weights!r}."
            )

    @classmethod
    def from_preset(cls, preset: str) -> MemoryEfficientInference | None:
        """Construct a :class:`MemoryEfficientInference` from a preset name."""
        if preset == "off":
            return None
        if preset == "on":
            return cls(chunk_tokens=65_536, host_offload_above_patches=None)
        if preset == "offload":
            return cls(chunk_tokens=65_536, host_offload_above_patches=0)
        if preset == "low_vram":
            return cls(
                chunk_tokens=LOW_VRAM_CHUNK_TOKENS,
                host_offload_above_patches=LOW_VRAM_OFFLOAD_ABOVE_PATCHES,
            )
        raise ValueError(
            f"Unknown memory_efficient preset {preset!r}; "
            f"expected one of {list(MEMORY_EFFICIENT_PRESETS)}."
        )

    @classmethod
    def from_mapping(
        cls,
        values: Mapping[str, Any],
        *,
        base: MemoryEfficientInference | None = None,
    ) -> MemoryEfficientInference:
        known = {field.name for field in fields(cls)} | {"preset"}
        unknown = set(values) - known
        if unknown:
            raise ValueError(
                f"Unknown memory_efficient options {sorted(unknown)}; "
                f"expected {sorted(known)}."
            )
        vals = dict(values)
        preset_name = vals.pop("preset", None)
        if preset_name is not None:
            if preset_name in ("off", "auto"):
                raise ValueError(
                    "memory_efficient mapping preset must be 'on', "
                    f"'offload', or 'low_vram', got {preset_name!r}."
                )
            base = cls.from_preset(preset_name)
        if base is None:
            return cls(**vals)
        merged = {
            field.name: getattr(base, field.name) for field in fields(cls)
        }
        merged.update(vals)
        return cls(**merged)

    def offloads(self, num_patches: int) -> bool:
        return (
            self.host_offload_above_patches is not None
            and num_patches > self.host_offload_above_patches
        )

    def frames_per_chunk(self, tokens_per_frame: int) -> int:
        return max(1, self.chunk_tokens // tokens_per_frame)


MemoryOptions = (
    MemoryEfficientInference | MemoryPreset | Mapping[str, Any] | bool
)


def resolve_memory_efficient(
    options: MemoryOptions,
    *,
    device: torch.device,
    accelerated: Any = None,
    sequence_parallel: bool = False,
) -> MemoryEfficientInference | None:
    """Resolve user-facing ``memory_efficient`` options."""
    if options is False or options == "off":
        return None
    if options == "auto":
        is_accel = is_accelerator_device(device)
        if not is_accel and not sequence_parallel:
            return None
        unified = is_unified_memory_device(device)
        if getattr(accelerated, "preset", None) == "low_vram":
            return MemoryEfficientInference(
                chunk_tokens=LOW_VRAM_CHUNK_TOKENS,
                host_offload_above_patches=(
                    None if unified else LOW_VRAM_OFFLOAD_ABOVE_PATCHES
                ),
            )
        if is_accel:
            return MemoryEfficientInference(
                chunk_tokens=65_536,
                host_offload_above_patches=(
                    None if unified else DEFAULT_OFFLOAD_ABOVE_PATCHES
                ),
            )
        return MemoryEfficientInference.from_preset("on")
    if isinstance(options, MemoryEfficientInference):
        return options
    if options is True:
        return MemoryEfficientInference.from_preset("on")
    if isinstance(options, str):
        return MemoryEfficientInference.from_preset(options)
    if isinstance(options, Mapping):
        auto_base = (
            resolve_memory_efficient(
                "auto",
                device=device,
                accelerated=accelerated,
                sequence_parallel=sequence_parallel,
            )
            if "preset" not in options
            else None
        )
        return MemoryEfficientInference.from_mapping(options, base=auto_base)
    raise ValueError(
        "memory_efficient must be a MemoryEfficientInference, preset name, "
        f"mapping, or bool, got {type(options).__name__}."
    )


def frame_chunks(num_frames: int, frames_per_chunk: int) -> Iterator[slice]:
    for start in range(0, num_frames, frames_per_chunk):
        yield slice(start, min(start + frames_per_chunk, num_frames))


def _frame_tiles(
    batch_size: int, num_frames: int, frame_capacity: int
) -> Iterator[tuple[slice, slice]]:
    """Slice independently processed frames without flattening a strided input.

    Each rectangular tile contains at most ``frame_capacity`` images across
    the batch, including when the batch alone is larger than that capacity.
    """
    for batches in frame_chunks(batch_size, frame_capacity):
        chunk_batch_size = batches.stop - batches.start
        for frames in frame_chunks(
            num_frames, frame_capacity // chunk_batch_size
        ):
            yield batches, frames


def run_frame_block_chunked(
    block: nn.Module,
    frame_tokens: torch.Tensor,
    rope: tuple[torch.Tensor, torch.Tensor],
    frames_per_chunk: int,
) -> None:
    """Run a frame-attention block in place on `(B * F, T, C)` tokens, a chunk
    of whole frames at a time.

    Frames attend only within themselves, so each chunk is the block's own call
    on fewer frames.
    """

    for frames in frame_chunks(frame_tokens.shape[0], frames_per_chunk):
        frame_tokens[frames] = block(frame_tokens[frames], rope)


def run_register_block(
    block: nn.Module,
    tokens: torch.Tensor,
    patch_token_start: int,
    sequence_parallel: SequenceParallelInference | None = None,
) -> None:
    """Run a register-attention block in place on `(B, F, T, C)` tokens: camera
    and register tokens of all frames attend to each other, patch tokens pass
    through (as `Aggregator._run_inter_frame_attention_block`).

    With ``sequence_parallel``, ``tokens`` holds this rank's frames; every rank
    gathers the camera/register tokens of all frames, runs the ``P = 1`` block,
    and writes back its own slice.
    """

    batch_size, num_frames, _, embed_dim = tokens.shape
    if sequence_parallel is not None:
        all_special = sequence_parallel.gather_views(
            tokens[:, :, :patch_token_start].contiguous()
        )
        all_frames = all_special.shape[1]
        updated = block(
            all_special.view(
                batch_size, all_frames * patch_token_start, embed_dim
            ),
            None,
        )
        tokens[:, :, :patch_token_start] = updated.view(
            batch_size, all_frames, patch_token_start, embed_dim
        )[:, sequence_parallel.local_slice]
        return
    special_tokens = tokens[:, :, :patch_token_start].reshape(
        batch_size, num_frames * patch_token_start, embed_dim
    )
    tokens[:, :, :patch_token_start] = block(special_tokens, None).view(
        batch_size, num_frames, patch_token_start, embed_dim
    )


def run_global_block_chunked(
    block: nn.Module,
    tokens: torch.Tensor,
    chunk_tokens: int,
    sequence_parallel: SequenceParallelInference | None = None,
    tokens_per_frame: int | None = None,
) -> None:
    """Run a global-attention `SelfAttentionBlock` in place on `(B, N, C)`
    tokens, `chunk_tokens` queries at a time.

    The same operations as the block's evaluation forward (`x +
    ls1(attn(norm1(x)))`, then `+ ls2(mlp(norm2(.)))`, no RoPE): pass 1 stores
    every token's normalized key and its value in the dtype scaled-dot-product
    attention reads them in (the autocast dtype when autocast is on, as autocast
    would cast them); pass 2 recomputes each chunk's queries and finishes its
    rows. Each chunk's rows are written only after their own queries were read.

    With ``sequence_parallel``, ``tokens`` holds this rank's frames
    (``tokens_per_frame`` each): pass 1 writes this rank's keys and values into
    its positions of the full sequence's key/value tensors and exchanges the
    rest across ranks, so pass 2 attends this rank's queries over all tokens.
    """

    attention = block.attn
    batch_size, num_tokens, embed_dim = tokens.shape
    num_heads = attention.num_heads
    head_dim = embed_dim // num_heads
    device_type = tokens.device.type
    attention_dtype = (
        torch.get_autocast_dtype(device_type)
        if torch.is_autocast_enabled(device_type)
        else None
    )

    def project(
        chunk: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # `SelfAttention.forward` / `compute_attention` up to the attention
        # call.
        qkv = attention.qkv(block.norm1(chunk)).reshape(
            batch_size, chunk.shape[1], 3, num_heads, head_dim
        )
        query, key, value = [
            projection.transpose(1, 2) for projection in torch.unbind(qkv, 2)
        ]
        if attention.use_qk_norm:
            query = attention.q_norm(query)
            key = attention.k_norm(key)
        return query, key, value

    chunks = [
        slice(start, min(start + chunk_tokens, num_tokens))
        for start in range(0, num_tokens, chunk_tokens)
    ]
    key_offset, num_keys = 0, num_tokens
    if sequence_parallel is not None:
        if (
            tokens_per_frame is None
            or num_tokens
            != sequence_parallel.local_view_count * tokens_per_frame
        ):
            raise ValueError(
                "tokens must match sequence_parallel.local_view_count * "
                "tokens_per_frame."
            )
        key_offset = sequence_parallel.view_offset * tokens_per_frame
        num_keys = sequence_parallel.global_view_count * tokens_per_frame
    keys = values = None
    for chunk in chunks:
        _, key, value = project(tokens[:, chunk])
        if keys is None:
            keys = key.new_empty(
                (batch_size, num_heads, num_keys, head_dim),
                dtype=attention_dtype or key.dtype,
            )
            values = value.new_empty(
                (batch_size, num_heads, num_keys, head_dim),
                dtype=attention_dtype or value.dtype,
            )
        keys[:, :, key_offset + chunk.start : key_offset + chunk.stop] = key
        values[:, :, key_offset + chunk.start : key_offset + chunk.stop] = value
    if sequence_parallel is not None:
        sequence_parallel.fill_from_owners(
            keys, dim=2, units_per_view=tokens_per_frame
        )
        sequence_parallel.fill_from_owners(
            values, dim=2, units_per_view=tokens_per_frame
        )

    for chunk in chunks:
        chunk_input = tokens[:, chunk]
        query, _, _ = project(chunk_input)
        attended = F.scaled_dot_product_attention(query, keys, values)
        attended = attended.transpose(1, 2).reshape(
            batch_size, chunk_input.shape[1], embed_dim
        )
        attended = attention.proj_drop(attention.proj(attended))
        after_attention = chunk_input + block.ls1(attended)
        tokens[:, chunk] = after_attention + block.ls2(
            block.mlp(block.norm2(after_attention))
        )


def aggregate_tokens_memory_efficient(
    aggregator: nn.Module,
    tokens: torch.Tensor,
    frame_rope: tuple[torch.Tensor, torch.Tensor],
    config: MemoryEfficientInference,
    retained_outputs: RetainedOutputs,
    output_device: torch.device,
    sequence_parallel: SequenceParallelInference | None = None,
) -> list[torch.Tensor | None]:
    """`Aggregator.forward` over all layers in the memory-efficient schedule,
    updating `tokens` in place.

    Args:
        aggregator: LoopMap's `Aggregator`.
        tokens: `(B, F, T, C)` float residual stream entering layer 0 (camera,
            register, patch tokens); holds the final layer's output afterwards
            (the next latent state).
        retained_outputs: Which cached layers to return (`RetainedOutputs`).
        output_device: Where retained dense layers are stored (the host under
            offload); the camera-only final layer always stays with `tokens`.

    Returns:
        `outputs` like `Aggregator.forward`: `(B, F, T', 2C)` concatenated
        frame- and inter-frame-attention tokens at the retained cached layers,
        None elsewhere; T' = T for dense retention, the camera and register
        tokens for camera-only retention.
    """

    batch_size, num_frames, num_tokens, embed_dim = tokens.shape
    patch_token_start = aggregator.patch_token_start
    frames_per_chunk = config.frames_per_chunk(num_tokens)
    final_layer = aggregator.depth - 1
    outputs: list[torch.Tensor | None] = [None] * aggregator.depth
    for layer_index in range(aggregator.depth):
        run_frame_block_chunked(
            aggregator.frame_blocks[layer_index],
            tokens.view(batch_size * num_frames, num_tokens, embed_dim),
            frame_rope,
            frames_per_chunk,
        )

        retained = None
        if layer_index in aggregator.cached_layer_indices:
            if retained_outputs == "dense":
                retained = tokens.new_empty(
                    (batch_size, num_frames, num_tokens, 2 * embed_dim),
                    device=output_device,
                )
            elif retained_outputs == "camera" and layer_index == final_layer:
                retained = tokens.new_empty(
                    (batch_size, num_frames, patch_token_start, 2 * embed_dim)
                )
        if retained is not None:
            # The frame-attention half, before the inter-frame block overwrites
            # the residual stream.
            retained[..., :embed_dim] = tokens[:, :, : retained.shape[2]]

        if aggregator.inter_frame_attention_types[layer_index] == "global":
            run_global_block_chunked(
                aggregator.inter_frame_blocks[layer_index],
                tokens.view(batch_size, num_frames * num_tokens, embed_dim),
                config.chunk_tokens,
                sequence_parallel,
                num_tokens,
            )
        else:
            run_register_block(
                aggregator.inter_frame_blocks[layer_index],
                tokens,
                patch_token_start,
                sequence_parallel,
            )

        if retained is not None:
            retained[..., embed_dim:] = tokens[:, :, : retained.shape[2]]
            if sequence_parallel is not None and retained_outputs == "camera":
                outputs[layer_index] = sequence_parallel.gather_views(retained)
            else:
                outputs[layer_index] = retained
    return outputs


def check_memory_efficient_support() -> None:
    if torch.is_grad_enabled():
        raise RuntimeError(
            "Memory-efficient LoopMap inference updates tokens in place and "
            "needs torch.no_grad() or torch.inference_mode()."
        )


def encode_images_memory_efficient(
    encode_images: Callable[[torch.Tensor], torch.Tensor],
    images: torch.Tensor,
    prefix_tokens: torch.Tensor,
    patch_size: int,
    config: MemoryEfficientInference,
    sequence_parallel: SequenceParallelInference | None = None,
) -> torch.Tensor:
    """``x_0`` from ``encode_images``, a chunk of whole frames at a time, in one
    preallocated tensor.

    Args:
        encode_images: LoopMap's `ImageEncoder`, ``(B, F, 3, H, W)`` images to
            ``(B * F, P, C)`` patch tokens (every frame is encoded on its own,
            so chunking changes nothing).
        images: ``(B, F, 3, H, W)`` images.
        prefix_tokens: ``(B, F, K, C)`` tokens placed before every view's patch
            tokens (the camera and register tokens).

    Returns:
        The ``(B, F, K + P, C)`` tokens, in the dtype ``torch.cat([prefix,
        patches])`` would give and in host memory above
        ``config.host_offload_above_patches``. Only one chunk's encoder
        activations are alive at a time.
    """
    check_memory_efficient_support()
    if getattr(encode_images, "training", False):
        raise RuntimeError(
            "Memory-efficient LoopMap inference requires eval mode."
        )
    batch_size, num_frames = images.shape[:2]
    num_prefix_tokens = prefix_tokens.shape[2]
    patches_per_frame = (images.shape[-2] // patch_size) * (
        images.shape[-1] // patch_size
    )
    offload_frames = (
        max(sequence_parallel.view_counts)
        if sequence_parallel is not None
        else num_frames
    )
    output_device = (
        torch.device("cpu")
        if config.offloads(batch_size * offload_frames * patches_per_frame)
        else images.device
    )

    tokens = None
    for batches, frames in _frame_tiles(
        batch_size,
        num_frames,
        config.frames_per_chunk(num_prefix_tokens + patches_per_frame),
    ):
        patch_tokens = encode_images(images[batches, frames])
        patch_tokens = patch_tokens.unflatten(
            0, (batches.stop - batches.start, frames.stop - frames.start)
        )
        if tokens is None:
            tokens = torch.empty(
                (
                    batch_size,
                    num_frames,
                    num_prefix_tokens + patch_tokens.shape[2],
                    patch_tokens.shape[3],
                ),
                dtype=torch.promote_types(
                    prefix_tokens.dtype, patch_tokens.dtype
                ),
                device=output_device,
            )
            tokens[:, :, :num_prefix_tokens] = prefix_tokens
        tokens[batches, frames, num_prefix_tokens:] = patch_tokens
    assert tokens is not None
    return tokens


def refine_latent_memory_efficient(
    aggregator: nn.Module,
    fuse_tokens: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    original_tokens: torch.Tensor,
    latent_state: torch.Tensor | None,
    patch_grid_hw: tuple[int, int],
    config: MemoryEfficientInference,
    retained_outputs: RetainedOutputs,
    device: torch.device,
    sequence_parallel: SequenceParallelInference | None = None,
) -> tuple[list[torch.Tensor | None], torch.Tensor]:
    """One LoopMap pass (fusion + aggregator) in the memory-efficient schedule.

    The aggregator input (``x_0``, or ``fuse_tokens(x_0, latent_state)`` in FP32
    with autocast off) is assembled on ``device`` a chunk of frames at a time
    into the residual stream, which the aggregator then updates in place under
    bf16 autocast (`aggregate_tokens_memory_efficient`). Returns the retained
    cached layers and the next latent state (the final residual stream), moved
    to ``original_tokens``' device (the host under offload).
    """
    check_memory_efficient_support()
    if aggregator.training:
        raise RuntimeError(
            "Memory-efficient LoopMap inference requires eval mode."
        )
    if latent_state is not None and latent_state.shape != original_tokens.shape:
        raise ValueError("latent state shape must match raw input tokens.")
    batch_size, num_frames, tokens_per_frame, embed_dim = original_tokens.shape

    tokens = None
    for batches, frames in _frame_tiles(
        batch_size, num_frames, config.frames_per_chunk(tokens_per_frame)
    ):
        image_tokens = original_tokens[batches, frames].to(device)
        if latent_state is None:
            chunk_input = image_tokens
        else:
            with torch.autocast(device_type=device.type, enabled=False):
                chunk_input = fuse_tokens(
                    image_tokens.float(),
                    latent_state[batches, frames].to(device).float(),
                )
        if tokens is None:
            tokens = chunk_input.new_empty(
                (batch_size, num_frames, tokens_per_frame, embed_dim)
            )
        tokens[batches, frames] = chunk_input
    assert tokens is not None

    autocast_dtype = device_compute_dtype(device)
    with torch.autocast(
        device_type=device.type,
        dtype=autocast_dtype or torch.bfloat16,
        enabled=autocast_dtype is not None,
        cache_enabled=False,
    ):
        outputs = aggregate_tokens_memory_efficient(
            aggregator,
            tokens,
            aggregator.patch_rope(patch_grid_hw, device),
            config,
            retained_outputs,
            output_device=original_tokens.device,
            sequence_parallel=sequence_parallel,
        )
    return outputs, tokens.to(original_tokens.device)

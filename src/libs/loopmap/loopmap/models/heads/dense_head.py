# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

# Inspired by https://github.com/DepthAnything/Depth-Anything-V2

import operator
from collections.abc import Sequence
from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F

from .utils import create_uv_grid, position_grid_to_embed


def _as_int(value: int) -> int | None:
    if isinstance(value, bool):
        return None
    try:
        return operator.index(value)
    except TypeError:
        return None


def _is_positive_multiple_of_four(value: int) -> bool:
    integer = _as_int(value)
    return integer is not None and integer > 0 and integer % 4 == 0


class DenseHead(nn.Module):
    """Dense prediction head used by the released VGGT-Omega checkpoints.

    The four ``intermediate_layer_idx`` entries map shallow-to-deep feature
    taps to the four decoder scales. Each projection and fused feature width
    must be a positive multiple of four for the 2D sinusoidal embedding.
    """

    def __init__(
        self,
        dim_in: int = 2048,
        patch_size: int = 16,
        features: int = 256,
        out_channels: Sequence[int] = (256, 512, 1024, 1024),
        intermediate_layer_idx: Sequence[int] = (4, 11, 17, 23),
    ) -> None:
        super().__init__()

        if len(out_channels) != 4 or any(
            not _is_positive_multiple_of_four(channels)
            for channels in out_channels
        ):
            raise ValueError(
                "out_channels must contain four positive multiples of 4."
            )
        if not _is_positive_multiple_of_four(features):
            raise ValueError("features must be a positive multiple of 4.")
        layer_indices = tuple(_as_int(idx) for idx in intermediate_layer_idx)
        if (
            len(layer_indices) != 4
            or any(idx is None or idx < 0 for idx in layer_indices)
            or any(
                a >= b
                for a, b in zip(layer_indices, layer_indices[1:], strict=False)
            )
        ):
            raise ValueError(
                "intermediate_layer_idx must contain four strictly increasing "
                "nonnegative layer indices (shallowest to deepest)."
            )
        if not _is_positive_multiple_of_four(patch_size):
            raise ValueError(
                "DenseHead expects patch_size divisible by 4 because the "
                "fused feature is decoded from 1/4 scale. Got "
                f"patch_size={patch_size}."
            )

        self.patch_size = patch_size
        self.intermediate_layer_idx = list(intermediate_layer_idx)
        self.final_shuffle_factor = patch_size // 4

        self.norm = nn.LayerNorm(dim_in, eps=1e-5)

        self.projects = nn.ModuleList(
            [
                nn.Conv2d(
                    in_channels=dim_in,
                    out_channels=oc,
                    kernel_size=1,
                    stride=1,
                    padding=0,
                )
                for oc in out_channels
            ]
        )
        self.resize_layers = nn.ModuleList(
            [
                _make_dense_resize_layer(
                    channels=out_channels[0], resize_scale=4.0
                ),
                _make_dense_resize_layer(
                    channels=out_channels[1], resize_scale=2.0
                ),
                _make_dense_resize_layer(
                    channels=out_channels[2], resize_scale=1.0
                ),
                _make_dense_resize_layer(
                    channels=out_channels[3], resize_scale=0.5
                ),
            ]
        )

        self.scratch = _make_scratch(out_channels, features)
        self.scratch.stem_transpose = None
        self.scratch.refinenet1 = _make_fusion_block(features)
        self.scratch.refinenet2 = _make_fusion_block(features)
        self.scratch.refinenet3 = _make_fusion_block(features)
        self.scratch.refinenet4 = _make_fusion_block(
            features, has_residual=False
        )

        prediction_channels = self.final_shuffle_factor**2
        self.proj = _make_prediction_head(features, prediction_channels)

    def _validate_forward_inputs(
        self,
        aggregated_tokens_list: list[torch.Tensor | None],
        images: torch.Tensor,
        patch_token_start: int,
        frames_chunk_size: int | None,
    ) -> tuple[int, int | None]:
        if images.ndim != 5:
            raise ValueError(
                "DenseHead images must have shape (B, F, C, H, W)."
            )
        batch_size, num_frames, _, height, width = images.shape
        if batch_size == 0 or num_frames == 0:
            raise ValueError("DenseHead requires a nonempty batch and frames.")
        if (
            height <= 0
            or width <= 0
            or height % self.patch_size
            or width % self.patch_size
        ):
            raise ValueError(
                f"DenseHead image size {height}x{width} must be positive and "
                f"divisible by patch_size={self.patch_size}."
            )
        patch_token_start_int = _as_int(patch_token_start)
        if patch_token_start_int is None or patch_token_start_int < 0:
            raise ValueError("patch_token_start must be a nonnegative integer.")
        patch_token_start = patch_token_start_int
        if frames_chunk_size is not None:
            chunk_int = _as_int(frames_chunk_size)
            if chunk_int is None or chunk_int <= 0:
                raise ValueError(
                    "frames_chunk_size must be a positive integer or None."
                )
            frames_chunk_size = chunk_int
        expected_shape = (
            batch_size,
            num_frames,
            patch_token_start
            + (height // self.patch_size) * (width // self.patch_size),
            self.norm.normalized_shape[0],
        )
        for layer_idx in self.intermediate_layer_idx:
            tokens = (
                aggregated_tokens_list[layer_idx]
                if layer_idx < len(aggregated_tokens_list)
                else None
            )
            if tokens is None:
                raise ValueError(
                    f"Aggregator did not cache layer {layer_idx}, which "
                    "DenseHead needs."
                )
            if tokens.shape != expected_shape:
                raise ValueError(
                    f"DenseHead cached layer {layer_idx} must have "
                    f"(B, F, T, C) shape {expected_shape}, got "
                    f"{tuple(tokens.shape)}."
                )
        return patch_token_start, frames_chunk_size

    def forward(
        self,
        aggregated_tokens_list: list[torch.Tensor | None],
        images: torch.Tensor,
        patch_token_start: int,
        frames_chunk_size: int | None = 8,
    ) -> torch.Tensor:
        """Decode depth ``(B, F, H, W, 1)`` from the cached tokens."""
        patch_token_start, frames_chunk_size = self._validate_forward_inputs(
            aggregated_tokens_list, images, patch_token_start, frames_chunk_size
        )
        batch_size, num_frames = images.shape[:2]

        if batch_size > 1:
            # Every image decodes independently, so chunk over all B * F
            # images: per-frame chunks of a batch would decode B images each.
            flat_tokens = [
                None
                if tokens is None
                else tokens.reshape(
                    1, batch_size * num_frames, *tokens.shape[2:]
                )
                for tokens in aggregated_tokens_list
            ]
            flat_images = images.reshape(
                1, batch_size * num_frames, *images.shape[2:]
            )
            flat_output = self.forward(
                flat_tokens, flat_images, patch_token_start, frames_chunk_size
            )
            return flat_output.view(
                batch_size, num_frames, *flat_output.shape[2:]
            )

        decode_chunk = self._forward_impl
        if (
            not self.training
            and not torch.is_grad_enabled()
            and frames_chunk_size is not None
            and frames_chunk_size < num_frames
        ):
            # All chunks in this call use the same positional features. Keep
            # the cache local so it cannot outlive the input size/device/dtype.
            decode_chunk = partial(self._forward_impl, position_cache={})

        if frames_chunk_size is None or frames_chunk_size >= num_frames:
            return decode_chunk(
                aggregated_tokens_list, images, patch_token_start
            )

        # Decode per-frame chunks then concatenate along the frame axis.
        chunks = [
            decode_chunk(
                aggregated_tokens_list,
                images,
                patch_token_start,
                frames_start_idx,
                min(frames_start_idx + frames_chunk_size, num_frames),
            )
            for frames_start_idx in range(0, num_frames, frames_chunk_size)
        ]
        return torch.cat(chunks, dim=1)

    def _forward_impl(
        self,
        aggregated_tokens_list: list[torch.Tensor | None],
        images: torch.Tensor,
        patch_token_start: int,
        frames_start_idx: int | None = None,
        frames_end_idx: int | None = None,
        *,
        position_cache: dict[tuple, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        if frames_start_idx is not None and frames_end_idx is not None:
            images = images[:, frames_start_idx:frames_end_idx].contiguous()

        batch_size, num_frames, _, height, width = images.shape
        patch_h, patch_w = height // self.patch_size, width // self.patch_size

        multi_scale_features = []
        for feature_idx, layer_idx in enumerate(self.intermediate_layer_idx):
            x = aggregated_tokens_list[layer_idx]
            if x is None:
                raise ValueError(
                    f"Aggregator did not cache layer {layer_idx}, which "
                    "DenseHead needs."
                )
            x = x[:, :, patch_token_start:]
            if frames_start_idx is not None and frames_end_idx is not None:
                x = x[:, frames_start_idx:frames_end_idx]
            # Memory-efficient inference may keep cached layers in host memory:
            # decode one frame chunk at a time here.
            x = x.to(images.device)
            if x.dtype != torch.float32:
                x = x.float()

            x = x.reshape(batch_size * num_frames, -1, x.shape[-1])
            x = self.norm(x)
            x = x.permute(0, 2, 1).reshape(
                (x.shape[0], x.shape[-1], patch_h, patch_w)
            )
            x = self.projects[feature_idx](x)
            x = self._apply_pos_embed(
                x, width, height, position_cache=position_cache
            )
            x = self.resize_layers[feature_idx](x)
            multi_scale_features.append(x)

        fused = self.scratch_forward(multi_scale_features)
        fused = self._apply_pos_embed(
            fused, width, height, position_cache=position_cache
        )

        prediction_logits = self.proj(fused)
        prediction_logits = F.pixel_shuffle(
            prediction_logits, self.final_shuffle_factor
        )
        prediction_logits = prediction_logits.permute(0, 2, 3, 1)

        prediction_logits = prediction_logits.view(
            batch_size,
            num_frames,
            *prediction_logits.shape[1:],
        )

        depth = torch.exp(prediction_logits)

        if depth.dtype != torch.float32:
            raise TypeError(
                f"DenseHead output must be fp32, got depth={depth.dtype}"
            )

        return depth

    def _apply_pos_embed(
        self,
        x: torch.Tensor,
        width: int,
        height: int,
        ratio: float = 0.1,
        *,
        position_cache: dict[tuple, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        channels, patch_h, patch_w = x.shape[1:]
        key = (
            channels,
            patch_h,
            patch_w,
            width,
            height,
            x.dtype,
            x.device,
            ratio,
        )
        pos_embed = None if position_cache is None else position_cache.get(key)
        if pos_embed is None:
            pos_embed = create_uv_grid(
                patch_w,
                patch_h,
                aspect_ratio=width / height,
                dtype=x.dtype,
                device=x.device,
            )
            pos_embed = position_grid_to_embed(pos_embed, channels) * ratio
            pos_embed = pos_embed.permute(2, 0, 1)[None]
            if position_cache is not None:
                position_cache[key] = pos_embed
        return x + pos_embed.expand(x.shape[0], -1, -1, -1)

    def scratch_forward(self, features: list[torch.Tensor]) -> torch.Tensor:
        layer_1, layer_2, layer_3, layer_4 = features

        layer_1_rn = self.scratch.layer1_rn(layer_1)
        layer_2_rn = self.scratch.layer2_rn(layer_2)
        layer_3_rn = self.scratch.layer3_rn(layer_3)
        layer_4_rn = self.scratch.layer4_rn(layer_4)

        out = self.scratch.refinenet4(layer_4_rn, size=layer_3_rn.shape[2:])
        out = self.scratch.refinenet3(
            out, layer_3_rn, size=layer_2_rn.shape[2:]
        )
        out = self.scratch.refinenet2(
            out, layer_2_rn, size=layer_1_rn.shape[2:]
        )
        return self.scratch.refinenet1(
            out, layer_1_rn, size=layer_1_rn.shape[2:]
        )


def _make_dense_resize_layer(channels: int, resize_scale: float) -> nn.Module:
    if resize_scale == 1.0:
        return nn.Identity()

    if resize_scale == 0.5:
        return nn.Conv2d(
            in_channels=channels,
            out_channels=channels,
            kernel_size=3,
            stride=2,
            padding=1,
        )

    upsample_scale = int(resize_scale)
    return nn.ConvTranspose2d(
        in_channels=channels,
        out_channels=channels,
        kernel_size=upsample_scale,
        stride=upsample_scale,
        padding=0,
    )


def _make_prediction_head(in_channels: int, out_channels: int) -> nn.Module:
    return nn.Conv2d(
        in_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=True
    )


def _make_fusion_block(features: int, has_residual: bool = True) -> nn.Module:
    return FeatureFusionBlock(
        features,
        nn.ReLU(inplace=False),
        has_residual=has_residual,
    )


def _make_scratch(in_shape: list[int], out_shape: int) -> nn.Module:
    scratch = nn.Module()
    scratch.layer1_rn = nn.Conv2d(
        in_shape[0], out_shape, kernel_size=3, stride=1, padding=1, bias=False
    )
    scratch.layer2_rn = nn.Conv2d(
        in_shape[1], out_shape, kernel_size=3, stride=1, padding=1, bias=False
    )
    scratch.layer3_rn = nn.Conv2d(
        in_shape[2], out_shape, kernel_size=3, stride=1, padding=1, bias=False
    )
    scratch.layer4_rn = nn.Conv2d(
        in_shape[3], out_shape, kernel_size=3, stride=1, padding=1, bias=False
    )
    return scratch


class ResidualConvUnit(nn.Module):
    def __init__(self, features: int, activation: nn.Module) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(
            features, features, kernel_size=3, stride=1, padding=1, bias=True
        )
        self.conv2 = nn.Conv2d(
            features, features, kernel_size=3, stride=1, padding=1, bias=True
        )
        self.activation = activation

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.activation(x)
        out = self.conv1(out)
        out = self.activation(out)
        out = self.conv2(out)
        return out + x


class FeatureFusionBlock(nn.Module):
    def __init__(
        self, features: int, activation: nn.Module, has_residual: bool = True
    ) -> None:
        super().__init__()
        self.out_conv = nn.Conv2d(
            features, features, kernel_size=1, stride=1, padding=0, bias=True
        )
        self.has_residual = has_residual
        if has_residual:
            self.resConfUnit1 = ResidualConvUnit(features, activation)
        self.resConfUnit2 = ResidualConvUnit(features, activation)

    def forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
        size: tuple[int, int] | None = None,
    ) -> torch.Tensor:
        output = x
        if self.has_residual:
            if residual is None:
                raise ValueError(
                    "FeatureFusionBlock requires a residual tensor when "
                    "has_residual=True"
                )
            output = output + self.resConfUnit1(residual)

        output = self.resConfUnit2(output)
        output = custom_interpolate(
            output, size=size, mode="bilinear", align_corners=True
        )
        return self.out_conv(output)


def custom_interpolate(
    x: torch.Tensor,
    size: tuple[int, int] | None = None,
    scale_factor: float | None = None,
    mode: str = "bilinear",
    align_corners: bool = True,
) -> torch.Tensor:
    if size is None:
        if scale_factor is None:
            raise ValueError(
                "custom_interpolate requires either size or scale_factor"
            )
        size = (
            int(x.shape[-2] * scale_factor),
            int(x.shape[-1] * scale_factor),
        )

    if tuple(x.shape[-2:]) == tuple(size):
        return x

    int_max = 1610612736
    input_elements = size[0] * size[1] * x.shape[0] * x.shape[1]
    if input_elements <= int_max:
        return F.interpolate(
            x, size=size, mode=mode, align_corners=align_corners
        )

    chunks = torch.chunk(x, chunks=(input_elements // int_max) + 1, dim=0)
    interpolated_chunks = [
        F.interpolate(
            chunk,
            size=size,
            mode=mode,
            align_corners=align_corners,
        )
        for chunk in chunks
    ]
    return torch.cat(interpolated_chunks, dim=0).contiguous()

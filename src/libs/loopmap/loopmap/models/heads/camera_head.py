# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..layers import SelfAttentionBlock
from ..layers.utils import named_apply
from ..layers.vision_transformer import init_weights_vit

# VGGT-Omega pose parametrization: translation (3) + quaternion (4) + FoV (2).
_POSE_OUTPUT_DIM = 9


class CameraHead(nn.Module):
    """Camera head predicting translation, quaternion, and FoV per frame."""

    def __init__(self, dim_in: int = 2048) -> None:
        super().__init__()

        self.pose_output_dim = _POSE_OUTPUT_DIM
        self.token_norm = nn.LayerNorm(dim_in, eps=1e-5)
        # Head-local transformer blocks that mix camera and register tokens
        # across frames.
        self.trunk = nn.ModuleList(
            [
                SelfAttentionBlock(
                    dim=dim_in,
                    num_heads=16,
                    ffn_ratio=4.0,
                    qkv_bias=True,
                    proj_bias=True,
                    ffn_bias=True,
                    init_values=1e-5,
                    use_qk_norm=False,
                    mask_k_bias=True,
                )
                for _ in range(4)
            ]
        )
        self.trunk_norm = nn.LayerNorm(dim_in, eps=1e-5)
        self.camera_branch = _make_prediction_branch(
            dim_in, self.pose_output_dim
        )

        self.init_weights()

    def init_weights(self) -> None:
        # Required so the trunk's LinearKMaskedBias.bias_mask is reset from its
        # NaN fail-loud default; otherwise a from-scratch forward returns NaN.
        named_apply(init_weights_vit, self)

    def forward(
        self,
        aggregated_tokens_list: list[torch.Tensor | None],
        patch_token_start: int,
    ) -> torch.Tensor:
        """Decode one pose per frame from the final-layer camera and register
        tokens."""
        camera_and_register_tokens = self._camera_and_register_tokens(
            aggregated_tokens_list,
            patch_token_start,
        )
        return self._decode_camera_and_register_tokens(
            camera_and_register_tokens
        )

    def _camera_and_register_tokens(
        self,
        aggregated_tokens_list: list[torch.Tensor | None],
        patch_token_start: int,
    ) -> torch.Tensor:
        """Select the final-layer camera and register tokens."""
        if not aggregated_tokens_list:
            raise ValueError("aggregated_tokens_list must not be empty.")
        tokens = aggregated_tokens_list[-1]
        if tokens is None:
            raise ValueError(
                "Aggregator did not cache the final layer, which CameraHead "
                "needs."
            )
        num_tokens = tokens.shape[2]

        if (
            patch_token_start is None
            or isinstance(patch_token_start, bool)
            or patch_token_start < 1
        ):
            raise ValueError("patch_token_start must be a positive integer.")
        if patch_token_start > num_tokens:
            raise ValueError(
                f"patch_token_start ({patch_token_start}) exceeds token "
                f"length ({num_tokens})"
            )

        if tokens.dtype != torch.float32:
            tokens = tokens.float()

        # Memory-efficient inference may keep cached layers in host memory; the
        # head reads them on its own device.
        return tokens[:, :, :patch_token_start].to(
            self.token_norm.weight.device
        )

    def _decode_camera_and_register_tokens(
        self,
        camera_and_register_tokens: torch.Tensor,
    ) -> torch.Tensor:
        """Decode one camera pose from per-frame camera/register tokens."""
        batch_size, num_frames, patch_token_start, _ = (
            camera_and_register_tokens.shape
        )
        camera_and_register_tokens = self.token_norm(camera_and_register_tokens)

        camera_and_register_tokens = camera_and_register_tokens.reshape(
            batch_size, num_frames * patch_token_start, -1
        )
        rope_sincos = None
        for block in self.trunk:
            camera_and_register_tokens = block(
                camera_and_register_tokens, rope_sincos
            )

        camera_and_register_tokens = camera_and_register_tokens.reshape(
            batch_size, num_frames, patch_token_start, -1
        )
        camera_tokens = self.trunk_norm(camera_and_register_tokens[:, :, 0])
        raw_output = self.camera_branch(camera_tokens)
        return _apply_camera_activation(raw_output)


def _make_prediction_branch(dim_in: int, dim_out: int) -> nn.Sequential:
    """Build a two-layer prediction MLP over shared camera features."""
    return nn.Sequential(
        nn.Linear(dim_in, dim_in // 2, bias=True),
        nn.GELU(),
        nn.Linear(dim_in // 2, dim_out, bias=True),
    )


def _apply_camera_activation(raw_camera: torch.Tensor) -> torch.Tensor:
    translation = raw_camera[..., :3]
    quaternion = raw_camera[..., 3:7]
    fov = F.relu(raw_camera[..., 7:]) + 0.01
    return torch.cat([translation, quaternion, fov], dim=-1)

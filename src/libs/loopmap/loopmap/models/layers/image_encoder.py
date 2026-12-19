# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""LoopMap's image encoder: DINOv3 patch tokens of every view."""

import torch
import torch.nn as nn

from loopmap.models._device import device_compute_dtype

from .vision_transformer import DinoVisionTransformer

# ImageNet normalization of the DINOv3 encoder's input.
_RESNET_MEAN = (0.485, 0.456, 0.406)
_RESNET_STD = (0.229, 0.224, 0.225)


class ImageEncoder(nn.Module):
    """Encode every image once with DINOv3 ViT-L into patch tokens.

    LoopMap prepends its camera and register tokens to the patch tokens to form
    ``x_0``; the aggregator adds the patches' RoPE. Every frame is encoded on
    its own, so memory-efficient inference can encode a chunk of frames at a
    time (`encode_images_memory_efficient`).
    """

    def __init__(self, patch_size: int = 16, embed_dim: int = 1024) -> None:
        super().__init__()
        self.patch_embed = _build_patch_embed(patch_size, embed_dim)
        for name, value in (
            ("_image_mean", _RESNET_MEAN),
            ("_image_std", _RESNET_STD),
        ):
            self.register_buffer(
                name,
                torch.tensor(value).view(1, 1, 3, 1, 1),
                persistent=False,
            )
        self.patch_size = patch_size
        self.init_weights()

    def init_weights(self) -> None:
        """Set the encoder's QKV bias masks (``bias_mask``, NaN until set) to
        zero, as in VGGT-Omega (no q/k/v bias); checkpoints store them too."""
        with torch.no_grad():
            for module in self.modules():
                if getattr(module, "bias_mask", None) is not None:
                    module.bias_mask.zero_()

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """DINOv3 patch tokens ``(B * F, P, C)`` of ``images``
        ``(B, F, 3, H, W)`` in [0, 1] (bf16 autocast on CUDA).

        H and W must be multiples of the patch size
        (``loopmap.inference.load_images`` resizes to such sizes).
        """
        batch_size, num_frames, num_channels, height, width = images.shape
        if num_channels != 3:
            raise ValueError(f"Expected 3 input channels, got {num_channels}")
        if (
            height <= 0
            or width <= 0
            or height % self.patch_size
            or width % self.patch_size
        ):
            raise ValueError(
                f"Image size {height}x{width} must be positive and a multiple "
                f"of the patch size {self.patch_size}; resize the images first "
                "(e.g. loopmap.inference.load_images)."
            )
        normalized = (images - self._image_mean) / self._image_std
        normalized = normalized.reshape(
            batch_size * num_frames, num_channels, height, width
        )
        autocast_dtype = device_compute_dtype(images.device)
        with torch.autocast(
            device_type=images.device.type,
            dtype=autocast_dtype or torch.bfloat16,
            enabled=autocast_dtype is not None,
            cache_enabled=False,
        ):
            patch_tokens = self.patch_embed(normalized)
        if isinstance(patch_tokens, dict):
            patch_tokens = patch_tokens["x_norm_patchtokens"]
        return patch_tokens


def _build_patch_embed(
    patch_size: int, embed_dim: int
) -> DinoVisionTransformer:
    """The DINOv3 ViT-L encoder of VGGT-Omega (patch tokens of one image)."""
    model = DinoVisionTransformer(
        img_size=224,
        patch_size=patch_size,
        in_chans=3,
        pos_embed_rope_base=100,
        pos_embed_rope_normalize_coords="max",
        pos_embed_rope_dtype="fp32",
        embed_dim=embed_dim,
        depth=24,
        num_heads=16,
        ffn_ratio=4,
        qkv_bias=True,
        drop_path_rate=0.0,
        layerscale_init=1.0e-5,
        norm_layer="layernormbf16",
        ffn_layer="mlp",
        ffn_bias=True,
        proj_bias=True,
        n_storage_tokens=4,
        mask_k_bias=True,
    )
    model.init_weights()
    return model

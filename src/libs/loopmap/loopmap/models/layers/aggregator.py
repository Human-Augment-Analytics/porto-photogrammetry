# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""LoopMap's aggregator: alternating per-view (frame) and cross-view
(inter-frame) attention over given tokens."""

from collections.abc import Sequence

import torch
import torch.nn as nn

from .block import SelfAttentionBlock
from .ffn_layers import Mlp
from .layer_scale import LayerScale
from .rope_position_encoding import RopePositionEmbedding


class Aggregator(nn.Module):
    """``depth`` pairs of blocks over the ``(B, F, T, C)`` tokens of every view.

    Each pair is a frame block (attention within each view, with the patches' 2D
    RoPE) and an inter-frame block:
    global attention over every token of every view, or, at
    ``register_attention_block_indices``, attention over the camera and register
    tokens only (patch tokens pass through). ``forward`` returns the
    ``cached_layer_indices`` layers as ``[frame tokens || inter-frame tokens]``
    (``2 * C`` channels).
    """

    def __init__(
        self,
        embed_dim: int = 1024,
        depth: int = 24,
        num_heads: int = 16,
        mlp_ratio: float = 4.0,
        num_register_tokens: int = 16,
        register_attention_block_indices: Sequence[int] = (2, 6, 9, 14, 20),
        cached_layer_indices: Sequence[int] = (4, 11, 17, 23),
    ) -> None:
        super().__init__()
        # 2D RoPE of the patch positions, used by the frame blocks.
        self.rope_embed = RopePositionEmbedding(
            embed_dim=embed_dim,
            num_heads=num_heads,
            base=100,
            normalize_coords="max",
            dtype=torch.float32,
        )
        block_kwargs = {
            "dim": embed_dim,
            "num_heads": num_heads,
            "ffn_ratio": mlp_ratio,
            "qkv_bias": True,
            "proj_bias": True,
            "ffn_bias": True,
            "ffn_layer": Mlp,
            "init_values": 1e-5,
            "use_qk_norm": True,
            "mask_k_bias": True,
        }
        self.frame_blocks = nn.ModuleList(
            [SelfAttentionBlock(**block_kwargs) for _ in range(depth)]
        )
        self.inter_frame_attention_types = ["global"] * depth
        for idx in register_attention_block_indices:
            if idx < 0 or idx >= depth:
                raise ValueError(
                    "register_attention_block_indices contains invalid block "
                    f"index {idx}"
                )
            self.inter_frame_attention_types[idx] = "register"
        self.inter_frame_blocks = nn.ModuleList(
            [
                SelfAttentionBlock(**block_kwargs)
                for _ in self.inter_frame_attention_types
            ]
        )

        self.depth = depth
        self.cached_layer_indices = set(cached_layer_indices)
        self.patch_token_start = 1 + num_register_tokens
        self.init_weights()

    def init_weights(self) -> None:
        """Initialize what a checkpoint would otherwise provide: layer-scale
        gammas at their ``init_values`` and the QKV bias masks (``bias_mask``,
        NaN until set) at zero, VGGT-Omega's convention (no q/k/v bias)."""
        with torch.no_grad():
            for module in self.modules():
                if isinstance(module, LayerScale):
                    module.reset_parameters()
                if getattr(module, "bias_mask", None) is not None:
                    module.bias_mask.zero_()

    def patch_rope(
        self, patch_grid_hw: tuple[int, int], device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The frame blocks' RoPE (sin, cos), FP32, of a patch grid of
        ``patch_grid_hw`` (rows, columns) patches."""
        with torch.no_grad():
            rope_sin, rope_cos = self.rope_embed(
                H=patch_grid_hw[0], W=patch_grid_hw[1]
            )
        return (
            rope_sin.to(device=device, dtype=torch.float32),
            rope_cos.to(device=device, dtype=torch.float32),
        )

    def forward(
        self, tokens: torch.Tensor, patch_grid_hw: tuple[int, int]
    ) -> list[torch.Tensor | None]:
        """Run every block pair on ``tokens`` ``(B, F, T, C)`` (camera,
        registers, then the patches of a ``patch_grid_hw`` grid, per view).

        Returns one entry per layer: the cached layers as ``(B, F, T, 2 * C)``,
        ``None`` elsewhere.
        """
        frame_rope = self.patch_rope(patch_grid_hw, tokens.device)
        batch_size, num_frames, num_tokens, embed_dim = tokens.shape
        tokens = tokens.reshape(batch_size * num_frames, num_tokens, embed_dim)

        outputs: list[torch.Tensor | None] = [None] * self.depth
        for block_idx in range(self.depth):
            tokens, frame_tokens = self._run_frame_block(
                tokens,
                batch_size,
                num_frames,
                num_tokens,
                embed_dim,
                block_idx,
                frame_rope,
            )
            tokens = self._run_inter_frame_attention_block(
                tokens, batch_size, num_frames, num_tokens, embed_dim, block_idx
            )
            if block_idx in self.cached_layer_indices:
                outputs[block_idx] = torch.cat([frame_tokens, tokens], dim=-1)
        return outputs

    def _run_frame_block(
        self,
        tokens: torch.Tensor,
        batch_size: int,
        num_frames: int,
        num_tokens: int,
        embed_dim: int,
        block_idx: int,
        rope_sincos: tuple[torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        tokens = tokens.view(batch_size * num_frames, num_tokens, embed_dim)
        tokens = self.frame_blocks[block_idx](tokens, rope_sincos)
        return tokens, tokens.view(
            batch_size, num_frames, num_tokens, embed_dim
        )

    def _run_inter_frame_attention_block(
        self,
        tokens: torch.Tensor,
        batch_size: int,
        num_frames: int,
        num_tokens: int,
        embed_dim: int,
        block_idx: int,
    ) -> torch.Tensor:
        tokens = tokens.view(batch_size, num_frames, num_tokens, embed_dim)
        block = self.inter_frame_blocks[block_idx]

        if self.inter_frame_attention_types[block_idx] == "global":
            tokens = tokens.view(batch_size, num_frames * num_tokens, embed_dim)
            tokens = block(tokens, None)
            return tokens.view(batch_size, num_frames, num_tokens, embed_dim)

        # Register attention: only the camera and register tokens of every view
        # attend to each other.
        patch_token_start = self.patch_token_start
        camera_and_register_tokens = tokens[:, :, :patch_token_start].reshape(
            batch_size,
            num_frames * patch_token_start,
            embed_dim,
        )
        patch_tokens = tokens[:, :, patch_token_start:].reshape(
            batch_size,
            num_frames * (num_tokens - patch_token_start),
            embed_dim,
        )

        camera_and_register_tokens = block(camera_and_register_tokens, None)
        tokens = torch.cat([camera_and_register_tokens, patch_tokens], dim=1)

        camera_and_register_tokens = tokens[
            :, : num_frames * patch_token_start
        ].view(
            batch_size,
            num_frames,
            patch_token_start,
            embed_dim,
        )
        patch_tokens = tokens[:, num_frames * patch_token_start :].view(
            batch_size,
            num_frames,
            num_tokens - patch_token_start,
            embed_dim,
        )
        return torch.cat([camera_and_register_tokens, patch_tokens], dim=2)

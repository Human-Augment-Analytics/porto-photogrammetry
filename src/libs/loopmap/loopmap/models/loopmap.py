# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""The LoopMap model: a recurrent VGGT-Omega-style aggregator over its own
final-layer token features.

``LoopMap`` owns the parts of the model:

- ``image_encoder`` (`ImageEncoder`): the DINOv3 ViT-L image encoder; every
  image is encoded once into patch tokens.
- ``camera_token`` / ``register_token``: the learned special tokens prepended to
  every view (the first view of a sequence has its own variant); with the patch
  tokens they form ``x_0``.
- ``token_fusion``: a linear layer, ``[x_0 || z_{k-1}] -> aggregator input``
  (identity-initialized on ``x_0``).
- ``aggregator`` (`Aggregator`): alternating frame / inter-frame attention over
  the tokens, with the patches' 2D RoPE; every pass runs it whole.
- ``camera_head`` and ``dense_head``: decode cameras and depth from the
  aggregator's cached layers.

Pass 1 feeds ``x_0`` to the aggregator; every later pass feeds
``token_fusion([x_0 || z_{k-1}])``, where the latent state ``z_{k-1}`` is the
inter-frame half of the previous pass's final layer.
"""

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from safetensors import SafetensorError
from safetensors.torch import load_file
from torch import nn

from ._device import device_compute_dtype
from .accelerated.config import AcceleratedInference
from .accelerated.schedule import (
    AcceleratedSession,
    encode_images_accelerated,
    refine_latent_accelerated,
)
from .adaptive_stopping import (
    AdaptiveStopping,
    AdaptiveStoppingConfig,
    validated_decode_steps,
)
from .heads import CameraHead, DenseHead
from .layers.aggregator import Aggregator
from .layers.image_encoder import ImageEncoder
from .memory_efficient_inference import (
    MemoryEfficientInference,
    RetainedOutputs,
    encode_images_memory_efficient,
    refine_latent_memory_efficient,
)
from .sequence_parallel_inference import SequenceParallelInference

DEFAULT_HUB_REPO_ID = "facebook/loopmap"
DEFAULT_CHECKPOINT_FILENAME = "model.safetensors"
DEFAULT_CONFIG_FILENAME = "config.json"
_CONFIG_METADATA_KEYS = frozenset({"architectures", "model_type"})


def _load_model_config_file(config_path: Path) -> dict[str, Any]:
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise ValueError(
            f"{config_path} must contain a JSON object of LoopMap arguments."
        )
    return {
        key: value
        for key, value in raw.items()
        if key not in _CONFIG_METADATA_KEYS
    }


def resolve_pretrained_checkpoint(
    pretrained_model_name_or_path: str | Path = DEFAULT_HUB_REPO_ID,
    *,
    filename: str = DEFAULT_CHECKPOINT_FILENAME,
    config_filename: str = DEFAULT_CONFIG_FILENAME,
    revision: str | None = None,
    cache_dir: str | Path | None = None,
    token: str | bool | None = None,
    local_files_only: bool = False,
) -> tuple[Path, dict[str, Any] | None]:
    """Resolve a local checkpoint/directory or Hugging Face Hub model repo.

    Fetching ``config.json`` alongside ``model.safetensors`` registers model
    downloads with Hugging Face Hub download analytics.
    """
    candidate = Path(pretrained_model_name_or_path).expanduser()
    if candidate.is_file():
        return candidate, None
    if candidate.is_dir():
        weights_path = candidate / filename
        if not weights_path.is_file() and filename == "model.safetensors":
            legacy = candidate / "loopmap.safetensors"
            if legacy.is_file():
                weights_path = legacy
        if not weights_path.is_file():
            raise FileNotFoundError(
                f"Expected checkpoint file {weights_path} in {candidate}."
            )
        config_path = candidate / config_filename
        config = (
            _load_model_config_file(config_path)
            if config_path.is_file()
            else None
        )
        return weights_path, config

    try:
        from huggingface_hub import hf_hub_download
        from huggingface_hub.errors import (
            EntryNotFoundError,
            LocalEntryNotFoundError,
        )
    except ImportError as error:
        raise ImportError(
            "Loading checkpoints from Hugging Face Hub requires "
            "`huggingface_hub` (`python -m pip install huggingface_hub`)."
        ) from error

    repo_id = str(pretrained_model_name_or_path)
    config: dict[str, Any] | None = None
    try:
        config_file = hf_hub_download(
            repo_id=repo_id,
            filename=config_filename,
            revision=revision,
            cache_dir=cache_dir,
            token=token,
            local_files_only=local_files_only,
        )
    except (EntryNotFoundError, LocalEntryNotFoundError):
        config = None
    else:
        config = _load_model_config_file(Path(config_file))

    weights_file = hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        revision=revision,
        cache_dir=cache_dir,
        token=token,
        local_files_only=local_files_only,
    )
    return Path(weights_file), config


@dataclass
class LoopMapOutput:
    """One adaptive refinement loop over a batch (``LoopMap.forward``).

    ``pose_enc`` / ``depth`` are each sample's endpoint at its
    stop pass ``stop_steps[b]`` (``K_stop``: the first pass at which the
    stopping rule fired, ``max_steps`` if it never did; ``stopped[b]`` says
    whether it fired). ``decoded`` holds the further passes requested with
    ``decode_steps``. ``signals`` are the rule's values, ``(transitions, B)``
    FP32, from pass 2 on while some sample's rule was undecided.
    """

    pose_enc: torch.Tensor  # (B, F, 9) camera-head pose encodings
    depth: torch.Tensor  # (B, F, H, W) z-depth
    stop_steps: list[int]
    stopped: list[bool]
    signals: torch.Tensor
    # Pass K -> (pose_enc, depth).
    decoded: dict[int, tuple[torch.Tensor, torch.Tensor]]
    executed_steps: int


@dataclass(frozen=True)
class LatentReplayInputs:
    """Fixed image-derived inputs reused throughout one refinement trajectory.

    ``original_tokens``: ``x_0``, the ``(B, F, T, C)`` camera, register and
    patch tokens of every view.
    """

    original_tokens: torch.Tensor


class LoopMap(nn.Module):
    """Iteratively decode geometry from final-layer aggregator tokens.

    Inference may set `memory_efficient_inference` (`MemoryEfficientInference`)
    to run without autograd in a chunked, optionally host-offloaded schedule
    with the same arithmetic.
    """

    memory_efficient_inference: MemoryEfficientInference | None = None
    accelerated_inference: AcceleratedInference | None = None
    sequence_parallel_inference: SequenceParallelInference | None = None

    def __init__(
        self,
        patch_size: int = 16,
        embed_dim: int = 1024,
        depth: int = 24,
        num_heads: int = 16,
        mlp_ratio: float = 4.0,
        num_register_tokens: int = 16,
        register_attention_block_indices: Sequence[int] = (2, 6, 9, 14, 20),
        cached_layer_indices: Sequence[int] = (4, 11, 17, 23),
    ) -> None:
        super().__init__()
        if depth < 1:
            raise ValueError("depth must be at least 1.")
        if any(idx < 0 or idx >= depth for idx in cached_layer_indices):
            raise ValueError(
                f"cached_layer_indices must lie in [0, {depth - 1}]."
            )
        if depth - 1 not in cached_layer_indices:
            raise ValueError(
                "LoopMap requires the final aggregator layer to be cached."
            )

        self.image_encoder = ImageEncoder(patch_size, embed_dim)
        self.aggregator = Aggregator(
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            num_register_tokens=num_register_tokens,
            register_attention_block_indices=sorted(
                register_attention_block_indices
            ),
            cached_layer_indices=tuple(sorted(set(cached_layer_indices))),
        )
        self.camera_head = CameraHead(dim_in=2 * embed_dim)
        self.dense_head = DenseHead(
            dim_in=2 * embed_dim,
            patch_size=patch_size,
            intermediate_layer_idx=list(cached_layer_indices),
        )
        # Linear fusion [x_0 || z_{k-1}] -> aggregator input.
        self.token_fusion = nn.Linear(2 * embed_dim, embed_dim)
        # Special tokens [first view, other views] x tokens: one camera token
        # and the register tokens.
        self.camera_token = nn.Parameter(torch.empty(1, 2, 1, embed_dim))
        self.register_token = nn.Parameter(
            torch.empty(1, 2, num_register_tokens, embed_dim)
        )

        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.patch_token_start = 1 + num_register_tokens
        self._accelerated_session = AcceleratedSession()
        self._init_weights()

    def _init_weights(self) -> None:
        """Initialize what a checkpoint would otherwise provide.

        The token fusion starts as the identity on ``x_0`` and the special
        tokens as small normals.
        """
        with torch.no_grad():
            self.token_fusion.weight.zero_()
            self.token_fusion.bias.zero_()
            self.token_fusion.weight[:, : self.embed_dim].copy_(
                torch.eye(self.embed_dim, dtype=self.token_fusion.weight.dtype)
            )
        nn.init.normal_(self.camera_token, std=1e-3)
        nn.init.normal_(self.register_token, std=1e-3)

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        *,
        model_config: Mapping[str, Any] | None = None,
        device: str | torch.device = "cpu",
    ) -> "LoopMap":
        """Load a LoopMap checkpoint (eval mode on ``device``).

        A checkpoint is a single ``.safetensors`` file holding the model's state
        dict and nothing else; it loads strictly into the default architecture.
        ``model_config`` (``LoopMap`` arguments) is only needed for a
        non-default architecture, e.g. small test models.
        """
        checkpoint_path = Path(checkpoint_path).expanduser()
        try:
            state_dict = load_file(str(checkpoint_path), device="cpu")
        except SafetensorError as error:  # e.g. a .pt / .pth checkpoint
            raise ValueError(
                f"{checkpoint_path} is not a LoopMap checkpoint: "
                "expected a .safetensors state dict."
            ) from error
        # Drop unused untrained confidence head weights if present in older
        # checkpoints.
        state_dict = {
            key: value
            for key, value in state_dict.items()
            if not key.startswith("dense_head.proj_conf.")
        }
        try:
            model = cls(**dict(model_config or {}))
        except TypeError as error:
            raise ValueError(
                f"invalid LoopMap model_config: {error}"
            ) from error
        model.load_state_dict(state_dict, strict=True)
        return model.to(device).eval()

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: str | Path = DEFAULT_HUB_REPO_ID,
        *,
        filename: str = DEFAULT_CHECKPOINT_FILENAME,
        revision: str | None = None,
        cache_dir: str | Path | None = None,
        token: str | bool | None = None,
        local_files_only: bool = False,
        model_config: Mapping[str, Any] | None = None,
        device: str | torch.device = "cpu",
    ) -> "LoopMap":
        """Load a LoopMap checkpoint from Hugging Face Hub or a local path."""
        checkpoint_path, resolved_config = resolve_pretrained_checkpoint(
            pretrained_model_name_or_path,
            filename=filename,
            revision=revision,
            cache_dir=cache_dir,
            token=token,
            local_files_only=local_files_only,
        )
        merged_config: dict[str, Any] = {}
        if resolved_config is not None:
            merged_config.update(resolved_config)
        if model_config is not None:
            merged_config.update(model_config)
        return cls.from_checkpoint(
            checkpoint_path,
            model_config=merged_config or None,
            device=device,
        )

    def forward(
        self,
        images: torch.Tensor,
        stopping: AdaptiveStoppingConfig | None = None,
        decode_steps: Sequence[int] = (),
    ) -> LoopMapOutput:
        """Run the refinement loop on ``images`` ``(B, F, 3, H, W)`` until each
        sample's stopping rule fires.

        Every pass refines the latent state without decoding
        (``refine_latent_once``); the stopping rule (`AdaptiveStopping`)
        compares consecutive latent states, and a sample stops at the first pass
        whose signal stays below ``stopping.cutoff`` for ``stopping.patience``
        transitions, else at ``stopping.max_steps`` (default rule:
        ``AdaptiveStoppingConfig()``). Only the passes that are needed are
        decoded (``decode_refinement``): each sample's stop pass and every pass
        in ``decode_steps``. The loop exits once every sample has stopped and
        every requested pass is decoded. ``cutoff=0`` never fires (the signal is
        non-negative): exactly ``max_steps`` passes.

        One device-to-host synchronization per pass reads the rule's decision
        (intended: it decides whether to decode and when to exit).
        """
        if images.ndim == 4:
            images = images.unsqueeze(0)
        if (
            images.ndim != 5
            or images.shape[2] != 3
            or min(images.shape) == 0
            or not images.is_floating_point()
        ):
            raise ValueError(
                "images must be a nonempty float tensor "
                "of shape (B, F, 3, H, W)."
            )
        stopping = stopping or AdaptiveStoppingConfig()
        max_steps = stopping.max_steps
        decode = validated_decode_steps(decode_steps, max_steps)
        decode_set = set(decode)

        replay_inputs = self.initialize_latent_state(images)
        latent_state = None
        adaptive_stopping = AdaptiveStopping(
            stopping, images.shape[0], images.device
        )
        decoded: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        drop_undecoded = (
            self.accelerated_inference is not None
            or self.memory_efficient_inference is not None
        )

        step = 0
        for step in range(1, max_steps + 1):
            can_be_endpoint = adaptive_stopping.can_be_endpoint(step, max_steps)
            retained: RetainedOutputs = (
                "dense"
                if (not drop_undecoded or can_be_endpoint or step in decode_set)
                else "none"
            )
            outputs, patch_token_start, latent_state = self.refine_latent_once(
                images,
                replay_inputs,
                latent_state,
                retained_outputs=retained,
            )

            is_endpoint = adaptive_stopping.update(
                latent_state,
                patch_token_start,
                step,
                sequence_parallel=self.sequence_parallel_inference,
                accelerated=self.accelerated_inference is not None,
            )

            if is_endpoint or step in decode:
                endpoint = self.decode_refinement(
                    images, outputs, patch_token_start
                )
                if step in decode:
                    decoded[step] = endpoint
                if is_endpoint:
                    adaptive_stopping.select(endpoint)
            # The next pass does not read this pass's dense layers
            # (memory-efficient inference may keep them on the host).
            del outputs
            if adaptive_stopping.all_stopped and (
                not decode or step >= decode[-1]
            ):
                break

        selected = adaptive_stopping.endpoint
        assert selected is not None
        return LoopMapOutput(
            pose_enc=selected[0],
            depth=selected[1],
            stop_steps=adaptive_stopping.stop_steps.tolist(),
            stopped=adaptive_stopping.stopped.tolist(),
            signals=adaptive_stopping.signal_history(),
            decoded=decoded,
            executed_steps=step,
        )

    def special_tokens(
        self,
        batch_size: int,
        num_frames: int,
        *,
        has_first_view: bool = True,
    ) -> torch.Tensor:
        """The camera token then the register tokens of every view,
        ``(B * F, 1 + R, C)``: the first view of each sequence takes the first
        variant of each token, the other views the second."""
        tokens = []
        for token in (self.camera_token, self.register_token):
            if has_first_view:
                first_view = token[:, 0:1].expand(
                    batch_size, 1, *token.shape[2:]
                )
                other_views = token[:, 1:].expand(
                    batch_size, num_frames - 1, *token.shape[2:]
                )
                combined = torch.cat([first_view, other_views], dim=1)
            else:
                combined = token[:, 1:].expand(
                    batch_size, num_frames, *token.shape[2:]
                )
            tokens.append(
                combined.reshape(batch_size * num_frames, *token.shape[2:])
            )
        return torch.cat(tokens, dim=1)

    def _require_sequence_parallel_support(self, num_frames: int) -> None:
        sp = self.sequence_parallel_inference
        if sp is None:
            return
        if self.memory_efficient_inference is None:
            raise ValueError(
                "sequence_parallel_inference requires "
                "memory_efficient_inference."
            )
        if num_frames != sp.local_view_count:
            raise ValueError(
                f"expected {sp.local_view_count} local views for rank "
                f"{sp.rank}, got {num_frames}."
            )

    def initialize_latent_state(
        self, images: torch.Tensor
    ) -> LatentReplayInputs:
        """Encode the images once into ``x_0`` (camera, register and patch
        tokens per view)."""
        batch_size, num_frames = images.shape[:2]
        self._require_sequence_parallel_support(num_frames)
        sp = self.sequence_parallel_inference
        special_tokens = self.special_tokens(
            batch_size,
            num_frames,
            has_first_view=sp is None or sp.view_offset == 0,
        )
        if self.accelerated_inference is not None:
            if self.training or self.image_encoder.training:
                raise RuntimeError(
                    "Accelerated LoopMap inference requires eval mode."
                )
            self._accelerated_session.reset()
            original_tokens = encode_images_accelerated(
                self.image_encoder,
                images,
                special_tokens.unflatten(0, (batch_size, num_frames)),
                self.patch_size,
                self.memory_efficient_inference,
                self.accelerated_inference,
                images.device,
                sequence_parallel=sp,
            )
        elif self.memory_efficient_inference is not None:
            if self.training or self.image_encoder.training:
                raise RuntimeError(
                    "Memory-efficient LoopMap inference requires eval mode."
                )
            original_tokens = encode_images_memory_efficient(
                self.image_encoder,
                images,
                special_tokens.unflatten(0, (batch_size, num_frames)),
                self.patch_size,
                self.memory_efficient_inference,
                sequence_parallel=sp,
            )
        else:
            original_tokens = torch.cat(
                [special_tokens, self.image_encoder(images)], dim=1
            ).unflatten(0, (batch_size, num_frames))
        return LatentReplayInputs(original_tokens=original_tokens)

    def refine_latent_once(
        self,
        images: torch.Tensor,
        replay_inputs: LatentReplayInputs,
        latent_state: torch.Tensor | None,
        retained_outputs: RetainedOutputs = "dense",
    ) -> tuple[list[torch.Tensor | None], int, torch.Tensor]:
        """Run one recurrent aggregator step without decoding geometry.

        `retained_outputs` names the cached layers the caller decodes
        (`RetainedOutputs`); only memory-efficient or accelerated inference
        drops the others, the plain path returns every cached layer.
        """
        batch_size, num_frames = images.shape[:2]
        self._require_sequence_parallel_support(num_frames)
        original_tokens = replay_inputs.original_tokens
        if original_tokens.shape[:2] != (batch_size, num_frames):
            raise ValueError(
                "raw token batch and frame dimensions must match images."
            )
        if original_tokens.shape[-1] != self.embed_dim:
            raise ValueError(
                "raw token feature dimension must match embed_dim."
            )
        patch_grid_hw = (
            images.shape[-2] // self.patch_size,
            images.shape[-1] // self.patch_size,
        )
        if self.accelerated_inference is not None:
            outputs, next_latent_state = refine_latent_accelerated(
                self.aggregator,
                self.token_fusion,
                original_tokens,
                latent_state,
                patch_grid_hw,
                self.memory_efficient_inference,
                self.accelerated_inference,
                retained_outputs,
                images.device,
                self._accelerated_session,
                sequence_parallel=self.sequence_parallel_inference,
            )
            return outputs, self.patch_token_start, next_latent_state
        if self.memory_efficient_inference is not None:
            outputs, next_latent_state = refine_latent_memory_efficient(
                self.aggregator,
                self._fuse_tokens,
                original_tokens,
                latent_state,
                patch_grid_hw,
                self.memory_efficient_inference,
                retained_outputs,
                images.device,
                sequence_parallel=self.sequence_parallel_inference,
            )
            return outputs, self.patch_token_start, next_latent_state

        aggregator_input = original_tokens
        if latent_state is not None:
            if latent_state.shape != original_tokens.shape:
                raise ValueError(
                    "latent state shape must match raw input tokens."
                )
            with torch.autocast(device_type=images.device.type, enabled=False):
                aggregator_input = self._fuse_tokens(
                    original_tokens.float(), latent_state.float()
                )

        autocast_dtype = device_compute_dtype(images.device)
        with torch.autocast(
            device_type=images.device.type,
            dtype=autocast_dtype or torch.bfloat16,
            enabled=autocast_dtype is not None,
            cache_enabled=False,
        ):
            outputs = self.aggregator(aggregator_input, patch_grid_hw)

        final_features = outputs[-1]
        if final_features is None:
            raise ValueError(
                "LoopMap requires final-layer aggregator features."
            )
        next_latent_state = final_features[..., self.embed_dim :]
        return outputs, self.patch_token_start, next_latent_state

    def decode_refinement(
        self,
        images: torch.Tensor,
        outputs: list[torch.Tensor | None],
        patch_token_start: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Decode camera pose encodings ``(B, F, 9)`` and depth
        ``(B, F, H, W)`` from one pass."""
        sp = self.sequence_parallel_inference
        with torch.autocast(device_type=images.device.type, enabled=False):
            if sp is not None:
                final_tokens = outputs[-1]
                if final_tokens is None:
                    raise ValueError(
                        "Aggregator did not cache the final layer, which "
                        "CameraHead needs."
                    )
                local_special = (
                    final_tokens[:, :, :patch_token_start]
                    .to(images.device)
                    .contiguous()
                )
                all_special = sp.gather_views(local_special)
                pose_endpoint = self.camera_head(
                    [all_special], patch_token_start=patch_token_start
                )
            else:
                pose_endpoint = self.camera_head(
                    outputs, patch_token_start=patch_token_start
                )
            depth_endpoint = self.dense_head(
                outputs,
                images=images,
                patch_token_start=patch_token_start,
            )
        # The dense head decodes at the input size (H and W are multiples of the
        # patch size).
        depth_endpoint = depth_endpoint.squeeze(-1)
        assert depth_endpoint.shape[-2:] == images.shape[-2:]
        if sp is not None:
            depth_endpoint = sp.gather_views(
                depth_endpoint.to(images.device).contiguous()
            )
        return pose_endpoint, depth_endpoint

    def _fuse_tokens(
        self, original_tokens: torch.Tensor, latent_state: torch.Tensor
    ) -> torch.Tensor:
        """Project the concatenated [x_0 || latent] tokens back to the
        aggregator input."""
        return self.token_fusion(
            torch.cat([original_tokens, latent_state], dim=-1)
        )

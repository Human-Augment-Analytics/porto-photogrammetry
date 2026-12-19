# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""High-level LoopMap inference: images in, cameras, depth and world points out.

Example::

    from loopmap import LoopMapper, load_images

    model = LoopMapper.from_checkpoint("loopmap.safetensors")
    images = load_images(sorted(Path("frames").glob("*.jpg")))
    # Adaptive stopping (latent-token RMSE rule): the primary result is K_stop.
    result = model.loop(images).primary
    # Also decode passes 1, 4 and 8 of the same loop:
    looped = model.loop(images, max_steps=32, decode_steps=[1, 4, 8])
    # A fixed budget of 8 passes:
    fixed = model.loop(images, max_steps=8, adaptive_stopping=False)
    result = fixed.primary

Conventions: images are ``(V, 3, H, W)`` RGB in [0, 1]; poses are
camera-to-world in OpenCV axes (+X right, +Y down, +Z forward), relative to the
first view and up to an unknown global scale; depth is z-depth in the same
scale.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from torch import Tensor

from loopmap.models import LoopMap
from loopmap.models._device import is_accelerator_device
from loopmap.models.accelerated import (
    AcceleratedInference,
    AccelerateOptions,
    resolve_accelerated,
)
from loopmap.models.accelerated.schedule import (
    AcceleratedSession,
    default_memory_for_accelerated,
)
from loopmap.models.adaptive_stopping import (
    AdaptiveStopping,
    AdaptiveStoppingConfig,
    positive_int,
    validated_decode_steps,
)
from loopmap.models.loopmap import (
    DEFAULT_CHECKPOINT_FILENAME,
    DEFAULT_HUB_REPO_ID,
    LatentReplayInputs,
    LoopMapOutput,
)
from loopmap.models.memory_efficient_inference import (
    MemoryEfficientInference,
    MemoryOptions,
    RetainedOutputs,
    resolve_memory_efficient,
)
from loopmap.models.sequence_parallel_inference import (
    SequenceParallelInference,
)
from loopmap.models.weight_quantization import (
    ensure_w8a16_trunk_weights,
    has_w8a16_weights,
)
from loopmap.utils.camera import pixel_rays

StoppingOptions = AdaptiveStoppingConfig | Mapping[str, Any] | Literal[False]
ResizePolicy = Literal["strict", "stretch"]


def inference_size_hw(
    height: int, width: int, *, long_side: int = 512, patch_size: int = 16
) -> tuple[int, int]:
    """Choose a patch-aligned size, preserving aspect ratio up to rounding."""
    height = positive_int(height, "height")
    width = positive_int(width, "width")
    patch_size = positive_int(patch_size, "patch_size")
    long_side = positive_int(long_side, "long_side")
    if long_side % patch_size:
        raise ValueError("long_side must be a multiple of patch_size.")
    scale = long_side / max(height, width)
    # Round half up (Python's round() rounds half to even).
    return tuple(
        max(
            patch_size, math.floor(size * scale / patch_size + 0.5) * patch_size
        )
        for size in (height, width)
    )


@dataclass(frozen=True)
class ImageTransform:
    """Mapping from the EXIF-oriented source to the inference pixel grid."""

    path: Path
    source_hw: tuple[int, int]
    inference_hw: tuple[int, int]
    exif_orientation: int

    @property
    def source_to_inference(self) -> np.ndarray:
        """Homogeneous pixel-center transform, including resize offsets."""
        sy, sx = (
            out / src
            for out, src in zip(self.inference_hw, self.source_hw, strict=True)
        )
        return np.array(
            [[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1]]
        )


@dataclass(frozen=True)
class ImageSequence:
    images: Tensor
    transforms: tuple[ImageTransform, ...]


def load_image_sequence(
    paths: Sequence[str | Path],
    *,
    long_side: int = 512,
    patch_size: int = 16,
    resize_policy: ResizePolicy = "strict",
) -> ImageSequence:
    """Load EXIF-oriented RGB images and preserve their resize transforms.

    All frames use the first frame's inference grid. By default oriented
    source aspect ratios must match to within 1%; use ``"stretch"`` to
    explicitly allow different ratios. Frame order follows ``paths``.
    """
    from PIL import Image, ImageOps

    if not paths:
        raise ValueError("no images given")
    if resize_policy not in ("strict", "stretch"):
        raise ValueError("resize_policy must be 'strict' or 'stretch'.")
    transforms = []
    frames = []
    size_hw = None
    for path in map(Path, paths):
        with Image.open(path) as source:
            exif_orientation = source.getexif().get(274, 1)
            image = ImageOps.exif_transpose(source).convert("RGB")
            if size_hw is None:
                ratio = image.width / image.height
                size_hw = inference_size_hw(
                    image.height,
                    image.width,
                    long_side=long_side,
                    patch_size=patch_size,
                )
            elif resize_policy == "strict" and not math.isclose(
                ratio, image.width / image.height, rel_tol=0.01
            ):
                raise ValueError(
                    f"{path} differs in aspect ratio from the first image; "
                    "prepare a common crop or set resize_policy='stretch'."
                )
            transforms.append(
                ImageTransform(
                    path, (image.height, image.width), size_hw, exif_orientation
                )
            )
            image = image.resize(
                (size_hw[1], size_hw[0]), Image.Resampling.BICUBIC
            )
            frames.append(np.asarray(image, dtype=np.float32) / 255.0)
    images = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).contiguous()
    return ImageSequence(images, tuple(transforms))


def load_images(
    paths: Sequence[str | Path],
    *,
    long_side: int = 512,
    patch_size: int = 16,
    resize_policy: ResizePolicy = "strict",
) -> Tensor:
    """Load ``(V, 3, H, W)`` float RGB in [0, 1].

    See :func:`load_image_sequence` for the sizing policy and metadata.
    """
    return load_image_sequence(
        paths,
        long_side=long_side,
        patch_size=patch_size,
        resize_policy=resize_policy,
    ).images


@dataclass
class Reconstruction:
    camera_to_world: Tensor  # (V, 4, 4) OpenCV axes
    intrinsics: Tensor  # (V, 3, 3) at the input resolution
    depth: Tensor  # (V, H, W) z-depth
    points: Tensor  # (V, H, W, 3) world points
    refinement_steps: int  # the endpoint's refinement pass

    def to_numpy(self) -> dict[str, Any]:
        return {
            key: (value.cpu().numpy() if isinstance(value, Tensor) else value)
            for key, value in self.__dict__.items()
        }


def decode_cameras_and_points(
    pose_encoding: Tensor, depth: Tensor, *, relative_to_first_view: bool = True
) -> tuple[Tensor, Tensor, Tensor]:
    """``(B, V, 9)`` pose encodings and ``(B, V, H, W)`` depth to
    camera-to-world, intrinsics and world points (IEEE FP32).

    The model predicts cameras in its own world frame;
    ``relative_to_first_view`` re-expresses poses and points in the first view's
    camera frame (``c2w_0^-1 @ c2w_i``), so the first pose is the identity.
    """
    from loopmap.utils.camera import closed_form_inverse_se3, encoding_to_camera

    height, width = depth.shape[-2:]
    with torch.autocast(device_type=depth.device.type, enabled=False):
        depth = depth.float()
        minimum, maximum = torch.aminmax(depth)
        if not bool(torch.isfinite(maximum) & (minimum > 0)):
            raise ValueError(
                "Predicted depth has nonfinite or nonpositive values."
            )
        extrinsics, intrinsics = encoding_to_camera(
            pose_encoding.float(), (height, width)
        )
        batch, views = extrinsics.shape[:2]
        camera_to_world = torch.eye(
            4, device=depth.device, dtype=torch.float32
        ).repeat(batch, views, 1, 1)
        camera_to_world[..., :3, :] = closed_form_inverse_se3(
            extrinsics.reshape(-1, 3, 4)
        ).reshape(batch, views, 4, 4)[..., :3, :]
        if relative_to_first_view:
            inv_first = closed_form_inverse_se3(
                camera_to_world[:, 0, :3, :]
            ).unsqueeze(1)
            camera_to_world = inv_first @ camera_to_world
        camera_points = pixel_rays(
            intrinsics, height, width
        ) * depth.float().unsqueeze(-1)
        world_points = (
            torch.einsum(
                "bvij,bvhwj->bvhwi", camera_to_world[..., :3, :3], camera_points
            )
            + camera_to_world[..., None, None, :3, 3]
        )
    return camera_to_world, intrinsics, world_points


@dataclass
class LoopState:
    """Everything the refinement loop needs to continue, kept by
    ``LoopMapper.loop(..., return_state=True)``.

    ``images`` is the ``(1, V, 3, H, W)`` input on the model's device;
    ``replay_inputs`` is the image encoding
    (``LoopMap.initialize_latent_state``), computed once; ``latent_state`` is
    the latent state after ``steps_done`` passes; ``stopping`` is the stopping
    rule's state (``AdaptiveStopping``: passes below the cutoff, whether and
    where it fired, its signals and the previous latent state). A loop resumed
    from it is identical to an uninterrupted one. Memory: the image encoding and
    the latent state each take frames x tokens x 1024 values (about 2.8 MB per
    336x512 frame in float32).
    """

    images: Tensor
    replay_inputs: LatentReplayInputs
    latent_state: Tensor | None
    stopping: AdaptiveStopping
    steps_done: int
    _owner: object = field(repr=False, compare=False)
    _settings: tuple[object, ...] = field(repr=False, compare=False)
    _accelerated_session: AcceleratedSession = field(
        default_factory=AcceleratedSession, repr=False, compare=False
    )
    _resolved_accelerated: AcceleratedInference | None = field(
        default=None, repr=False, compare=False
    )
    _resolved_memory_efficient: MemoryEfficientInference | None = field(
        default=None, repr=False, compare=False
    )


@dataclass
class LoopResult:
    """One refinement loop: the decoded endpoints by pass ``K`` and the adaptive
    stop step.

    ``stop_step`` is ``K_stop``, the first pass at which the stopping rule fired
    (``max_steps`` when it never fired within the loop); ``stopped`` says
    whether it fired. ``reconstructions`` holds the passes decoded by this
    call. On a fresh call it includes ``K_stop``; after an earlier stop,
    a continuation reports the historical ``stop_step`` without decoding that
    pass again. ``signals`` records the evaluated transitions (pass 2 on).
    """

    reconstructions: dict[int, Reconstruction]
    stop_step: int
    stopped: bool
    executed_steps: int
    signals: list[float]
    state: LoopState | None = None

    @property
    def primary(self) -> Reconstruction | None:
        """The stop result, or ``None`` if a previous call decoded it."""
        return self.stop_result

    @property
    def stop_result(self) -> Reconstruction | None:
        """The stop endpoint decoded by this call, if available."""
        return self.reconstructions.get(self.stop_step)

    @property
    def latest(self) -> Reconstruction:
        """The last decoded pass of this call."""
        return self.reconstructions[max(self.reconstructions)]


def _stopping_config(
    options: StoppingOptions | None, max_steps: int | None
) -> AdaptiveStoppingConfig:
    if isinstance(options, AdaptiveStoppingConfig):
        config = options
    elif options is False:
        config = AdaptiveStoppingConfig(cutoff=0)
    elif options is None:
        config = AdaptiveStoppingConfig()
    else:
        config = AdaptiveStoppingConfig.from_mapping(options)
    return config if max_steps is None else replace(config, max_steps=max_steps)


def _validate_images(images: Tensor | None) -> Tensor:
    if (
        images is None
        or images.ndim != 4
        or images.shape[1] != 3
        or min(images.shape) == 0
        or not images.is_floating_point()
    ):
        raise ValueError(
            "images must be a nonempty float tensor of shape (V, 3, H, W)."
        )
    return images


class LoopMapper:
    """A loaded LoopMap model: inference (under ``torch.inference_mode``) on
    one sequence of images at a time.

    By default ``accelerate="auto"`` and ``memory_efficient="auto"`` enable
    accelerated inference (fused Triton kernels + hybrid dense/sparse global
    attention) and chunked memory with host offload above 1M patches per GPU on
    CUDA when Triton is available (both single-GPU and multi-GPU
    ``sequence_parallel=True``), falling back cleanly to standard PyTorch on
    CPU.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        device: str | torch.device = "cuda",
        *,
        accelerate: AccelerateOptions = "auto",
        memory_efficient: MemoryOptions = "auto",
    ) -> None:
        self.device = torch.device(device)
        self.model = model.eval().requires_grad_(False)
        self._accelerate_option: AccelerateOptions = accelerate
        self._memory_option: MemoryOptions = memory_efficient
        resolved_acc, resolved_mem = self._resolve_schedules(
            accelerate=accelerate,
            memory_efficient=memory_efficient,
            sequence_parallel=False,
        )
        if (
            resolved_mem is not None
            and resolved_mem.quantize_weights
            and is_accelerator_device(self.device)
        ):
            ensure_w8a16_trunk_weights(self.model, target_device=self.device)
        self.model = self.model.to(self.device)
        actual_w8 = has_w8a16_weights(self.model)
        if (
            resolved_mem is not None
            and resolved_mem.quantize_weights != actual_w8
        ):
            resolved_mem = replace(resolved_mem, quantize_weights=actual_w8)
        self.model.accelerated_inference = resolved_acc
        self.model.memory_efficient_inference = resolved_mem
        self._state_owner = object()

    @property
    def accelerated_inference(self) -> AcceleratedInference | None:
        return getattr(self.model, "accelerated_inference", None)

    @property
    def memory_efficient_inference(self) -> MemoryEfficientInference | None:
        return getattr(self.model, "memory_efficient_inference", None)

    def _resolve_schedules(
        self,
        *,
        accelerate: AccelerateOptions,
        memory_efficient: MemoryOptions,
        sequence_parallel: bool,
    ) -> tuple[AcceleratedInference | None, MemoryEfficientInference | None]:
        resolved_acc = resolve_accelerated(
            accelerate,
            model=self.model,
            device=self.device,
            sequence_parallel=sequence_parallel,
        )
        resolved_mem = resolve_memory_efficient(
            memory_efficient,
            device=self.device,
            accelerated=resolved_acc,
            sequence_parallel=sequence_parallel,
        )
        return resolved_acc, resolved_mem

    def _state_settings(self) -> tuple[object, ...]:
        precision = (
            (
                torch.backends.cuda.matmul.allow_tf32,
                torch.backends.cudnn.allow_tf32,
            )
            if self.device.type == "cuda"
            else ()
        )
        return (
            id(self.model),
            self.device,
            self.model.training,
            has_w8a16_weights(self.model),
            getattr(self.model, "memory_efficient_inference", None),
            getattr(self.model, "accelerated_inference", None),
            precision,
        )

    def continue_loop(
        self,
        state: LoopState,
        *,
        additional_steps: int,
        decode_steps: Sequence[int] | None = None,
    ) -> LoopResult:
        """Advance a state in place; decode steps use absolute pass indices."""
        return self.loop(
            resume=state,
            max_steps=state.steps_done
            + positive_int(additional_steps, "additional_steps"),
            decode_steps=decode_steps,
        )

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint: str | Path,
        *,
        device: str | torch.device = "cuda",
        accelerate: AccelerateOptions = "auto",
        memory_efficient: MemoryOptions = "auto",
        model_config: Mapping[str, Any] | None = None,
    ) -> LoopMapper:
        if isinstance(device, str) and device.strip().lower() == "mlx":
            try:
                from loopmap.mlx import MLXLoopMapper
            except ImportError as error:
                raise ImportError(
                    "device='mlx' requires Apple Silicon MLX "
                    "(`python -m pip install 'loopmap[mlx]'`)."
                ) from error
            return MLXLoopMapper.from_checkpoint(  # type: ignore[return-value]
                checkpoint,
                accelerate=accelerate,
                memory_efficient=memory_efficient,
                model_config=model_config,
            )
        return cls(
            LoopMap.from_checkpoint(checkpoint, model_config=model_config),
            device,
            accelerate=accelerate,
            memory_efficient=memory_efficient,
        )

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: str | Path = DEFAULT_HUB_REPO_ID,
        *,
        device: str | torch.device = "cuda",
        accelerate: AccelerateOptions = "auto",
        memory_efficient: MemoryOptions = "auto",
        filename: str = DEFAULT_CHECKPOINT_FILENAME,
        revision: str | None = None,
        cache_dir: str | Path | None = None,
        token: str | bool | None = None,
        local_files_only: bool = False,
        model_config: Mapping[str, Any] | None = None,
    ) -> LoopMapper:
        """Load a LoopMapper from Hugging Face Hub or a local path."""
        if isinstance(device, str) and device.strip().lower() == "mlx":
            try:
                from loopmap.mlx import MLXLoopMapper
            except ImportError as error:
                raise ImportError(
                    "device='mlx' requires Apple Silicon MLX "
                    "(`python -m pip install 'loopmap[mlx]'`)."
                ) from error
            return MLXLoopMapper.from_pretrained(  # type: ignore[return-value]
                pretrained_model_name_or_path,
                accelerate=accelerate,
                memory_efficient=memory_efficient,
                filename=filename,
                revision=revision,
                cache_dir=cache_dir,
                token=token,
                local_files_only=local_files_only,
                model_config=model_config,
            )
        return cls(
            LoopMap.from_pretrained(
                pretrained_model_name_or_path,
                filename=filename,
                revision=revision,
                cache_dir=cache_dir,
                token=token,
                local_files_only=local_files_only,
                model_config=model_config,
            ),
            device,
            accelerate=accelerate,
            memory_efficient=memory_efficient,
        )

    @staticmethod
    def _build_loop_result(
        output: LoopMapOutput,
        _config: AdaptiveStoppingConfig,
        _decode: Sequence[int],
        state: LoopState | None = None,
    ) -> LoopResult:
        stop_step = output.stop_steps[0]
        endpoints = {
            **output.decoded,
            stop_step: (output.pose_enc, output.depth),
        }
        reconstructions: dict[int, Reconstruction] = {}
        for step, (pose, depth) in sorted(endpoints.items()):
            camera_to_world, intrinsics, points = decode_cameras_and_points(
                pose, depth
            )
            reconstructions[step] = Reconstruction(
                camera_to_world[0],
                intrinsics[0],
                depth[0].float(),
                points[0],
                step,
            )
        return LoopResult(
            reconstructions,
            stop_step,
            output.stopped[0],
            output.executed_steps,
            output.signals[:, 0].tolist(),
            state,
        )

    @torch.inference_mode()
    def loop(
        self,
        images: Tensor | None = None,
        *,
        max_steps: int | None = None,
        decode_steps: Sequence[int] | None = None,
        adaptive_stopping: StoppingOptions | None = None,
        accelerate: AccelerateOptions | None = None,
        memory_efficient: MemoryOptions | None = None,
        resume: LoopState | None = None,
        return_state: bool = False,
        sequence_parallel: bool = False,
    ) -> LoopResult:
        """Run the refinement loop for at most ``max_steps`` passes and decode
        the requested passes.

        ``K_stop``, the adaptive endpoint, is always decoded: it is the primary
        result (``LoopResult.primary``). ``decode_steps``: further passes ``K``
        to decode (each at most ``max_steps``); the loop then runs until every
        requested pass is decoded and the stopping rule has decided (or
        ``max_steps``). Without ``decode_steps`` the loop exits at ``K_stop``.

        ``adaptive_stopping`` configures the latent-token RMSE stopping rule
        (:class:`AdaptiveStoppingConfig`, a mapping, or ``False`` for a fixed
        budget of ``max_steps`` passes). Pass ``return_state=True`` to retain a
        :class:`LoopState` for :meth:`continue_loop` (or ``resume=...``),
        ``sequence_parallel=True`` inside a ``torchrun`` process group to shard
        views across ranks, or ``accelerate`` / ``memory_efficient`` to
        override this mapper's schedule for a single call.
        """
        previous_sp = self.model.sequence_parallel_inference
        previous_me = self.model.memory_efficient_inference
        previous_acc = getattr(self.model, "accelerated_inference", None)
        model_is_w8 = has_w8a16_weights(self.model)

        if sequence_parallel and (
            memory_efficient is False or memory_efficient == "off"
        ):
            raise ValueError(
                "sequence_parallel=True requires memory_efficient to be "
                "enabled."
            )
        explicit_qw: bool | None = None
        if isinstance(memory_efficient, MemoryEfficientInference):
            explicit_qw = memory_efficient.quantize_weights
        elif (
            isinstance(memory_efficient, Mapping)
            and "quantize_weights" in memory_efficient
        ):
            qw_val = memory_efficient["quantize_weights"]
            if not isinstance(qw_val, bool):
                raise ValueError(
                    "memory_efficient.quantize_weights must be a bool, "
                    f"got {qw_val!r}."
                )
            explicit_qw = qw_val

        if explicit_qw is False and model_is_w8:
            raise ValueError(
                "Trunk weights were quantized to INT8 (W8A16) when this "
                "LoopMapper was initialized; construct a new LoopMapper with "
                "memory_efficient={'quantize_weights': False} or "
                "memory_efficient='off' for unquantized FP32 weights."
            )
        if (
            isinstance(memory_efficient, Mapping)
            and explicit_qw is True
            and not model_is_w8
            and is_accelerator_device(self.device)
        ):
            raise ValueError(
                "Cannot quantize trunk weights to W8A16 in a per-call "
                "override; construct LoopMapper with memory_efficient='auto' "
                "to enable W8A16 at initialization."
            )

        try:
            if (
                resume is not None
                and accelerate is None
                and memory_efficient is None
                and not sequence_parallel
            ):
                active_acc = resume._resolved_accelerated
                active_mem = resume._resolved_memory_efficient
            elif accelerate is None and memory_efficient is None:
                active_acc = previous_acc
                active_mem = previous_me
                if sequence_parallel and active_mem is None:
                    if (
                        self._memory_option is False
                        or self._memory_option == "off"
                    ):
                        raise ValueError(
                            "sequence_parallel=True requires memory_efficient "
                            "to be enabled."
                        )
                    active_mem = (
                        default_memory_for_accelerated(active_acc, self.device)
                        if active_acc is not None
                        else MemoryEfficientInference.from_preset("on")
                    )
            else:
                eff_acc_opt = (
                    self._accelerate_option
                    if accelerate is None
                    else accelerate
                )
                eff_mem_opt = (
                    self._memory_option
                    if memory_efficient is None
                    else memory_efficient
                )
                active_acc, active_mem = self._resolve_schedules(
                    accelerate=eff_acc_opt,
                    memory_efficient=eff_mem_opt,
                    sequence_parallel=sequence_parallel,
                )

            if (
                active_mem is not None
                and active_mem.quantize_weights != model_is_w8
            ):
                active_mem = replace(active_mem, quantize_weights=model_is_w8)

            self.model.accelerated_inference = active_acc
            self.model.memory_efficient_inference = active_mem

            if resume is not None or return_state:
                if sequence_parallel:
                    raise ValueError(
                        "sequence_parallel=True on LoopMapper.loop does not "
                        "support return_state/resume; set "
                        "model.sequence_parallel_inference explicitly on local "
                        "shards instead."
                    )
                return self._resumable_loop(
                    images,
                    max_steps=max_steps,
                    decode_steps=decode_steps,
                    adaptive_stopping=adaptive_stopping,
                    resume=resume,
                )

            config = _stopping_config(adaptive_stopping, max_steps)
            validated = _validate_images(images)
            if sequence_parallel:
                import torch.distributed as dist

                if not dist.is_available() or not dist.is_initialized():
                    raise RuntimeError(
                        "sequence_parallel=True requires an initialized "
                        "torch.distributed process group (e.g. torchrun)."
                    )
                world_size = dist.get_world_size()
                if world_size > 1 and validated.shape[0] >= world_size:
                    sp = SequenceParallelInference.from_process_group(
                        validated.shape[0]
                    )
                    local_sched = (
                        self.model.accelerated_inference,
                        self.model.memory_efficient_inference,
                    )
                    gathered_sched: list[Any] = [None] * world_size
                    dist.all_gather_object(
                        gathered_sched, local_sched, group=sp.group
                    )
                    if any(s != gathered_sched[0] for s in gathered_sched):
                        raise RuntimeError(
                            "sequence_parallel=True requires all ranks to "
                            "agree on accelerated_inference and "
                            "memory_efficient_inference."
                        )
                    validated = validated[sp.local_slice]
                    if self.model.memory_efficient_inference is None:
                        self.model.memory_efficient_inference = (
                            default_memory_for_accelerated(
                                self.model.accelerated_inference, self.device
                            )
                            if self.model.accelerated_inference is not None
                            else MemoryEfficientInference()
                        )
                    self.model.sequence_parallel_inference = sp
            output = self.model(
                validated.to(self.device, non_blocking=True).unsqueeze(0),
                config,
                decode_steps or (),
            )
            return self._build_loop_result(output, config, decode_steps or ())
        finally:
            self.model.sequence_parallel_inference = previous_sp
            self.model.memory_efficient_inference = previous_me
            self.model.accelerated_inference = previous_acc

    def _resumable_loop(
        self,
        images: Tensor | None,
        *,
        max_steps: int | None,
        decode_steps: Sequence[int] | None,
        adaptive_stopping: StoppingOptions | None,
        resume: LoopState | None,
    ) -> LoopResult:
        """Retain the state of the same inference schedule for one sequence."""
        settings = self._state_settings()
        if resume is None:
            images = _validate_images(images)
            config = _stopping_config(adaptive_stopping, max_steps)
            first_step = 1
        else:
            if images is not None:
                raise ValueError("pass either images or resume, not both")
            if resume._owner is not self._state_owner:
                raise ValueError(
                    "resume state belongs to a different LoopMapper"
                )
            if resume._settings != settings:
                raise ValueError("a resumed loop keeps its inference settings")
            if max_steps is None:
                raise ValueError("max_steps is required when resuming a loop")
            max_steps = positive_int(max_steps, "max_steps")
            if max_steps <= resume.steps_done:
                raise ValueError(
                    f"max_steps ({max_steps}) must exceed the passes already "
                    f"run ({resume.steps_done})"
                )
            config = replace(resume.stopping.config, max_steps=max_steps)
            if (
                adaptive_stopping is not None
                and _stopping_config(adaptive_stopping, max_steps) != config
            ):
                raise ValueError("a resumed loop keeps its stopping rule")
            first_step = resume.steps_done + 1
        max_steps = config.max_steps
        decode = validated_decode_steps(
            decode_steps or (), max_steps, first_step=first_step
        )
        decode_set = set(decode)

        model_session = getattr(self.model, "_accelerated_session", None)
        if resume is None:
            batch = images.to(self.device, non_blocking=True).unsqueeze(0)
            state = LoopState(
                batch,
                self.model.initialize_latent_state(batch),
                None,
                AdaptiveStopping(config, 1, batch.device),
                0,
                self._state_owner,
                settings,
                AcceleratedSession(),
                getattr(self.model, "accelerated_inference", None),
                getattr(self.model, "memory_efficient_inference", None),
            )
        else:
            state = resume
            stopping = state.stopping
            stopping.config = config
            stopping.stop_steps = torch.where(
                stopping.stopped,
                stopping.stop_steps,
                torch.full_like(stopping.stop_steps, max_steps),
            )

        drop_undecoded = (
            getattr(self.model, "accelerated_inference", None) is not None
            or getattr(self.model, "memory_efficient_inference", None)
            is not None
        )
        reconstructions: dict[int, Reconstruction] = {}
        if model_session is not None:
            self.model._accelerated_session = state._accelerated_session
        try:
            for step in range(first_step, max_steps + 1):
                last_of_resumed = resume is not None and step == max_steps
                can_be_endpoint = state.stopping.can_be_endpoint(
                    step, max_steps
                )
                retained: RetainedOutputs = (
                    "dense"
                    if (
                        not drop_undecoded
                        or can_be_endpoint
                        or step in decode_set
                        or last_of_resumed
                    )
                    else "none"
                )
                outputs, patch_token_start, state.latent_state = (
                    self.model.refine_latent_once(
                        state.images,
                        state.replay_inputs,
                        state.latent_state,
                        retained_outputs=retained,
                    )
                )
                state.steps_done = step
                is_endpoint = state.stopping.update(
                    state.latent_state,
                    patch_token_start,
                    step,
                    sequence_parallel=self.model.sequence_parallel_inference,
                    accelerated=getattr(
                        self.model, "accelerated_inference", None
                    )
                    is not None,
                )
                if is_endpoint or step in decode_set or last_of_resumed:
                    pose, depth = self.model.decode_refinement(
                        state.images, outputs, patch_token_start
                    )
                    camera_to_world, intrinsics, points = (
                        decode_cameras_and_points(pose, depth)
                    )
                    reconstructions[step] = Reconstruction(
                        camera_to_world[0],
                        intrinsics[0],
                        depth[0].float(),
                        points[0],
                        step,
                    )
                del outputs
                if (
                    resume is None
                    and state.stopping.all_stopped
                    and (not decode or step >= decode[-1])
                ):
                    break
        finally:
            if model_session is not None:
                self.model._accelerated_session = model_session

        return LoopResult(
            reconstructions,
            int(state.stopping.stop_steps[0]),
            bool(state.stopping.stopped[0]),
            state.steps_done,
            state.stopping.signal_history()[:, 0].tolist(),
            state,
        )

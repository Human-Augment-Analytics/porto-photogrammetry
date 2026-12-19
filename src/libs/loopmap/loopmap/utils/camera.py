# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Camera helpers: pixel rays, the camera head's pose encoding, and
rigid-transform inversion."""

from __future__ import annotations

import math

import torch
from torch import Tensor


def pixel_rays(intrinsics: Tensor, height: int, width: int) -> Tensor:
    """``(..., H, W, 3)`` rays ``K^-1 [u, v, 1]`` for pinhole intrinsics.

    ``K`` is upper triangular with bottom row ``(0, 0, 1)`` and nonzero
    focal lengths; ``K[0, 1]`` is the skew. Pixel centers are at integers.
    """
    v, u = torch.meshgrid(
        torch.arange(height, device=intrinsics.device, dtype=intrinsics.dtype),
        torch.arange(width, device=intrinsics.device, dtype=intrinsics.dtype),
        indexing="ij",
    )
    fx, fy = (
        intrinsics[..., 0, 0, None, None],
        intrinsics[..., 1, 1, None, None],
    )
    cx, cy = (
        intrinsics[..., 0, 2, None, None],
        intrinsics[..., 1, 2, None, None],
    )
    y = (v - cy) / fy
    skew = intrinsics[..., 0, 1, None, None]
    x = (u - cx - skew * y) / fx
    return torch.stack([x, y, torch.ones_like(x)], dim=-1)


def quat_to_mat(quaternions: torch.Tensor) -> torch.Tensor:
    """Rotation matrices ``(..., 3, 3)`` of quaternions ``(..., 4)`` in (x, y,
    z, w) order (not necessarily normalized)."""
    i, j, k, r = torch.unbind(quaternions, -1)
    two_s = 2.0 / (quaternions * quaternions).sum(-1)
    matrix = torch.stack(
        (
            1 - two_s * (j * j + k * k),
            two_s * (i * j - k * r),
            two_s * (i * k + j * r),
            two_s * (i * j + k * r),
            1 - two_s * (i * i + k * k),
            two_s * (j * k - i * r),
            two_s * (i * k - j * r),
            two_s * (j * k + i * r),
            1 - two_s * (i * i + j * j),
        ),
        -1,
    )
    return matrix.reshape(quaternions.shape[:-1] + (3, 3))


def encoding_to_camera(
    pose_encoding: torch.Tensor,
    image_size_hw: tuple[int, int],
    build_intrinsics: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Decode the camera head's ``(B, V, 9)`` pose encoding into extrinsics and
    intrinsics.

    The encoding is translation (3), quaternion (4, x y z w) and vertical /
    horizontal field of view (2, radians) of the camera-from-world transform
    (OpenCV axes). Returns ``(B, V, 3, 4)`` camera-from-world extrinsics and,
    with ``build_intrinsics``, ``(B, V, 3, 3)`` zero-skew pinhole intrinsics at
    the legacy principal point ``(W/2, H/2)``. Both outputs use the encoding's
    dtype. Inputs must be finite, with nonzero quaternions and FoVs in (0, pi).
    """
    if pose_encoding.ndim != 3 or pose_encoding.shape[-1] != 9:
        raise ValueError(
            "expected a (B, V, 9) VGGT translation/XYZW/FoV encoding"
        )
    if not pose_encoding.is_floating_point():
        raise ValueError("pose encoding must be floating point")
    translation = pose_encoding[..., :3]
    quaternion = pose_encoding[..., 3:7]
    fov = pose_encoding[..., 7:9]
    norm_sq = quaternion.square().sum(dim=-1)
    valid = (
        torch.isfinite(pose_encoding).all()
        & (torch.isfinite(norm_sq) & (norm_sq > 0)).all()
        & ((fov > 0) & (fov < math.pi)).all()
    )
    if not valid:
        raise ValueError(
            "expected finite poses, nonzero quaternions, and FoV in (0, pi)"
        )
    fov_h, fov_w = fov.unbind(-1)
    extrinsics = torch.cat(
        [quat_to_mat(quaternion), translation[..., None]], dim=-1
    )

    intrinsics = None
    if build_intrinsics:
        height, width = image_size_hw
        if height <= 0 or width <= 0:
            raise ValueError("image size must be positive")
        fy = (height / 2.0) / torch.tan(fov_h / 2.0)
        fx = (width / 2.0) / torch.tan(fov_w / 2.0)
        intrinsics = pose_encoding.new_zeros((*pose_encoding.shape[:2], 3, 3))
        intrinsics[..., 0, 0] = fx
        intrinsics[..., 1, 1] = fy
        intrinsics[..., 0, 2] = width / 2
        intrinsics[..., 1, 2] = height / 2
        intrinsics[..., 2, 2] = 1.0
    return extrinsics, intrinsics


def closed_form_inverse_se3(se3, R=None, T=None):
    """Invert a batch ``(N, 3|4, 4)`` of rigid transforms (torch or numpy);
    returns ``(N, 4, 4)``."""
    import numpy as np

    is_numpy = isinstance(se3, np.ndarray)
    if se3.shape[-2:] != (4, 4) and se3.shape[-2:] != (3, 4):
        raise ValueError(
            f"se3 must have shape (N, 4, 4) or (N, 3, 4), got {se3.shape}"
        )
    if R is None:
        R = se3[:, :3, :3]
    if T is None:
        T = se3[:, :3, 3:]
    if is_numpy:
        R_t = np.transpose(R, (0, 2, 1))
        top_right = -np.matmul(R_t, T)
        inverted = np.tile(np.eye(4), (len(R), 1, 1))
    else:
        R_t = R.transpose(1, 2)
        top_right = -torch.bmm(R_t, T)
        inverted = torch.eye(4, device=R.device, dtype=R.dtype)[None].repeat(
            len(R), 1, 1
        )
    inverted[:, :3, :3] = R_t
    inverted[:, :3, 3:] = top_right
    return inverted

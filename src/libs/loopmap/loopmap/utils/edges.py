# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Edge masks for visualization, as in MapAnything's ``mask_edges``.

A pixel is an edge when it is both a depth edge and a normal edge, the rule of
MapAnything's ``postprocess_model_outputs_for_inference`` (``mask_edges=True``,
its default): ``depth_edge`` (3x3 depth range relative to the depth above
``depth_rtol``, 0.03) and ``normals_edge`` (normals from the four neighbour
cross products, largest normal angle in the 3x3 window, max-pooled over 3x3,
above ``normal_tol`` degrees, 5). Depth is the camera-frame z of the points.
"""

import numpy as np


def _max_pool_3x3(values: np.ndarray, pad: float) -> np.ndarray:
    """3x3 max over the last two axes, stride 1, ``pad`` outside the image."""
    padded = np.pad(
        values,
        [(0, 0)] * (values.ndim - 2) + [(1, 1), (1, 1)],
        constant_values=pad,
    )
    height, width = values.shape[-2:]
    return np.max(
        [
            padded[..., dy : dy + height, dx : dx + width]
            for dy in range(3)
            for dx in range(3)
        ],
        axis=0,
    )


def _points_to_normals(
    points: np.ndarray, mask: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Unit normals ``(H, W, 3)`` and their validity ``(H, W)`` from points
    ``(H, W, 3)``: the mean of the four normalized cross products of the
    up / left / down / right neighbour offsets whose two neighbours are
    valid."""
    height, width = mask.shape
    valid = np.zeros((height + 2, width + 2), dtype=bool)
    valid[1:-1, 1:-1] = mask
    pts = np.zeros((height + 2, width + 2, 3), dtype=points.dtype)
    pts[1:-1, 1:-1] = points
    center = pts[1:-1, 1:-1]
    up = pts[:-2, 1:-1] - center
    left = pts[1:-1, :-2] - center
    down = pts[2:, 1:-1] - center
    right = pts[1:-1, 2:] - center
    normals = np.stack(
        [
            np.cross(up, left),
            np.cross(left, down),
            np.cross(down, right),
            np.cross(right, up),
        ]
    )
    normals = normals / (
        np.linalg.norm(normals, axis=-1, keepdims=True) + 1e-12
    )
    pair_valid = (
        np.stack(
            [
                valid[:-2, 1:-1] & valid[1:-1, :-2],
                valid[1:-1, :-2] & valid[2:, 1:-1],
                valid[2:, 1:-1] & valid[1:-1, 2:],
                valid[1:-1, 2:] & valid[:-2, 1:-1],
            ]
        )
        & valid[None, 1:-1, 1:-1]
    )
    normal = (normals * pair_valid[..., None]).sum(axis=0)
    normal = normal / (np.linalg.norm(normal, axis=-1, keepdims=True) + 1e-12)
    normal_mask = pair_valid.any(axis=0)
    return np.where(normal_mask[..., None], normal, 0), normal_mask


def _normals_edge(
    normals: np.ndarray, mask: np.ndarray, tol: float
) -> np.ndarray:
    """``(H, W)`` bool: the largest angle between a unit normal and the valid
    normals of its (edge-padded) 3x3 window, max-pooled over 3x3, exceeds
    ``tol`` degrees."""
    height, width = mask.shape
    normals_pad = np.pad(normals, ((1, 1), (1, 1), (0, 0)), mode="edge")
    mask_pad = np.pad(mask, 1, mode="edge")
    angle = np.zeros((height, width), dtype=np.float32)
    for dy in range(3):
        for dx in range(3):
            other = normals_pad[dy : dy + height, dx : dx + width]
            valid = mask_pad[dy : dy + height, dx : dx + width]
            cosine = np.clip((normals * other).sum(axis=-1), -1.0, 1.0)
            angle = np.maximum(angle, np.where(valid, np.arccos(cosine), 0))
    return _max_pool_3x3(angle, -np.inf) > np.deg2rad(tol)


def _depth_edge(depth: np.ndarray, mask: np.ndarray, rtol: float) -> np.ndarray:
    """``(H, W)`` bool: the range of the valid depths in the 3x3 window,
    relative to the depth, exceeds ``rtol`` (False outside ``mask``)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        high = _max_pool_3x3(np.where(mask, depth, -np.inf), -np.inf)
        low = _max_pool_3x3(np.where(mask, -depth, -np.inf), -np.inf)
        return mask & ((high + low) / depth > rtol)


def non_edge_masks(
    points: np.ndarray,
    camera_to_world: np.ndarray,
    *,
    normal_tol: float = 5.0,
    depth_rtol: float = 0.03,
) -> np.ndarray:
    """``(V, H, W)`` bool, True where not an edge, for world points ``(V, H, W,
    3)`` and camera-to-world poses ``(V, 4, 4)``. Non-finite and
    non-positive-depth points are excluded from the neighbourhoods (and kept:
    other filters drop them)."""
    with np.errstate(invalid="ignore", over="ignore"):
        points = np.asarray(points, dtype=np.float32)
        camera_to_world = np.asarray(camera_to_world, dtype=np.float32)
    if points.ndim != 4 or points.shape[-1] != 3:
        raise ValueError("points must have shape (V, H, W, 3)")
    if camera_to_world.shape != (points.shape[0], 4, 4):
        raise ValueError("camera_to_world must have shape (V, 4, 4)")
    keep = np.ones(points.shape[:-1], dtype=bool)
    for view, (world, pose) in enumerate(
        zip(points, camera_to_world, strict=True)
    ):
        rotation, center = pose[:3, :3], pose[:3, 3]
        with np.errstate(invalid="ignore", over="ignore"):
            depth = (world - center) @ rotation[:, 2]
        mask = (
            np.isfinite(world).all(axis=-1) & np.isfinite(depth) & (depth > 0)
        )
        if not mask.any():
            continue
        normals, normal_mask = _points_to_normals(
            np.where(mask[..., None], world, 0), mask
        )
        edges = _normals_edge(normals, normal_mask, normal_tol) & _depth_edge(
            depth, mask, depth_rtol
        )
        keep[view] = ~edges
    return keep

"""Tests that separate the possible causes of a poor Surflo reconstruction.

Each function measures one link in the chain, so a failure can be placed:
  cameras      do Surflo's cameras agree with COLMAP's?            pose_errors, true_intrinsics
  export       do Surflo's points project onto its own inputs?     reprojection_stats
  geometry     are the points near the specimen in 3D?             surface_stats
  floaters     which points no mask supports (a clean-up filter)   mask_support, filter_by_masks
verdict() combines the numbers of several input arms into a judgement per hypothesis.

numpy + scipy only, no augenblick imports, so scripts can load it by file path in the Surflo env.
Cameras are dicts with w2c (4x4 or 3x4, OpenCV axes), fovx, fovy, width, height.
"""
import struct
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation
from scipy.spatial import cKDTree

GOOD_NEAR = 0.80      # fraction of points near the specimen for an arm to count as good ...
GOOD_DIST_PCT = 3.0   # ... with the median distance to the reference at most this, % of bbox diagonal
NEAR_GAIN = 0.20      # "clearly better": at least this much more of the cloud near the specimen ...
ROT_GAIN_DEG = 3.0    # ... or at least this much less rotation error, and no worse than half
BAD_ROT_DEG = 10.0    # median rotation error above this means the poses themselves are poor


def project(points: np.ndarray, cam: dict):
    """Pixel coordinates (u, v), depth z, and which points fall inside the image."""
    w2c = np.asarray(cam["w2c"], np.float64)
    x = np.asarray(points, np.float64) @ w2c[:3, :3].T + w2c[:3, 3]
    z = x[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        nu = x[:, 0] / z / np.tan(cam["fovx"] / 2)
        nv = x[:, 1] / z / np.tan(cam["fovy"] / 2)
    inside = (z > 0) & (np.abs(nu) < 1) & (np.abs(nv) < 1)
    # Pixel i covers [i, i + 1), so normalised -1..1 maps onto 0..width.
    u = np.clip(np.where(inside, (nu + 1) / 2 * cam["width"], 0), 0, cam["width"] - 1)
    v = np.clip(np.where(inside, (nv + 1) / 2 * cam["height"], 0), 0, cam["height"] - 1)
    return u.astype(int), v.astype(int), z, inside


def mask_support(points: np.ndarray, cams: list, masks: list):
    """Per point: the fraction of views seeing it in which it lands on the mask, and the view count."""
    on = np.zeros(len(points))
    seen = np.zeros(len(points))
    for cam, mask in zip(cams, masks):
        u, v, _, inside = project(points, cam)
        seen += inside
        on[inside] += mask[v[inside], u[inside]]
    return np.divide(on, seen, out=np.zeros_like(on), where=seen > 0), seen


def filter_by_masks(points, cams, masks, min_support: float = 0.9, min_seen: int = 3,
                    dilate: int = 2) -> np.ndarray:
    """Boolean keep-mask: points seen by enough views and on the specimen in nearly all of them.

    A visual-hull test using Surflo's own cameras. It removes floaters; it does not fix depth errors
    that stay inside the silhouettes, and it is a clean-up step, not a cure for a wrong camera.
    """
    if dilate:  # surface points on the silhouette rim must not be lost to a pixel of error
        masks = [binary_dilation(m, iterations=dilate) for m in masks]
    support, seen = mask_support(points, cams, masks)
    return (seen >= min_seen) & (support >= min_support)


def reprojection_stats(points, cams: list, masks: list) -> dict:
    """Are points in front of and on the specimen in their own input views? Includes the chance level."""
    front, inside_f, on, chance = [], [], [], []
    for cam, mask in zip(cams, masks):
        u, v, z, inside = project(points, cam)
        front.append((z > 0).mean())
        inside_f.append(inside.mean())
        on.append(mask[v[inside], u[inside]].mean() if inside.any() else 0.0)
        chance.append(mask.mean())
    return {"in_front": float(np.mean(front)), "in_frame": float(np.mean(inside_f)),
            "on_specimen": float(np.mean(on)), "chance": float(np.mean(chance))}


def pose_errors(surflo: dict, colmap: dict) -> dict:
    """Rotation disagreement between two camera sets, over all view pairs, needing no alignment.

    Args:
        surflo: name -> 3x3 (or larger) world-to-camera matrix in Surflo's frame.
        colmap: name -> the same in COLMAP's frame.

    Returns:
        Median and 90th percentile angle (degrees) between the two sets' relative rotations.
    """
    names = sorted(set(surflo) & set(colmap))
    if len(names) < 2:
        raise ValueError("need at least two cameras in common")
    rs = [np.asarray(surflo[n], float)[:3, :3] for n in names]
    rc = [np.asarray(colmap[n], float)[:3, :3] for n in names]
    angles = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            delta = (rs[i] @ rs[j].T) @ (rc[i] @ rc[j].T).T
            angles.append(np.degrees(np.arccos(np.clip((np.trace(delta) - 1) / 2, -1, 1))))
    return {"rot_error_median_deg": float(np.median(angles)),
            "rot_error_p90_deg": float(np.percentile(angles, 90)), "n_cameras": len(names)}


def surflo_preprocess_box(width: int, height: int, target: int = 518, patch: int = 14):
    """The (left, top, width, height) of the input that survives Surflo's `no_stretch` resize.

    Surflo scales the long side to `target`, then centre-crops each side to a multiple of the patch.
    """
    scale = target / max(width, height)
    nw, nh = round(width * scale), round(height * scale)
    cw = nw if nw % patch == 0 else int(width * scale / patch) * patch
    ch = nh if nh % patch == 0 else int(height * scale / patch) * patch
    left = (nw // 2 - cw // 2) / scale
    top = (nh // 2 - ch // 2) / scale
    return left, top, cw / scale, ch / scale


def true_intrinsics(fx: float, fy: float, cx: float, cy: float, box) -> dict:
    """What a crop does to a calibrated camera: the field of view and where the principal point lands.

    Args:
        fx, fy, cx, cy: Pinhole intrinsics of the uncropped image.
        box: (left, top, width, height) of the region kept.

    Returns:
        fovx/fovy in radians and pp_offset, the principal point's distance from the crop centre as a
        fraction of the crop's longer side (0 for a centred principal point).
    """
    left, top, w, h = box
    off = np.hypot(cx - (left + w / 2), cy - (top + h / 2)) / max(w, h)
    return {"fovx": float(2 * np.arctan(w / (2 * fx))), "fovy": float(2 * np.arctan(h / (2 * fy))),
            "pp_offset": float(off)}


def surface_stats(points: np.ndarray, reference: np.ndarray) -> dict:
    """How much of an aligned cloud is near the specimen, and how far it is from the reference.

    "Near" means within half the reference bounding-box diagonal of the reference's median point.
    """
    centre = np.median(reference, 0)
    diag = float(np.linalg.norm(reference.max(0) - reference.min(0)))
    near = np.linalg.norm(points - centre, axis=1) < diag / 2
    dist = cKDTree(reference).query(points)[0] / diag * 100
    return {"near_fraction": float(near.mean()), "median_dist_pct": float(np.median(dist)),
            "near_median_dist_pct": float(np.median(dist[near])) if near.any() else float("nan")}


def clean_mesh(vertices: np.ndarray, faces: np.ndarray, keep: np.ndarray):
    """Drop faces touching a rejected vertex, then drop unused vertices; returns (vertices, faces)."""
    faces = np.asarray(faces)[np.asarray(keep)[np.asarray(faces)].all(1)]
    used = np.unique(faces)
    remap = np.full(len(vertices), -1)
    remap[used] = np.arange(len(used))
    return np.asarray(vertices)[used], remap[faces]


def read_cameras_bin(path: Path) -> dict:
    """camera id -> (fx, fy, cx, cy) for COLMAP SIMPLE_PINHOLE (0) and PINHOLE (1) cameras."""
    out = {}
    with Path(path).open("rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        for _ in range(n):
            cam_id, model = struct.unpack("<ii", f.read(8))
            f.read(16)  # width, height
            if model == 0:
                fx, cx, cy = struct.unpack("<3d", f.read(24))
                fy = fx
            elif model == 1:
                fx, fy, cx, cy = struct.unpack("<4d", f.read(32))
            else:
                raise ValueError(f"camera model {model} not supported (need a pinhole model)")
            out[cam_id] = (fx, fy, cx, cy)
    return out


def is_good(m: dict) -> bool:
    return m["near_fraction"] >= GOOD_NEAR and m["near_median_dist_pct"] <= GOOD_DIST_PCT


def clearly_better(a: dict, b: dict) -> bool:
    """Whether arm a beats arm b by more than run-to-run noise plausibly would."""
    if a["near_fraction"] - b["near_fraction"] >= NEAR_GAIN:
        return True
    ra, rb = a["rot_error_median_deg"], b["rot_error_median_deg"]
    return rb - ra >= ROT_GAIN_DEG and ra <= rb / 2


def verdict(arms: dict, sample_ok: bool | None = None) -> list:
    """Judge each hypothesis from per-arm metrics.

    Args:
        arms: arm name ("bbox", "full", "raw", "center") -> metrics of ONE specimen.
        sample_ok: Whether the authors' own sample scene reconstructs well (judged by eye, since it
            has no reference); None if not looked at.

    Returns:
        (hypothesis, "supported" | "rejected" | "undetermined", reason) tuples.
    """
    out = []

    def add(name, state, why):
        out.append((name, state, why))

    if sample_ok is None:
        add("install is broken", "undetermined", "the authors' sample scene has not been judged")
    else:
        add("install is broken", "rejected" if sample_ok else "supported",
            f"the sample scene reconstructs {'well' if sample_ok else 'badly'}")

    def pair(name, better, worse, label):
        if better not in arms or worse not in arms:
            add(name, "undetermined", f"needs both the {better} and {worse} arms")
        else:
            a, b = arms[better], arms[worse]
            won = clearly_better(a, b)
            add(name, "supported" if won else "rejected",
                f"{label}: near {b['near_fraction']:.2f}->{a['near_fraction']:.2f}, rotation error "
                f"{b['rot_error_median_deg']:.1f}->{a['rot_error_median_deg']:.1f} deg")

    pair("per-image crop distorts the cameras", "full", "bbox", "removing the crop")
    pair("a centred crop fixes the crop problem", "center", "bbox", "centred instead of per-image crop")
    pair("grey composite hurts", "raw", "full", "raw photographs instead of the composite")
    pair("field of view is too narrow", "pad", "full", "padding to a wider view")

    if arms:
        rot = [m["rot_error_median_deg"] for m in arms.values()]
        add("camera estimates are poor on these images",
            "supported" if min(rot) > BAD_ROT_DEG else "rejected",
            f"median rotation error across arms {min(rot):.1f}-{max(rot):.1f} deg (limit {BAD_ROT_DEG:g})")
        if any(is_good(m) for m in arms.values()):
            add("domain gap (no input variant works)", "rejected", "at least one arm is good")
        elif sample_ok is None or "full" not in arms or "raw" not in arms:
            add("domain gap (no input variant works)", "undetermined",
                "needs a judged sample scene and the full and raw arms")
        else:
            add("domain gap (no input variant works)", "supported" if sample_ok else "undetermined",
                "every input arm is bad" + ("" if sample_ok else ", but the install is suspect too"))
    return out

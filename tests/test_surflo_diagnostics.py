"""Tests for the Surflo failure diagnosis, on a synthetic orbit capture with known faults injected."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from augenblick.eval import surflo_diagnostics as diag
from augenblick.reconstruction.surflo_staging import centred_size, crop_box

W, H, F = 320, 200, 400.0
RADIUS, DIST = 1.0, 6.0
OFFSET = np.array([0.35, 0.15, 0.0])  # specimen sits off the orbit axis, so crops are off-centre


def _look_at(centre, target):
    f = (target - centre) / np.linalg.norm(target - centre)
    right = np.cross(f, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    w2c = np.eye(4)
    w2c[:3, :3] = np.stack([right, np.cross(f, right), f])
    w2c[:3, 3] = -w2c[:3, :3] @ centre
    return w2c


def _sphere(n, seed=0):
    p = np.random.default_rng(seed).normal(size=(n, 3))
    return RADIUS * p / np.linalg.norm(p, axis=1, keepdims=True) + OFFSET


def _mask(w2c):
    """Exact silhouette of the sphere in a W x H pinhole image."""
    u, v = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    rays = np.stack([(u - W / 2) / F, (v - H / 2) / F, np.ones_like(u)], -1)
    rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
    c = w2c[:3, :3] @ OFFSET + w2c[:3, 3]
    along = rays @ c
    return (c @ c - along ** 2) <= RADIUS ** 2


def _orbit(n=8):
    return [_look_at(np.array([DIST * np.cos(a), DIST * np.sin(a), 1.5]), np.zeros(3))
            for a in np.linspace(0, 2 * np.pi, n, endpoint=False)]


def _cams(poses):
    return [{"w2c": p, "fovx": 2 * np.arctan(W / 2 / F), "fovy": 2 * np.arctan(H / 2 / F),
             "width": W, "height": H} for p in poses]


def _rot_z(deg):
    a = np.radians(deg)
    m = np.eye(4)
    m[:2, :2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
    return m


def test_correct_cameras_project_the_surface_onto_the_specimen():
    poses = _orbit()
    masks = [_mask(p) for p in poses]
    good = diag.reprojection_stats(_sphere(3000), _cams(poses), masks)
    # Not 1.0: a sphere's surface crowds its silhouette rim, where a point can fall one pixel outside.
    assert good["on_specimen"] > 0.94 and good["chance"] < 0.3
    # Injected export bug: camera-to-world handed over as world-to-camera.
    bad = diag.reprojection_stats(_sphere(3000), _cams([np.linalg.inv(p) for p in poses]), masks)
    assert bad["on_specimen"] * bad["in_frame"] < 0.5


def test_mask_filter_removes_floaters_and_keeps_the_surface():
    poses = _orbit()
    cams, masks = _cams(poses), [_mask(p) for p in poses]
    floaters = np.random.default_rng(1).uniform(-4, 4, size=(2000, 3))
    floaters = floaters[np.linalg.norm(floaters - OFFSET, axis=1) > 2 * RADIUS]
    keep = diag.filter_by_masks(np.vstack([_sphere(2000), floaters]), cams, masks)
    assert keep[:2000].mean() > 0.9
    assert keep[2000:].mean() < 0.02


def test_pose_errors_ignore_the_world_frame_and_catch_bad_rotations():
    poses = _orbit()
    colmap = {f"v{i}": p for i, p in enumerate(poses)}
    frame = _rot_z(33)
    frame[:3, 3] = [4, -2, 1]
    same = {n: p @ frame for n, p in colmap.items()}  # identical capture, different world frame
    assert diag.pose_errors(same, colmap)["rot_error_median_deg"] < 1e-5
    rng = np.random.default_rng(2)
    noisy = {n: _rot_z(rng.uniform(-60, 60)) @ p for n, p in same.items()}
    assert diag.pose_errors(noisy, colmap)["rot_error_median_deg"] > diag.BAD_ROT_DEG


def test_surflo_preprocess_box():
    left, top, w, h = diag.surflo_preprocess_box(1600, 1067)
    assert left == pytest.approx(0, abs=2) and w == pytest.approx(1600, abs=2)
    assert h == pytest.approx(336 * 1600 / 518, abs=1) and top == pytest.approx((1067 - h) / 2, abs=4)
    assert diag.surflo_preprocess_box(1000, 1000) == pytest.approx((0, 0, 1000, 1000))


def test_per_image_crop_moves_the_principal_point_and_changes_focal_length():
    masks = [_mask(p) for p in _orbit()]
    size = centred_size(masks, pad=0.05)
    centred = [diag.true_intrinsics(F, F, W / 2, H / 2, crop_box(m, "center", 0.05, size)) for m in masks]
    boxed = [diag.true_intrinsics(F, F, W / 2, H / 2, crop_box(m, "bbox", 0.05)) for m in masks]
    assert max(c["pp_offset"] for c in centred) == 0 and len({c["fovx"] for c in centred}) == 1
    assert max(b["pp_offset"] for b in boxed) > 0.05 and len({round(b["fovx"], 4) for b in boxed}) > 1
    for m in masks:  # the fix must not cut the specimen
        left, top, cw, ch = crop_box(m, "center", 0.05, size)
        assert m[top:top + ch, left:left + cw].sum() == m.sum()


def test_centred_size_rejects_empty_or_mismatched_masks():
    with pytest.raises(ValueError):
        centred_size([np.zeros((4, 4), bool)])
    with pytest.raises(ValueError):
        centred_size([np.ones((4, 4), bool), np.ones((5, 4), bool)])


def _arm(near, dist=2.0, rot=2.0):
    return {"near_fraction": near, "near_median_dist_pct": dist, "rot_error_median_deg": rot}


def _judged(arms, sample_ok=True):
    return {h: s for h, s, _ in diag.verdict(arms, sample_ok)}


def test_verdict_blames_the_crop_when_removing_it_fixes_things():
    v = _judged({"bbox": _arm(0.3, 9, 14), "full": _arm(0.9, 2, 3), "center": _arm(0.9, 2, 3), "raw": _arm(0.9, 2, 3)})
    assert v["per-image crop distorts the cameras"] == "supported"
    assert v["a centred crop fixes the crop problem"] == "supported"
    assert v["grey composite hurts"] == "rejected" and v["domain gap (no input variant works)"] == "rejected"
    assert v["install is broken"] == "rejected"


def test_verdict_blames_the_composite_or_the_domain():
    v = _judged({"bbox": _arm(0.3, 9, 5), "full": _arm(0.32, 9, 5), "raw": _arm(0.9, 2, 2)})
    assert v["grey composite hurts"] == "supported" and v["per-image crop distorts the cameras"] == "rejected"
    allbad = {k: _arm(0.3, 9, 15) for k in ("bbox", "full", "raw")}
    v = _judged(allbad)
    assert v["domain gap (no input variant works)"] == "supported"
    assert v["camera estimates are poor on these images"] == "supported"
    v = _judged(allbad, sample_ok=False)
    assert v["install is broken"] == "supported" and v["domain gap (no input variant works)"] == "undetermined"


def test_verdict_stays_undetermined_without_the_evidence():
    v = _judged({"bbox": _arm(0.3, 9, 5)}, sample_ok=None)
    assert v["install is broken"] == "undetermined" and v["grey composite hurts"] == "undetermined"
    assert v["domain gap (no input variant works)"] == "undetermined"


def test_clean_mesh_drops_faces_touching_rejected_vertices():
    verts = np.arange(15, dtype=float).reshape(5, 3)
    faces = np.array([[0, 1, 2], [2, 3, 4]])
    v, f = diag.clean_mesh(verts, faces, np.array([True, True, True, True, False]))
    assert f.tolist() == [[0, 1, 2]] and np.allclose(v, verts[:3])


def test_padding_widens_the_view_and_keeps_the_principal_point():
    from augenblick.reconstruction.surflo_staging import stage_image

    mask = _mask(_orbit()[0])
    box = crop_box(mask, "pad", 0.15)
    assert box == (-48, -30, 416, 260)
    before = diag.true_intrinsics(F, F, W / 2, H / 2, (0, 0, W, H))
    after = diag.true_intrinsics(F, F, W / 2, H / 2, box)
    assert after["fovx"] > before["fovx"] and after["pp_offset"] == 0
    img = Image.fromarray(np.full((H, W, 3), 200, np.uint8))
    staged = np.asarray(stage_image(img, Image.fromarray((mask * 255).astype(np.uint8)), 10, "pad", 0.15))
    assert staged.shape == (260, 416, 3) and staged[0, 0, 0] == 10
    assert (staged[..., 0] == 200).sum() == mask.sum()  # the specimen is intact and nothing else is kept


def test_clean_script_uses_staged_masks_exactly_as_surflo_saw_them(tmp_path):
    """The mask filter path, from staged masks and exported cameras to keep decisions."""
    from augenblick.reconstruction.surflo_staging import stage_mask

    spec = importlib.util.spec_from_file_location(
        "surflo_clean", Path(__file__).resolve().parents[1] / "scripts" / "surflo_clean.py")
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    poses = _orbit()
    (tmp_path / "masks").mkdir()
    cams = []
    for i, pose in enumerate(poses):
        staged = stage_mask(Image.fromarray((_mask(pose) * 255).astype(np.uint8)), (W, H), "pad", 0.15)
        staged.save(tmp_path / "masks" / f"v{i}.png")
        left, top, bw, bh = diag.surflo_preprocess_box(*staged.size)
        border = (int(round(W * 0.15)), int(round(H * 0.15)))
        box = (left - border[0], top - border[1], bw, bh)  # in original-photo pixels
        true = diag.true_intrinsics(F, F, W / 2, H / 2, box)
        cams.append({"name": f"v{i}", "w2c_refined": pose.tolist(), "fovx": true["fovx"],
                     "fovy": true["fovy"], "width": 518, "height": int(round(518 * bh / bw))})
    (tmp_path / "cameras.json").write_text(json.dumps({"cameras": cams}))
    views, masks = tool.views_and_masks(tmp_path, tmp_path / "masks")
    floaters = _sphere(500, seed=7) + np.array([2.5, 0, 0])
    keep = diag.filter_by_masks(np.vstack([_sphere(1500), floaters]), views, masks)
    assert keep[:1500].mean() > 0.9 and keep[1500:].mean() < 0.1

"""BLASt3R adapter: install/scene checks, weights, options, frame map, model build and masks.

BLASt3R itself needs a GPU, so `Blast3rSfM._infer` is stubbed by a synthetic camera ring with
exact network-frame tracks; everything after it (filtering, remap, COLMAP model) is real.
Tests that need upstream code (`blast3r.image`, `blast3r.inference.args`) skip without it.
"""
import importlib.util
import logging
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from augenblick.cli.main import build_parser, main
from augenblick.core.errors import SceneError
from augenblick.core.scene import Scene
from augenblick.sfm import blast3r as b3
from augenblick.sfm.blast3r import Blast3rConfig, Blast3rSfM, FrameMap

HAVE_BLAST3R = importlib.util.find_spec("blast3r") is not None
needs_blast3r = pytest.mark.skipif(not HAVE_BLAST3R, reason="blast3r is not installed in this env")

# A small original frame and the map BLASt3R's --size 64 preprocessing gives it.
ORIG_W, ORIG_H = 320, 240
SMALL_MAP = FrameMap(width=ORIG_W, height=ORIG_H, net_width=64, net_height=48,
                     sx=0.2, sy=0.2, off_x=0.0, off_y=0.0)


def write_images(root: Path, names, size=(ORIG_W, ORIG_H), masks=None):
    """Real images (PIL opens them in validate) and, for names in masks, disc masks."""
    from PIL import Image

    (root / "images").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    for name in names:
        pixels = rng.integers(0, 255, (size[1], size[0], 3), dtype=np.uint8)
        Image.fromarray(pixels).save(root / "images" / name)
    if masks is not None:
        (root / "masks").mkdir(exist_ok=True)
        yy, xx = np.mgrid[:size[1], :size[0]]
        disc = (xx - size[0] / 2) ** 2 + (yy - size[1] / 2) ** 2 < (size[1] / 3) ** 2
        for name in masks:
            Image.fromarray((disc * 255).astype(np.uint8)).save(
                root / "masks" / f"{Path(name).stem}.png")
    return Scene(root)


@pytest.fixture
def installed(monkeypatch, tmp_path):
    """Pretend every module is importable and both extensions are compiled."""
    package = tmp_path / "site" / "blast3r"
    for sub, ext in b3.EXTENSIONS:
        (package / "extensions" / sub).mkdir(parents=True)
        (package / "extensions" / sub / f"{ext}.cpython-310-x86_64-linux-gnu.so").touch()
    spec = SimpleNamespace(submodule_search_locations=[str(package)])
    monkeypatch.setattr(b3.importlib.util, "find_spec", lambda name: spec)
    return package


@pytest.fixture
def weights(monkeypatch, tmp_path):
    calls = []

    def fetch(repo, revision):
        calls.append((repo, revision))
        return tmp_path / "hf" / repo
    monkeypatch.setattr(b3, "_checkpoint", fetch)
    return calls


@pytest.fixture
def scene(tmp_path):
    return write_images(tmp_path / "input", ["a.jpg", "b.JPG", "c.png"], size=(64, 48))


def synthetic_ring(names, fmap: FrameMap, f: float, n_points=300, seed=0):
    """Cameras on a ring around a ball of points, with exact tracks in the network frame.

    Returns the values `_infer` returns: names, views (K, cam2w), tracks (P, N, 2) with NaN
    off-image, points (P, 3), one FrameMap per image and a timing summary.
    """
    rng = np.random.default_rng(seed)
    unit = rng.normal(size=(n_points, 3))
    points = 0.5 * unit / np.linalg.norm(unit, axis=1, keepdims=True) * rng.uniform(0.3, 1, (n_points, 1))
    K = np.array([[f, 0, fmap.net_width / 2], [0, f, fmap.net_height / 2], [0, 0, 1]])
    views, tracks = [], np.full((n_points, len(names), 2), np.nan)
    for n in range(len(names)):
        angle = 2 * np.pi * n / len(names)
        centre = np.array([3 * np.cos(angle), 3 * np.sin(angle), 0.4 * np.sin(2 * angle)])
        z = -centre / np.linalg.norm(centre)
        x = np.cross(z, [0, 0, 1.0])
        x /= np.linalg.norm(x)
        R = np.stack([x, np.cross(z, x), z], 1)  # camera-to-world rotation
        cam2w = np.eye(4)
        cam2w[:3, :3], cam2w[:3, 3] = R, centre
        views.append({"K": K.copy(), "cam2w": cam2w})
        cam = (points - centre) @ R
        uv = cam[:, :2] / cam[:, 2:] * f + K[:2, 2]
        inside = (cam[:, 2] > 0) & (uv >= 0).all(1) & (uv < [fmap.net_width, fmap.net_height]).all(1)
        tracks[inside, n] = uv[inside]
    return list(names), views, tracks, points, [fmap] * len(names), {"total": {"total_time": 1.0}}


def stub_infer(monkeypatch, *, seen=None, raises=None, **ring_kwargs):
    """Replace _infer with the synthetic ring over the images it is handed."""
    def infer(self, images_dir, masks, weights):
        names = sorted(p.name for p in Path(images_dir).iterdir()
                       if p.name.lower().endswith(b3.IMAGE_SUFFIXES))
        if seen is not None:
            seen.append(SimpleNamespace(dir=Path(images_dir), names=names, masks=dict(masks)))
        if raises is not None:
            raise raises
        return synthetic_ring(names, SMALL_MAP, f=60.0, **ring_kwargs)
    monkeypatch.setattr(Blast3rSfM, "_infer", infer)


# --- validate -------------------------------------------------------------------------

@pytest.mark.parametrize("module", b3.REQUIRED_MODULES)
def test_missing_module_is_unavailable(scene, installed, monkeypatch, module):
    spec = SimpleNamespace(submodule_search_locations=[str(installed)])
    monkeypatch.setattr(b3.importlib.util, "find_spec",
                        lambda name: None if name == module else spec)
    with pytest.raises(SceneError, match="BLAST3R_UNAVAILABLE.*stage 8d"):
        Blast3rSfM(Blast3rConfig()).validate(scene)


@pytest.mark.parametrize("ext", [e for _, e in b3.EXTENSIONS])
def test_missing_extension_is_unavailable(scene, installed, ext):
    for so in installed.rglob(f"{ext}*.so"):
        so.unlink()
    with pytest.raises(SceneError, match=f"BLAST3R_UNAVAILABLE.*{ext}"):
        Blast3rSfM(Blast3rConfig()).validate(scene)


def test_suffix_blast3r_skips_is_rejected(scene, installed):
    (scene.images_dir / "d.tif").touch()
    with pytest.raises(SceneError, match="d.tif"):
        Blast3rSfM(Blast3rConfig()).validate(scene)


def aspect_frame_map(width, height, size):
    """frame_map without blast3r: resize the long edge to size, crop nothing."""
    scale = size / max(width, height)
    net_w, net_h = round(width * scale), round(height * scale)
    return FrameMap(width, height, net_w, net_h, net_w / width, net_h / height, 0.0, 0.0)


def test_mixed_aspect_ratios_are_rejected(scene, installed, monkeypatch):
    monkeypatch.setattr(b3, "frame_map", aspect_frame_map)
    write_images(scene.root, ["d.jpg"], size=(48, 64))
    with pytest.raises(SceneError, match="one network frame"):
        Blast3rSfM(Blast3rConfig()).validate(scene)


def test_one_aspect_ratio_at_two_resolutions_is_accepted(scene, installed, monkeypatch):
    monkeypatch.setattr(b3, "frame_map", aspect_frame_map)
    write_images(scene.root, ["d.jpg"], size=(128, 96))
    Blast3rSfM(Blast3rConfig()).validate(scene)


@needs_blast3r
def test_benchmark_image_sizes_share_a_network_frame():
    full, small = b3.frame_map(6240, 4160, 512), b3.frame_map(2400, 1600, 512)
    assert full.network_frame == small.network_frame == (512, 341, 512, 336, 0.0, 2.0)
    assert b3.frame_map(4160, 6240, 512).network_frame != full.network_frame


def test_exif_rotated_image_is_rejected(scene, installed):
    from PIL import Image

    image = Image.open(scene.images_dir / "a.jpg")
    exif = image.getexif()
    exif[b3.EXIF_ORIENTATION] = 6
    image.save(scene.images_dir / "a.jpg", exif=exif)
    with pytest.raises(SceneError, match="EXIF orientation.*a.jpg"):
        Blast3rSfM(Blast3rConfig()).validate(scene)


@pytest.mark.parametrize("bad", [{"size": 500}, {"size": 0}, {"kpt_spacing": 0},
                                 {"num_retrieved_images": 0}, {"max_reproj_error": 0.0},
                                 {"mask_fill": 255.0}, {"mask_fill": float("nan")}])
def test_out_of_range_config_is_rejected(scene, installed, bad):
    with pytest.raises(ValueError):
        Blast3rSfM(Blast3rConfig(**bad)).validate(scene)


def test_use_masks_needs_masks(scene, installed):
    with pytest.raises(SceneError, match="needs masks/"):
        Blast3rSfM(Blast3rConfig(use_masks=True)).validate(scene)


def test_use_masks_needs_two_masked_images(tmp_path, installed):
    scene = write_images(tmp_path / "s", ["a.jpg", "b.jpg", "c.jpg"], masks=["a.jpg"])
    with pytest.raises(SceneError, match="at least 2 images with a mask; 1 of 3"):
        Blast3rSfM(Blast3rConfig(use_masks=True)).validate(scene)


def test_colmap_named_masks_pair_with_nothing(tmp_path, installed):
    scene = write_images(tmp_path / "s", ["a.jpg", "b.jpg"], masks=[])
    for name in ("a.jpg", "b.jpg"):
        (scene.masks_dir / f"{name}.png").touch()
    with pytest.raises(SceneError, match="0 of 2"):
        Blast3rSfM(Blast3rConfig(use_masks=True)).validate(scene)


# --- weights and options --------------------------------------------------------------

def test_weights_use_pinned_revisions(weights):
    paths = Blast3rSfM(Blast3rConfig()).resolve_weights()
    assert weights == [(b3.MATCHER_REPO, b3.MATCHER_REVISION), (b3.DEPTH_REPO, b3.DEPTH_REVISION)]
    assert set(paths) == {"matcher", "depth"}


def test_failed_fetch_is_unavailable_before_running(tmp_path, installed, monkeypatch):
    scene = write_images(tmp_path / "s", ["a.jpg", "b.jpg"])

    def offline(repo, revision):
        raise OSError("no network")
    monkeypatch.setattr(b3, "_checkpoint", offline)
    seen = []
    stub_infer(monkeypatch, seen=seen)
    with pytest.raises(SceneError, match="BLAST3R_UNAVAILABLE.*blast3r-matcher"):
        Blast3rSfM(Blast3rConfig()).run(scene, tmp_path / "out")
    assert not seen


@needs_blast3r
def test_inference_options_are_upstreams_published_defaults():
    options = Blast3rSfM(Blast3rConfig()).inference_options()
    assert options == {
        "kpt_spacing": 8, "remove_far_kpts": True, "retrieval_mode": "coreset_fps_30",
        "num_retrieved_images": 40, "mono_cam": True, "max_iters": 100, "pnorm": 1,
        "weight_z": [1e-4], "n_zcfs": [1], "optim_K": [True], "optim_P": [True],
        "huber_delta": 0.5, "min_loss_delta": 1e-4, "optim_memory": False,
        "denoise_depth": False}


@needs_blast3r
def test_config_fields_reach_inference_options():
    options = Blast3rSfM(Blast3rConfig(mono_cam=False, kpt_spacing=4, retrieval_mode="topsim",
                                       num_retrieved_images=10, keep_far_kpts=True)).inference_options()
    assert (options["mono_cam"], options["kpt_spacing"], options["retrieval_mode"],
            options["num_retrieved_images"], options["remove_far_kpts"]) == (False, 4, "topsim", 10, False)


# --- frame map ------------------------------------------------------------------------

@needs_blast3r
def test_frame_map_matches_upstream_preprocessing():
    """A square drawn on the original lands, after BLASt3R's resize+crop, where the map says."""
    from blast3r.image import resize_and_crop
    from PIL import Image

    fmap = b3.frame_map(6240, 4160, 512)
    assert (fmap.net_width, fmap.net_height) == (512, 336)
    assert (fmap.sx, fmap.sy) == (512 / 6240, 341 / 4160)
    assert (fmap.off_x, fmap.off_y) == (0.0, 2.0)
    for x0, y0 in [(1000.0, 700.0), (5000.0, 3500.0), (3120.0, 2080.0)]:
        image = np.zeros((4160, 6240), dtype=np.uint8)
        image[int(y0) - 60:int(y0) + 60, int(x0) - 60:int(x0) + 60] = 255
        net = np.asarray(resize_and_crop(Image.fromarray(image).convert("RGB"), size=512,
                                         patch_size=16), dtype=float)[..., 0]
        rows, cols = np.mgrid[:net.shape[0], :net.shape[1]]
        # Pixel centres sit at +0.5 in both frames.
        centroid = np.array([(net * (cols + 0.5)).sum(), (net * (rows + 0.5)).sum()]) / net.sum()
        np.testing.assert_allclose(fmap.to_original(centroid), [x0, y0], atol=1.5)


def test_frame_map_maps_intrinsics_like_points():
    fmap = FrameMap(6240, 4160, 512, 336, sx=512 / 6240, sy=341 / 4160, off_x=0.0, off_y=2.0)
    K = np.array([[400.0, 0, 256], [0, 402.0, 168], [0, 0, 1]])
    fx, fy, cx, cy = fmap.intrinsics(K)
    cam = np.array([[0.1, -0.2, 1.0], [-0.3, 0.25, 2.0]])
    net = cam[:, :2] / cam[:, 2:] * [K[0, 0], K[1, 1]] + K[:2, 2]
    orig = cam[:, :2] / cam[:, 2:] * [fx, fy] + [cx, cy]
    np.testing.assert_allclose(fmap.to_original(net), orig, atol=1e-9)
    # The 341-row resize is cropped to 336 from row 2, so the crop centre (where BLASt3R pins
    # the principal point) is resized row 170, half a resized pixel above the image centre.
    assert abs(cx - 3120) < 1e-9 and abs(cy - 170 * 4160 / 341) < 1e-9


# --- model build ----------------------------------------------------------------------

def test_model_points_reproject_onto_original_frame_points2d():
    pycolmap = pytest.importorskip("pycolmap")
    fmap = FrameMap(6240, 4160, 512, 336, sx=512 / 6240, sy=341 / 4160, off_x=0.0, off_y=2.0)
    names, views, tracks, points, fmaps, _ = synthetic_ring([f"v{i}.jpg" for i in range(12)], fmap, 400.0)
    K = np.stack([v["K"] for v in views])
    cfw = np.stack([np.linalg.inv(v["cam2w"])[:3] for v in views])
    rec, stats = b3.build_reconstruction(names, K, cfw, tracks, points, fmaps, 2.0, True)
    assert stats["tracks_kept"] > 250 and stats["median_reproj_net_px"] < 1e-9
    assert len(rec.cameras) == 1
    camera = rec.cameras[1]
    assert (camera.model, camera.width, camera.height) == (pycolmap.CameraModelId.PINHOLE, 6240, 4160)
    worst = 0.0
    for image in rec.images.values():
        assert image.name in names
        for p2d in image.points2D:
            xyz = rec.points3D[p2d.point3D_id].xyz
            projected = camera.img_from_cam(image.cam_from_world() * xyz)
            worst = max(worst, float(np.linalg.norm(projected - p2d.xy)))
    assert worst < 1e-6


def test_reprojection_filter_drops_outliers_behind_and_single_view_tracks():
    names, views, tracks, points, fmaps, _ = synthetic_ring(["a", "b", "c", "d"], SMALL_MAP, 60.0,
                                                            n_points=50)
    K = np.stack([v["K"] for v in views])
    cfw = np.stack([np.linalg.inv(v["cam2w"])[:3] for v in views])
    seen = np.flatnonzero(np.isfinite(tracks).all(-1).sum(1) >= 3)
    p_out, p_lone = seen[0], seen[1]
    views_out = np.flatnonzero(np.isfinite(tracks[p_out]).all(-1))
    tracks[p_out, views_out[0]] += 5.0                      # one outlier observation
    lone_views = np.flatnonzero(np.isfinite(tracks[p_lone]).all(-1))
    tracks[p_lone, lone_views[1:]] += 5.0                   # leaves a single inlier
    inliers, _ = b3.reprojection_inliers(K, cfw, tracks, points, 2.0)
    assert not inliers[p_out, views_out[0]] and inliers[p_out, views_out[1]]
    rec, stats = b3.build_reconstruction(names, K, cfw, tracks, points, fmaps, 2.0, True)
    assert stats["tracks_kept"] == int((np.isfinite(tracks).all(-1).sum(1) >= 2).sum()) - 1
    behind = points.copy()
    behind[:] = -10 * np.asarray(views[0]["cam2w"])[:3, 2] + views[0]["cam2w"][:3, 3]
    inliers, _ = b3.reprojection_inliers(K, cfw, tracks, behind, 1e9)
    assert not inliers[:, 0].any()


def test_without_mono_cam_each_image_gets_a_camera():
    names, views, tracks, points, fmaps, _ = synthetic_ring(["a", "b", "c"], SMALL_MAP, 60.0)
    K = np.stack([v["K"] for v in views])
    cfw = np.stack([np.linalg.inv(v["cam2w"])[:3] for v in views])
    rec, _ = b3.build_reconstruction(names, K, cfw, tracks, points, fmaps, 2.0, False)
    assert len(rec.cameras) == 3


def test_mixed_resolutions_get_one_camera_per_size_and_still_reproject():
    pytest.importorskip("pycolmap")
    full = FrameMap(6240, 4160, 512, 336, sx=512 / 6240, sy=341 / 4160, off_x=0.0, off_y=2.0)
    small = FrameMap(2400, 1600, 512, 336, sx=512 / 2400, sy=341 / 1600, off_x=0.0, off_y=2.0)
    names, views, tracks, points, _, _ = synthetic_ring([f"v{i}.jpg" for i in range(9)], full, 400.0)
    fmaps = [small if i % 3 == 1 else full for i in range(9)]
    K = np.stack([v["K"] for v in views])
    cfw = np.stack([np.linalg.inv(v["cam2w"])[:3] for v in views])
    rec, _ = b3.build_reconstruction(names, K, cfw, tracks, points, fmaps, 2.0, True)
    assert sorted((c.width, c.height) for c in rec.cameras.values()) == [(2400, 1600), (6240, 4160)]
    worst = 0.0
    for image in rec.images.values():
        camera = rec.cameras[image.camera_id]
        assert camera.width == fmaps[names.index(image.name)].width
        for p2d in image.points2D:
            projected = camera.img_from_cam(image.cam_from_world() * rec.points3D[p2d.point3D_id].xyz)
            worst = max(worst, float(np.linalg.norm(projected - p2d.xy)))
    assert worst < 1e-6


# --- run ------------------------------------------------------------------------------

def test_run_writes_the_standard_scene(tmp_path, installed, weights, monkeypatch):
    pycolmap = pytest.importorskip("pycolmap")
    names = [f"v{i:02d}.jpg" for i in range(10)]
    scene = write_images(tmp_path / "s", names)
    stub_infer(monkeypatch)
    result = Blast3rSfM(Blast3rConfig()).run(scene, tmp_path / "out")
    out = tmp_path / "out"
    assert (out / "images").resolve() == scene.images_dir.resolve()
    rec = pycolmap.Reconstruction(str(out / "sparse" / "0"))
    assert sorted(i.name for i in rec.images.values()) == names
    assert all((out / "images" / i.name).is_file() for i in rec.images.values())
    assert len(rec.cameras) == 1
    camera = next(iter(rec.cameras.values()))
    assert (camera.model, camera.width, camera.height) == (pycolmap.CameraModelId.PINHOLE, ORIG_W, ORIG_H)
    colours = np.array([p.color for p in rec.points3D.values()])
    assert colours.std() > 0
    assert (result.num_images, result.num_points) == (rec.num_reg_images(), rec.num_points3D())
    assert not (out / "sparse" / "0" / "points3D.ply").exists()


def test_no_surviving_track_is_blast3r_fail(tmp_path, installed, weights, monkeypatch):
    scene = write_images(tmp_path / "s", ["a.jpg", "b.jpg"])

    def infer(self, images_dir, masks, weights):
        names, views, tracks, points, fmaps, summary = synthetic_ring(["a.jpg", "b.jpg"], SMALL_MAP, 60.0)
        return names, views, tracks + 50.0, points, fmaps, summary
    monkeypatch.setattr(Blast3rSfM, "_infer", infer)
    with pytest.raises(SceneError, match="BLAST3R_FAIL"):
        Blast3rSfM(Blast3rConfig()).run(scene, tmp_path / "out")


def test_use_masks_discards_images_without_a_mask(tmp_path, installed, weights, monkeypatch,
                                                  caplog):
    pycolmap = pytest.importorskip("pycolmap")
    names = [f"v{i:02d}.jpg" for i in range(8)]
    scene = write_images(tmp_path / "s", names, masks=names[:5])
    node_local = tmp_path / "node_local"
    node_local.mkdir()
    monkeypatch.setenv("TMPDIR", str(node_local))
    seen = []
    stub_infer(monkeypatch, seen=seen)
    with caplog.at_level(logging.WARNING):
        Blast3rSfM(Blast3rConfig(use_masks=True)).run(scene, tmp_path / "out")
    assert seen[0].names == names[:5]
    assert seen[0].dir.parent == node_local and not seen[0].dir.exists()
    assert set(seen[0].masks) >= {Path(n).stem for n in names[:5]}
    assert "discards 3 image(s) with no mask: v05.jpg, v06.jpg, v07.jpg" in caplog.text
    rec = pycolmap.Reconstruction(str(tmp_path / "out" / "sparse" / "0"))
    assert sorted(i.name for i in rec.images.values()) == names[:5]
    assert (tmp_path / "out" / "images").resolve() == scene.images_dir.resolve()


def test_masked_subset_is_removed_when_the_run_raises(tmp_path, installed, weights, monkeypatch):
    names = ["a.jpg", "b.jpg", "c.jpg"]
    scene = write_images(tmp_path / "s", names, masks=names)
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    seen = []
    stub_infer(monkeypatch, seen=seen, raises=RuntimeError("CUDA out of memory"))
    with pytest.raises(RuntimeError, match="out of memory"):
        Blast3rSfM(Blast3rConfig(use_masks=True)).run(scene, tmp_path / "out")
    assert not seen[0].dir.exists()


def test_network_mask_follows_the_resize_and_crop(tmp_path):
    from PIL import Image

    fmap = FrameMap(320, 260, 64, 48, sx=0.2, sy=0.2, off_x=0.0, off_y=2.0)
    for scale in (1, 2):  # a half-resolution mask must land in the same place
        mask = np.zeros((260 // scale, 320 // scale), dtype=np.uint8)
        mask[60 // scale:160 // scale, 100 // scale:200 // scale] = 128   # just above 127
        Image.fromarray(mask).save(tmp_path / "m.png")
        net = b3.network_mask(tmp_path / "m.png", fmap)
        rows, cols = np.mgrid[:48, :64]
        xy = fmap.to_original(np.stack([cols + 0.5, rows + 0.5], -1))
        expected = ((xy >= [100, 60]) & (xy < [200, 160])).all(-1)
        assert net.shape == (48, 64) and net.dtype == bool
        np.testing.assert_array_equal(net, expected)


def stored_flows(shape, flows):
    """Upstream's StoredFlows on the CPU; flows[src, tgt] = (xy (H, W, 2), score (H, W))."""
    from blast3r.inference.tracks import StoredFlows

    n = 1 + max(max(pair) for pair in flows)
    stored = StoredFlows(n, "cpu", imshapes=[shape] * n)
    for (src, tgt), (flow, score) in flows.items():
        stored[src, tgt] = [flow], [score]
    return stored


def blank_views(n, shape):
    """The part of BLASt3R's views that masking reads: all-zero tokenised images."""
    import torch

    return {"img": torch.zeros(n, shape[0] * shape[1] // 256, 3, 16, 16)}


@needs_blast3r
def test_matcher_input_is_blanked_off_the_masks(monkeypatch):
    torch = pytest.importorskip("torch")
    from blast3r.image import detokenize
    from blast3r.inference import tracks as upstream
    from blast3r.utils.geometry import xy_grid

    H, W = 32, 48
    masks = [torch.zeros(H, W, dtype=torch.bool) for _ in range(2)]
    masks[0][3:20, 5:40] = True                             # not aligned to the 16 px tokens
    masks[1][10:30, 20:25] = True
    grid = xy_grid(W, H, device="cpu") + 0.5
    seen = []

    def matcher(model, views, **kwargs):
        seen.append(views["img"])
        return stored_flows((H, W), {(0, 1): (grid, torch.ones(H, W))})
    monkeypatch.setattr(upstream, "get_absolute_flow", matcher)
    views = blank_views(2, (H, W))
    upstream.compute_tracks(None, views, kpt_spacing=8, masks=masks)
    upstream.compute_tracks(None, views, kpt_spacing=8, masks=masks, mask_fill=-1.1)
    upstream.compute_tracks(None, views, kpt_spacing=8)
    for images, fill in ((seen[0], Blast3rConfig().mask_fill), (seen[1], -1.1)):
        for image, mask in zip(images, masks):
            pixels = detokenize(image, (H, W), chan_dim=-3)
            assert torch.equal(pixels == 0, mask.expand(3, H, W))
            assert torch.allclose(pixels[:, ~mask], torch.tensor(fill))
    assert seen[2] is views["img"] and not views["img"].any()  # unmasked path and input untouched


@needs_blast3r
def test_apply_masks_removes_matches_off_either_mask():
    torch = pytest.importorskip("torch")
    from blast3r.utils.geometry import xy_grid

    H, W = 32, 48
    grid = xy_grid(W, H, device="cpu") + 0.5
    shifted = grid + torch.tensor([10.0, 0.0])              # leaves the frame for x >= 38
    stored = stored_flows((H, W), {(0, 1): (shifted, torch.ones(H, W))})
    masks = [torch.zeros(H, W, dtype=torch.bool) for _ in range(2)]
    masks[0][8:24, 10:46] = True
    masks[1][:, 24:] = True                                 # source x >= 14 lands on it
    before, after = stored.apply_masks(masks)
    expected = torch.zeros(H, W, dtype=torch.bool)
    expected[9:23, 14:38] = True                            # source mask eroded by 1 px
    assert torch.equal(stored.abs_flow[0][1][1] > 0, expected)
    assert (before, after) == (H * W, int(expected.sum()))
    eroded = torch.zeros(H, W, dtype=torch.bool)
    eroded[9:23, 11:45] = True
    assert torch.equal(stored.posterior_proba(0) > 0, eroded)  # background cannot be a keypoint
    with pytest.raises(AssertionError, match="1 masks for 2 images"):
        stored.apply_masks(masks[:1])


@needs_blast3r
def test_masked_tracks_survive_a_zoomed_background_match(monkeypatch):
    """remove_far_kpts drops a specimen track if a false background match looks closer."""
    torch = pytest.importorskip("torch")
    from blast3r.inference import tracks as upstream
    from blast3r.utils.geometry import xy_grid

    H, W = 32, 48
    grid = xy_grid(W, H, device="cpu") + 0.5
    peak = torch.exp(-((grid - torch.tensor([12.5, 16.5])) ** 2).sum(-1) / 8)
    zoomed = (grid - 12.5) * 1.5 + torch.tensor([36.0, 10.0])
    masks = [torch.zeros(H, W, dtype=torch.bool) for _ in range(3)]
    for mask in masks:
        mask[8:25, 4:21] = True

    def tracks(**kwargs):
        stored = stored_flows((H, W), {(0, 1): (grid, peak), (0, 2): (zoomed, peak)})
        monkeypatch.setattr(upstream, "get_absolute_flow", lambda *a, **k: stored)
        return upstream.compute_tracks(None, blank_views(3, (H, W)), kpt_spacing=8, **kwargs)

    def at_peak(found):
        return found[(found[:, 0] == torch.tensor([12.5, 16.5])).all(-1)]

    assert len(at_peak(tracks())) == 0
    kept = at_peak(tracks(masks=masks))
    assert len(kept) == 1
    assert torch.equal(torch.isfinite(kept[0]).all(-1), torch.tensor([True, True, False]))


@needs_blast3r
def test_empty_mask_gives_no_tracks(monkeypatch):
    torch = pytest.importorskip("torch")
    from blast3r.inference import tracks as upstream
    from blast3r.utils.geometry import xy_grid

    grid = xy_grid(48, 32, device="cpu") + 0.5
    stored = stored_flows((32, 48), {(0, 1): (grid, torch.ones(32, 48))})
    monkeypatch.setattr(upstream, "get_absolute_flow", lambda *a, **k: stored)
    empty = [torch.zeros(32, 48, dtype=torch.bool)] * 2
    found = upstream.compute_tracks(None, blank_views(2, (32, 48)), kpt_spacing=8, masks=empty)
    assert found.shape == (0, 2, 2)


@needs_blast3r
def test_masked_scale_ignores_flow_that_is_not_a_match():
    """A keypoint beside a masked match must not look zoomed because of that match's flow."""
    torch = pytest.importorskip("torch")
    from blast3r.utils.geometry import xy_grid

    H, W = 32, 48
    grid = xy_grid(W, H, device="cpu") + 0.5
    flow = grid.clone()
    flow[:, 21:, 0] += 15                                   # from x = 21 on it lands off the mask
    masks = [torch.zeros(H, W, dtype=torch.bool) for _ in range(2)]
    masks[0][4:28, 4:40] = True
    masks[1][4:28, 4:24] = True
    stored = stored_flows((H, W), {(0, 1): (flow, torch.ones(H, W))})
    stored.apply_masks(masks)
    kpts = (torch.tensor([16, 16]), torch.tensor([12, 20]))
    assert stored.get_tracks(0, kpts)[1][1, 1] > 2          # upstream's estimate
    assert torch.equal(stored.get_tracks(0, kpts, masked=True)[1], torch.ones(2, 2))


@needs_blast3r
@pytest.mark.parametrize("zoom, kept", [(0.9, True), (1.5, False)])
def test_remove_far_kpts_with_masks_tolerates_whole_pixel_flow(monkeypatch, zoom, kept):
    """Sources survive 25 farther views despite rounding; one 1.5x closer view drops them."""
    torch = pytest.importorskip("torch")
    from blast3r.inference import tracks as upstream
    from blast3r.utils.geometry import xy_grid

    H, W, n = 32, 48, 26
    grid = xy_grid(W, H, device="cpu") + 0.5
    centre = torch.tensor([W / 2, H / 2])
    peak = torch.exp(-((grid - torch.tensor([24.5, 16.5])) ** 2).sum(-1) / 8)
    generator = torch.Generator().manual_seed(0)
    flows = {}
    for tgt in range(1, n):
        scale = zoom if tgt == 1 else 0.9
        shift = torch.rand(2, generator=generator)
        flows[0, tgt] = (((grid - centre) * scale + centre + shift).floor() + 0.5, peak)
    stored = stored_flows((H, W), flows)
    monkeypatch.setattr(upstream, "get_absolute_flow", lambda *a, **k: stored)
    masks = [torch.ones(H, W, dtype=torch.bool)] * n
    found = upstream.compute_tracks(None, blank_views(n, (H, W)), kpt_spacing=8, masks=masks)
    at_peak = (found[:, 0] == torch.tensor([24.5, 16.5])).all(-1)
    assert bool(at_peak.any()) is kept


# --- CLI ------------------------------------------------------------------------------

def test_cli_exposes_every_field():
    import dataclasses

    args = build_parser().parse_args(["sfm", "blast3r", "--scene", "s", "--output", "o",
                                      "--size", "1024", "--no-mono_cam", "--use_masks",
                                      "--max_reproj_error", "3", "--save_scene", "--mask_fill", "-1"])
    config = Blast3rSfM.from_namespace(args).config
    assert (config.size, config.mono_cam, config.use_masks, config.max_reproj_error,
            config.save_scene, config.mask_fill) == (1024, False, True, 3.0, True, -1.0)
    assert {f.name for f in dataclasses.fields(Blast3rConfig)} <= set(vars(args))
    assert Blast3rSfM.from_namespace(build_parser().parse_args(
        ["sfm", "blast3r", "--scene", "s", "--output", "o"])).config.mono_cam


def test_sfm_list_includes_blast3r(capsys):
    assert main(["sfm", "--list"]) == 0
    assert "blast3r" in capsys.readouterr().out

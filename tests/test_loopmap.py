"""LoopMap adapter: install/scene checks, weights, options, frame map, model build and masks.

LoopMap itself needs a GPU, so `LoopMapSfM._infer` is stubbed by a synthetic camera ring with
a depth map per view; image loading, filtering, remap and the COLMAP model are real. Tests that
need the vendored `loopmap` skip without it.
"""
import dataclasses
import importlib.util
import logging
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from augenblick.cli.main import build_parser, main
from augenblick.core.errors import SceneError
from augenblick.core.scene import Scene
from augenblick.sfm import loopmap as lm
from augenblick.sfm.loopmap import LoopMapConfig, LoopMapSfM

needs_loopmap = pytest.mark.skipif(importlib.util.find_spec("loopmap") is None,
                                   reason="loopmap is not installed in this env")
needs_model = pytest.mark.skipif(
    any(importlib.util.find_spec(m) is None for m in ("loopmap", "pycolmap", "vggt", "trimesh")),
    reason="writing a model needs loopmap, pycolmap, vggt and trimesh")

ORIG_W, ORIG_H = 240, 160


def write_images(root: Path, names, size=(ORIG_W, ORIG_H), masks=None):
    """Noise images and, for names in masks, centred disc masks."""
    from PIL import Image

    (root / "images").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    for name in names:
        pixels = rng.integers(0, 200, (size[1], size[0], 3), dtype=np.uint8)
        Image.fromarray(pixels).save(root / "images" / name)
    if masks is not None:
        (root / "masks").mkdir(exist_ok=True)
        yy, xx = np.mgrid[:size[1], :size[0]]
        disc = (xx - size[0] / 2) ** 2 + (yy - size[1] / 2) ** 2 < (size[1] / 3) ** 2
        for name in masks:
            Image.fromarray((disc * 255).astype(np.uint8)).save(
                root / "masks" / f"{Path(name).stem}.png")
    return Scene(root)


def blank_image(path: Path, size, **save):
    """An image file of one colour: quick to write at full resolution."""
    from PIL import Image

    Image.new("RGB", size).save(path, **save)


@pytest.fixture
def installed(monkeypatch):
    """Pretend loopmap is importable."""
    monkeypatch.setattr(lm.importlib.util, "find_spec", lambda name: SimpleNamespace())


@pytest.fixture
def weights(monkeypatch, tmp_path):
    calls = []

    def fetch(repo, revision):
        calls.append((repo, revision))
        return tmp_path / "model.safetensors", {"patch_size": 16}
    monkeypatch.setattr(lm, "_checkpoint", fetch)
    return calls


@pytest.fixture
def scene(tmp_path):
    return write_images(tmp_path / "input", ["a.jpg", "b.JPG", "c.png"])


def ring(n, height, width, f=60.0):
    """Float64 cameras on a ring with smooth random depth, in LoopMap's integer-pixel frame."""
    rng = np.random.default_rng(0)
    c2w = np.tile(np.eye(4), (n, 1, 1))
    K = np.tile(np.array([[f, 0, width / 2], [0, f * 1.02, height / 2], [0, 0, 1]]), (n, 1, 1))
    K[:, 0, 0] += np.arange(n)  # per-view intrinsics
    v, u = np.mgrid[:height, :width].astype(float)
    points = np.empty((n, height, width, 3))
    for i in range(n):
        angle = 2 * np.pi * i / n
        centre = np.array([3 * np.cos(angle), 3 * np.sin(angle), 0.4])
        z = -centre / np.linalg.norm(centre)
        x = np.cross(z, [0, 0, 1.0])
        x /= np.linalg.norm(x)
        c2w[i, :3, :3] = np.stack([x, np.cross(z, x), z], 1)
        c2w[i, :3, 3] = centre
        depth = 2.5 + 0.2 * np.sin(u / 9 + rng.uniform(0, 6)) * np.cos(v / 7)
        rays = np.stack([(u - K[i, 0, 2]) / K[i, 0, 0], (v - K[i, 1, 2]) / K[i, 1, 1],
                         np.ones_like(u)], -1)
        points[i] = (rays * depth[..., None]) @ c2w[i, :3, :3].T + centre
    return {"camera_to_world": c2w, "intrinsics": K, "points": points}


def stub_infer(monkeypatch, *, seen=None, edit=None):
    """Replace _infer with the synthetic ring, recording the image tensor it is handed."""
    def infer(self, images, weights, model_config):
        if seen is not None:
            seen.append(images.clone())
        prediction = ring(len(images), *images.shape[-2:])
        if edit is not None:
            edit(prediction)
        return prediction, 5
    monkeypatch.setattr(LoopMapSfM, "_infer", infer)


def worst_reprojection(reconstruction) -> float:
    """Largest distance between an observation and its projected 3D point, in pixels."""
    worst = 0.0
    for image in reconstruction.images.values():
        camera = reconstruction.cameras[image.camera_id]
        for p2d in image.points2D:
            xyz = reconstruction.points3D[p2d.point3D_id].xyz
            projected = camera.img_from_cam(image.cam_from_world() * xyz)
            worst = max(worst, float(np.linalg.norm(projected - p2d.xy)))
    return worst


# --- validate -------------------------------------------------------------------------

def test_missing_loopmap_is_unavailable(scene, monkeypatch):
    monkeypatch.setattr(lm.importlib.util, "find_spec", lambda name: None)
    with pytest.raises(SceneError, match="LOOPMAP_UNAVAILABLE.*stage 4"):
        LoopMapSfM(LoopMapConfig()).validate(scene)


def test_valid_scene_passes(scene, installed):
    LoopMapSfM(LoopMapConfig()).validate(scene)


def test_unread_suffix_is_rejected(scene, installed):
    (scene.images_dir / "d.tif").touch()
    with pytest.raises(SceneError, match="d.tif"):
        LoopMapSfM(LoopMapConfig()).validate(scene)


def test_mixed_aspect_ratios_are_rejected(scene, installed):
    write_images(scene.root, ["d.jpg"], size=(240, 180))
    with pytest.raises(SceneError, match="one aspect ratio; d.jpg"):
        LoopMapSfM(LoopMapConfig()).validate(scene)


def test_benchmark_resolutions_mix(tmp_path, installed):
    (tmp_path / "images").mkdir()
    blank_image(tmp_path / "images" / "a.jpg", (6240, 4160))
    blank_image(tmp_path / "images" / "b.jpg", (2400, 1600))
    LoopMapSfM(LoopMapConfig()).validate(Scene(tmp_path))


def test_exif_rotated_image_is_rejected(scene, installed):
    from PIL import Image

    exif = Image.Exif()
    exif[lm.EXIF_ORIENTATION] = 6
    blank_image(scene.images_dir / "a.jpg", (ORIG_W, ORIG_H), exif=exif)
    with pytest.raises(SceneError, match="EXIF orientation.*a.jpg"):
        LoopMapSfM(LoopMapConfig()).validate(scene)


@pytest.mark.parametrize("bad", [{"long_side": 500}, {"long_side": 0}, {"max_steps": 0},
                                 {"max_points": 0}, {"stop_cutoff": -0.1},
                                 {"stop_cutoff": math.nan}, {"mask_fill": 255.0},
                                 {"mask_fill": math.nan}, {"mask_input": True}])
def test_out_of_range_config_is_rejected(scene, installed, bad):
    with pytest.raises(ValueError):
        LoopMapSfM(LoopMapConfig(**bad)).validate(scene)


def test_long_side_beyond_training_warns(scene, installed, caplog):
    with caplog.at_level(logging.WARNING):
        LoopMapSfM(LoopMapConfig(long_side=lm.TRAINED_LONG_SIDE)).validate(scene)
        assert not caplog.text
        LoopMapSfM(LoopMapConfig(long_side=1024)).validate(scene)
    assert "beyond the image sizes" in caplog.text


def test_use_masks_needs_masks(scene, installed):
    with pytest.raises(SceneError, match="needs masks/"):
        LoopMapSfM(LoopMapConfig(use_masks=True)).validate(scene)


def test_use_masks_needs_two_masked_images(tmp_path, installed):
    scene = write_images(tmp_path / "s", ["a.jpg", "b.jpg", "c.jpg"], masks=["a.jpg"])
    with pytest.raises(SceneError, match="at least 2 images with a mask; 1 of 3"):
        LoopMapSfM(LoopMapConfig(use_masks=True)).validate(scene)


# --- weights and options --------------------------------------------------------------

def test_weights_use_the_pinned_revision(weights):
    LoopMapSfM(LoopMapConfig()).resolve_weights()
    assert weights == [(lm.WEIGHTS_REPO, lm.WEIGHTS_REVISION)]


def test_failed_fetch_is_unavailable(monkeypatch):
    def gated(repo, revision):
        raise OSError("403 Forbidden")
    monkeypatch.setattr(lm, "_checkpoint", gated)
    with pytest.raises(SceneError, match="LOOPMAP_UNAVAILABLE.*gated.*403"):
        LoopMapSfM(LoopMapConfig()).resolve_weights()


@needs_loopmap
def test_default_stopping_is_upstreams():
    from loopmap import AdaptiveStoppingConfig

    assert LoopMapSfM(LoopMapConfig()).stopping() == AdaptiveStoppingConfig()


@needs_loopmap
@pytest.mark.parametrize("raises", [None, ValueError("Predicted depth has nonfinite values.")])
def test_config_reaches_the_mapper(monkeypatch, tmp_path, raises):
    import loopmap
    import torch

    calls = {}

    class Mapper:
        accelerated_inference = memory_efficient_inference = None

        @classmethod
        def from_checkpoint(cls, checkpoint, **kwargs):
            calls["load"] = (checkpoint, kwargs)
            return cls()

        def loop(self, images, adaptive_stopping):
            calls["stop"] = adaptive_stopping
            if raises:
                raise raises
            primary = SimpleNamespace(to_numpy=lambda: {"points": 1})
            return SimpleNamespace(primary=primary, stop_step=3, stopped=True, signals=[0.5, 0.1])

    monkeypatch.setattr(loopmap, "LoopMapper", Mapper)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    for name in ("reset_peak_memory_stats", "empty_cache"):
        monkeypatch.setattr(torch.cuda, name, lambda: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 0)
    method = LoopMapSfM(LoopMapConfig(max_steps=7, stop_cutoff=0.1, accelerate="sparse",
                                      quantize_weights=True))
    if raises:
        with pytest.raises(SceneError, match="LOOPMAP_FAIL: Predicted depth"):
            method._infer(None, tmp_path, {"depth": 24})
    else:
        assert method._infer(None, tmp_path, {"depth": 24}) == ({"points": 1}, 3)
    assert calls["load"] == (tmp_path, {
        "device": "cuda", "model_config": {"depth": 24}, "accelerate": "sparse",
        "memory_efficient": {"quantize_weights": True}})
    assert (calls["stop"].max_steps, calls["stop"].cutoff) == (7, 0.1)


# --- frame map and model --------------------------------------------------------------

@needs_model
def test_points_reproject_in_mixed_original_frames():
    from loopmap.inference import ImageTransform, inference_size_hw

    sizes = [(6240, 4160), (2400, 1600), (6240, 4160), (2400, 1600)]
    hw = inference_size_hw(4160, 6240)
    assert hw == (336, 512)
    to_original = np.stack([lm.network_to_original(
        ImageTransform(Path("x"), (h, w), hw, 1).source_to_inference) for w, h in sizes])
    truth = ring(len(sizes), *hw, f=1400.0)
    rng = np.random.default_rng(1)
    pixels = np.c_[rng.integers(0, 512, 400), rng.integers(0, 336, 400),
                   rng.integers(0, len(sizes), 400)]
    points = truth["points"][pixels[:, 2], pixels[:, 1], pixels[:, 0]]
    rec = lm.build_reconstruction([f"v{i}.jpg" for i in range(4)], sizes, to_original,
                                  truth["camera_to_world"], truth["intrinsics"], points, pixels,
                                  np.zeros((400, 3), np.uint8))
    assert rec.num_points3D() == 400
    assert worst_reprojection(rec) < 1e-6
    for i, size in enumerate(sizes):
        image = rec.images[i + 1]
        camera = rec.cameras[image.camera_id]
        assert (image.name, camera.model.name) == (f"v{i}.jpg", "PINHOLE")
        assert (camera.width, camera.height) == size
        np.testing.assert_allclose(image.projection_center(),
                                   truth["camera_to_world"][i, :3, 3], atol=1e-9)
    # Upstream's (W/2, H/2) is half a network pixel off centre, and stays so.
    np.testing.assert_allclose(rec.cameras[1].params[2:], [3126.09375, 2086.190476], atol=1e-4)


@needs_loopmap
def test_frame_map_matches_the_real_resize(tmp_path):
    """A square drawn on the original lands, after LoopMap's resize, where the map says."""
    from loopmap import load_image_sequence
    from PIL import Image

    for x0, y0 in [(1000, 700), (5000, 3500)]:
        pixels = np.zeros((4160, 6240), dtype=np.uint8)
        pixels[y0 - 60:y0 + 60, x0 - 60:x0 + 60] = 255
        Image.fromarray(pixels).save(tmp_path / "a.png")
        sequence = load_image_sequence([tmp_path / "a.png"])
        net = sequence.images[0, 0].numpy().astype(float)
        rows, cols = np.mgrid[:net.shape[0], :net.shape[1]]
        centroid = [(net * cols).sum() / net.sum(), (net * rows).sum() / net.sum(), 1]
        mapped = lm.network_to_original(sequence.transforms[0].source_to_inference) @ centroid
        np.testing.assert_allclose(mapped[:2], [x0, y0], atol=1.0)


# --- run ------------------------------------------------------------------------------

@needs_model
def test_run_writes_the_standard_scene(tmp_path, weights, monkeypatch, caplog):
    import pycolmap

    names = [f"v{i}.jpg" for i in range(6)]
    scene = write_images(tmp_path / "s", names)
    stub_infer(monkeypatch)
    out = tmp_path / "out"
    stale = out / "sparse" / "0" / "points3D.ply"
    stale.parent.mkdir(parents=True)
    stale.touch()
    with caplog.at_level(logging.INFO):
        result = LoopMapSfM(LoopMapConfig(long_side=96, max_points=500)).run(scene, out)
    assert (out / "images").resolve() == scene.images_dir.resolve()
    rec = pycolmap.Reconstruction(str(out / "sparse" / "0"))
    assert sorted(i.name for i in rec.images.values()) == names
    assert {(c.model.name, c.width, c.height) for c in rec.cameras.values()} == {
        ("PINHOLE", ORIG_W, ORIG_H)}
    assert len(rec.cameras) == 6
    assert (result.num_images, result.num_points) == (6, 500) == (rec.num_reg_images(),
                                                                  rec.num_points3D())
    assert worst_reprojection(rec) < 1e-2
    assert np.array([p.color for p in rec.points3D.values()]).std() > 0
    assert (out / "sparse" / "0" / "points.ply").is_file() and not stale.exists()
    assert "LOOPMAP_DONE 6img 500pts K=5" in caplog.text


@needs_model
def test_subsample_is_seeded(tmp_path, weights, monkeypatch):
    import pycolmap

    scene = write_images(tmp_path / "s", ["a.jpg", "b.jpg"])
    stub_infer(monkeypatch)

    def cloud(tag, seed):
        LoopMapSfM(LoopMapConfig(long_side=96, max_points=50, seed=seed)).run(scene, tmp_path / tag)
        rec = pycolmap.Reconstruction(str(tmp_path / tag / "sparse" / "0"))
        return np.array([rec.points3D[i].xyz for i in sorted(rec.points3D)])
    assert np.array_equal(cloud("x", 1), cloud("y", 1))
    assert not np.array_equal(cloud("x", 1), cloud("z", 2))


@needs_model
def test_no_surviving_point_is_loopmap_fail(tmp_path, weights, monkeypatch):
    scene = write_images(tmp_path / "s", ["a.jpg", "b.jpg"])
    stub_infer(monkeypatch, edit=lambda p: p["points"].fill(np.nan))
    with pytest.raises(SceneError, match="LOOPMAP_FAIL"):
        LoopMapSfM(LoopMapConfig(long_side=96)).run(scene, tmp_path / "out")


@needs_model
def test_filter_edges_drops_a_depth_step(tmp_path, weights, monkeypatch):
    scene = write_images(tmp_path / "s", ["a.jpg", "b.jpg"])

    def step(prediction):  # push the right half of every view twice as far from its camera
        centre = prediction["camera_to_world"][:, None, None, :3, 3]
        half = prediction["points"].shape[2] // 2
        rays = prediction["points"] - centre
        rays[:, :, half:] *= 2
        prediction["points"][:] = centre + rays
    stub_infer(monkeypatch, edit=step)
    counts = {f: LoopMapSfM(LoopMapConfig(long_side=96, filter_edges=f)).run(
        scene, tmp_path / str(f)).num_points for f in (True, False)}
    assert 0 < counts[True] < counts[False] == 2 * 96 * 64


@needs_model
def test_use_masks_keeps_only_object_points(tmp_path, weights, monkeypatch, caplog):
    import pycolmap

    names = [f"v{i}.jpg" for i in range(5)]
    scene = write_images(tmp_path / "s", names, masks=names[:3])
    seen = []
    stub_infer(monkeypatch, seen=seen)
    with caplog.at_level(logging.WARNING):
        LoopMapSfM(LoopMapConfig(long_side=96, use_masks=True)).run(scene, tmp_path / "out")
    assert "discards 2 image(s) with no mask: v3.jpg, v4.jpg" in caplog.text
    assert len(seen[0]) == 3
    rec = pycolmap.Reconstruction(str(tmp_path / "out" / "sparse" / "0"))
    assert sorted(i.name for i in rec.images.values()) == names[:3]
    xy = np.array([p.xy for i in rec.images.values() for p in i.points2D])
    radius = np.linalg.norm(xy - [ORIG_W / 2, ORIG_H / 2], axis=1)
    assert len(xy) and radius.max() < ORIG_H / 3 + 3  # within a network pixel of the disc
    assert (tmp_path / "out" / "masks").is_dir()


@needs_model
def test_mask_input_changes_only_the_background(tmp_path, weights, monkeypatch):
    names = ["a.jpg", "b.jpg"]
    scene = write_images(tmp_path / "s", names, masks=names)
    seen = []
    stub_infer(monkeypatch, seen=seen)
    for mask_input in (False, True):
        LoopMapSfM(LoopMapConfig(long_side=96, use_masks=True, mask_input=mask_input,
                                 mask_fill=0.5)).run(scene, tmp_path / str(mask_input))
    full, blanked = (s.permute(0, 2, 3, 1).numpy() for s in seen)
    inside = lm.network_mask(scene.masks_dir / "a.png", 96, 64)
    assert 0 < inside.mean() < 1
    assert np.array_equal(full[:, inside], blanked[:, inside])
    assert (blanked[:, ~inside] == 0.5).all() and not (full[:, ~inside] == 0.5).all()


# --- CLI ------------------------------------------------------------------------------

def test_cli_exposes_every_field():
    argv = ["sfm", "loopmap", "--scene", "s", "--output", "o"]
    args = build_parser().parse_args([*argv, "--use_masks", "--mask_input", "--mask_fill", "0",
                                      "--no-filter_edges", "--accelerate", "auto",
                                      "--stop_cutoff", "0", "--max_steps", "8"])
    assert {f.name for f in dataclasses.fields(LoopMapConfig)} <= set(vars(args))
    assert LoopMapSfM.from_namespace(args).config == LoopMapConfig(
        use_masks=True, mask_input=True, mask_fill=0.0, filter_edges=False, accelerate="auto",
        stop_cutoff=0.0, max_steps=8)
    assert LoopMapSfM.from_namespace(build_parser().parse_args(argv)).config == LoopMapConfig()
    with pytest.raises(SystemExit):
        build_parser().parse_args([*argv, "--accelerate", "fast"])


def test_sfm_list_includes_loopmap(capsys):
    assert main(["sfm", "--list"]) == 0
    assert "loopmap" in capsys.readouterr().out

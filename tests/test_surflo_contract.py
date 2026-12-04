"""Tier 1 contract tests for the Surflo backend: bad setup, odd inputs, determinism, filter invariants.

Each test names the validation-suite item it covers (U1-U11 in the research notes). None needs a GPU
or a Surflo install: the export stage is replaced by a fake that writes what the real one writes.
"""
import importlib.util
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from augenblick.core.errors import SceneError
from augenblick.core.scene import Scene
from augenblick.eval import surflo_diagnostics as diag
from augenblick.reconstruction.surflo import SurfloBackend, SurfloConfig

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load_script(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _scene(root, sizes, masks=True, split=None, seed=0):
    """A scene with one image per (stem, (w, h)); each mask is a rectangle inside the frame."""
    rng = np.random.default_rng(seed)
    (root / "images").mkdir(parents=True)
    if masks:
        (root / "masks").mkdir()
    for stem, (w, h) in sizes.items():
        Image.fromarray(rng.integers(0, 255, (h, w, 3), dtype=np.uint8)).save(root / "images" / f"{stem}.jpg")
        if masks is True or (isinstance(masks, set) and stem in masks):
            m = np.zeros((h, w), np.uint8)
            m[h // 4: 3 * h // 4, w // 3: 2 * w // 3] = 255
            Image.fromarray(m).save(root / "masks" / f"{stem}.png")
    if split:
        (root / "split.json").write_text(json.dumps(split))
    return Scene(root)


@pytest.fixture
def install(tmp_path):
    """A fake but well-formed Surflo install: directory, checkpoint file, and this interpreter."""
    (tmp_path / "surflo").mkdir()
    (tmp_path / "ckpt.pt").write_bytes(b"0")
    return {"surflo_dir": str(tmp_path / "surflo"), "ckpt": str(tmp_path / "ckpt.pt"), "python": sys.executable}


# --- U1: clear errors for a broken setup, before anything is written --------------------------------

@pytest.mark.parametrize("field, value, flag", [
    ("surflo_dir", "", "--surflo_dir"),
    ("surflo_dir", "/no/such/dir", "--surflo_dir"),
    ("ckpt", "/no/such/ckpt.pt", "--ckpt"),
    ("python", "/no/such/python", "--python"),
    ("n_images", 2, "--n_images"),
    ("n_images", -1, "--n_images"),
    ("min_support", 0.0, "--min_support"),
    ("min_support", 1.5, "--min_support"),
    ("crop_pad", -0.1, "--crop_pad"),
    ("background", 300, "--background"),
])
def test_u1_bad_setup_is_refused_with_the_flag_named(tmp_path, install, field, value, flag):
    scene = _scene(tmp_path / "in", {f"v{i}": (40, 30) for i in range(4)})
    out = tmp_path / "out"
    backend = SurfloBackend(SurfloConfig(**{**install, field: value}))
    with pytest.raises(SceneError, match=flag):
        backend.run(scene, out)
    assert not out.exists()  # refused before the output directory was created


def test_u1_good_setup_passes(install):
    SurfloBackend(SurfloConfig(**install)).check_setup()
    SurfloBackend(SurfloConfig(**{**install, "python": "python3"})).check_setup()  # found on PATH


# --- U2: a scene without masks is padded only and not filtered ---------------------------------------

def test_u2_no_masks_pads_only_and_skips_the_filter(tmp_path, caplog):
    scene = _scene(tmp_path / "in", {"a": (40, 30), "b": (40, 30), "c": (40, 30)}, masks=False)
    out = tmp_path / "out"
    backend = SurfloBackend(SurfloConfig(n_images=0))
    prepared = backend.prepare(scene, out)
    assert not (out / "scene_masks").exists()
    img = np.asarray(Image.open(out / "scene" / "a.jpg"))
    assert img.shape[:2] == (30 + 2 * 4, 40 + 2 * 6)  # 15 % border, rounded per side
    with caplog.at_level(logging.WARNING):
        stages = backend.stages(prepared, out)
    assert len(stages) == 1 and "not mask-filtered" in caplog.text
    assert backend.mesh_path(out).name == "mesh.ply"


# --- U3: some views masked and some not is an error, not a silent mix --------------------------------

def test_u3_partial_masks_are_refused(tmp_path):
    scene = _scene(tmp_path / "in", {"a": (40, 30), "b": (40, 30), "c": (40, 30)}, masks={"a", "b"})
    with pytest.raises(SceneError, match="2 of 3"):
        SurfloBackend(SurfloConfig(n_images=0)).prepare(scene, tmp_path / "out")


# --- U4: portrait, landscape and mixed captures ------------------------------------------------------

def test_u4_mixed_orientation_stages_each_view_in_its_own_frame(tmp_path):
    scene = _scene(tmp_path / "in", {"land": (60, 40), "port": (40, 60), "sq": (50, 50)})
    out = tmp_path / "out"
    SurfloBackend(SurfloConfig(n_images=0)).prepare(scene, out)
    for stem, (w, h) in {"land": (60, 40), "port": (40, 60), "sq": (50, 50)}.items():
        img, mask = Image.open(out / "scene" / f"{stem}.jpg"), Image.open(out / "scene_masks" / f"{stem}.png")
        assert img.size == mask.size == (w + 2 * round(0.15 * w), h + 2 * round(0.15 * h))


def test_u4_clean_script_resamples_a_portrait_mask_to_the_landscape_view_surflo_used(tmp_path):
    clean = _load_script("surflo_clean")
    run, masks = tmp_path / "run", tmp_path / "masks"
    run.mkdir(), masks.mkdir()
    m = np.zeros((600, 400), np.uint8)  # portrait: 400 wide, 600 tall
    m[250:350, 150:250] = 255  # centred, so Surflo's centre crop keeps it
    Image.fromarray(m).save(masks / "p.png")
    cam = {"name": "p", "w2c_refined": np.eye(4).tolist(), "fovx": 1.0, "fovy": 0.7, "width": 518, "height": 350}
    (run / "cameras.json").write_text(json.dumps({"cameras": [cam]}))
    views, out_masks = clean.views_and_masks(run, masks)
    assert out_masks[0].shape == (350, 518)  # rotated to landscape, then Surflo's resize/crop
    assert 0 < out_masks[0].mean() < 0.2


# --- U5: view counts -------------------------------------------------------------------------------

def test_u5_more_views_requested_than_staged_is_an_error(tmp_path):
    scene = _scene(tmp_path / "in", {f"v{i}": (40, 30) for i in range(5)})
    with pytest.raises(SceneError, match="only 5 train views"):
        SurfloBackend(SurfloConfig(n_images=8)).prepare(scene, tmp_path / "out")


def test_u5_view_count_is_checked_on_reuse_too(tmp_path):
    scene = _scene(tmp_path / "in", {f"v{i}": (40, 30) for i in range(5)})
    out = tmp_path / "out"
    SurfloBackend(SurfloConfig(n_images=5)).prepare(scene, out)
    with pytest.raises(SceneError, match="only 5 train views"):
        SurfloBackend(SurfloConfig(n_images=6)).prepare(scene, out)


def test_u5_empty_train_split_is_an_error(tmp_path):
    scene = _scene(tmp_path / "in", {"a": (40, 30)}, split={"train": [], "test": ["a"]})
    with pytest.raises(SceneError, match="no images were staged"):
        SurfloBackend(SurfloConfig(n_images=0)).prepare(scene, tmp_path / "out")


def test_u5_all_views_and_exact_count_are_accepted(tmp_path):
    scene = _scene(tmp_path / "in", {f"v{i}": (40, 30) for i in range(4)})
    SurfloBackend(SurfloConfig(n_images=4)).prepare(scene, tmp_path / "a")
    SurfloBackend(SurfloConfig(n_images=0)).prepare(scene, tmp_path / "b")


# --- U6: staging is deterministic ------------------------------------------------------------------

def test_u6_staging_twice_gives_identical_bytes(tmp_path):
    scene = _scene(tmp_path / "in", {f"v{i}": (64, 48) for i in range(4)})
    for out in ("a", "b"):
        SurfloBackend(SurfloConfig(n_images=0)).prepare(scene, tmp_path / out)
    for sub in ("scene", "scene_masks"):
        for f in sorted((tmp_path / "a" / sub).iterdir()):
            assert f.read_bytes() == (tmp_path / "b" / sub / f.name).read_bytes(), f
    assert (tmp_path / "a" / "staging.json").read_text() == (tmp_path / "b" / "staging.json").read_text()


# --- U7: re-running into an output directory -------------------------------------------------------

def test_u7_rerun_same_settings_reuses_and_does_not_rewrite(tmp_path):
    scene = _scene(tmp_path / "in", {f"v{i}": (40, 30) for i in range(3)})
    out = tmp_path / "out"
    SurfloBackend(SurfloConfig(n_images=0)).prepare(scene, out)
    stamp = {p.name: p.stat().st_mtime_ns for p in (out / "scene").iterdir()}
    SurfloBackend(SurfloConfig(n_images=0, preset="minimal", seed=1)).prepare(scene, out)  # not staging settings
    assert stamp == {p.name: p.stat().st_mtime_ns for p in (out / "scene").iterdir()}


@pytest.mark.parametrize("change", [{"crop": "none"}, {"crop_pad": 0.25}, {"background": 0}])
def test_u7_rerun_with_other_staging_settings_is_refused(tmp_path, change):
    scene = _scene(tmp_path / "in", {f"v{i}": (40, 30) for i in range(3)})
    out = tmp_path / "out"
    SurfloBackend(SurfloConfig(n_images=0)).prepare(scene, out)
    with pytest.raises(SceneError, match="staged with"):
        SurfloBackend(SurfloConfig(n_images=0, **change)).prepare(scene, out)


# --- U8: mask filter edge cases --------------------------------------------------------------------

def _ring(n=6, dist=5.0):
    cams = []
    for a in np.linspace(0, 2 * np.pi, n, endpoint=False):
        centre = np.array([dist * np.cos(a), dist * np.sin(a), 0.0])
        f = -centre / np.linalg.norm(centre)
        right = np.cross(f, [0, 0, 1.0])
        right /= np.linalg.norm(right)
        w2c = np.eye(4)
        w2c[:3, :3] = np.stack([right, np.cross(f, right), f])
        w2c[:3, 3] = -w2c[:3, :3] @ centre
        cams.append({"w2c": w2c, "fovx": 0.8, "fovy": 0.6, "width": 80, "height": 60})
    return cams


def test_u8_min_seen_above_view_count_keeps_nothing():
    cams = _ring(4)
    masks = [np.ones((60, 80), bool)] * 4
    keep = diag.filter_by_masks(np.zeros((10, 3)), cams, masks, min_seen=5)
    assert not keep.any()


def test_u8_points_behind_every_camera_are_never_seen():
    cam = _ring(1)[0]
    behind = (np.linalg.inv(cam["w2c"]) @ np.array([0, 0, -2.0, 1]))[:3]  # 2 units behind the camera
    _, seen = diag.mask_support(behind[None], [cam], [np.ones((60, 80), bool)])
    assert seen[0] == 0


def test_u8_clean_script_refuses_when_every_face_is_removed(tmp_path):
    trimesh = pytest.importorskip("trimesh")
    clean = _load_script("surflo_clean")
    run, masks = tmp_path / "run", tmp_path / "masks"
    run.mkdir(), masks.mkdir()
    cams = _ring(4)
    for i, cam in enumerate(cams):
        Image.fromarray(np.zeros((60, 80), np.uint8)).save(masks / f"v{i}.png")  # empty masks
    (run / "cameras.json").write_text(json.dumps({"cameras": [
        {"name": f"v{i}", "w2c_refined": c["w2c"].tolist(), "fovx": c["fovx"], "fovy": c["fovy"],
         "width": 80, "height": 60} for i, c in enumerate(cams)]}))
    trimesh.Trimesh([[0, 0, 0], [0.1, 0, 0], [0, 0.1, 0]], [[0, 1, 2]]).export(run / "mesh.ply")
    with pytest.raises(SystemExit, match="removed every face"):
        clean.main(["--run", str(run), "--masks", str(masks)])
    assert not (run / "mesh_clean.ply").exists()


# --- U9: the filter does not depend on the frame or scale the cameras are expressed in --------------

def test_u9_filter_is_invariant_to_a_similarity_transform():
    rng = np.random.default_rng(3)
    cams = _ring(8)
    sphere = rng.normal(size=(1500, 3))
    sphere = 0.6 * sphere / np.linalg.norm(sphere, axis=1, keepdims=True)
    points = np.vstack([sphere, rng.uniform(-3, 3, (1500, 3))])
    masks = []
    for cam in cams:
        u, v, _, inside = diag.project(sphere, cam)
        m = np.zeros((60, 80), bool)
        m[v[inside], u[inside]] = True
        masks.append(m)
    keep = diag.filter_by_masks(points, cams, masks)

    a = 0.7
    rot = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    s, t = 3.7, np.array([10.0, -4.0, 2.5])
    moved_points = s * points @ rot.T + t
    moved_cams = []
    for cam in cams:
        r_c, t_c = cam["w2c"][:3, :3], cam["w2c"][:3, 3]
        w2c = np.eye(4)
        w2c[:3, :3] = r_c @ rot.T
        w2c[:3, 3] = s * t_c - r_c @ rot.T @ t
        moved_cams.append({**cam, "w2c": w2c})
    assert np.array_equal(keep, diag.filter_by_masks(moved_points, moved_cams, masks))
    assert 0.2 < keep.mean() < 0.8  # the test discriminates: some kept, some removed


# --- U10: held-out views never reach Surflo, for any split -----------------------------------------

@pytest.mark.parametrize("seed", range(5))
def test_u10_only_train_views_are_staged(tmp_path, seed):
    rng = np.random.default_rng(seed)
    stems = [f"v{i:02d}" for i in range(12)]
    test = sorted(rng.choice(stems, size=int(rng.integers(1, 6)), replace=False).tolist())
    train = [s for s in stems if s not in test]
    scene = _scene(tmp_path / "in", {s: (32, 24) for s in stems}, split={"train": train, "test": test})
    out = tmp_path / "out"
    SurfloBackend(SurfloConfig(n_images=0)).prepare(scene, out)
    assert sorted(p.stem for p in (out / "scene").iterdir()) == train
    assert sorted(p.stem for p in (out / "scene_masks").iterdir()) == train


# --- U11: the filtered mesh is a valid mesh that keeps its colours ---------------------------------

def test_u11_clean_output_is_a_valid_coloured_mesh(tmp_path):
    trimesh = pytest.importorskip("trimesh")
    clean = _load_script("surflo_clean")
    run, masks = tmp_path / "run", tmp_path / "masks"
    run.mkdir(), masks.mkdir()
    cams = _ring(6)
    sphere = trimesh.creation.icosphere(subdivisions=3, radius=0.6)
    far = trimesh.creation.icosphere(subdivisions=1, radius=0.2)
    far.apply_translation([0, 0, 1.6])  # a floater above the specimen, outside every mask
    mesh = trimesh.util.concatenate([sphere, far])
    mesh.visual.vertex_colors = np.tile([200, 100, 50, 255], (len(mesh.vertices), 1)).astype(np.uint8)
    mesh.export(run / "mesh.ply")
    records = []
    for i, cam in enumerate(cams):
        u, v, _, inside = diag.project(sphere.vertices, cam)
        m = np.zeros((60, 80), np.uint8)
        m[v[inside], u[inside]] = 255
        from scipy.ndimage import binary_closing
        m = (binary_closing(m > 0, iterations=3) * 255).astype(np.uint8)
        Image.fromarray(m).save(masks / f"v{i}.png")
        records.append({"name": f"v{i}", "w2c_refined": cam["w2c"].tolist(), "fovx": cam["fovx"],
                        "fovy": cam["fovy"], "width": 80, "height": 60})
    (run / "cameras.json").write_text(json.dumps({"cameras": records}))
    # The staged masks are already at the view size here, so skip Surflo's preprocessing crop.
    clean.diag.surflo_preprocess_box = lambda w, h: (0, 0, w, h)
    clean.main(["--run", str(run), "--masks", str(masks)])

    out = trimesh.load(run / "mesh_clean.ply", process=False)
    assert len(out.faces) > 0 and np.isfinite(out.vertices).all()
    assert out.faces.min() >= 0 and out.faces.max() < len(out.vertices)
    assert out.vertices[:, 2].max() < 1.0  # the floater is gone
    assert len(out.faces) >= 0.8 * len(sphere.faces)  # the specimen is kept
    assert (np.asarray(out.visual.vertex_colors)[:, :3] == [200, 100, 50]).all()
    summary = json.loads((run / "mesh_clean.json").read_text())
    assert summary["faces_before"] == len(mesh.faces) and summary["faces_after"] == len(out.faces)

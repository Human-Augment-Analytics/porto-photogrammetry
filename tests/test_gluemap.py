"""GLUEMAP adapter: install/scene checks, weights, argv, work dir, and model post-processing.

gluemap-demo itself needs a GPU; process.run is mocked and plays its part by writing a
model (a real pycolmap one where post-processing is under test) into --write_path.
"""
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from augenblick.cli.main import build_parser, main
from augenblick.core.errors import BackendError, SceneError
from augenblick.core.scene import Scene
from augenblick.sfm import gluemap as gm
from augenblick.sfm.base import drop_unsupported_frames
from augenblick.sfm.gluemap import GluemapConfig, GluemapSfM


@pytest.fixture
def installed(monkeypatch, tmp_path):
    """Pretend gluemap, pygluemap, vggt and the gluemap-demo script are installed."""
    bindir = tmp_path / "env" / "bin"
    bindir.mkdir(parents=True)
    (bindir / "gluemap-demo").touch()
    monkeypatch.setattr(sys, "executable", str(bindir / "python"))
    monkeypatch.setattr(gm.importlib.util, "find_spec", lambda name: object())
    return bindir / "gluemap-demo"


@pytest.fixture
def weights(monkeypatch, tmp_path):
    """Route the torch/HF fetches into tmp caches, recording every call."""
    torch_dir, hf_dir = tmp_path / "torch_hub", tmp_path / "hf"
    calls = SimpleNamespace(torch=[], hf=[])

    def torch_fetch(url):
        calls.torch.append(url)
        return torch_dir / "checkpoints" / url.rsplit("/", 1)[-1]

    def hf_fetch(repo, filename, revision):
        calls.hf.append((repo, filename, revision))
        return hf_dir / filename

    monkeypatch.setattr(gm, "_torch_checkpoint", torch_fetch)
    monkeypatch.setattr(gm, "_hf_checkpoint", hf_fetch)
    return calls


@pytest.fixture
def node_local(monkeypatch, tmp_path):
    local = tmp_path / "node_local"
    local.mkdir()
    monkeypatch.setenv("TMPDIR", str(local))
    return local


@pytest.fixture
def scene(tmp_path):
    root = tmp_path / "input"
    (root / "images").mkdir(parents=True)
    (root / "masks").mkdir()
    for name in ("a.jpg", "b.JPG", "c.png"):
        (root / "images" / name).touch()
    return Scene(root)


def fake_gluemap(writer):
    """A process.run stand-in that calls writer(write_path, argv) like gluemap-demo would."""
    def run(cmd, cwd=None):
        write_path = Path(cmd[cmd.index("--write_path") + 1])
        write_path.mkdir(parents=True)
        writer(write_path, cmd)
    return Mock(side_effect=run)


def write_ring_model(ring_scene, **kwargs):
    """A ring scene whose model names images by absolute path, as GLUEMAP does."""
    import pycolmap

    root = ring_scene(**kwargs)
    rec = pycolmap.Reconstruction(str(root / "sparse/0"))
    for image in rec.images.values():
        image.name = str(root / "images" / image.name)
    shutil.rmtree(root / "sparse")
    return root, rec


# --- validate -------------------------------------------------------------------------

@pytest.mark.parametrize("module", gm.REQUIRED_MODULES)
def test_missing_module_is_unavailable(scene, installed, monkeypatch, tmp_path, module):
    monkeypatch.setattr(gm.importlib.util, "find_spec",
                        lambda name: None if name == module else object())
    run = Mock()
    monkeypatch.setattr(gm.process, "run", run)
    with pytest.raises(SceneError, match=f"GLUEMAP_UNAVAILABLE: missing {module}"):
        GluemapSfM(GluemapConfig()).run(scene, tmp_path / "out")
    run.assert_not_called()


def test_missing_demo_script_is_unavailable(scene, installed):
    installed.unlink()
    with pytest.raises(SceneError, match="GLUEMAP_UNAVAILABLE: missing .*gluemap-demo"):
        GluemapSfM(GluemapConfig()).validate(scene)


def test_suffix_gluemap_ignores_is_rejected(scene, installed):
    (scene.images_dir / "d.tif").touch()
    with pytest.raises(SceneError, match="suffix GLUEMAP ignores.*d.tif"):
        GluemapSfM(GluemapConfig()).validate(scene)


def test_subdirectory_is_rejected(scene, installed):
    (scene.images_dir / "nested").mkdir()
    with pytest.raises(SceneError, match="must be flat"):
        GluemapSfM(GluemapConfig()).validate(scene)


def test_use_masks_needs_masks(scene, installed):
    GluemapSfM(GluemapConfig()).validate(scene)  # empty masks/ is fine without the flag
    with pytest.raises(SceneError, match="--use_masks needs masks/"):
        GluemapSfM(GluemapConfig(use_masks=True)).validate(scene)


@pytest.mark.parametrize("bad", [{"mask_keep_frac": 1.5}, {"valid_pose_threshold": -0.1},
                                 {"num_neighbors": 0}, {"max_num_tracks": 0}])
def test_out_of_range_config_is_rejected(scene, installed, bad):
    with pytest.raises(ValueError):
        GluemapSfM(GluemapConfig(**bad)).validate(scene)


# --- weights and argv -----------------------------------------------------------------

def test_weights_use_pinned_sources(weights):
    paths = GluemapSfM(GluemapConfig()).resolve_weights()
    assert weights.torch == [gm.VGGT_URL, gm.SALAD_URL, gm.TRACKER_URL]
    assert weights.hf == [(gm.DG_REPO, gm.DG_FILE, gm.DG_REVISION)]
    assert paths["feedforward"].name == "model.pt"
    assert paths["tracker"].name == "vggsfm_v2_tracker.pt"
    for url in (gm.VGGT_URL, gm.TRACKER_URL):
        assert "/resolve/main/" not in url  # a revision, not a moving branch


def test_doppelgangers_weights_not_fetched_when_skipped(weights):
    paths = GluemapSfM(GluemapConfig(skip_doppelgangers=True)).resolve_weights()
    assert weights.hf == [] and "dg" not in paths


def test_torch_checkpoint_lands_in_torch_home(monkeypatch, tmp_path):
    torch = pytest.importorskip("torch")
    monkeypatch.setenv("TORCH_HOME", str(tmp_path / "torch"))
    download = Mock(side_effect=lambda url, dst: Path(dst).write_text("w"))
    monkeypatch.setattr(torch.hub, "download_url_to_file", download)
    path = gm._torch_checkpoint(gm.SALAD_URL)
    assert path == tmp_path / "torch/hub/checkpoints/dino_salad.ckpt" and path.is_file()
    gm._torch_checkpoint(gm.SALAD_URL)
    download.assert_called_once()  # cached on the second call


def test_failed_fetch_is_unavailable_before_running(scene, installed, weights, monkeypatch,
                                                    tmp_path):
    def offline(repo, filename, revision):
        raise OSError("network unreachable")
    monkeypatch.setattr(gm, "_hf_checkpoint", offline)
    run = Mock()
    monkeypatch.setattr(gm.process, "run", run)
    with pytest.raises(SceneError, match="GLUEMAP_UNAVAILABLE: cannot fetch the dg"):
        GluemapSfM(GluemapConfig()).run(scene, tmp_path / "out")
    run.assert_not_called()


def test_default_argv(installed, tmp_path):
    w = {k: tmp_path / k for k in ("feedforward", "retrieval", "tracker", "dg")}
    argv = GluemapSfM(GluemapConfig()).argv(Path("/imgs"), Path("/work"), w)
    assert argv == [
        str(installed),
        "--images_path", "/imgs", "--write_path", "/work/out", "--temp_path", "/work/tmp",
        "--chosen_model", "vggt", "--camera_model", "SIMPLE_PINHOLE",
        "--intrinsics_mode", "SHARED", "--num_neighbors", "100",
        "--num_track_per_img", "1024", "--batch_size", "30", "--valid_pose_threshold", "0.05",
        "--path_feedforward", str(w["feedforward"]), "--path_retrieval", str(w["retrieval"]),
        "--path_tracker", str(w["tracker"]),
        "--no-skip_doppelgangers", "--no-coarse_only",
        "--no-force_load", "--no-is_sequential", "--no-is_multi_sequence",
        "--path_dg", str(w["dg"]),
    ]


def test_argv_with_options(installed, tmp_path):
    w = {k: tmp_path / k for k in ("feedforward", "retrieval", "tracker")}
    config = GluemapConfig(skip_doppelgangers=True, coarse_only=True, max_num_tracks=50000,
                           camera_model="PINHOLE", intrinsics_mode="PER_CAMERA")
    argv = GluemapSfM(config).argv(Path("/imgs"), Path("/work"), w)
    assert "--skip_doppelgangers" in argv and "--coarse_only" in argv
    assert "--path_dg" not in argv
    assert argv[-2:] == ["--max_num_tracks", "50000"]
    assert argv[argv.index("--camera_model") + 1] == "PINHOLE"
    assert argv[argv.index("--intrinsics_mode") + 1] == "PER_CAMERA"


def test_argv_passes_mask_path_only_when_given(installed, tmp_path):
    w = {k: tmp_path / k for k in ("feedforward", "retrieval", "tracker")}
    sfm = GluemapSfM(GluemapConfig())
    assert "--mask_path" not in sfm.argv(Path("/imgs"), Path("/work"), w)
    argv = sfm.argv(Path("/imgs"), Path("/work"), w, Path("/work/masks_colmap"))
    assert argv[-2:] == ["--mask_path", "/work/masks_colmap"]


def test_argv_flags_exist_upstream(installed, tmp_path):
    """Every flag we pass is one gluemap's own parser accepts (skipped until vendored)."""
    cli = pytest.importorskip("gluemap.utils.cli")
    w = {k: tmp_path / k for k in ("feedforward", "retrieval", "tracker", "dg")}
    argv = GluemapSfM(GluemapConfig(max_num_tracks=10)).argv(Path("/i"), Path("/w"), w,
                                                             Path("/m"))
    args = cli.get_args_parser().parse_args(argv[1:])
    assert args.chosen_model == "vggt" and args.force_load is False
    assert args.mask_path == "/m"


# --- run: work dir, copy-out, model selection -----------------------------------------

def test_work_dir_is_node_local_and_removed_and_copied_out_on_failure(
        scene, installed, weights, node_local, monkeypatch, tmp_path):
    def crash(write_path, cmd):
        (write_path / "database_sift.db").write_text("db")
        (write_path / "pairs.txt").write_text("a b")
        raise BackendError("boom", 3)
    run = fake_gluemap(crash)
    monkeypatch.setattr(gm.process, "run", run)
    out = tmp_path / "out"
    with pytest.raises(BackendError):
        GluemapSfM(GluemapConfig()).run(scene, out)
    work = Path(run.call_args.kwargs["cwd"])
    assert node_local in work.parents
    assert list(node_local.iterdir()) == []
    # On failure everything is kept for debugging.
    assert (out / "gluemap/database_sift.db").read_text() == "db"
    assert (out / "gluemap/pairs.txt").is_file()


def test_missing_model_is_gluemap_fail(scene, installed, weights, node_local, monkeypatch,
                                       tmp_path):
    out = tmp_path / "out"
    (out / "gluemap/gluemap_aba").mkdir(parents=True)  # stale, from an earlier run
    (out / "gluemap/gluemap_aba/cameras.bin").write_text("old")

    def no_model(write_path, cmd):
        (write_path / "database_sift.db").write_text("db")
    monkeypatch.setattr(gm.process, "run", fake_gluemap(no_model))
    with pytest.raises(SceneError, match="GLUEMAP_FAIL: no model at .*gluemap_aba"):
        GluemapSfM(GluemapConfig()).run(scene, out)
    # Only the kept outputs are copied on a clean exit, and the stale model is gone.
    assert not (out / "gluemap/database_sift.db").exists()
    assert not (out / "gluemap/gluemap_aba").exists()


def test_run_post_processes_refined_model(ring_scene, installed, weights, node_local,
                                          monkeypatch, tmp_path):
    import pycolmap

    root, rec = write_ring_model(ring_scene, n_views=8)
    # A trackless image of a registered frame, as global positioning can leave behind.
    stray = next(iter(rec.images.values()))
    bare_frame = stray.frame_id
    for idx, point2D in enumerate(stray.points2D):
        if point2D.has_point3D():
            rec.delete_observation(stray.image_id, idx)
    assert stray.num_points3D == 0 and rec.num_points3D() > 0

    def refined(write_path, cmd):
        for sub in ("coarse", "gluemap_aba"):
            (write_path / sub).mkdir()
            rec.write(str(write_path / sub))
        (write_path / "database_merged.db").write_text("db")
        (write_path / "pipeline_timing.pth").write_text("t")
    run = fake_gluemap(refined)
    monkeypatch.setattr(gm.process, "run", run)
    out = tmp_path / "out"
    (out / "sparse/0").mkdir(parents=True)
    (out / "sparse/0/points3D.ply").write_text("stale")

    result = GluemapSfM(GluemapConfig()).run(Scene(root), out)

    model = pycolmap.Reconstruction(str(out / "sparse/0"))
    # Names are basenames under images/; the trackless frame is deregistered, so not written.
    assert sorted(i.name for i in model.images.values()) == sorted(
        p.name for p in (root / "images").iterdir() if p.name != Path(stray.name).name)
    assert bare_frame not in {image.frame_id for image in model.images.values()}
    assert result.num_images == model.num_reg_images() == 7
    assert result.num_points == model.num_points3D() > 0
    colours = np.array([p.color for p in model.points3D.values()])
    assert colours.std() > 0  # recoloured from images/, GLUEMAP leaves them black
    assert not (out / "sparse/0/points3D.ply").exists()
    assert sorted(p.name for p in (out / "gluemap").iterdir()) == [
        "coarse", "gluemap_aba", "pipeline_timing.pth"]
    assert (out / "images").resolve() == (root / "images").resolve()
    assert (out / "masks").resolve() == (root / "masks").resolve()
    assert list(node_local.iterdir()) == []
    images_arg = run.call_args.args[0][run.call_args.args[0].index("--images_path") + 1]
    assert images_arg == str((root / "images").resolve())


def test_coarse_only_reads_coarse(ring_scene, installed, weights, node_local, monkeypatch,
                                  tmp_path):
    root, rec = write_ring_model(ring_scene, n_views=6)

    def coarse(write_path, cmd):
        (write_path / "coarse").mkdir()
        rec.write(str(write_path / "coarse"))
    monkeypatch.setattr(gm.process, "run", fake_gluemap(coarse))
    result = GluemapSfM(GluemapConfig(coarse_only=True)).run(Scene(root), tmp_path / "out")
    assert result.num_images == 6


def test_pointless_coarse_model_keeps_every_pose(ring_scene, installed, weights, node_local,
                                                 monkeypatch, tmp_path):
    # GLUEMAP's coarse/ has poses but no points; dropping trackless frames would empty it.
    root, rec = write_ring_model(ring_scene, n_views=6)
    for point_id in list(rec.points3D):
        rec.delete_point3D(point_id)

    def coarse(write_path, cmd):
        (write_path / "coarse").mkdir()
        rec.write(str(write_path / "coarse"))
    monkeypatch.setattr(gm.process, "run", fake_gluemap(coarse))
    result = GluemapSfM(GluemapConfig(coarse_only=True)).run(Scene(root), tmp_path / "out")
    assert (result.num_images, result.num_points) == (6, 0)


def test_unknown_image_name_is_gluemap_fail(ring_scene, installed, weights, node_local,
                                            monkeypatch, tmp_path):
    root, rec = write_ring_model(ring_scene, n_views=6)
    next(iter(rec.images.values())).name = "/elsewhere/ghost.jpg"

    def refined(write_path, cmd):
        (write_path / "gluemap_aba").mkdir()
        rec.write(str(write_path / "gluemap_aba"))
    monkeypatch.setattr(gm.process, "run", fake_gluemap(refined))
    with pytest.raises(SceneError, match="ghost.jpg.*matches nothing"):
        GluemapSfM(GluemapConfig()).run(Scene(root), tmp_path / "out")


def test_duplicate_basenames_are_gluemap_fail(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    (images / "a.jpg").touch()
    rec = SimpleNamespace(images={1: SimpleNamespace(name="/x/a.jpg"),
                                  2: SimpleNamespace(name="/y/a.jpg")})
    with pytest.raises(SceneError, match="both map to 'a.jpg'"):
        gm._rename_images(rec, images)


# --- masks ----------------------------------------------------------------------------

def test_mask_vote_rules():
    """Only masked images vote; unvoted points stay; the keep fraction is inclusive."""
    def image(xy):
        return SimpleNamespace(camera_id=1, points2D=[SimpleNamespace(xy=p) for p in xy])

    def point(*obs):
        return SimpleNamespace(track=SimpleNamespace(
            elements=[SimpleNamespace(image_id=i, point2D_idx=k) for i, k in obs]))

    # Images 1 and 2 are masked (left half kept); image 3 has no mask.
    images = {1: image([(1.5, 1.5), (7.5, 1.5)]), 2: image([(1.5, 1.5), (7.5, 1.5)]),
              3: image([(7.5, 1.5)])}
    points = {
        10: point((1, 0), (2, 0)),          # in, in       -> keep
        11: point((1, 0), (2, 1)),          # in, out      -> 0.5, keep at keep_frac 0.5
        12: point((1, 1), (2, 1), (3, 0)),  # out, out     -> drop (image 3 does not vote)
        13: point((3, 0)),                  # no votes     -> keep
        14: point((1, 1), (2, 0), (2, 1)),  # out, in, out -> 1/3, drop
    }
    deleted = []
    rec = SimpleNamespace(images=images, points3D=points,
                          cameras={1: SimpleNamespace(width=8, height=4)},
                          delete_point3D=deleted.append)
    mask = np.zeros((4, 8), bool)
    mask[:, :4] = True
    assert gm.filter_points_by_masks(rec, {1: mask, 2: mask}, 0.5) == 2
    assert deleted == [12, 14]


def test_mask_at_other_resolution_is_scaled():
    rec = SimpleNamespace(
        images={1: SimpleNamespace(camera_id=1, points2D=[SimpleNamespace(xy=(70.0, 5.0))])},
        points3D={1: SimpleNamespace(track=SimpleNamespace(
            elements=[SimpleNamespace(image_id=1, point2D_idx=0)]))},
        cameras={1: SimpleNamespace(width=80, height=40)}, delete_point3D=Mock())
    mask = np.zeros((4, 8), bool)
    mask[:, 7] = True  # pixel x=70 of 80 is column 7 of 8
    assert gm.filter_points_by_masks(rec, {1: mask}, 0.5) == 0


def test_use_masks_drops_background_points(ring_scene, installed, weights, node_local,
                                           monkeypatch, tmp_path):
    # The ring's masks cover the ball; outliers far off it project outside most masks.
    root, rec = write_ring_model(ring_scene, n_views=8, outliers=40)
    (root / "masks/v01.png").unlink()  # an unmasked frame stays unconstrained
    total = rec.num_points3D()

    def refined(write_path, cmd):
        (write_path / "gluemap_aba").mkdir()
        rec.write(str(write_path / "gluemap_aba"))
    monkeypatch.setattr(gm.process, "run", fake_gluemap(refined))
    plain = GluemapSfM(GluemapConfig()).run(Scene(root), tmp_path / "plain")
    masked = GluemapSfM(GluemapConfig(use_masks=True)).run(Scene(root), tmp_path / "masked")
    assert plain.num_points == total
    assert total - 40 <= masked.num_points < total


def test_use_masks_hands_gluemap_colmap_named_masks(ring_scene, installed, weights,
                                                    node_local, monkeypatch, tmp_path):
    root, rec = write_ring_model(ring_scene, n_views=4)
    (root / "masks/v02.png").unlink()  # GLUEMAP, like COLMAP, then skips v02
    seen = {}

    def refined(write_path, cmd):
        if "--mask_path" in cmd:
            mask_dir = Path(cmd[cmd.index("--mask_path") + 1])
            seen["masks"] = sorted(p.name for p in mask_dir.iterdir())
            seen["local"] = mask_dir.is_relative_to(node_local)
            seen["linked"] = all(p.is_symlink() for p in mask_dir.iterdir())
        (write_path / "gluemap_aba").mkdir()
        rec.write(str(write_path / "gluemap_aba"))
    monkeypatch.setattr(gm.process, "run", fake_gluemap(refined))
    GluemapSfM(GluemapConfig()).run(Scene(root), tmp_path / "plain")
    assert "masks" not in seen
    GluemapSfM(GluemapConfig(use_masks=True)).run(Scene(root), tmp_path / "masked")
    assert seen == {"masks": ["v01.jpg.png", "v03.jpg.png", "v04.jpg.png"], "local": True,
                    "linked": True}


def test_gluemap_mask_track_filter(ring_scene, tmp_path):
    """The vendored pre-BA filter drops off-mask observations (needs the built pygluemap)."""
    pytest.importorskip("pygluemap")
    refinement = pytest.importorskip("gluemap.controllers.global_refinement")
    import pycolmap

    root = ring_scene(n_views=8, outliers=40)
    rec = pycolmap.Reconstruction(str(root / "sparse/0"))
    mask_dir = tmp_path / "masks_colmap"
    mask_dir.mkdir()
    names = sorted(image.name for image in rec.images.values())
    for name in names[1:]:  # names[0] has no mask and stays unfiltered
        (mask_dir / f"{name}.png").symlink_to(root / "masks" / f"{Path(name).stem}.png")
    masks = refinement.load_colmap_masks(str(mask_dir), names)
    assert sorted(masks) == names[1:]
    unmasked_id = next(i for i, image in rec.images.items() if image.name == names[0])
    unmasked_obs = {idx: p.point3D_id for idx, p in enumerate(rec.images[unmasked_id].points2D)
                    if p.has_point3D()}
    total = rec.num_points3D()

    removed_obs, removed_tracks = refinement.filter_reconstruction_by_masks(rec, masks)
    assert removed_obs > 0 and 0 < removed_tracks <= 40
    assert rec.num_points3D() == total - removed_tracks
    for point in rec.points3D.values():
        assert point.track.length() >= 2
        for elem in point.track.elements:
            image = rec.images[elem.image_id]
            if image.name in masks:
                x, y = image.points2D[elem.point2D_idx].xy
                assert masks[image.name][int(y), int(x)]
    # The unmasked image loses observations only with whole tracks.
    points2D = rec.images[unmasked_id].points2D
    for idx, point3D_id in unmasked_obs.items():
        if point3D_id in rec.points3D:
            assert points2D[idx].point3D_id == point3D_id


def test_gluemap_virtual_filter_drops_off_frame_observations(ring_scene):
    """Virtual observations off the image go, with or without masks; real ones stay."""
    pytest.importorskip("pygluemap")
    refinement = pytest.importorskip("gluemap.controllers.global_refinement")
    import pycolmap

    rec = pycolmap.Reconstruction(str(ring_scene(n_views=8) / "sparse/0"))
    image_id, image = next(iter(rec.images.items()))
    moved = [idx for idx, p in enumerate(image.points2D) if p.has_point3D()][:5]
    for idx in moved:
        image.points2D[idx].xy = np.array([-3.0, 10.0])
    assert all(image.points2D[idx].xy[0] == -3.0 for idx in moved)
    real = pycolmap.Reconstruction(rec)

    assert refinement.filter_reconstruction_by_masks(real, {}) == (0, 0)
    removed_obs, _ = refinement.filter_reconstruction_by_masks(rec, {}, in_frame=True)
    assert removed_obs >= len(moved)
    assert not any(rec.images[image_id].points2D[idx].has_point3D() for idx in moved)
    for point in rec.points3D.values():
        for elem in point.track.elements:
            x, y = rec.images[elem.image_id].points2D[elem.point2D_idx].xy
            camera = rec.cameras[rec.images[elem.image_id].camera_id]
            assert 0 <= x < camera.width and 0 <= y < camera.height


def test_gluemap_skips_images_without_masks(tmp_path):
    pytest.importorskip("pygluemap")
    twoview = pytest.importorskip("gluemap.datasets.twoview")
    images, masks = tmp_path / "images", tmp_path / "masks_colmap"
    images.mkdir()
    masks.mkdir()
    for name in ("a.jpg", "b.jpg", "c.png"):
        (images / name).touch()
    for name in ("a.jpg", "c.png"):
        (masks / f"{name}.png").touch()
    args = SimpleNamespace(images_path=str(images), images_list=None, mask_path=None)
    get = twoview.BaseTwoViewDataset._get_image_list
    full, used = get(None, args)
    assert len(full) == len(used) == 3
    args.mask_path = str(masks)
    full, used = get(None, args)
    assert len(full) == 3
    assert [Path(x).name for x in used] == ["a.jpg", "c.png"]


def test_gluemap_masks_are_downsampled(tmp_path):
    pytest.importorskip("pygluemap")
    refinement = pytest.importorskip("gluemap.controllers.global_refinement")
    from PIL import Image

    mask = np.zeros((1500, 3000), dtype=np.uint8)
    mask[:, 1500:] = 255
    Image.fromarray(mask).save(tmp_path / "big.jpg.png")
    loaded = refinement.load_colmap_masks(str(tmp_path), ["big.jpg", "none.jpg"])
    assert list(loaded) == ["big.jpg"]
    assert loaded["big.jpg"].shape == (512, 1024)
    assert not loaded["big.jpg"][:, :511].any() and loaded["big.jpg"][:, 513:].all()


def test_gluemap_pose_scores_count_only_mask_pixels():
    torch = pytest.importorskip("torch")
    cov = pytest.importorskip("gluemap.estimators.covisibility_extraction")
    # View 1 is shifted half a frame, so only the left half of view 0 stays in frame.
    H, W = 20, 40
    ext = cov.CovisibilityExtraction()
    K = torch.tensor([[W, 0, W / 2], [0, W, H / 2], [0, 0, 1.0]]).expand(1, 2, 3, 3).clone()
    E = torch.eye(4).expand(1, 2, 4, 4).clone()
    E[0, 1, 0, 3] = 0.5
    wp = ext._convert_from_depth_to_world_points(torch.ones(1, 2, H, W, 1), E, K)
    left = torch.zeros(1, H, W, dtype=torch.bool)
    left[..., : W // 2] = True
    assert ext._verify_by_reprojection(wp, E, K)[0][0, 1].item() == pytest.approx(0.5)
    assert ext._verify_by_reprojection(wp, E, K, ref_mask=left)[0][0, 1].item() == pytest.approx(1.0)
    assert ext._verify_by_reprojection(wp, E, K, ref_mask=~left)[0][0, 1].item() == 0.0
    # The inlier mask feeding virtual tracks is unchanged by ref_mask.
    assert torch.equal(ext._verify_by_reprojection(wp, E, K)[1],
                       ext._verify_by_reprojection(wp, E, K, ref_mask=left)[1])


def test_gluemap_star_masks_follow_resize_and_padding(tmp_path):
    torch = pytest.importorskip("torch")
    star = pytest.importorskip("gluemap.datasets.star")
    from PIL import Image

    mask = np.zeros((100, 200), dtype=np.uint8)
    mask[:, 100:] = 255
    Image.fromarray(mask).save(tmp_path / "a.jpg.png")
    ds = star.BaseStarDataset.__new__(star.BaseStarDataset)
    ds.mask_path, ds.images_list = str(tmp_path), ["a.jpg", "b.jpg"]
    # Half-size resize, padded 10 rows on top into a 70 x 100 grid; b.jpg has no mask.
    out = ds._load_masks(np.array([0, 1]), (70, 100), [[0.5, 0.5, 0, 10], [0.5, 0.5, 0, 10]])
    assert out.shape == (2, 70, 100) and out.dtype == torch.bool
    assert not out[0, :10].any() and not out[0, 60:].any()
    assert not out[0, 10:60, :50].any() and out[0, 10:60, 50:].all()
    assert out[1].all()


# --- shared helper and CLI ------------------------------------------------------------

def test_drop_unsupported_frames():
    def image(frame_id, points, has_pose=True):
        return SimpleNamespace(frame_id=frame_id, has_pose=has_pose, num_points3D=points)
    rec = Mock()
    rec.images = {1: image(1, 300), 2: image(2, 0), 3: image(3, 0), 4: image(3, 50),
                  5: image(5, 0, has_pose=False)}
    assert drop_unsupported_frames(rec, "gluemap") == 1
    # Frame 3 keeps a supported image; the unposed image 5 is not registered to begin with.
    assert [c.args for c in rec.deregister_frame.call_args_list] == [(2,)]


def test_cli_exposes_every_field_and_only_vggt():
    import dataclasses

    args = build_parser().parse_args(["sfm", "gluemap", "--scene", "s", "--output", "o",
                                      "--max_num_tracks", "5", "--skip_doppelgangers"])
    config = GluemapSfM.from_namespace(args).config
    assert config.max_num_tracks == 5 and config.skip_doppelgangers
    assert {f.name for f in dataclasses.fields(GluemapConfig)} <= set(vars(args))
    with pytest.raises(SystemExit):
        build_parser().parse_args(["sfm", "gluemap", "--scene", "s", "--output", "o",
                                   "--chosen_model", "pi3"])


def test_sfm_list_includes_gluemap(capsys):
    assert main(["sfm", "--list"]) == 0
    assert "gluemap" in capsys.readouterr().out

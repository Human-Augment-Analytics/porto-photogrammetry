"""GLUEMAP (colmap/gluemap): feed-forward star inference feeding COLMAP-style global mapping.

Runs the vendored src/libs/gluemap's `gluemap-demo` console script as a subprocess, which
isolates its sys.path prepends, torch.distributed init and GPU memory. The run writes into a
node-local work dir (its SQLite databases SIGBUS on Lustre); the model and a few small
artifacts are copied to output_dir/gluemap/, then the model is renamed, recoloured, optionally
mask-filtered, and written to sparse/0/.
"""
import importlib.util
import logging
import math
import os
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar, Literal, Optional

from augenblick.core import process
from augenblick.core.errors import SceneError
from augenblick.core.registry import register_sfm
from augenblick.core.scene import Scene
from augenblick.core.timing import StageTimer
from augenblick.sfm.base import SfMMethod, SfMResult, drop_unsupported_frames, link_dir

logger = logging.getLogger(__name__)

# What GLUEMAP's datasets/utils.get_image_list keeps (it lowercases before matching).
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".bmp", ".tiff")

# Pinned revisions; model.pt and the tracker share the torch-cache files `sfm vggt` loads.
VGGT_URL = ("https://huggingface.co/facebook/VGGT-1B/resolve/"
            "860abec7937da0a4c03c41d3c269c366e82abdf9/model.pt")
TRACKER_URL = ("https://huggingface.co/facebook/VGGSfM/resolve/"
               "643a1eb2069dad9b4cff071960323542477272e3/vggsfm_v2_tracker.pt")
SALAD_URL = "https://github.com/serizba/salad/releases/download/v1.0.0/dino_salad.ckpt"
DG_REPO = "doppelgangers25/doppelgangers_plusplus"
DG_FILE = "checkpoint-dg+visym.pth"
DG_REVISION = "a274834beb3589b5b549d0a4ceed6d9e08fdfe05"

# Copied out of the work dir on success; everything is copied on failure.
KEPT_OUTPUTS = ("gluemap_aba", "coarse", "pairs.txt", "pipeline_timing.pth")
REQUIRED_MODULES = ("gluemap", "pygluemap", "vggt")


@dataclass(frozen=True)
class GluemapConfig:
    """GLUEMAP run parameters; the defaults match upstream's CLI except the backbone."""

    chosen_model: Literal["vggt"] = field(default="vggt", metadata={
        "help": "Feed-forward backbone for star inference (only vggt is vendored)"})
    camera_model: Literal["SIMPLE_PINHOLE", "PINHOLE"] = field(default="SIMPLE_PINHOLE", metadata={
        "help": "COLMAP camera model; GLUEMAP sets no distortion, so pinhole only"})
    intrinsics_mode: Literal["SHARED", "PER_FOLDER", "PER_CAMERA"] = field(default="SHARED", metadata={
        "help": "SHARED: one camera per image shape; PER_CAMERA: one per image"})
    num_neighbors: int = field(default=100, metadata={
        "help": "Retrieval neighbours per image"})
    skip_doppelgangers: bool = field(default=False, metadata={
        "help": "Skip the Doppelgangers++ pair filter and treat every retrieved pair as valid"})
    coarse_only: bool = field(default=False, metadata={
        "help": "Stop after global mapping; use coarse/ instead of the refined gluemap_aba/"})
    num_track_per_img: int = field(default=1024, metadata={
        "help": "VGGSfM tracks queried per image"})
    max_num_tracks: Optional[int] = field(default=None, metadata={
        "help": "Cap on tracks before bundle adjustment (default: unlimited)"})
    batch_size: int = field(default=30, metadata={
        "help": "Pairs per Doppelgangers++ batch"})
    valid_pose_threshold: float = field(default=0.05, metadata={
        "help": "Minimum covisible fraction for a pose to count as valid"})
    use_masks: bool = field(default=False, metadata={
        "help": "Drop 3D points mostly observed outside masks/ (post-hoc; poses are unaffected)"})
    mask_keep_frac: float = field(default=0.5, metadata={
        "help": "With --use_masks, keep a point when at least this fraction of its masked "
                "observations fall inside the mask"})
    keep_workdir: bool = field(default=False, metadata={
        "help": "Copy the whole GLUEMAP write dir (databases, caches) to <output>/gluemap/"})


def _demo_script() -> Path:
    """The gluemap-demo console script installed next to this interpreter."""
    return Path(sys.executable).parent / "gluemap-demo"


def _torch_checkpoint(url: str) -> Path:
    """Path of url's basename under torch's hub checkpoints dir, downloading it if absent."""
    import torch

    path = Path(torch.hub.get_dir()) / "checkpoints" / url.rsplit("/", 1)[-1]
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        logger.info(f"Downloading {url} -> {path}")
        torch.hub.download_url_to_file(url, str(path))
    return path


def _hf_checkpoint(repo: str, filename: str, revision: str) -> Path:
    """Path of a pinned HF Hub file in $HF_HOME, downloading it if absent."""
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(repo, filename, revision=revision))


def _rename_images(reconstruction, images_dir: Path) -> None:
    """Rename GLUEMAP's absolute image paths to names under the flat images_dir.

    Raises:
        SceneError: If a name matches no file under images_dir, or two images map to one.
    """
    available = {p.name for p in images_dir.iterdir() if p.is_file()}
    seen: dict[str, str] = {}
    for image in reconstruction.images.values():
        name = Path(image.name).name
        if name not in available:
            raise SceneError(f"GLUEMAP_FAIL: model image {image.name!r} matches nothing "
                             f"under {images_dir}")
        if name in seen:
            raise SceneError(f"GLUEMAP_FAIL: model images {seen[name]!r} and {image.name!r} "
                             f"both map to {name!r}")
        seen[name] = image.name
        image.name = name


def _load_masks(reconstruction, masks_dir: Path) -> dict:
    """Boolean masks (True = keep) keyed by image id, paired to images by stem."""
    import numpy as np
    from PIL import Image

    by_stem = {p.name.rsplit(".", 1)[0]: p for p in masks_dir.iterdir() if p.is_file()}
    masks = {}
    for image_id, image in reconstruction.images.items():
        path = by_stem.get(Path(image.name).stem)
        if path is not None:
            with Image.open(path) as mask:
                masks[image_id] = np.asarray(mask.convert("L")) > 127
    return masks


def filter_points_by_masks(reconstruction, masks: dict, keep_frac: float) -> int:
    """Delete points whose in-mask fraction of masked observations is below keep_frac.

    Only observations in images with a mask vote; a point with no votes is kept, so frames
    without a mask stay unconstrained. A mask of a different size than its camera is
    sampled at the scaled pixel. Returns the number of points deleted.
    """
    import numpy as np

    xy_cache: dict[int, np.ndarray] = {}
    drop, unvoted = [], 0
    for point_id, point in reconstruction.points3D.items():
        votes = inside = 0
        for element in point.track.elements:
            mask = masks.get(element.image_id)
            if mask is None:
                continue
            if element.image_id not in xy_cache:
                image = reconstruction.images[element.image_id]
                camera = reconstruction.cameras[image.camera_id]
                xy = np.array([p.xy for p in image.points2D], dtype=float).reshape(-1, 2)
                xy_cache[element.image_id] = xy * [mask.shape[1] / camera.width,
                                                   mask.shape[0] / camera.height]
            x, y = xy_cache[element.image_id][element.point2D_idx]
            col, row = math.floor(x), math.floor(y)
            votes += 1
            inside += bool(0 <= row < mask.shape[0] and 0 <= col < mask.shape[1]
                           and mask[row, col])
        if votes == 0:
            unvoted += 1
        elif inside / votes < keep_frac:
            drop.append(point_id)
    for point_id in drop:
        reconstruction.delete_point3D(point_id)
    logger.info(f"[gluemap] mask filter: dropped {len(drop)} point(s); kept {unvoted} "
                f"seen only in unmasked images")
    return len(drop)


def _copy_out(src: Path, dst: Path, everything: bool) -> None:
    """Copy GLUEMAP's write dir (all of it, or only KEPT_OUTPUTS) into dst."""
    if not src.is_dir():
        return
    dst.mkdir(parents=True, exist_ok=True)
    for item in src.iterdir():
        if not everything and item.name not in KEPT_OUTPUTS:
            continue
        if item.is_dir():
            shutil.copytree(item, dst / item.name, dirs_exist_ok=True)
        else:
            shutil.copy2(item, dst / item.name)
    logger.info(f"Copied {'all' if everything else 'kept'} GLUEMAP outputs -> {dst}")


@register_sfm
class GluemapSfM(SfMMethod):
    """Runs gluemap-demo and converts its refined model into the standard scene."""

    name: ClassVar[str] = "gluemap"
    config_cls: ClassVar[type] = GluemapConfig

    def validate(self, scene: Scene) -> None:
        """Check the install, the images layout, the masks and the config, all on CPU."""
        super().validate(scene)
        missing = [m for m in REQUIRED_MODULES if importlib.util.find_spec(m) is None]
        if not _demo_script().is_file():
            missing.append(str(_demo_script()))
        if missing:
            raise SceneError(f"GLUEMAP_UNAVAILABLE: missing {', '.join(missing)}; build "
                             f"src/libs/gluemap into this env (setup_common.sh stage 8c)")
        entries = [p for p in scene.images_dir.iterdir() if not p.name.startswith(".")]
        subdirs = [p.name for p in entries if p.is_dir()]
        if subdirs:
            raise SceneError(f"images/ must be flat (GLUEMAP globs recursively); found "
                             f"{len(subdirs)} subdirectory(ies), e.g. {subdirs[0]}")
        unseen = [p.name for p in entries if p.suffix.lower() not in IMAGE_SUFFIXES]
        if unseen:
            raise SceneError(f"{len(unseen)} file(s) in images/ have a suffix GLUEMAP ignores "
                             f"(accepted: {', '.join(IMAGE_SUFFIXES)}), e.g. {unseen[0]}")
        if self.config.use_masks and not scene.has_masks():
            raise SceneError(f"--use_masks needs masks/, none at {scene.masks_dir}")
        c = self.config
        if min(c.num_neighbors, c.num_track_per_img, c.batch_size) < 1:
            raise ValueError("--num_neighbors, --num_track_per_img and --batch_size must be >= 1")
        if c.max_num_tracks is not None and c.max_num_tracks < 1:
            raise ValueError(f"--max_num_tracks must be >= 1, got {c.max_num_tracks}")
        for flag, value in (("valid_pose_threshold", c.valid_pose_threshold),
                            ("mask_keep_frac", c.mask_keep_frac)):
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"--{flag} must be in [0, 1], got {value}")

    def resolve_weights(self) -> dict[str, Path]:
        """Locate (downloading if absent) every checkpoint the run needs.

        Raises:
            SceneError: GLUEMAP_UNAVAILABLE if any checkpoint cannot be fetched.
        """
        sources = {"feedforward": lambda: _torch_checkpoint(VGGT_URL),
                   "retrieval": lambda: _torch_checkpoint(SALAD_URL),
                   "tracker": lambda: _torch_checkpoint(TRACKER_URL)}
        if not self.config.skip_doppelgangers:
            sources["dg"] = lambda: _hf_checkpoint(DG_REPO, DG_FILE, DG_REVISION)
        weights = {}
        for key, fetch in sources.items():
            try:
                weights[key] = fetch()
            except Exception as exc:  # network, auth and disk errors all mean unavailable
                raise SceneError(f"GLUEMAP_UNAVAILABLE: cannot fetch the {key} checkpoint: "
                                 f"{exc}") from exc
            logger.info(f"  {key} weights: {weights[key]}")
        return weights

    def argv(self, images_dir: Path, work: Path, weights: dict[str, Path]) -> list[str]:
        """The full gluemap-demo command; every flag this adapter owns is explicit."""
        c = self.config

        def switch(flag: str, on: bool) -> str:
            return f"--{flag}" if on else f"--no-{flag}"

        cmd = [
            str(_demo_script()),
            "--images_path", str(images_dir),
            "--write_path", str(work / "out"),
            "--temp_path", str(work / "tmp"),
            "--chosen_model", c.chosen_model,
            "--camera_model", c.camera_model,
            "--intrinsics_mode", c.intrinsics_mode,
            "--num_neighbors", str(c.num_neighbors),
            "--num_track_per_img", str(c.num_track_per_img),
            "--batch_size", str(c.batch_size),
            "--valid_pose_threshold", str(c.valid_pose_threshold),
            "--path_feedforward", str(weights["feedforward"]),
            "--path_retrieval", str(weights["retrieval"]),
            "--path_tracker", str(weights["tracker"]),
            switch("skip_doppelgangers", c.skip_doppelgangers),
            switch("coarse_only", c.coarse_only),
            "--no-force_load", "--no-is_sequential", "--no-is_multi_sequence",
        ]
        if "dg" in weights:
            cmd += ["--path_dg", str(weights["dg"])]
        if c.max_num_tracks is not None:
            cmd += ["--max_num_tracks", str(c.max_num_tracks)]
        return cmd

    def run(self, scene: Scene, output_dir: Path) -> SfMResult:
        """Run GLUEMAP and write its model to output_dir/sparse/0.

        Args:
            scene: Input scene with a flat images/ and optionally masks/.
            output_dir: Directory to write the COLMAP scene into.

        Returns:
            An SfMResult for the post-processed model.

        Raises:
            SceneError: GLUEMAP_UNAVAILABLE before any GPU work, or GLUEMAP_FAIL when the
                run exits cleanly but leaves no usable model.
            BackendError: If gluemap-demo exits non-zero.
        """
        import pycolmap

        self.validate(scene)
        c = self.config
        out_dir = output_dir.resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        images_dir = scene.images_dir.resolve()
        link_dir(images_dir, out_dir / "images")
        if scene.has_masks():
            link_dir(scene.masks_dir.resolve(), out_dir / "masks")
        raw = out_dir / "gluemap"
        # A stale model from an earlier run must not stand in for this one's.
        shutil.rmtree(raw, ignore_errors=True)

        t0 = time.time()
        timer = StageTimer("GLUEMAP to COLMAP Pipeline", 3, {
            "Input": scene.root, "Output": out_dir, "Backbone": c.chosen_model,
            "Doppelgangers++": not c.skip_doppelgangers, "Coarse only": c.coarse_only,
            "Use masks": c.use_masks})
        with timer.stage("Weights"):
            weights = self.resolve_weights()

        work = Path(tempfile.mkdtemp(prefix="gluemap_", dir=os.environ.get("TMPDIR")))
        logger.info(f"GLUEMAP work dir (node-local): {work}")
        succeeded = False
        try:
            with timer.stage("GLUEMAP"):
                process.run(self.argv(images_dir, work, weights), cwd=work)
            succeeded = True
        finally:
            _copy_out(work / "out", raw, everything=c.keep_workdir or not succeeded)
            shutil.rmtree(work, ignore_errors=True)

        model_dir = raw / ("coarse" if c.coarse_only else "gluemap_aba")
        if not model_dir.is_dir() or not any(model_dir.iterdir()):
            raise SceneError(f"GLUEMAP_FAIL: no model at {model_dir}")

        with timer.stage("Post-process"):
            reconstruction = pycolmap.Reconstruction(str(model_dir))
            if reconstruction.num_reg_images() == 0:
                raise SceneError(f"GLUEMAP_FAIL: model at {model_dir} registers no image")
            _rename_images(reconstruction, images_dir)
            if reconstruction.num_points3D() == 0:
                # coarse/ holds poses only; every frame would look unsupported.
                logger.warning(f"[gluemap] model at {model_dir} has no 3D points; kept every "
                               f"pose, and backends needing an init cloud will fail on it")
            else:
                drop_unsupported_frames(reconstruction, self.name)
            if reconstruction.num_reg_images() == 0:
                raise SceneError(f"GLUEMAP_FAIL: no image left registered in {model_dir}")
            reconstruction.extract_colors_for_all_images(str(images_dir))
            if c.use_masks:
                masks = _load_masks(reconstruction, scene.masks_dir)
                logger.info(f"[gluemap] {len(masks)} of {len(reconstruction.images)} model "
                            f"images have a mask")
                filter_points_by_masks(reconstruction, masks, c.mask_keep_frac)
            sparse = out_dir / "sparse" / "0"
            # This stage owns sparse/0; clear files an earlier run (e.g. a .ply) left.
            shutil.rmtree(sparse, ignore_errors=True)
            sparse.mkdir(parents=True)
            reconstruction.write(str(sparse))

        n_img, n_pts = reconstruction.num_reg_images(), reconstruction.num_points3D()
        elapsed = time.time() - t0
        timer.summary({"Images": n_img, "Points": n_pts, "Model": sparse})
        logger.info(f"GLUEMAP_DONE {n_img}img {n_pts}pts in {elapsed:.0f}s -> {out_dir}")
        return SfMResult(output_dir=out_dir, elapsed=elapsed, scene=Scene(out_dir),
                         num_images=n_img, num_points=n_pts)

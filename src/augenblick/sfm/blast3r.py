"""BLASt3R (naver/blast3r): one GPU bundle adjustment over an unposed image set.

Runs BLASt3R's offline pipeline in-process, as scripts/run_offline.py does, and keeps what
that driver throws away: the multi-view tracks and their bundle-adjusted 3D points (a local
patch to run_inference returns them). They become a track-backed COLMAP model whose cameras
and 2D points are mapped from BLASt3R's resized, centre-cropped network frame back to the
original images.
"""
import importlib.util
import logging
import math
import os
import shutil
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar

from augenblick.core.errors import SceneError
from augenblick.core.registry import register_sfm
from augenblick.core.scene import Scene
from augenblick.core.timing import StageTimer
from augenblick.sfm.base import (SfMMethod, SfMResult, drop_unsupported_frames, link_dir,
                                 masks_by_stem)

logger = logging.getLogger(__name__)

# blast3r.image.IMAGE_SUFFIXES: load_scene skips everything else without a word.
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")
PATCH_SIZE = 16
EXIF_ORIENTATION = 0x0112

# Pinned checkpoint revisions; snapshot_download caches them under $HF_HOME.
MATCHER_REPO = "naver/blast3r-matcher"
MATCHER_REVISION = "6fdb6db1db2cd874458dd009fb5f2be0505dbec5"
DEPTH_REPO = "naver/blast3r-depth"
DEPTH_REVISION = "a28c2f67d97f3175639765246b8df2651264be20"

REQUIRED_MODULES = ("blast3r", "asmk", "faiss", "roma", "torch_scatter")
# Compiled by setup.py; extensions/*/__init__.py only warn when these are missing.
EXTENSIONS = (("curope", "cuda_rope"), ("cujac", "ba_with_rigs_cuda_kernels"))

# The base_parser keys run_offline.run consumes itself; the rest go to run_inference.
DRIVER_KEYS = ("images", "output", "name", "ckpt_match", "ckpt_depth", "size", "force_ar",
               "skip_existing", "skip_failures", "export_mode", "seed", "device", "dtype")


@dataclass(frozen=True)
class Blast3rConfig:
    """BLASt3R run parameters; bundle-adjustment settings stay at upstream's published values."""

    size: int = field(default=512, metadata={
        "help": "Long edge fed to the networks (a multiple of 16); the image is then "
                "centre-cropped to multiples of 16"})
    mono_cam: bool = field(default=True, metadata={
        "help": "All images share one camera (one set of intrinsics)"})
    retrieval_mode: str = field(default="coreset_fps_30", metadata={
        "help": "Image retrieval strategy, e.g. coreset_fps_30, topsim, none"})
    num_retrieved_images: int = field(default=40, metadata={
        "help": "Images retrieved as match candidates per query"})
    kpt_spacing: int = field(default=8, metadata={
        "help": "Minimum spacing between keypoints, in network pixels"})
    keep_far_kpts: bool = field(default=False, metadata={
        "help": "Keep tracks whose source image is not the one seeing the point largest; "
                "BLASt3R calls them imprecise, but dropping them can disconnect masked scenes"})
    max_reproj_error: float = field(default=2.0, metadata={
        "help": "Drop an observation reprojecting further than this, in network pixels "
                "(about 12 original pixels each at --size 512 on a 6240-pixel image)"})
    use_masks: bool = field(default=False, metadata={
        "help": "Discard images without a mask, blank the background for retrieval and matching, "
                "and remove matches outside the masks before keypoints are selected"})
    mask_fill: float = field(default=1.0, metadata={
        "help": "With --use_masks, the value the matcher sees off the masks: 1 is white, -1 is "
                "black; -1.1 is BLASt3R's own out-of-range background value"})
    seed: int = field(default=0, metadata={
        "help": "Seed for the retrieval coreset; the BA kernels still use atomics, so runs "
                "are not bit-reproducible"})
    save_scene: bool = field(default=False, metadata={
        "help": "Also write BLASt3R's own scene file (poses, depthmaps) to <output>/blast3r/"})


@dataclass(frozen=True)
class FrameMap:
    """The map from BLASt3R's network frame to one original image size.

    Both frames put pixel centres at +0.5, so a point maps as x_orig = (x_net + off_x) / sx.

    Args:
        width, height: Original image size.
        net_width, net_height: Network (resized, cropped) image size.
        sx, sy: Per-axis resize factors, as PIL applies them.
        off_x, off_y: Crop offsets, in resized pixels.
    """

    width: int
    height: int
    net_width: int
    net_height: int
    sx: float
    sy: float
    off_x: float
    off_y: float

    def to_original(self, xy):
        """Map (..., 2) network-frame points to the original frame."""
        import numpy as np

        return (np.asarray(xy, dtype=float) + [self.off_x, self.off_y]) / [self.sx, self.sy]

    def intrinsics(self, K) -> list[float]:
        """PINHOLE params (fx, fy, cx, cy) in the original frame for a network-frame K."""
        return [K[0][0] / self.sx, K[1][1] / self.sy,
                (K[0][2] + self.off_x) / self.sx, (K[1][2] + self.off_y) / self.sy]

    @property
    def network_frame(self) -> tuple:
        """What the network sees: resized size, crop size and offsets. Image sizes agreeing on
        it are one camera at different resolutions."""
        return (round(self.width * self.sx), round(self.height * self.sy),
                self.net_width, self.net_height, self.off_x, self.off_y)


def frame_map(width: int, height: int, size: int) -> FrameMap:
    """The FrameMap BLASt3R's own preprocessing implies for one image size.

    The crop offsets come from blast3r.image.resize_and_crop's recorded transform, run on a
    blank image. Its scale is the single long-edge factor, but PIL resizes each axis to a
    rounded size, so the per-axis factors use those rounded sizes instead.
    """
    from blast3r.image import resize_and_crop
    from PIL import Image

    crop, C = resize_and_crop(Image.new("RGB", (width, height)), size=size,
                              patch_size=PATCH_SIZE, return_transform=True)
    scale = C[0, 0]
    return FrameMap(width=width, height=height, net_width=crop.size[0], net_height=crop.size[1],
                    sx=int(round(width * scale)) / width, sy=int(round(height * scale)) / height,
                    off_x=float(-C[0, 2]) + 0.0, off_y=float(-C[1, 2]) + 0.0)  # + 0.0: no -0.0


def network_mask(path: Path, fmap: FrameMap):
    """A mask file as a bool (net_height, net_width) array: pixels at least half object.

    The mask follows the image's resize and crop; its own resolution may differ from the image's.
    """
    import numpy as np
    from PIL import Image

    resized = (round(fmap.width * fmap.sx), round(fmap.height * fmap.sy))
    x0, y0 = int(fmap.off_x), int(fmap.off_y)
    with Image.open(path) as mask:
        # Binarise first, so a soft mask keeps the same 127 threshold as the other methods.
        binary = mask.convert("L").point(lambda v: 255 if v > 127 else 0)
    net = binary.resize(resized, Image.Resampling.BOX).crop(
        (x0, y0, x0 + fmap.net_width, y0 + fmap.net_height))
    return np.asarray(net) > 127


def reprojection_inliers(K, cam_from_world, tracks, points, max_error: float):
    """Observations that exist, lie in front of their camera and reproject within max_error.

    All inputs are in the network frame: K (N, 3, 3), cam_from_world (N, 3, 4), tracks
    (P, N, 2) with NaN where unobserved, points (P, 3). Returns (inliers (P, N) bool, the
    reprojection errors of the observed entries).
    """
    import numpy as np

    P, N, _ = tracks.shape
    inliers = np.zeros((P, N), dtype=bool)
    errors = []
    for n in range(N):
        observed = np.isfinite(tracks[:, n]).all(1) & np.isfinite(points).all(1)
        cam = points[observed] @ cam_from_world[n][:, :3].T + cam_from_world[n][:, 3]
        z = cam[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            uv = cam[:, :2] / z[:, None] * [K[n][0, 0], K[n][1, 1]] + [K[n][0, 2], K[n][1, 2]]
            err = np.linalg.norm(uv - tracks[observed, n], axis=1)
        ok = (z > 0) & (err < max_error)
        inliers[np.flatnonzero(observed)[ok], n] = True
        errors.append(err[z > 0])
    return inliers, np.concatenate(errors) if errors else np.zeros(0)


def build_reconstruction(names: list[str], K, cam_from_world, tracks, points,
                         fmaps: list[FrameMap], max_reproj_error: float, shared_camera: bool):
    """A COLMAP model of BLASt3R's output, with cameras and 2D points in the original frame.

    fmaps holds one FrameMap per image. With shared_camera, each image size gets one camera,
    all mapped from the same network intrinsics.

    Observations failing reprojection_inliers are dropped, then tracks left with fewer than
    two views. Every image is registered, including any left with no observation; callers
    drop those with drop_unsupported_frames.

    Returns:
        (reconstruction, stats) with stats holding the observation and track counts.
    """
    import numpy as np
    import pycolmap

    inliers, errors = reprojection_inliers(K, cam_from_world, tracks, points, max_reproj_error)
    observed = int(np.isfinite(tracks).all(-1).sum())
    keep = inliers.sum(1) >= 2
    inliers &= keep[:, None]
    stats = {"tracks_in": len(tracks), "tracks_kept": int(keep.sum()), "obs_in": observed,
             "obs_kept": int(inliers.sum()),
             "median_reproj_net_px": float(np.median(errors)) if len(errors) else math.nan}

    reconstruction = pycolmap.Reconstruction()
    cameras = {}
    point_ids, image_ids, point2d_idx = [], [], []
    for n, (name, fmap) in enumerate(zip(names, fmaps, strict=True)):
        key = (fmap.width, fmap.height) if shared_camera else n
        camera = cameras.get(key)
        if camera is None:
            camera = pycolmap.Camera(model="PINHOLE", width=fmap.width, height=fmap.height,
                                     params=fmap.intrinsics(K[n]), camera_id=n + 1)
            reconstruction.add_camera_with_trivial_rig(camera)
            cameras[key] = camera
        rows = np.flatnonzero(inliers[:, n])
        xy = fmap.to_original(tracks[rows, n])
        image = pycolmap.Image(image_id=n + 1, name=name, camera_id=camera.camera_id)
        image.points2D = pycolmap.Point2DList([pycolmap.Point2D(p) for p in xy])
        pose = pycolmap.Rigid3d(pycolmap.Rotation3d(cam_from_world[n][:, :3]),
                                cam_from_world[n][:, 3])
        reconstruction.add_image_with_trivial_frame(image, pose)
        point_ids.append(rows)
        image_ids.append(np.full(len(rows), n + 1))
        point2d_idx.append(np.arange(len(rows)))

    point_ids, image_ids, point2d_idx = (np.concatenate(a) for a in (point_ids, image_ids,
                                                                      point2d_idx))
    order = np.argsort(point_ids, kind="stable")
    point_ids, image_ids, point2d_idx = point_ids[order], image_ids[order], point2d_idx[order]
    starts = np.flatnonzero(np.r_[True, point_ids[1:] != point_ids[:-1]]) if len(point_ids) else []
    ends = np.r_[starts[1:], len(point_ids)]
    black = np.zeros(3, dtype=np.uint8)
    for start, end in zip(starts, ends):
        track = pycolmap.Track()
        for image_id, idx in zip(image_ids[start:end].tolist(), point2d_idx[start:end].tolist()):
            track.add_element(image_id, idx)
        reconstruction.add_point3D(points[point_ids[start]], track, black)
    return reconstruction, stats


def _checkpoint(repo: str, revision: str) -> Path:
    """Local snapshot dir of a pinned HF Hub repo, downloading it into $HF_HOME if absent."""
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo, revision=revision))


@register_sfm
class Blast3rSfM(SfMMethod):
    """Runs BLASt3R offline and writes its tracks as a COLMAP model in the original frame."""

    name: ClassVar[str] = "blast3r"
    config_cls: ClassVar[type] = Blast3rConfig

    def _missing_install(self) -> list[str]:
        """Modules and compiled extensions this run needs but the env lacks."""
        missing = [m for m in REQUIRED_MODULES if importlib.util.find_spec(m) is None]
        if "blast3r" not in missing:
            package = Path(next(iter(importlib.util.find_spec("blast3r").submodule_search_locations)))
            for sub, ext in EXTENSIONS:
                if not list((package / "extensions" / sub).glob(f"{ext}*.so")):
                    missing.append(f"blast3r/extensions/{sub}/{ext}*.so")
        return missing

    def _paired_images(self, scene: Scene) -> tuple[list[Path], dict[str, Path]]:
        """The images BLASt3R will see and the masks paired to them by stem."""
        images = sorted(p for p in scene.images_dir.iterdir()
                        if p.is_file() and p.name.lower().endswith(IMAGE_SUFFIXES))
        if not self.config.use_masks:
            return images, {}
        masks = masks_by_stem(scene.masks_dir)
        return [p for p in images if p.stem in masks], masks

    def validate(self, scene: Scene) -> None:
        """Check the install, the images, the masks and the config, all on CPU."""
        from PIL import Image

        super().validate(scene)
        c = self.config
        missing = self._missing_install()
        if missing:
            raise SceneError(f"BLAST3R_UNAVAILABLE: missing {', '.join(missing)}; build "
                             f"src/libs/blast3r into this env (setup_common.sh stage 8d)")
        if c.size < PATCH_SIZE or c.size % PATCH_SIZE:
            raise ValueError(f"--size must be a positive multiple of {PATCH_SIZE}, got {c.size}")
        if min(c.num_retrieved_images, c.kpt_spacing) < 1:
            raise ValueError("--num_retrieved_images and --kpt_spacing must be >= 1")
        if not c.max_reproj_error > 0:
            raise ValueError(f"--max_reproj_error must be > 0, got {c.max_reproj_error}")

        if not -1.1 <= c.mask_fill <= 1.1:
            raise ValueError(f"--mask_fill must be in [-1.1, 1.1], got {c.mask_fill}")

        entries = [p for p in scene.images_dir.iterdir() if not p.name.startswith(".")]
        unseen = [p.name for p in entries if not p.name.lower().endswith(IMAGE_SUFFIXES)]
        if unseen:
            raise SceneError(f"{len(unseen)} entry(ies) in images/ are not images BLASt3R reads "
                             f"(accepted: {', '.join(IMAGE_SUFFIXES)}), e.g. {unseen[0]}")
        sizes, rotated = {}, []
        for path in entries:
            with Image.open(path) as image:
                sizes.setdefault(image.size, path.name)
                if image.getexif().get(EXIF_ORIENTATION, 1) != 1:
                    rotated.append(path.name)
        if len(sizes) > 1 and len({frame_map(*s, c.size).network_frame for s in sizes}) > 1:
            raise SceneError(f"BLASt3R needs images that share one network frame (the same aspect "
                             f"ratio); found "
                             f"{', '.join(f'{w}x{h} ({n})' for (w, h), n in sizes.items())}")
        if rotated:
            raise SceneError(f"{len(rotated)} image(s) carry an EXIF orientation other than 1, "
                             f"e.g. {rotated[0]}: BLASt3R rotates them, COLMAP and the "
                             f"splatting loaders do not")
        if c.use_masks:
            if not scene.has_masks():
                raise SceneError(f"--use_masks needs masks/, none at {scene.masks_dir}")
            paired, _ = self._paired_images(scene)
            if len(paired) < 2:
                raise SceneError(f"--use_masks needs at least 2 images with a mask; "
                                 f"{len(paired)} of {len(entries)} have one")

    def inference_options(self) -> dict:
        """run_inference's keyword arguments, defaulted by upstream's own CLI parser."""
        from blast3r.inference.args import base_parser

        c = self.config
        argv = ["--images", "-", "--output", "-", "--size", str(c.size),
                "--kpt_spacing", str(c.kpt_spacing), "--retrieval_mode", c.retrieval_mode,
                "--num_retrieved_images", str(c.num_retrieved_images), "--seed", str(c.seed)]
        if c.mono_cam:
            argv.append("--mono_cam")
        if c.keep_far_kpts:
            argv.append("--keep_far_kpts")
        options = vars(base_parser("blast3r").parse_args(argv))
        for key in DRIVER_KEYS:
            options.pop(key)
        return options

    def resolve_weights(self) -> dict[str, Path]:
        """Snapshot dirs of both pinned checkpoints.

        Raises:
            SceneError: BLAST3R_UNAVAILABLE if either cannot be fetched.
        """
        weights = {}
        for key, repo, revision in (("matcher", MATCHER_REPO, MATCHER_REVISION),
                                    ("depth", DEPTH_REPO, DEPTH_REVISION)):
            try:
                weights[key] = _checkpoint(repo, revision)
            except Exception as exc:  # network, auth and disk errors all mean unavailable
                raise SceneError(f"BLAST3R_UNAVAILABLE: cannot fetch {repo}@{revision[:7]}: "
                                 f"{exc}") from exc
            logger.info(f"  {key} weights: {repo}@{revision[:7]} -> {weights[key]}")
        return weights

    def run(self, scene: Scene, output_dir: Path) -> SfMResult:
        """Run BLASt3R and write its tracks as output_dir/sparse/0.

        Args:
            scene: Input scene with images/ and optionally masks/.
            output_dir: Directory to write the COLMAP scene into.

        Returns:
            An SfMResult for the written model.

        Raises:
            SceneError: BLAST3R_UNAVAILABLE before any GPU work, or BLAST3R_FAIL when the
                run leaves no usable model.
        """
        self.validate(scene)
        c = self.config
        out_dir = output_dir.resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        images_dir = scene.images_dir.resolve()
        link_dir(images_dir, out_dir / "images")
        if scene.has_masks():
            link_dir(scene.masks_dir.resolve(), out_dir / "masks")
        raw = out_dir / "blast3r"
        shutil.rmtree(raw, ignore_errors=True)

        t0 = time.time()
        timer = StageTimer("BLASt3R to COLMAP Pipeline", 4, {
            "Input": scene.root, "Output": out_dir, "Size": c.size, "Mono cam": c.mono_cam,
            "Use masks": c.use_masks})
        with timer.stage("Weights"):
            weights = self.resolve_weights()

        images, masks = self._paired_images(scene)
        subset = None
        try:
            if c.use_masks:
                skipped = sorted({p.name for p in images_dir.iterdir()
                                  if p.name.lower().endswith(IMAGE_SUFFIXES)}
                                 - {p.name for p in images})
                if skipped:
                    logger.warning(f"[blast3r] --use_masks discards {len(skipped)} image(s) with "
                                   f"no mask: {', '.join(skipped)}")
                # load_scene reads one directory, so the kept images are linked into one.
                subset = Path(tempfile.mkdtemp(prefix="blast3r_", dir=os.environ.get("TMPDIR")))
                for path in images:
                    (subset / path.name).symlink_to(path.resolve())
                logger.info(f"[blast3r] {len(images)} masked image(s) linked under {subset}")
            with timer.stage("BLASt3R"):
                result = self._infer(subset or images_dir, masks, weights)
        finally:
            if subset is not None:
                shutil.rmtree(subset, ignore_errors=True)
        names, views, tracks, points, fmaps, summary = result

        with timer.stage("COLMAP model"):
            import numpy as np

            K = np.stack([np.asarray(v["K"], dtype=float) for v in views])
            cam_from_world = np.stack([np.linalg.inv(np.asarray(v["cam2w"], dtype=float))[:3]
                                       for v in views])
            reconstruction, stats = build_reconstruction(
                names, K, cam_from_world, tracks.astype(float), points.astype(float), fmaps,
                c.max_reproj_error, shared_camera=c.mono_cam)
            logger.info(f"[blast3r] tracks {stats['tracks_kept']}/{stats['tracks_in']} kept, "
                        f"observations {stats['obs_kept']}/{stats['obs_in']}; median "
                        f"reprojection {stats['median_reproj_net_px']:.3f} network px")
            if reconstruction.num_points3D() == 0:
                raise SceneError("BLAST3R_FAIL: no track survives the reprojection filter")

        with timer.stage("Post-process"):
            drop_unsupported_frames(reconstruction, self.name)
            if reconstruction.num_reg_images() == 0:
                raise SceneError("BLAST3R_FAIL: no image left registered")
            reconstruction.extract_colors_for_all_images(str(images_dir))
            sparse = out_dir / "sparse" / "0"
            # This stage owns sparse/0; clear files an earlier run (e.g. a .ply) left.
            shutil.rmtree(sparse, ignore_errors=True)
            sparse.mkdir(parents=True)
            reconstruction.write(str(sparse))
            if c.save_scene:
                self._save_scene(raw, names, views, summary)

        n_img, n_pts = reconstruction.num_reg_images(), reconstruction.num_points3D()
        elapsed = time.time() - t0
        timer.summary({"Images": n_img, "Points": n_pts, "Model": sparse})
        logger.info(f"BLAST3R_DONE {n_img}img {n_pts}pts in {elapsed:.0f}s -> {out_dir}")
        return SfMResult(output_dir=out_dir, elapsed=elapsed, scene=Scene(out_dir),
                         num_images=n_img, num_points=n_pts)

    def _infer(self, images_dir: Path, masks: dict[str, Path], weights: dict[str, Path]):
        """Load the models and run BLASt3R on every image in images_dir.

        Returns:
            (names, views, tracks (P, N, 2), points (P, 3), one FrameMap per image, timing
            summary), all network-frame numpy arrays in BLASt3R's view order.
        """
        import numpy as np
        import torch
        from blast3r.inference.loading import load_dataset, load_depth_model, load_match_model
        from blast3r.inference.pipeline import run_inference
        from blast3r.inference.timing import timer as blast3r_timer
        from PIL import Image

        if not torch.cuda.is_available():
            raise SceneError("BLAST3R_UNAVAILABLE: BLASt3R's bundle adjustment needs a CUDA GPU")
        c = self.config
        options = self.inference_options()

        views = next(iter(load_dataset(str(images_dir), size=c.size, force_ar=None,
                                       name=images_dir.name)))
        names = [Path(instance).name for instance in views["instance"]]
        sizes = []
        for name in names:
            with Image.open(images_dir / name) as image:
                sizes.append(image.size)
        by_size = {size: frame_map(*size, c.size) for size in dict.fromkeys(sizes)}
        fmaps = [by_size[size] for size in sizes]
        fmap = fmaps[0]                      # validate() guarantees one shared network frame
        net_h, net_w = (int(v) for v in views["true_shape"][0])
        if (net_w, net_h) != (fmap.net_width, fmap.net_height):
            raise SceneError(f"BLAST3R_FAIL: network frame {net_w}x{net_h} disagrees with the "
                             f"expected {fmap.net_width}x{fmap.net_height}")
        for (width, height), m in by_size.items():
            logger.info(f"[blast3r] {sizes.count((width, height))} images {width}x{height} -> "
                        f"network {net_w}x{net_h} (sx {m.sx:.6f}, sy {m.sy:.6f}, offset "
                        f"{m.off_x:g},{m.off_y:g})")

        net_masks = None
        if c.use_masks:
            net_masks = [torch.from_numpy(network_mask(masks[Path(name).stem], m))
                         for name, m in zip(names, fmaps)]
            cover = [float(m.float().mean()) for m in net_masks]
            logger.info(f"[blast3r] matcher background value {c.mask_fill:g}")
            logger.info(f"[blast3r] masks cover min/median/max {min(cover):.1%}/"
                        f"{float(np.median(cover)):.1%}/{max(cover):.1%} of the network frame")

        depther = load_depth_model(str(weights["depth"]), device="cuda", dtype=torch.float32)
        matcher = load_match_model(str(weights["matcher"]), device="cuda", dtype=torch.float32)()
        if matcher[1] is None:
            raise SceneError("BLAST3R_UNAVAILABLE: the matcher loaded without its retriever "
                             "(asmk or faiss missing); BLASt3R would fall back to weak retrieval")

        torch.manual_seed(c.seed)
        torch.cuda.reset_peak_memory_stats()
        blast3r_timer.reset()
        with blast3r_timer.time("total"):
            out_views, tracks, points = run_inference(
                views, depther, matcher, device="cuda", return_sparse=True,
                masks=net_masks, mask_fill=c.mask_fill, **options)
        summary = blast3r_timer.summary()
        logger.info(f"[blast3r] timing: {summary}")
        logger.info(f"[blast3r] {len(tracks)} tracks; peak GPU memory "
                    f"{torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
        del depther, matcher
        torch.cuda.empty_cache()
        return names, out_views, np.asarray(tracks), np.asarray(points), fmaps, summary

    @staticmethod
    def _save_scene(raw: Path, names: list[str], views: list, summary) -> None:
        """Write BLASt3R's own scene file, as scripts/run_offline.py would."""
        import torch
        from blast3r.inference.results import prepare_results

        raw.mkdir(parents=True, exist_ok=True)
        scene = prepare_results(views, names, extra_data={"timing": summary}, export_mode="full")
        torch.save(scene, raw / "scene.pth")
        logger.info(f"[blast3r] wrote {raw / 'scene.pth'}")

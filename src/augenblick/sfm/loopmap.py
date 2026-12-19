"""LoopMap (facebookresearch/loopmap): looped VGGT-Omega feed-forward SfM.

Same output contract as the DVLT adapter: the network predicts a pose, intrinsics and a depth
map per view, and each 3D point is one unprojected pixel with one observation. Cameras and 2D
points are mapped from LoopMap's resized network frame back to the original images.
"""
import importlib.util
import logging
import math
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar, Literal

from augenblick.core.errors import SceneError
from augenblick.core.registry import register_sfm
from augenblick.core.scene import Scene
from augenblick.core.timing import StageTimer
from augenblick.sfm.base import SfMMethod, SfMResult, link_dir, masks_by_stem

logger = logging.getLogger(__name__)

IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")
PATCH_SIZE = 16
EXIF_ORIENTATION = 0x0112
# Upstream's load_image_sequence rejects anything further from the first image's ratio.
ASPECT_TOLERANCE = 0.01
# Training saw 100K-255K pixels per view; a 3:2 image passes that above this long side.
TRAINED_LONG_SIDE = 608

# Pinned, gated checkpoint; cached under $HF_HOME.
WEIGHTS_REPO = "facebook/loopmap"
WEIGHTS_REVISION = "62fda9617533dc0da792a8ac0062b5fb86dfd051"


@dataclass(frozen=True)
class LoopMapConfig:
    """LoopMap inference parameters; the defaults run the exact (unapproximated) model."""

    long_side: int = field(default=512, metadata={
        "help": "Long edge fed to the network (a multiple of 16); each side is resized to a "
                "multiple of 16, without cropping"})
    max_steps: int = field(default=32, metadata={
        "help": "Most refinement passes to run"})
    stop_cutoff: float = field(default=0.2, metadata={
        "help": "Stop once the latent state changes by less than this between passes; 0 runs "
                "exactly --max_steps passes"})
    accelerate: Literal["off", "auto", "balanced", "sparse", "low_vram"] = field(
        default="off", metadata={
            "help": "Fused kernels and sampled global attention; anything but off approximates "
                    "the model above 53,248 tokens (about 77 images)"})
    quantize_weights: bool = field(default=False, metadata={
        "help": "Store the trunk weights as INT8: less GPU memory, approximate results"})
    use_masks: bool = field(default=False, metadata={
        "help": "Discard images without a mask and drop points outside the masks; the network "
                "still sees the background unless --mask_input"})
    mask_input: bool = field(default=False, metadata={
        "help": "Also blank the background before the network sees it, so the poses follow the "
                "object (needs --use_masks)"})
    mask_fill: float = field(default=1.0, metadata={
        "help": "With --mask_input, the background value: 0 is black, 1 is white"})
    filter_edges: bool = field(default=True, metadata={
        "help": "Drop points on depth and normal edges, where silhouettes smear into space"})
    max_points: int = field(default=100_000, metadata={
        "help": "Randomly subsample the point cloud to at most this many points"})
    seed: int = field(default=42, metadata={
        "help": "Seed for the point subsample; the network itself samples nothing by default"})


def network_mask(path: Path, net_width: int, net_height: int):
    """A mask file as a bool (net_height, net_width) array: pixels at least half object."""
    import numpy as np
    from PIL import Image

    with Image.open(path) as mask:
        # Binarise first, so a soft mask keeps the same 127 threshold as the other methods.
        binary = mask.convert("L").point(lambda v: 255 if v > 127 else 0)
    return np.asarray(binary.resize((net_width, net_height), Image.Resampling.BOX)) > 127


def network_to_original(source_to_inference):
    """The 3x3 map from LoopMap's network pixels to COLMAP pixels of the original image.

    LoopMap puts pixel centres at integers in both frames, COLMAP at +0.5. Per axis this is
    x = (u + 0.5) / s, and it applies to K and to 2D points alike.
    """
    import numpy as np

    to_colmap = np.array([[1.0, 0, 0.5], [0, 1.0, 0.5], [0, 0, 1.0]])
    return to_colmap @ np.linalg.inv(np.asarray(source_to_inference, dtype=float))


def build_reconstruction(names: list[str], sizes: list[tuple[int, int]], to_original,
                         camera_to_world, intrinsics, points, pixels, colors):
    """A COLMAP model with one PINHOLE camera per image, in the original image frame.

    Args:
        names: Image file names, in view order.
        sizes: Original (width, height) per view.
        to_original: (V, 3, 3) maps from network to original COLMAP pixels.
        camera_to_world: (V, 4, 4) poses.
        intrinsics: (V, 3, 3) network-frame intrinsics.
        points: (P, 3) world points.
        pixels: (P, 3) network-frame x, y and view index of each point.
        colors: (P, 3) uint8 colours.
    """
    import numpy as np
    from vggt.dependency.np_to_pycolmap import batch_np_matrix_to_pycolmap_wo_track

    c2w = np.asarray(camera_to_world, dtype=float)
    R = c2w[:, :3, :3].transpose(0, 2, 1)
    t = -np.einsum("vij,vj->vi", R, c2w[:, :3, 3])
    to_original = np.asarray(to_original, dtype=float)
    K = to_original @ np.asarray(intrinsics, dtype=float)

    view = np.asarray(pixels)[:, 2].astype(int)
    uv1 = np.c_[np.asarray(pixels, dtype=float)[:, :2], np.ones(len(view))]
    xyf = np.c_[np.einsum("pij,pj->pi", to_original[view], uv1)[:, :2], view]

    # The writer takes one image size and names images itself, so both are set afterwards.
    reconstruction = batch_np_matrix_to_pycolmap_wo_track(
        np.asarray(points, dtype=float), xyf, colors, np.concatenate([R, t[..., None]], axis=-1),
        K, np.array(sizes[0]), shared_camera=False, camera_type="PINHOLE")
    for image_id, image in reconstruction.images.items():
        image.name = names[image_id - 1]
        camera = reconstruction.cameras[image.camera_id]
        camera.width, camera.height = sizes[image_id - 1]
    return reconstruction


def _checkpoint(repo: str, revision: str) -> tuple[Path, dict | None]:
    """Local weights file and model config of a pinned HF Hub repo, downloaded if absent."""
    from loopmap.models.loopmap import resolve_pretrained_checkpoint

    return resolve_pretrained_checkpoint(repo, revision=revision)


@register_sfm
class LoopMapSfM(SfMMethod):
    """Runs LoopMap once over all images and writes its output as a COLMAP model."""

    name: ClassVar[str] = "loopmap"
    config_cls: ClassVar[type] = LoopMapConfig

    def _paired_images(self, scene: Scene) -> tuple[list[Path], dict[str, Path]]:
        """The images LoopMap will see and, with --use_masks, the masks paired by stem."""
        images = sorted(p for p in scene.images_dir.iterdir()
                        if p.is_file() and p.name.lower().endswith(IMAGE_SUFFIXES))
        if not self.config.use_masks:
            return images, {}
        masks = masks_by_stem(scene.masks_dir)
        return [p for p in images if p.stem in masks], masks

    def validate(self, scene: Scene) -> None:
        """Check the install, the config, the images and the masks, all on CPU."""
        from PIL import Image

        super().validate(scene)
        if importlib.util.find_spec("loopmap") is None:
            raise SceneError("LOOPMAP_UNAVAILABLE: loopmap is not installed; install "
                             "src/libs/loopmap into this env (setup_common.sh stage 4)")
        c = self.config
        if c.long_side < PATCH_SIZE or c.long_side % PATCH_SIZE:
            raise ValueError(f"--long_side must be a positive multiple of {PATCH_SIZE}, "
                             f"got {c.long_side}")
        if c.max_steps < 1 or c.max_points < 1:
            raise ValueError("--max_steps and --max_points must be >= 1")
        if not (math.isfinite(c.stop_cutoff) and c.stop_cutoff >= 0):
            raise ValueError(f"--stop_cutoff must be >= 0, got {c.stop_cutoff}")
        if not 0.0 <= c.mask_fill <= 1.0:
            raise ValueError(f"--mask_fill must be in [0, 1], got {c.mask_fill}")
        if c.mask_input and not c.use_masks:
            raise ValueError("--mask_input needs --use_masks")
        if c.long_side > TRAINED_LONG_SIDE:
            logger.warning(f"--long_side {c.long_side} is beyond the image sizes LoopMap was "
                           f"trained on (about {TRAINED_LONG_SIDE}); proceeding")

        entries = [p for p in scene.images_dir.iterdir() if not p.name.startswith(".")]
        unseen = [p.name for p in entries if not p.name.lower().endswith(IMAGE_SUFFIXES)]
        if unseen:
            raise SceneError(f"{len(unseen)} entry(ies) in images/ are not images this method "
                             f"reads (accepted: {', '.join(IMAGE_SUFFIXES)}), e.g. {unseen[0]}")
        if c.use_masks and not scene.has_masks():
            raise SceneError(f"--use_masks needs masks/, none at {scene.masks_dir}")
        images, _ = self._paired_images(scene)
        if c.use_masks and len(images) < 2:
            raise SceneError(f"--use_masks needs at least 2 images with a mask; "
                             f"{len(images)} of {len(entries)} have one")

        first, rotated = None, []
        for path in images:
            with Image.open(path) as image:
                width, height = image.size
                if image.getexif().get(EXIF_ORIENTATION, 1) != 1:
                    rotated.append(path.name)
            first = first or (path.name, width, height)
            if not math.isclose(first[1] / first[2], width / height, rel_tol=ASPECT_TOLERANCE):
                raise SceneError(f"LoopMap needs one aspect ratio; {path.name} is "
                                 f"{width}x{height} but {first[0]} is {first[1]}x{first[2]}")
        if rotated:
            raise SceneError(f"{len(rotated)} image(s) carry an EXIF orientation other than 1, "
                             f"e.g. {rotated[0]}: LoopMap rotates them, COLMAP and the "
                             f"splatting loaders do not")

    def resolve_weights(self) -> tuple[Path, dict | None]:
        """The pinned weights file and its model config.

        Raises:
            SceneError: LOOPMAP_UNAVAILABLE if they cannot be fetched.
        """
        try:
            weights, model_config = _checkpoint(WEIGHTS_REPO, WEIGHTS_REVISION)
        except Exception as exc:  # network, auth and disk errors all mean unavailable
            raise SceneError(f"LOOPMAP_UNAVAILABLE: cannot fetch {WEIGHTS_REPO}@"
                             f"{WEIGHTS_REVISION[:7]} (a gated repo: request access, then "
                             f"`hf auth login`): {exc}") from exc
        logger.info(f"  weights: {WEIGHTS_REPO}@{WEIGHTS_REVISION[:7]} -> {weights}")
        return weights, model_config

    def mapper_options(self) -> dict:
        """The schedule arguments of LoopMapper.from_checkpoint."""
        return {"accelerate": self.config.accelerate,
                "memory_efficient": {"quantize_weights": self.config.quantize_weights}}

    def stopping(self):
        """The stopping rule, with upstream's criterion and patience."""
        from loopmap import AdaptiveStoppingConfig

        return AdaptiveStoppingConfig(cutoff=self.config.stop_cutoff,
                                      max_steps=self.config.max_steps)

    def run(self, scene: Scene, output_dir: Path) -> SfMResult:
        """Run LoopMap and write its cameras and points as output_dir/sparse/0.

        Args:
            scene: Input scene with images/ and optionally masks/.
            output_dir: Directory to write the COLMAP scene into.

        Returns:
            An SfMResult for the written model.

        Raises:
            SceneError: LOOPMAP_UNAVAILABLE before inference, or LOOPMAP_FAIL when the network
                or the point filters leave no usable model.
        """
        self.validate(scene)
        import numpy as np
        import trimesh
        from loopmap import load_image_sequence
        from loopmap.utils.edges import non_edge_masks
        from vggt.utils.helper import create_pixel_coordinate_grid, randomly_limit_trues

        c = self.config
        out_dir = output_dir.resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        link_dir(scene.images_dir.resolve(), out_dir / "images")
        if scene.has_masks():
            link_dir(scene.masks_dir.resolve(), out_dir / "masks")
        sparse = out_dir / "sparse" / "0"

        t0 = time.time()
        timer = StageTimer("LoopMap to COLMAP Pipeline", 4, {
            "Input": scene.root, "Output": out_dir, "Long side": c.long_side,
            "Accelerate": c.accelerate, "INT8 weights": c.quantize_weights,
            "Use masks": c.use_masks, "Mask input": c.mask_input})
        with timer.stage("Weights"):
            weights, model_config = self.resolve_weights()

        with timer.stage("Images"):
            paths, masks = self._paired_images(scene)
            if c.use_masks:
                kept = set(paths)
                skipped = sorted(p.name for p in scene.images_dir.iterdir()
                                 if p.name.lower().endswith(IMAGE_SUFFIXES) and p not in kept)
                if skipped:
                    logger.warning(f"[loopmap] --use_masks discards {len(skipped)} image(s) with "
                                   f"no mask: {', '.join(skipped)}")
            sequence = load_image_sequence(paths, long_side=c.long_side)
            images = sequence.images
            height, width = images.shape[-2:]
            logger.info(f"[loopmap] {len(paths)} images at network {width}x{height}")
            colors = (images.permute(0, 2, 3, 1).numpy() * 255).round().astype(np.uint8)
            inside = None
            if c.use_masks:
                inside = np.stack([network_mask(masks[p.stem], width, height) for p in paths])
                cover = inside.mean(axis=(1, 2))
                logger.info(f"[loopmap] masks cover min/median/max {cover.min():.1%}/"
                            f"{np.median(cover):.1%}/{cover.max():.1%} of the network frame")
            if c.mask_input:
                images = images.permute(0, 2, 3, 1).contiguous()
                images.numpy()[~inside] = c.mask_fill
                images = images.permute(0, 3, 1, 2).contiguous()
                logger.info(f"[loopmap] background set to {c.mask_fill:g} for the network")

        with timer.stage("LoopMap"):
            prediction, passes = self._infer(images, weights, model_config)

        with timer.stage("COLMAP model"):
            points, c2w = prediction["points"], prediction["camera_to_world"]
            keep = np.isfinite(points).all(axis=-1)
            if inside is not None:
                keep &= inside
            if c.filter_edges:
                keep &= non_edge_masks(points, c2w)
            logger.info(f"[loopmap] {keep.mean():.1%} of pixels are point candidates")
            if not keep.any():
                raise SceneError("LOOPMAP_FAIL: no pixel survives the point filters")
            bare = [p.name for p, k in zip(paths, keep) if not k.any()]
            if bare:
                logger.warning(f"[loopmap] {len(bare)} image(s) contribute no points: "
                               f"{', '.join(bare)}")
            np.random.seed(c.seed)  # randomly_limit_trues draws from numpy's global state
            keep = randomly_limit_trues(keep, c.max_points)
            cloud, cloud_colors = points[keep], colors[keep]
            pixels = create_pixel_coordinate_grid(len(paths), height, width)[keep]

            reconstruction = build_reconstruction(
                names=[p.name for p in paths],
                sizes=[(t.source_hw[1], t.source_hw[0]) for t in sequence.transforms],
                to_original=np.stack([network_to_original(t.source_to_inference)
                                      for t in sequence.transforms]),
                camera_to_world=c2w, intrinsics=prediction["intrinsics"],
                points=cloud, pixels=pixels, colors=cloud_colors)
            focal = np.array([cam.params[:2] for cam in reconstruction.cameras.values()])
            logger.info(f"[loopmap] focal median fx {np.median(focal[:, 0]):.0f}, fy "
                        f"{np.median(focal[:, 1]):.0f}; range {focal.min():.0f}-{focal.max():.0f}")
            # This stage owns sparse/0; clear files an earlier run (e.g. a hull .ply) left.
            shutil.rmtree(sparse, ignore_errors=True)
            sparse.mkdir(parents=True)
            reconstruction.write(str(sparse))
            trimesh.PointCloud(cloud, colors=cloud_colors).export(sparse / "points.ply")

        n_img, n_pts = reconstruction.num_reg_images(), reconstruction.num_points3D()
        elapsed = time.time() - t0
        timer.summary({"Images": n_img, "Points": n_pts, "Model": sparse})
        logger.info(f"LOOPMAP_DONE {n_img}img {n_pts}pts K={passes} in {elapsed:.0f}s -> {out_dir}")
        return SfMResult(output_dir=out_dir, elapsed=elapsed, scene=Scene(out_dir),
                         num_images=n_img, num_points=n_pts)

    def _infer(self, images, weights: Path, model_config: dict | None) -> tuple[dict, int]:
        """Load the model and run the refinement loop on one image tensor (V, 3, H, W).

        Returns:
            (prediction, passes): the stop pass's numpy camera_to_world, intrinsics, depth and
            points in the network frame, and the number of passes it took.
        """
        import torch
        from loopmap import LoopMapper

        if not torch.cuda.is_available():
            raise SceneError("LOOPMAP_UNAVAILABLE: LoopMap needs a CUDA GPU")
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        mapper = LoopMapper.from_checkpoint(weights, device="cuda", model_config=model_config,
                                            **self.mapper_options())
        logger.info(f"[loopmap] model loaded in {time.time() - t0:.1f}s")
        # The resolved schedules, since upstream falls back to other backends silently.
        logger.info(f"[loopmap] acceleration: {mapper.accelerated_inference}")
        logger.info(f"[loopmap] memory: {mapper.memory_efficient_inference}")

        t0 = time.time()
        try:
            result = mapper.loop(images, adaptive_stopping=self.stopping())
        except ValueError as exc:  # upstream's check for nonfinite depth or cameras
            raise SceneError(f"LOOPMAP_FAIL: {exc}") from exc
        prediction, passes = result.primary.to_numpy(), result.stop_step
        signals = " ".join(f"{float(s):.3f}" for s in result.signals)
        logger.info(f"[loopmap] {passes} passes in {time.time() - t0:.1f}s; peak GPU memory "
                    f"{torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
        logger.info(f"[loopmap] change per pass from pass 2: {signals}")
        if not result.stopped and self.config.stop_cutoff > 0:
            logger.warning(f"[loopmap] still changing after --max_steps {self.config.max_steps}; "
                           f"using the last pass")
        del mapper, result
        torch.cuda.empty_cache()
        return prediction, passes

"""Mask-restricted COLMAP SfM via pycolmap: extract, match, map, keep the best model."""
import logging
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
from augenblick.sfm.base import SfMMethod, SfMResult

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ColmapConfig:
    """Feature extraction parameters for the COLMAP SfM run."""

    max_image_size: int = field(default=2400, metadata={"help": "Max image dimension for SIFT"})
    camera_model: str = field(default="SIMPLE_PINHOLE", metadata={"help": "COLMAP camera model"})


@register_sfm
class ColmapSfM(SfMMethod):
    """Runs SIFT extraction, exhaustive matching, and incremental mapping through pycolmap."""

    name: ClassVar[str] = "colmap"
    config_cls: ClassVar[type] = ColmapConfig

    def _map(self, pycolmap, db_path: str, image_path: str, output_path: str):
        options = pycolmap.IncrementalPipelineOptions()
        options.num_threads = len(os.sched_getaffinity(0))
        return pycolmap.incremental_mapping(db_path, image_path, output_path, options=options)

    def run(self, scene: Scene, output_dir: Path) -> SfMResult:
        """Reconstruct the scene and write the largest model to output_dir/sparse/0.

        Args:
            scene: Input scene with images/ and optionally masks/.
            output_dir: Directory to write the COLMAP scene into.

        Returns:
            An SfMResult for the selected best model.

        Raises:
            SceneError: If COLMAP reconstructs no model at all.
        """
        import pycolmap

        self.validate(scene)
        t0 = time.time()
        out_dir = output_dir.resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        if not (out_dir / "images").exists():
            os.symlink(scene.images_dir, out_dir / "images")
        if scene.has_masks() and not (out_dir / "masks").exists():
            os.symlink(scene.masks_dir, out_dir / "masks")

        mask_dir = scene.link_colmap_masks(out_dir / "masks_colmap")
        mask_path = str(mask_dir) if mask_dir else None

        # SQLite memory-maps its WAL index (database.db-shm); on Lustre (/blue) that mapping
        # can fault, killing extraction with SIGBUS inside OpenSqliteDatabase. Build the
        # database on node-local disk and copy it to the output once mapping is done.
        final_db = out_dir / "database.db"
        for stale in (final_db, out_dir / "database.db-wal", out_dir / "database.db-shm"):
            if stale.exists():
                stale.unlink()
        work = Path(tempfile.mkdtemp(prefix=f"{self.name}_db_", dir=os.environ.get("TMPDIR")))
        db_path = str(work / "database.db")
        try:
            return self._reconstruct(pycolmap, scene, out_dir, db_path, mask_path, t0)
        finally:
            if os.path.exists(db_path):
                shutil.copy2(db_path, final_db)
            shutil.rmtree(work, ignore_errors=True)

    def _drop_unsupported(self, reconstruction) -> None:
        """Deregister frames whose images observe no 3D point.

        Global positioning places such images with nothing constraining them (seen at 1e6
        model units on a mandible). Splatting backends size their scene from the camera
        spread, so one stray camera wrecks training. Incremental mapping never leaves any.
        """
        frames: dict[int, list] = {}
        for image in reconstruction.images.values():
            if image.has_pose:
                frames.setdefault(image.frame_id, []).append(image)
        bare = [frame_id for frame_id, images in frames.items()
                if all(image.num_points3D == 0 for image in images)]
        for frame_id in bare:
            reconstruction.deregister_frame(frame_id)
        if bare:
            logger.warning(f"[{self.name}] dropped {len(bare)} frame(s) with no 3D points")

    def _reconstruct(self, pycolmap, scene: Scene, out_dir: Path, db_path: str,
                     mask_path: str | None, t0: float) -> SfMResult:
        """Extract, match and map into db_path, writing the best model to out_dir/sparse/0."""
        ro = pycolmap.ImageReaderOptions()
        if mask_path:
            ro.mask_path = mask_path
        ro.camera_model = self.config.camera_model
        eo = pycolmap.FeatureExtractionOptions()
        eo.max_image_size = self.config.max_image_size
        n_threads = len(os.sched_getaffinity(0))
        eo.num_threads = n_threads
        mo = pycolmap.FeatureMatchingOptions()
        mo.num_threads = n_threads
        logger.info(f"[{self.name}] {n_threads} thread(s) per stage")

        t = time.time()
        pycolmap.extract_features(db_path, str(out_dir / "images"),
                                  camera_mode=pycolmap.CameraMode.PER_IMAGE,
                                  reader_options=ro, extraction_options=eo)
        logger.info(f"[{self.name}] extraction {time.time()-t:.0f}s")

        t = time.time()
        pycolmap.match_exhaustive(db_path, matching_options=mo)
        logger.info(f"[{self.name}] matching {time.time()-t:.0f}s")

        t = time.time()
        maps_dir = out_dir / "sparse"
        maps_dir.mkdir(exist_ok=True)
        recs = self._map(pycolmap, db_path, str(out_dir / "images"), str(maps_dir))
        logger.info(f"[{self.name}] mapping {time.time()-t:.0f}s -> {len(recs)} model(s)")

        if not recs:
            raise SceneError(f"{self.name.upper()}_FAIL: no model reconstructed")

        best_id = max(recs, key=lambda k: recs[k].num_reg_images())
        best = recs[best_id]
        self._drop_unsupported(best)
        logger.info(f"[{self.name}] best model {best_id}: {best.num_reg_images()} images, "
                    f"{best.num_points3D()} points")

        final = maps_dir / "0"
        final.mkdir(exist_ok=True)
        best.write(str(final))
        elapsed = time.time() - t0
        logger.info(f"{self.name.upper()}_DONE {best.num_reg_images()}img {best.num_points3D()}pts "
                    f"in {elapsed:.0f}s -> {out_dir}")

        return SfMResult(
            output_dir=out_dir,
            elapsed=elapsed,
            scene=Scene(out_dir),
            num_images=best.num_reg_images(),
            num_points=best.num_points3D(),
        )

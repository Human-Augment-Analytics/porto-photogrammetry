"""Shared shape of the SfM methods, and the refiner variant that needs an existing model."""
import logging
import os
from abc import abstractmethod
from dataclasses import dataclass, field
from pathlib import Path

from augenblick.core.method import Method, SceneInputMixin, StageResult
from augenblick.core.scene import Scene

logger = logging.getLogger(__name__)


def link_dir(src: Path, dst: Path) -> None:
    """Symlink dst -> src, replacing a stale link left by an earlier run."""
    # lexists, not exists: a link dangling from a moved scene still blocks os.symlink.
    if dst.is_symlink():
        dst.unlink()
    elif os.path.lexists(dst):
        logger.warning("%s exists and is not a symlink; leaving it in place", dst)
        return
    os.symlink(src, dst)
    logger.info("Linked %s -> %s", dst, src)


def masks_by_stem(masks_dir: Path) -> dict[str, Path]:
    """Masks in masks_dir keyed by stem, the key an image's own stem looks up.

    The repo's masks are named after the image stem (masks/IMG_1.png for images/IMG_1.jpg).
    COLMAP-named masks (IMG_1.jpg.png) key as 'IMG_1.jpg' and so pair with nothing.
    """
    return {p.name.rsplit(".", 1)[0]: p for p in masks_dir.iterdir() if p.is_file()}


def drop_unsupported_frames(reconstruction, label: str) -> int:
    """Deregister frames whose images observe no 3D point, returning how many were dropped.

    Global mappers place such images with nothing constraining them (seen at 1e6 model
    units on a mandible). Splatting backends size their scene from the camera spread, so
    one stray camera wrecks training. Incremental mapping never leaves any.

    Args:
        reconstruction: A pycolmap.Reconstruction, edited in place.
        label: Method name used in the log line.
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
        logger.warning(f"[{label}] dropped {len(bare)} frame(s) with no 3D points")
    return len(bare)


@dataclass
class SfMResult(StageResult):
    """A completed SfM run: the output scene plus its registered image and point counts."""

    scene: Scene | None = None
    num_images: int = 0
    num_points: int = 0


class SfMMethod(SceneInputMixin, Method[Scene]):
    """Consumes a scene with images/, produces sparse/0/ in the output directory."""

    @abstractmethod
    def run(self, scene: Scene, output_dir: Path) -> SfMResult:
        """Run the SfM stage, writing a COLMAP model into output_dir/sparse/0.

        Args:
            scene: Input scene providing images/ and optionally masks/.
            output_dir: Directory to write the resulting COLMAP scene into.

        Returns:
            An SfMResult describing the reconstruction produced.
        """


class SceneRefiner(SfMMethod):
    """An SfM step that refines an existing reconstruction rather than creating one."""

    def validate(self, scene: Scene) -> None:
        """Require images/ and an existing non-empty sparse/0/ to refine."""
        super().validate(scene)
        scene.require_reconstruction()

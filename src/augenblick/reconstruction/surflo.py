"""Surflo: feed-forward surface reconstruction from unposed images (upstream scripts/infer.py).

Surflo reads only images, so this backend ignores the scene's COLMAP model. It stages the
train-split images with the specimen composited onto a flat grey canvas that is larger than the
photograph (Surflo has no mask input, and handled our long-lens captures better with a wider view),
runs the upstream guided inference through scripts/surflo_export.py (which also saves the cameras),
then removes mesh geometry that those cameras do not place on the specimen (scripts/surflo_clean.py).
Surflo needs its own conda env and compiled extensions, so it is run as a separate interpreter and is
not vendored under src/libs.

The mesh is in Surflo's first-camera frame at VGGT scale, NOT the scene's COLMAP frame and not
metric. Held-out views are not rendered, so evaluation is skipped.
"""
import json
import logging
import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar, Literal

from augenblick.core.errors import SceneError
from augenblick.core.method import SceneInputMixin
from augenblick.core.registry import register_reconstruction
from augenblick.core.scene import Scene
from augenblick.eval.split import read_split
from augenblick.reconstruction.base import REPO_ROOT, Stage, SubprocessBackend

logger = logging.getLogger(__name__)

STAGING_NAME = "scene"
MASKS_NAME = "scene_masks"
RUN_NAME = "surflo"
EXPORT_SCRIPT = REPO_ROOT / "scripts" / "surflo_export.py"
CLEAN_SCRIPT = REPO_ROOT / "scripts" / "surflo_clean.py"


@dataclass(frozen=True)
class SurfloConfig:
    """Input staging, Surflo guided inference, and the mesh mask filter."""

    surflo_dir: str = field(default_factory=lambda: os.environ.get("SURFLO_DIR", ""), metadata={
        "help": "Surflo checkout (env SURFLO_DIR); not vendored, it needs its own conda env"})
    python: str = field(default_factory=lambda: os.environ.get("SURFLO_PYTHON", "python"), metadata={
        "help": "Interpreter of the Surflo env (env SURFLO_PYTHON)"})
    ckpt: str = field(default_factory=lambda: os.environ.get("SURFLO_CKPT", ""), metadata={
        "help": "surflo_v0.pt checkpoint (env SURFLO_CKPT)"})
    preset: str = field(default="default", metadata={
        "help": "Guided preset: minimal, short, default or long"})
    n_images: int = field(default=16, metadata={
        "help": "Views sampled uniformly from the staged images; 0 uses all"})
    num_query_points: int = field(default=100_000, metadata={
        "help": "Points flowed through the ODE; seeds the Gaussians in guided mode"})
    background: int = field(default=128, metadata={
        "help": "Grey level (0-255) the masked-out background is replaced with"})
    crop: Literal["none", "bbox", "center", "pad"] = field(default="pad", metadata={
        "help": "pad (default) centres the photo on a larger grey canvas, widening the field of view; "
                "center crops all views to one image-centred rectangle holding every mask; none keeps "
                "the framing. bbox crops each image to its own mask box and badly degraded Surflo "
                "on our specimens; kept only to reproduce that result"})
    crop_pad: float = field(default=0.15, metadata={
        "help": "pad: border per side as a fraction of the frame; center/bbox: padding around the box"})
    mask_filter: bool = field(default=True, metadata={
        "help": "Remove mesh geometry that Surflo's own views do not place inside the masks; "
                "needs masks/. Writes mesh_clean.ply beside the raw mesh.ply"})
    min_support: float = field(default=0.9, metadata={
        "help": "Fraction of seeing views that must place a vertex on the specimen to keep it"})
    seed: int = field(default=42, metadata={"help": "Sampling seed"})


@register_reconstruction
class SurfloBackend(SubprocessBackend):
    """Stages masked train images, then runs Surflo guided inference and mesh extraction."""

    name: ClassVar[str] = "surflo"
    config_cls: ClassVar[type] = SurfloConfig
    backend_dir: ClassVar[Path] = Path(".")
    use_cwd: ClassVar[bool] = False
    title: ClassVar[str] = "Surflo Reconstruction Pipeline"

    def validate(self, scene: Scene) -> None:
        """Require images only: Surflo estimates its own cameras, so sparse/0 is not needed."""
        # Calls the mixin directly: ReconstructionMethod.validate would demand a COLMAP model.
        SceneInputMixin.validate(self, scene)

    def check_setup(self) -> None:
        """Fail before anything is written when the Surflo install or a setting cannot work.

        Kept out of validate(), which judges the scene: staging and argv can be exercised
        without a Surflo install, a real run cannot.
        """
        c = self.config
        if not c.surflo_dir or not Path(c.surflo_dir).is_dir():
            raise SceneError(f"--surflo_dir {c.surflo_dir!r} is not a directory (set it or SURFLO_DIR)")
        if not c.ckpt or not Path(c.ckpt).is_file():
            raise SceneError(f"--ckpt {c.ckpt!r} is not a file (set it or SURFLO_CKPT)")
        if not (Path(c.python).is_file() or shutil.which(c.python)):
            raise SceneError(f"--python {c.python!r} is not an interpreter (set it or SURFLO_PYTHON)")
        if c.n_images != 0 and c.n_images < 3:
            raise SceneError(f"--n_images must be 0 (all) or at least 3, got {c.n_images}")
        if not 0.0 < c.min_support <= 1.0:
            raise SceneError(f"--min_support must be in (0, 1], got {c.min_support}")
        if c.crop_pad < 0:
            raise SceneError(f"--crop_pad must not be negative, got {c.crop_pad}")
        if not 0 <= c.background <= 255:
            raise SceneError(f"--background must be a grey level 0-255, got {c.background}")

    def run(self, scene: Scene, output_dir: Path):
        """Check the Surflo setup, then validate, stage and run as every subprocess backend does."""
        self.check_setup()
        return super().run(scene, output_dir)

    def prepare(self, scene: Scene, output_dir: Path) -> Scene:
        """Write the staged train images to <output>/scene/ and their masks to <output>/scene_masks/."""
        # Imported here so loading the CLI does not pull in PIL (checked by the regression suite).
        from PIL import Image

        from augenblick.reconstruction.surflo_staging import (
            centred_size, mask_array, stage_image, stage_mask)

        staged = output_dir / STAGING_NAME
        split = read_split(scene.root)
        wanted = set(split["train"]) if split else None
        c = self.config
        bg = c.background
        settings = {"crop": c.crop, "crop_pad": c.crop_pad, "background": bg}
        record = output_dir / "staging.json"
        if staged.exists() and any(staged.iterdir()):
            previous = json.loads(record.read_text()) if record.is_file() else None
            if previous != settings:
                raise SceneError(f"{staged} was staged with {previous}, not {settings}; "
                                 "use a new output directory")
            logger.info(f"Staged images already exist at {staged}, reusing")
            self._check_view_count(len(list(staged.glob("*.jpg"))))
            return Scene(staged.parent)

        staged.mkdir(parents=True, exist_ok=True)
        staged_masks = output_dir / MASKS_NAME
        selected = [p for p in sorted(scene.images_dir.iterdir())
                    if wanted is None or p.name.split(".")[0] in wanted]

        def mask_for(img_path):
            return next((m for m in (scene.masks_dir / f"{img_path.name}.png",
                                     scene.masks_dir / f"{img_path.name.split('.')[0]}.png")
                         if m.is_file()), None)

        size = None
        if c.crop == "center":
            def masks():
                for p in selected:
                    m = mask_for(p)
                    if m is not None:
                        with Image.open(p) as im:
                            yield mask_array(Image.open(m), im.size)
            size = centred_size(masks(), c.crop_pad)
        count = 0
        for img_path in selected:
            stem = img_path.name.split(".")[0]
            mask = mask_for(img_path)
            staged_img = stage_image(Image.open(img_path), Image.open(mask) if mask else None,
                                     bg, c.crop, c.crop_pad, size)
            staged_img.save(staged / f"{stem}.jpg", quality=95)
            if mask:
                staged_masks.mkdir(exist_ok=True)
                with Image.open(img_path) as im:
                    stage_mask(Image.open(mask), im.size, c.crop, c.crop_pad, size).save(
                        staged_masks / f"{stem}.png")
            count += 1
        n_masks = len(list(staged_masks.glob("*.png"))) if staged_masks.is_dir() else 0
        if n_masks and n_masks != count:
            raise SceneError(f"only {n_masks} of {count} staged views have a mask")
        self._check_view_count(count)
        record.write_text(json.dumps(settings))
        logger.info(f"Staged {count} images at {staged} "
                    f"({'masked' if n_masks else 'no masks found'})")
        return Scene(staged.parent)

    def _check_view_count(self, count: int) -> None:
        """Surflo samples n_images of the staged views; asking for more than exist is an error."""
        if count == 0:
            raise SceneError("no images were staged (empty images/ or an empty train split)")
        if self.config.n_images > count:
            raise SceneError(f"--n_images {self.config.n_images} but only {count} train views were staged")

    def stages(self, scene: Scene, output_dir: Path) -> list[Stage]:
        """Guided inference with camera export, then the mesh mask filter when masks were staged."""
        c = self.config
        run_dir = output_dir / RUN_NAME
        stages = [Stage("Surflo guided inference + mesh", [
            c.python, str(EXPORT_SCRIPT),
            "--surflo-dir", c.surflo_dir, "--ckpt", c.ckpt,
            "--images", str(scene.root / STAGING_NAME), "--out", str(run_dir),
            "--preset", c.preset, "--n-images", str(c.n_images),
            "--num-query-points", str(c.num_query_points), "--seed", str(c.seed),
        ])]
        if self._filtering(output_dir):
            stages.append(Stage("Mesh mask filter", [
                c.python, str(CLEAN_SCRIPT), "--run", str(run_dir),
                "--masks", str(output_dir / MASKS_NAME), "--min-support", str(c.min_support),
            ]))
        elif c.mask_filter:
            logger.warning("No masks were staged, so the mesh is not mask-filtered")
        return stages

    def _filtering(self, output_dir: Path) -> bool:
        return self.config.mask_filter and (output_dir / MASKS_NAME).is_dir()

    def mesh_path(self, output_dir: Path) -> Path:
        """The mask-filtered mesh when the filter ran, else Surflo's raw mesh."""
        name = "mesh_clean.ply" if self._filtering(output_dir) else "mesh.ply"
        return output_dir / RUN_NAME / name

    def test_renders_root(self, output_dir: Path) -> Path | None:
        """Surflo exports no held-out renders, so NVS scoring is skipped."""
        return None

"""Image staging for Surflo: composite the specimen onto a flat background, optionally crop to it.

Pure numpy/PIL with no augenblick imports, so scripts can load this file by path inside the Surflo
env, which does not have augenblick installed.

Crop modes:
  none    original framing.
  bbox    a square around each image's own mask box. Largest specimen per pixel, but every view gets a
          different focal length and an off-centre principal point, which a pose-estimating encoder
          (VGGT) assumes is centred.
  center  one rectangle for ALL views, centred on the image centre, just large enough to hold every
          mask. Focal length and principal point stay consistent across views.
  pad     the whole frame centred on a larger grey canvas, which widens the field of view and keeps the
          principal point centred (for encoders unused to long lenses). The specimen gets fewer pixels.
"""
import numpy as np
from PIL import Image


def mask_array(mask_img: Image.Image, size: tuple[int, int]) -> np.ndarray:
    """Boolean specimen mask at (width, height) `size`."""
    return np.asarray(mask_img.convert("L").resize(size), dtype=np.float32) / 255.0 > 0.5


def centred_size(masks, pad: float = 0.10) -> tuple[int, int]:
    """Width and height of the smallest image-centred rectangle holding every mask, plus padding.

    Args:
        masks: Iterable of boolean masks, all the same shape (H, W).
        pad: Fraction added on every side, clamped to the frame.
    """
    half_x = half_y = 0.0
    shape = None
    for m in masks:
        if shape is not None and m.shape != shape:
            raise ValueError(f"centred crop needs equal image sizes, got {shape} and {m.shape}")
        shape = m.shape
        if m.any():
            ys, xs = np.where(m)
            h, w = m.shape
            half_x = max(half_x, w / 2 - xs.min(), xs.max() + 1 - w / 2)
            half_y = max(half_y, h / 2 - ys.min(), ys.max() + 1 - h / 2)
    if shape is None or half_x == 0:
        raise ValueError("no non-empty mask to size the centred crop from")
    h, w = shape

    def side(half, full):
        s = int(min(np.ceil(2 * half * (1 + 2 * pad)), full))
        s += (full - s) % 2  # same parity as the frame, so the crop is exactly centred
        return min(s, full)

    return side(half_x, w), side(half_y, h)


def crop_box(alpha: np.ndarray, crop: str, pad: float = 0.10, size: tuple[int, int] | None = None):
    """The (left, top, width, height) region staging keeps, or None for the whole frame."""
    h, w = alpha.shape
    if crop == "none":
        return None
    if crop == "pad":
        gx, gy = int(round(w * pad)), int(round(h * pad))
        return -gx, -gy, w + 2 * gx, h + 2 * gy
    if crop == "center":
        if size is None:
            raise ValueError("center crop needs the scene-wide size from centred_size()")
        cw, ch = size
        return (w - cw) // 2, (h - ch) // 2, cw, ch
    if crop != "bbox":
        raise ValueError(f"unknown crop mode {crop!r}")
    if not alpha.any():
        return None
    ys, xs = np.where(alpha)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    side = max(y1 - y0, x1 - x0) * (1 + 2 * pad)
    side = int(min(side, min(h, w)))
    cy, cx = (y0 + y1) / 2, (x0 + x1) / 2
    top = int(round(min(max(cy - side / 2, 0), h - side)))
    left = int(round(min(max(cx - side / 2, 0), w - side)))
    return left, top, side, side


def stage_image(rgb_img: Image.Image, mask_img: Image.Image | None, background: int = 128,
                crop: str = "none", pad: float = 0.10,
                size: tuple[int, int] | None = None) -> Image.Image:
    """Return the image with everything outside the mask replaced by a flat grey, cropped as asked.

    Args:
        rgb_img: Source photograph.
        mask_img: Specimen mask (white = specimen), or None to leave the image untouched.
        background: Grey level 0-255 used outside the mask.
        crop: "none", "bbox" or "center" (see the module docstring).
        pad: Padding fraction: around the box for bbox/center, around the frame for pad.
        size: Scene-wide (width, height) for the center crop.
    """
    rgb = np.asarray(rgb_img.convert("RGB"), dtype=np.float32)
    h, w = rgb.shape[:2]
    if mask_img is None:
        if crop in ("bbox", "center"):
            return Image.fromarray(rgb.astype(np.uint8))  # nothing to crop to
        alpha = np.ones((h, w), bool)
    else:
        alpha = mask_array(mask_img, (w, h))
    out = np.where(alpha[..., None], rgb, float(background)).astype(np.uint8)
    box = crop_box(alpha, crop, pad, size)
    if box:
        out = _cut(out, box, background)
    return Image.fromarray(out)


def stage_mask(mask_img: Image.Image, image_size: tuple[int, int], crop: str = "none", pad: float = 0.10,
               size: tuple[int, int] | None = None) -> Image.Image:
    """The specimen mask in the staged image's frame (same cut or padding as stage_image)."""
    alpha = mask_array(mask_img, image_size)
    out = (alpha * 255).astype(np.uint8)
    box = crop_box(alpha, crop, pad, size)
    if box:
        out = _cut(out, box, 0)
    return Image.fromarray(out)


def _cut(array: np.ndarray, box, fill: int) -> np.ndarray:
    """Take (left, top, width, height) from an array; parts outside the frame are filled."""
    left, top, bw, bh = box
    h, w = array.shape[:2]
    canvas = np.full((bh, bw, *array.shape[2:]), fill, np.uint8)
    y0, x0, y1, x1 = max(top, 0), max(left, 0), min(top + bh, h), min(left + bw, w)
    canvas[y0 - top:y1 - top, x0 - left:x1 - left] = array[y0:y1, x0:x1]
    return canvas

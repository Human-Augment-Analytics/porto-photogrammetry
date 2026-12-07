# Masking stage (`augenblick mask`)

The only stage that produces `masks/`. It runs before SfM.

```bash
augenblick mask rembg --images data/neurips/prepared/<scene>/images \
                      --output data/neurips/prepared/<scene>_masked
```

It writes `<output>/images/` (a symlink to the input) + `<output>/masks/`, ready for
`augenblick sfm vggt --use_ba --use_masks --scene <output>`.

9 of 47 neurips scenes ship no masks, all with ≥432 images. Without them, masked BA is impossible and
`eval.nvs` scores a scene against the black surround.

## Contracts

**Input:** `.jpg/.JPG/.jpeg/.JPEG` files with unique stems. The stage reads nothing else and never changes the
input directory.

**Mask:** a PNG named `<image stem>.png`, mode `L`, values `{0, 255}`, `> 127` = foreground, **with the
source image's dimensions**. Wrong dimensions misalign *silently* (hull indexes `mask[vi, ui]`, `eval.nvs`
resizes NEAREST).

**Missing mask:** most consumers of optional masks treat the view as unmasked or skip it. The backends that
need every mask are in [pipeline-reconstruction.md](pipeline-reconstruction.md#requirements-and-mesh-paths). A
mask outside the foreground bounds is therefore **not written**. An all-foreground mask would disable masking
while looking successful.

## Shared flags

- `--only_missing` (underscore): skips images that already have a mask, without checking its settings or
  contents. When you change settings, use a new output directory or omit the flag.
- `--min_foreground` (0.005) / `--max_foreground` (0.95): reject bounds.
- `--keep_largest`, `--fill_holes`: postprocessing, both off by default, so holes are preserved.
- `--batch_log_every` (25): progress interval.

A failed image is logged and the run continues, but the final exit code reports it. The CLI refuses a
symlinked `masks/`.

## Methods

- **`rembg`**: learned matting (U²-Net / IS-Net / BiRefNet) on ONNX Runtime. On CPU it is 4.0x slower (2.35
  vs 9.40 s/mask, isnet-general-use, L40S, 663 images). The model downloads to `~/.u2net/` on first use.
  Compute nodes on both clusters can download it. Flags: `--model` (`isnet-general-use`), `--alpha_threshold` (127),
  `--providers`.
- **`threshold`**: Otsu or GrabCut, CPU-only. Flags: `--mode {otsu,grabcut}`,
  `--polarity {auto,dark-background,light-background}` (auto compares border and centre luminance per
  image), `--downscale` (4), `--blur_px`, `--grabcut_iters`, `--border_px`.
- **`sam3`**: text-prompted instance segmentation, GPU-only, with a gated checkpoint
  ([backend-sam3.md](backend-sam3.md)). Flags: `--prompt` (`skeleton`), `--score_threshold` (0.3),
  `--max_detections` (0 = all above threshold), `--checkpoint_path` (local weights),
  `--checkpoint_revision`, `--device`.

## Cost

`rembg` infers at 1024² but returns a mask at **source resolution**, so postprocessing runs on 26 MP.
Measured on 6240×4160 images (L40S, 4370 images):

| Stage | ~Time | Device |
|-------|-------|--------|
| `binary_fill_holes` (`--fill_holes`) | 1.70 s | CPU |
| decode 26 MP JPEG → RGB | 0.57 s | CPU |
| `write_mask` (`optimize=True`) | 0.32 s | CPU |
| `ndimage.label` (`--keep_largest`) | 0.23 s | CPU |
| U²-Net inference | ~0.1–0.2 s | GPU |

- With filling on, masking is CPU-bound. More `--cpus-per-task` helps, a bigger card does not.
- Postprocessing at model resolution would cut ~3-4x but moves mask boundaries. Validate it visually first.
- `sam3` takes **1.60 s/image** (L40S, 432 images, 6240×4160). It beat `rembg` end to end because it ran no
  `binary_fill_holes`.
- Guard `rembg` jobs against silent CPU fallback ([environment-and-gpu.md](environment-and-gpu.md)).

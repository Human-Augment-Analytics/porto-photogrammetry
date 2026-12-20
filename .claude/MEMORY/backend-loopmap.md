# `src/libs/loopmap/` — LoopMap (looped VGGT-Ω feed-forward SfM)

Meta's LoopMap (arXiv 2612.10865). It encodes each image once, then loops a 24-block attention trunk until the
latent state settles. It decodes one camera and one depth map per view, with no confidence.

Wrapper: `src/augenblick/sfm/loopmap.py`. It reuses VGGT's COLMAP writer, so `src/libs/vggt` must be installed
too. Spec: `.claude/PLANS/loopmap-sfm-method.md`.

## Flag semantics

The output is a PINHOLE model with one camera per image and one observation per 3D point.

- `--use_masks` drops points off the masks. The network still sees the background, so poses change only through
  the images that are left out.
- `--mask_input` (requires `--use_masks`) also blanks the background before the network sees it, which does
  change the poses. `--mask_fill` is the blank value: 1 is white, 0 is black.
- `--max_steps` is the most passes to run, and `--stop_cutoff` the change per pass that ends the loop early. With
  `--stop_cutoff 0` it runs exactly `--max_steps` passes.
- `--accelerate` and `--quantize_weights` approximate the model. The defaults run the exact one. **Upstream's
  defaults do not**: `accelerate="auto"` samples global attention above 53,248 tokens (about 77 images at 512×336),
  and the trunk is stored as INT8. Upstream also falls back to a slower backend silently, so the adapter logs the
  resolved schedule.
- `--filter_edges` (default) drops points on depth and normal edges. It replaces the confidence percentile of VGGT
  and DVLT, because LoopMap's confidence weights are untrained.

## Install

Editable. It is pure Python with no new dependency, so every env can carry it and edits need no reinstall.

## Weights

`facebook/loopmap` @ `62fda96` (pinned in the adapter), 4.58 GB, downloads into `$HF_HOME`. The repo is **gated with
manual approval**. SHA-256 of `model.safetensors`:
`7ac34169981e2846142595f1a4080a22134b68b6a9e8f41e391d103ed3621e57`. `config.json` holds the code's own default
architecture (patch 16, width 1024, depth 24, 16 heads, 16 register tokens).

## Vendoring

Upstream [facebookresearch/loopmap](https://github.com/facebookresearch/loopmap) @ `7b8a2a7`, trimmed to offline
single-GPU inference: the closure of `loopmap.inference` plus `utils/edges.py`. Removed: demo, CLI, SLAM,
exporters, MLX, multi-GPU, tests, docs.

Local patches, each marked `LOCAL PATCH (augenblick)`:

| File | Change |
|---|---|
| `loopmap/__init__.py` | no `ParallelLoopMapper` (its module is not vendored) |
| `pyproject.toml` | `dependencies = []`, no readme, scripts, extras or package data |

## Facts the adapter depends on (check them after a resync)

- **Frame map.** Images are resized without a crop, each side rounded to a multiple of 16, so the axes scale
  differently: 6240×4160 → 512×336. Pixel centres are at integers, but COLMAP's are at +0.5. Per axis
  `x = (u + 0.5) / s`, for K and 2D points alike (`network_to_original`).
- **The principal point is (3126.1, 2086.2) at 6240×4160, not (3120, 2080).** Upstream puts it at `(W/2, H/2)` of an
  integer-centred grid. Do not recentre it: every point would shift.
- Poses are camera-to-world with OpenCV axes, and view 0 is the identity.
- `fx` and `fy` are predicted per view. Averaging them would break the agreement between cameras and points.
- Nonfinite or nonpositive depth raises `ValueError` upstream. The adapter turns it into `LOOPMAP_FAIL`.
- Aspect ratios may differ by 1%.

## Results on specimens turned over mid-scan (2026-12)

[pipeline-sfm.md](pipeline-sfm.md#check-the-poses-before-recon) describes the scenes. Median pairwise rotation /
translation-direction error vs `colmap`, degrees:

| Run | Scene | Same ring | Other ring | Across the flip |
|---|---|---|---|---|
| default | 14 | 0.7 / 0.9 | 0.9 / 2.9 | 175 / 68 |
| `--use_masks --mask_input` (white) | 14 | 1.3 / 1.8 | 1.7 / 3.9 | **3.5 / 2.7** |
| same, `--mask_fill 0` or `0.5` | 14 | 1.2-1.3 / 1.9 | 1.7 / 3.9 | 3.4 / 2.5 |
| same, `--max_steps 8 --stop_cutoff 0` | 14 | 1.4 / 1.6 | 1.6 / 3.9 | 2.9 / 2.3 |
| default | 11 | 0.9 / 4.1 | 1.0 / 4.3 | 173 / 68 |
| `--use_masks --mask_input` (white) | 11 | 7.9 / 8.0 | 8.4 / 8.6 | 176 / 67 |
| same, `--mask_fill 0` / `0.5` | 11 | 10.7 / 8.7 (rotation) | 11.7 / 9.6 | 99 / 149 |

- **Meshes (scene 14):** GW gives a clean mandible from `colmap` poses and a blob from the masked LoopMap poses.
  Unmasked, the poses are tight within one placement but miss the flip, so GW fuses two copies of the mandible, one
  upside down.
- **Focals.** Scene 14: 25.8k px unmasked, 23.9k masked (`colmap` median 25.0k). Scene 11: 32.5k unmasked and only
  10.9k masked, against 28.6k. The camera check passed on every run.
- **The stopping rule never fired on a full scene**, so every run used 32 passes. The change per pass levels off at
  0.34-0.45 unmasked and 0.8-2.9 masked. The rule does fire on 30 images (pass 7). 8 passes are about as accurate as
  32, except on scene 11 masked, which fails either way.
- `--accelerate auto --quantize_weights` moves the poses by 0.04° (median) and uses the Triton backend.
- Repeat runs agree: median 0.00°, p90 0.03°. An RTX PRO 6000 run differs from the B200 one by 0.03° (median).
- Points reproject within 0.013 px of their pixels, not 1e-6, because the network's output is float32.

## Cost (scene 14: 276 images, 6240×4160, B200)

| Run | Job wall | 32 passes | Peak GPU |
|---|---|---|---|
| exact (default) | 5-6 min | 146 s | 16.7 GiB |
| `--accelerate auto --quantize_weights` | 4.7 min | 49 s | 12.9 GiB |
| `--max_steps 8 --stop_cutoff 0` | 4 min | 40 s (8 passes) | 16.7 GiB |
| exact, RTX PRO 6000 | 7.5 min | 314 s | 16.7 GiB |

Host RSS is 4-10 GB. Reading the JPEGs takes about 90 s and loading a cold checkpoint 60-100 s, so fewer or
faster passes save little.

## Licence

Code, weights **and outputs** (so also meshes built on its poses): FAIR Noncommercial Research License. Keep
`LICENSE` in-tree, and acknowledge LoopMap in publications.

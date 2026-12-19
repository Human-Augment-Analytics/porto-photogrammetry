# `src/libs/loopmap/` — LoopMap (looped VGGT-Ω feed-forward SfM)

Meta's LoopMap ([facebookresearch/loopmap](https://github.com/facebookresearch/loopmap) @ `7b8a2a7`,
arXiv 2612.10865). It encodes each image once, then loops a 24-block attention trunk until the latent
state settles (at most 32 passes), and decodes one camera and one depth map per view. No tracks, no
confidence, no BA. Wrapper: `augenblick sfm loopmap` (`src/augenblick/sfm/loopmap.py`); flags in
[pipeline-sfm.md](pipeline-sfm.md). The plan is `PLANS/loopmap-sfm-method.md`.

The adapter reuses VGGT's COLMAP writer, so `src/libs/vggt` must be installed alongside it.

## Install

`setup_common.sh` stage 4/9, editable, `--no-deps --no-build-isolation`. Pure Python with no new
dependency, so it installs the same way in every env, and edits need no reinstall.

## Weights

`facebook/loopmap` @ `62fda96` (pinned in the adapter), 4.58 GB, fetched into `$HF_HOME`. The repo is
**gated with manual approval**: without access the run exits 2 with `LOOPMAP_UNAVAILABLE`. SHA-256 of
`model.safetensors`: `7ac34169981e2846142595f1a4080a22134b68b6a9e8f41e391d103ed3621e57`.
`config.json` holds the code's own default architecture (patch 16, width 1024, depth 24, 16 heads,
16 register tokens).

## Vendoring

Trimmed to offline single-GPU inference: the closure of `loopmap.inference` plus `utils/edges.py`.
Removed: demo, CLI, SLAM, exporters, MLX, multi-GPU, tests, docs. Local patches, each marked
`LOCAL PATCH (augenblick)`:

| File | Change |
|---|---|
| `loopmap/__init__.py` | no `ParallelLoopMapper` (its module is not vendored) |
| `pyproject.toml` | `dependencies = []`; no readme, scripts, extras or package data |

## Facts the adapter depends on (re-check on a re-vendor)

- **Upstream's defaults approximate the model.** `accelerate="auto"` samples global attention above
  53,248 tokens (about 77 images at 512×336), and its memory default stores the trunk as INT8. The
  adapter defaults to the exact model (`--accelerate off`, no `--quantize_weights`), and logs the
  resolved schedule, because upstream falls back to a slower backend silently.
- **Frame map.** Images are resized without a crop, each side rounded to a multiple of 16, so the axes
  scale differently: 6240×4160 → 512×336. Pixel centres are at integers; COLMAP's are at +0.5. Per
  axis `x = (u + 0.5) / s`, for K and 2D points alike (`network_to_original`).
- **The principal point is (3126.1, 2086.2) at 6240×4160, not (3120, 2080).** Upstream puts it at
  `(W/2, H/2)` of an integer-centred grid. Don't recentre it: every point would shift.
- Poses are camera-to-world with OpenCV axes, and view 0 is the identity.
- `fx` and `fy` are predicted per view, so each image gets its own PINHOLE camera. Averaging them would
  break the agreement between cameras and points.
- Nonfinite or nonpositive depth raises `ValueError` upstream; the adapter turns it into
  `LOOPMAP_FAIL`.
- There is no confidence map (the head's confidence weights are untrained). `--filter_edges` takes the
  place of the percentile that VGGT and DVLT use.

## Turntable scenes: no setting gives usable poses on both (2026-12)

Scenes 14 (`UF_Mammals_1199_mandible`) and 11 (`UF_Mammals_10941_skull`); the specimen was turned over
mid-scan, as described in [backend-blast3r.md](backend-blast3r.md). Median pairwise rotation /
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

- **Recovering the flip is not enough for a mesh.** On scene 14 GW gives a clean mandible from `colmap`
  poses and a blob from the masked LoopMap poses. "GW finished" says nothing about this: look at the mesh.
- Unmasked, the poses are tight within one specimen placement but miss the flip, so GW fuses two copies
  of the mandible, one upside down. Also unusable.
- **Focals.** Scene 14: 25.8k px unmasked, 23.9k masked (`colmap` median 25.0k). Scene 11: 32.5k
  unmasked and only 10.9k masked, against 28.6k.
- The camera check ([backend-gluemap.md](backend-gluemap.md)) passed on every run, so it detects neither
  the missed flip nor the bad focal.
- **The stopping rule never fired on a full scene**: the change per pass levels off at 0.34-0.45
  unmasked and 0.8-2.9 masked, above the 0.2 cutoff, so every run used 32 passes. It does fire on 30 images
  (pass 7). `--max_steps 8 --stop_cutoff 0` is about as accurate as 32 passes, except on scene 11 masked,
  which fails either way.
- `--accelerate auto --quantize_weights` moves the poses by 0.04° (median) and uses the Triton backend.
- Repeat runs agree: median 0.00°, p90 0.03°. An RTX PRO 6000 run differs from the B200 one by 0.03° (median).
- Points reproject within 0.013 px of their pixels, not 1e-6: the network's output is float32.

## Cost (scene 14: 276 images, 6240×4160, B200)

| Run | Job wall | 32 passes | Peak GPU |
|---|---|---|---|
| exact (default) | 5-6 min | 146 s | 16.7 GiB |
| `--accelerate auto --quantize_weights` | 4.7 min | 49 s | 12.9 GiB |
| `--max_steps 8 --stop_cutoff 0` | 4 min | 40 s (8 passes) | 16.7 GiB |
| exact, RTX PRO 6000 | 7.5 min | 314 s | 16.7 GiB |

Host RSS is 4-10 GB. Reading the JPEGs takes about 90 s and loading a cold checkpoint 60-100 s, so fewer
or faster passes save little.

## Licence

Code, weights **and outputs** (so also meshes built on its poses): FAIR Noncommercial Research
License. Keep `LICENSE` in-tree, and acknowledge LoopMap in publications.

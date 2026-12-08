# `src/libs/blast3r/` — BLASt3R (one GPU bundle adjustment over unposed images)

NAVER's BLASt3R, offline pipeline. Wrapper: `augenblick sfm blast3r` (`src/augenblick/sfm/blast3r.py`);
flags in [pipeline-sfm.md](pipeline-sfm.md). Runs **in-process** (no subprocess, unlike GLUEMAP).

Pipeline, in order (upstream `inference/pipeline.py::run_inference`):

1. **MonoDepth** (`naver/blast3r-depth`): per-image raymap + log-depth.
2. **Retrieval:** ASMK with the matcher repo's retrieval weights, `coreset_fps_30`, 40 candidates per image.
   Needs `asmk` **and** `faiss`; without either upstream prints a warning and silently uses a
   weak heuristic, so the adapter refuses a `None` retriever (`BLAST3R_UNAVAILABLE`).
3. **Causal multi-view matcher** → dense tracks on a `kpt_spacing` grid, `(n_tracks, n_views, 2)`,
   NaN where unobserved.
4. **Pose init:** a maximum spanning tree over views (an edge needs ≥ 3 shared tracks) + Kabsch.
   A disconnected graph raises `ValueError('Disconnected track graph ...')` (`inference/rigs.py`).
5. **GPU LM bundle adjustment** with a log-depth residual (custom CUDA Jacobians). Optimises fx and
   fy separately; the principal point stays at the crop centre.

Upstream returns per-view `K`/`cam2w`/depth only; it has no COLMAP writer.

## Install (B200 env only)

`setup_common.sh` stage 8d (`SKIP_BLAST3R=1` skips; a failure is a WARN): `torch-scatter` from the
PyG wheel index for the installed torch (source build as fallback), then
`rm -rf src/libs/blast3r/build && pip install --no-deps --no-build-isolation src/libs/blast3r`.

- **Non-editable on purpose.** A setuptools editable build writes the two CUDA extensions'
  `.so` files into the source tree, which both HPG envs share. Consequence: **an edit under
  `src/libs/blast3r` does nothing until reinstalled.** Check with
  `diff -r --exclude='*.so' --exclude=__pycache__ <site-packages>/blast3r src/libs/blast3r/src/blast3r`.
- `extensions/*/__init__.py` swallow the `ImportError`: import
  `blast3r.extensions.curope.cuda_rope` and `blast3r.extensions.cujac.ba_with_rigs_cuda_kernels`
  directly to prove the build. `validate()` globs for both `.so` files.
- Python deps: `roma`, `pyaml`, `asmk` (git SHA `f561c11`; builds the shipped `hamming.c`, no
  Cython) in `requirements.txt`; `faiss-cpu` is GLUEMAP's. `xformers`, `evo`, `gradio`, `viser` are not
  installed (eval/demo only).
- On the RTX env `sfm blast3r` exits 2 with `BLAST3R_UNAVAILABLE` in ~2 s.

## Vendoring

Upstream `naver/blast3r` @ `a5ab1a7`, trimmed to the 38-module static import closure of
`inference.{pipeline,loading,args,results,timing}` + the extensions (46 files with `LICENSE`,
`NOTICE`, `docs/licenses/DINOv3_LICENSE.md`, `pyproject.toml`, `setup.py`, 3 CUDA sources;
`git show --stat 7a79cea`). A runtime audit hook confirmed nothing outside it is imported.
Removed: `scripts/` (incl. `run_offline.py`), `eval/`, `viz.py`, `utils/atomic.py`, `assets/`, docs.

Local patches, each marked `LOCAL PATCH (augenblick)` ; re-apply after any re-vendor:

| Where | Change |
|---|---|
| `pyproject.toml` | `requires-python >=3.10`; `dependencies = []`; no `readme` (README trimmed) |
| `inference/pipeline.py::run_inference` | `masks=None`: network-frame bool masks, passed to `compute_tracks`. `return_sparse=False`: also return `(tracks, new_pts3d)`, which upstream discards. Both off = upstream behaviour |
| `inference/tracks.py` | `StoredFlows.apply_masks`, called by `compute_tracks` before `find_keypoints`: a match whose source pixel (mask eroded 1 px) or landing point is off the masks gets score 0, upstream's "no match" |

## Weights

`snapshot_download` at pinned revisions into `$HF_HOME` (constants at the top of `sfm/blast3r.py`;
upstream would take unpinned `main`): `naver/blast3r-matcher` @ `6fdb6db` (2.2 GB + 0.28 GB
retrieval), `naver/blast3r-depth` @ `a28c2f6` (1.3 GB). Never committed.

## Adapter behaviour worth knowing

- **Frame map.** BLASt3R EXIF-transposes, resizes the long edge to `--size`, then centre-crops each
  side to a multiple of 16. 6240×4160 at 512 → resized 512×341 → **512×336, crop offset (0, 2)**.
  `x_orig = (x_net + off) / s` per axis, with `s = round(W·scale)/W`; offsets come from upstream's
  own `resize_and_crop(..., return_transform=True)` on a blank image. So `cy` = 170·4160/341 =
  **2073.9, not 2080**. Pixel centres are +0.5 in both BLASt3R and COLMAP. EXIF orientation ≠ 1,
  mixed image sizes and a `--size` not divisible by 16 are refused in `validate()`.
- **Own model builder**, not VGGT's `batch_np_matrix_to_pycolmap`: VGGT's writer loops in Python
  over frames × tracks (too slow at BLASt3R's track counts) and its depth-sign check fires too
  late. `build_reconstruction` keeps observations with z > 0 and reprojection < `max_reproj_error`
  **network** px (2.0 ≈ 24 original px at 512), one PINHOLE camera (`mono_cam`), points from BA's
  `new_pts3d`. ~4 s for 1.4M observations.
- **`--use_masks`**: images with no mask (`masks_by_stem`) are left out of a node-local `$TMPDIR`
  symlink dir and logged; each mask is resized and cropped like its image, then applied to the
  flows before keypoints are selected, so `remove_far_kpts` and the ≥ 2 view rule see only
  specimen matches. It usually also needs `--kpt_spacing 4` or `--keep_far_kpts` (below).
- BA defaults come from upstream's `base_parser` (`max_iters=100`, `weight_z=[1e-4]`, `pnorm=1`,
  `huber_delta=0.5`, ...), pinned by `test_blast3r.py`; `bundle_adjustment`'s own signature
  defaults differ (`weight_z=0.1`) and are never used.
- **Not reproducible bitwise**, seed or not: BA kernels accumulate with atomics. Identical inputs
  (same tracks, same iteration-0 loss) split at iteration 1 and BA amplifies it: same-seed upstream
  runs on a 30-image subset differ by up to 3% focal and 22° rotation. On 276 images two runs
  differ by 3.3° / 1.7° (pairwise rotation / translation direction, median).

## Turntable scenes: usable only within one specimen position (2026-12)

Scenes 11 and 14 are two 360° turns at 8° per image, with the **specimen turned over between them**
(visible in the photos; after about image 46 of each ring). `colmap` recovers the flip (2717 / 1803
points seen on both sides, ~1 px error) and is the reference. **dvlt, GLUEMAP and BLASt3R all miss
it**, so never score against dvlt here. Median pairwise rotation / translation-direction error vs
`colmap`, degrees:

| Scene 14 | Same ring | Other ring, same position | Across the flip |
|---|---|---|---|
| dvlt | 2.6 / 2.1 | 2.7 / 2.1 | 175 / 68 |
| GLUEMAP, no masks | 0.2 / 0.8 | 0.2 / 2.8 | 176 / 73 |
| BLASt3R, no masks | 6.0 / 6.1 | 74 / 35 | 169 / 67 |
| `--use_masks --keep_far_kpts` | 2.6 / 2.5 | 25 / 16 | 173 / 69 |
| `--use_masks --kpt_spacing 4` | 2.5 / 2.5 | **4.8 / 7.6** | 178 / 66 |

Scene 11 with `--use_masks --keep_far_kpts`: 28 / 28, 83 / 48, 166 / 70 (unusable).

- Unmasked, ~96% of observations sit on the backdrop. `--size 1024` is no better.
- With masks, upstream's `remove_far_kpts` (keep a track only if its source image sees the point
  largest) drops ~99% of specimen tracks and can disconnect the views: `--use_masks` alone fails on
  both scenes with `Disconnected track graph`. `--kpt_spacing 4` connects scene 14 but not scene 11
  (173 components); `--keep_far_kpts` connects both.
- The camera check ([backend-gluemap.md](backend-gluemap.md)) **passes** for all three masked runs: it
  does not detect a missed flip.

## Cost (scene 14: 276 images, 6240×4160, B200)

| `--size` | Adapter wall | Peak GPU | Host RSS |
|---|---|---|---|
| 512 | 3.5–4 min | 31 GiB | 13–26 GB |
| 512, `--use_masks --keep_far_kpts` (1.4M observations) | 4 min | 31 GiB | 14 GB |
| 1024 | 15 min | 125 GiB | 17 GB |

## Licences

Research use only. BLASt3R code and both checkpoints: NAVER non-commercial (`LICENSE`, `NOTICE`
kept in-tree); `blast3r-depth` additionally the DINOv3 Licence; `models/pos_embed.py` (MAE) CC BY-NC
4.0; asmk, torch-scatter, faiss MIT; roma BSD-3-Clause.

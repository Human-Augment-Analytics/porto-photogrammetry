# `src/libs/gluemap/` — GLUEMAP (global SfM over feed-forward stars)

"GLUEMAP: Global Structure-from-Motion Meets Feedforward Reconstruction" (Pan, Schönberger, Pollefeys, CVPR
2026). It is not `sfm glomap`, which is COLMAP's own global mapper. Wrapper: `src/augenblick/sfm/gluemap.py`,
which runs `gluemap-demo` as a subprocess.

1. **Retrieval:** SALAD on DINOv2 picks `--num_neighbors` images per image.
2. **Doppelgangers++** (MASt3R-based) rejects look-alike pairs.
3. **Star inference:** VGGT predicts poses, depth and intrinsics per star (one image plus its neighbours). The
   VGGSfM tracker adds tracks. `CovisibilityExtraction` scores each pair by depth round-trip overlap
   (`pose_scores`).
4. **Global mapping** (`controllers/global_merger.py`, C++ in `pygluemap`): drop inconsistent edges, intrinsics
   averaging, rotation averaging, MST init, similarity averaging → `coarse/`. It reads **only VGGT's star poses
   and `pose_scores`**, never tracks.
5. **Refinement:** SIFT database + track snapping, then two passes of triangulate → filter → augmented BA over
   real and virtual (VGGT-point) tracks → `gluemap_aba/`.

## Flag semantics

- `--use_masks` masks SIFT, filters tracks before each BA and weights the pose scores. Afterwards it drops points
  that are mostly observed off the masks (`--mask_keep_frac`). It does not fix the drift below.
- `--camera_model` offers only pinhole models, because GLUEMAP sets no distortion.
- `--intrinsics_mode SHARED` merges cameras by image shape, so scene 14's three Canon EOS RP bodies share one
  camera. Its fitted f (~25k px) is above EXIF's 17.4k, as expected at macro focus.
- `--coarse_only` stops after step 4 and uses `coarse/` as `sparse/0/`. The default is `gluemap_aba/`.
- `--skip_doppelgangers` cut the scene 14 run by 58%, but flipped 20 camera1 images by ~180°.
- `--keep_workdir` copies the whole work dir to `<output>/gluemap/`, as a failed run always does. The default is
  `gluemap_aba/`, `coarse/`, `pairs.txt` and `pipeline_timing.pth`.

In `sparse/0/`, names are rewritten under `images/` and points are recoloured from the images. GLUEMAP leaves
`point.error` at 0. Upstream has no seed, so runs are not deterministic.

## Install (stage 8c)

- **Conda Ceres 2.2.0 `cpugpl`** (SuiteSparse) + METIS 5.1.0. The env's `eigen`/`eigen-abi`/`libboost` are named
  at their current versions, so that Ceres cannot move them. Never install `compilers`: it sets `CC`/`CXX`
  env-wide.
- **pybind11 3.0.2, installed off `sys.path`** (`$CONDA_PREFIX/var/augenblick/gluemap-deps`) and passed as
  `pybind11_DIR`. The env's 2.7.1 fails on Eigen 5. Version 3.1 has internals ABI v12, and pygluemap's cost
  functions then reach pyceres 2.6 / pycolmap 4.1.1 (v11) as "Unregistered type".
- The install is editable, with a per-env build dir (`$CONDA_PREFIX/var/augenblick/gluemap-build`).

## Vendoring

Upstream `colmap/gluemap` @ `adc9e4b`, **trimmed to what `gluemap-demo --chosen_model vggt` loads** (113 files:
`git show --stat 628d48f`). salad @ `6aede13`, doppelgangers-plusplus @ `f58d86a`. pi3 and mapanything are
dropped.

`src/libs/vggt` replaces GLUEMAP's own VGGT (`44b3afb`). The outputs are bitwise identical on the same weights.
Check that again after a resync of either.

Local patches, each marked `LOCAL PATCH (augenblick)`:

| Where | Change |
|---|---|
| `pyproject.toml` | `requires-python >=3.10`, `dependencies = []`, `wheel.packages = ["gluemap"]`, no `gluemap-benchmark` |
| `thirdparty/path_to_thirdparty.py` | no pi3/vggt/mapanything entries, so `import vggt` is `src/libs/vggt` |
| salad `dinov2.py` | `torch.hub` pinned to `facebookresearch/dinov2@7764ea0` |
| mast3r/dust3r `load_model` | `torch.load(weights_only=False)`, because the DG++ checkpoint pickles `argparse.Namespace` |
| `utils/cli.py`, `datasets/twoview.py` | `--mask_path` (COLMAP-named), which skips images without a mask |
| `utils/colmap.py`, `gluemap_impl.py` | SIFT extraction masked via `ImageReaderOptions.mask_path` |
| `controllers/global_refinement.py` | before each BA: drop real and virtual observations off the masks, and virtual ones outside the frame (even without masks) |
| `datasets/star.py`, `star_inference.py`, `covisibility_extraction.py` | with masks, `pose_scores` count only reference-view mask pixels (edge weights only, poses unchanged) |

## Weights

The adapter downloads them at pinned revisions (constants at the top of `sfm/gluemap.py`). They are never
committed.

| Flag | File | Cache |
|---|---|---|
| `--path_feedforward` | VGGT-1B `model.pt` (same file as `sfm vggt`) | `$TORCH_HOME/hub/checkpoints/` |
| `--path_retrieval` | `dino_salad.ckpt` (+ dinov2 hub code and weights) | `$TORCH_HOME/hub/` |
| `--path_tracker` | `vggsfm_v2_tracker.pt` (same as `sfm vggt --use_ba`) | `$TORCH_HOME/hub/checkpoints/` |
| `--path_dg` | `checkpoint-dg+visym.pth` (only when DG++ runs) | `$HF_HOME/hub/` |

## Turntable scenes: poses drift (scene 14, 2026-12)

Every run failed the [camera check](pipeline-sfm.md#check-the-poses-before-recon): each camera sees only ~40–59%
of the core points (`dvlt` and `colmap`: 100%). The drift starts in global mapping, from VGGT's star poses. No mask
setting removes it. Median pairwise rotation / translation-direction error vs `dvlt`:

| Run | Result |
|---|---|
| no masks | 3.4° / 7.8° |
| `--use_masks` | 8.7–8.8° / 6.2–7.2° |
| white background outside masks before GLUEMAP (tried, not kept) | 21.8° / 7.6°, and VGGT's coarse f fell to 8.8k px |

`dvlt` itself misses this scene's flip, and its rotations differ from `colmap`'s by a pairwise median of 170°.
[backend-blast3r.md](backend-blast3r.md) scores GLUEMAP against `colmap`.

## Cost (scene 14: 276 images, 6240×4160, B200)

~2 h wall, 22 GiB GPU, 74 GiB host RSS, < 1 GB in `$TMPDIR`. Doppelgangers++ takes ~84 min of that, bound by data
loading (GLUEMAP's `--num_workers` defaults to 4, and the adapter does not pass it).

## Licences

Research use only. GLUEMAP BSD, VGGT Meta licence, VGGSfM tracker CC BY-NC 4.0, Doppelgangers++ CC BY-NC-SA 4.0,
**SALAD GPL-3.0**, DINOv2 Apache-2.0, SuiteSparse GPL.

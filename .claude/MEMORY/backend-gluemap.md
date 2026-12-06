# `src/libs/gluemap/` — GLUEMAP (global SfM over feed-forward stars)

"GLUEMAP: Global Structure-from-Motion Meets Feedforward Reconstruction" (Pan, Schönberger,
Pollefeys; CVPR 2026). Wrapper: `augenblick sfm gluemap` (`src/augenblick/sfm/gluemap.py`); flags
in [pipeline-sfm.md](pipeline-sfm.md). Not `sfm glomap`, which is COLMAP's own global mapper.

Pipeline, in order:

1. **Retrieval:** SALAD on DINOv2 picks `--num_neighbors` per image.
2. **Doppelgangers++** (MASt3R-based) rejects look-alike pairs; `--skip_doppelgangers` skips it.
3. **Star inference:** VGGT predicts poses, depth and intrinsics per star (one image plus its
   neighbours); the VGGSfM tracker adds tracks; `CovisibilityExtraction` scores each pair by
   depth round-trip overlap (`pose_scores`).
4. **Global mapping** (`controllers/global_merger.py`, C++ in `pygluemap`): drop inconsistent
   edges, intrinsics averaging, rotation averaging, MST init, similarity averaging → `coarse/`.
   It reads **only VGGT's star poses and `pose_scores`**, never tracks.
5. **Refinement:** SIFT database + track snapping, then two passes of triangulate → filter →
   augmented BA over real and virtual (VGGT-point) tracks → `gluemap_aba/`.

## Install (B200 env only)

`setup_common.sh` stage 8c (`SKIP_GLUEMAP=1` skips; a failure is a WARN). On HPG only
`augenblick_b200` carries it; the RTX env exits 2 with `GLUEMAP_UNAVAILABLE` in seconds, and
`hpg_slurm/gluemap_sfm.sbatch` defaults to `GPU=b200`.

- **Conda Ceres 2.2.0 `cpugpl`** (SuiteSparse) + METIS 5.1.0, with the env's `eigen`/`eigen-abi`/
  `libboost` named at their current versions so Ceres cannot move them. Never install
  `compilers` (it sets `CC`/`CXX` env-wide).
- **pybind11 3.0.2, installed off `sys.path`** (`$CONDA_PREFIX/var/augenblick/gluemap-deps`) and
  passed as `pybind11_DIR`. The env's 2.7.1 fails on Eigen 5; 3.1 has internals ABI v12, and
  pygluemap's cost functions then reach pyceres 2.6 / pycolmap 4.1.1 (v11) as "Unregistered type".
- Editable install with a per-env build dir (`$CONDA_PREFIX/var/augenblick/gluemap-build`).
- Python deps live in `requirements.txt` (`pyceres`, `faiss-cpu`, `imagesize`,
  `pytorch-lightning`, ...); the vendored `pyproject.toml` declares none.

## Vendoring

Upstream `colmap/gluemap` @ `adc9e4b`, **trimmed to what `gluemap-demo --chosen_model vggt`
loads** (113 files: `git show --stat 628d48f`). salad @ `6aede13`, doppelgangers-plusplus @
`f58d86a`; pi3/mapanything dropped. GLUEMAP's VGGT (`44b3afb`) is replaced by `src/libs/vggt`,
whose outputs are bitwise identical on the same weights; re-check that after a resync of either.

Local patches, each marked `LOCAL PATCH (augenblick)`; re-apply after any re-vendor:

| Where | Change |
|---|---|
| `pyproject.toml` | `requires-python >=3.10`; `dependencies = []`; `wheel.packages = ["gluemap"]`, no `gluemap-benchmark` |
| `thirdparty/path_to_thirdparty.py` | no pi3/vggt/mapanything entries, so `import vggt` is `src/libs/vggt` |
| salad `dinov2.py` | `torch.hub` pinned to `facebookresearch/dinov2@7764ea0` |
| mast3r/dust3r `load_model` | `torch.load(weights_only=False)`; the DG++ checkpoint pickles `argparse.Namespace` |
| `utils/cli.py`, `datasets/twoview.py` | `--mask_path` (COLMAP-named); images without a mask are skipped, as COLMAP does |
| `utils/colmap.py`, `gluemap_impl.py` | SIFT extraction masked via `ImageReaderOptions.mask_path` |
| `controllers/global_refinement.py` | before each BA: drop real and virtual observations off the masks, and virtual ones outside the frame (even without masks) |
| `datasets/star.py`, `star_inference.py`, `covisibility_extraction.py` | with masks, `pose_scores` count only reference-view mask pixels (edge weights only; poses unchanged) |

## Weights

All resolved by the adapter into the shared caches at pinned revisions (constants at the top of
`sfm/gluemap.py`); never committed.

| Flag | File | Cache |
|---|---|---|
| `--path_feedforward` | VGGT-1B `model.pt` (same file as `sfm vggt`) | `$TORCH_HOME/hub/checkpoints/` |
| `--path_retrieval` | `dino_salad.ckpt` (+ dinov2 hub code and weights) | `$TORCH_HOME/hub/` |
| `--path_tracker` | `vggsfm_v2_tracker.pt` (same as `sfm vggt --use_ba`) | `$TORCH_HOME/hub/checkpoints/` |
| `--path_dg` | `checkpoint-dg+visym.pth` (only when DG++ runs) | `$HF_HOME/hub/` |

## Adapter behaviour worth knowing

- Runs `gluemap-demo` as a subprocess in a **node-local** `$TMPDIR` work dir (its SQLite
  databases SIGBUS on Lustre), then copies `gluemap_aba/`, `coarse/`, `pairs.txt`,
  `pipeline_timing.pth` to `<output>/gluemap/` (everything with `--keep_workdir` or on failure).
- `sparse/0/` is `gluemap_aba/` (or `coarse/`) with names rewritten under `images/`, trackless
  frames deregistered (`drop_unsupported_frames`), points recoloured from the images, and, with
  `--use_masks`, points mostly observed off the masks dropped. GLUEMAP leaves `point.error` at 0.
- Upstream has no seed: runs are not deterministic.
- `SHARED` intrinsics merge cameras by image shape; scene 14's three Canon EOS RP bodies share
  one camera. The fitted f (~25k px) sits above EXIF's 17.4k, as expected at macro focus.

## Turntable scenes: poses drift (scene 14, 2026-12)

GLUEMAP's cameras disagree with their own points on the turntable: each camera sees only ~40–59%
of the object's core points (dvlt and `colmap`: 100%). GW then keeps a mesh fragment that ~half
the cameras miss, and its texture step crashes on the first empty view (`'NoneType' object has
no attribute 'pix_to_face'`). **Check before reconstructing:** project the core object points
(in-mask, within the 90th-percentile distance of their median) into every camera and require
≥ 80% in frame for each.

The drift is born in global mapping, from VGGT's star poses. No mask lever removes it (pairwise
rotation / translation-direction error vs dvlt, median):

| Run | Result |
|---|---|
| no masks | 3.4° / 7.8° |
| `--use_masks` (SIFT + pre-BA filter + mask-only pose scores) | 8.7–8.8° / 6.2–7.2° |
| white background outside masks before GLUEMAP (tried, not kept) | 21.8° / 7.6°; VGGT's coarse f fell to 8.8k px |

`colmap` and dvlt disagree on scene 14's rotations (pairwise median 170°), so neither is ground
truth there; the camera check above needs no reference.

## Cost (scene 14: 276 images, 6240×4160, B200)

~2 h wall, 22 GiB GPU, 74 GiB host RSS, < 1 GB in `$TMPDIR`. Doppelgangers++ is ~84 min of
that, bound by data loading (GLUEMAP's `--num_workers` defaults to 4; the adapter does not pass
it). `--skip_doppelgangers` cuts the run by 58% but flipped 20 camera1 images by ~180°.

## Licences

Research use only. GLUEMAP BSD; VGGT Meta licence; VGGSfM tracker CC BY-NC 4.0;
Doppelgangers++ CC BY-NC-SA 4.0; **SALAD GPL-3.0**; DINOv2 Apache-2.0; SuiteSparse GPL.

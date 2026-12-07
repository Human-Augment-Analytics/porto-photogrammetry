# `src/libs/milo/` — MILo (Mesh-In-the-Loop Gaussian Splatting)

MILo (Guédon, Gomez et al., SIGGRAPH Asia 2025 / TOG, arXiv 2506.24096, `guedon2025milo`) extracts the
mesh **inside** training:

1. Each Gaussian spawns 9 pivots. A subset feeds a CGAL Delaunay tetrahedralisation (`tetranerf`),
   rebuilt every 500 iterations.
2. Each pivot carries a learnable occupancy/SDF. Differentiable marching tetrahedra makes a mesh in
   every iteration of the mesh phase.
3. nvdiffrast rasterises that mesh. The loss pulls its depth and normals toward the Gaussians'.

It shares authors and code lineage with SuGaR and GW.

Wrapper: `src/augenblick/reconstruction/milo.py`. Full reasoning:
`.claude/PLANS/milo-reconstruction-backend.md`.

Layout: `src/libs/milo/milo/` is the code and the required cwd, because `train.py`'s default
`--config_path ./configs/fast` is relative. `src/libs/milo/submodules/` holds the two rasterisers that
only MILo needs.

## Two recipes: `--densification regular|fast`

| | `regular` (default) | `fast` |
|---|---|---|
| Script | `train_regular_densification.py` | `train.py` |
| Upstream use | DTU, object-centric | the paper's T&T scenes |
| Densification | RaDe-GS/GOF style | Mini-Splatting2 (depth re-init, aggressive cloning, 2 simplifications) |
| Iterations | 30,000 | 18,000 (`configs/fast`) |
| Mesh config | `default_dtu` (mesh loop 20,001–30,000) | `default` (8,001–18,000) |

- **Extraction must match training** in iteration and mesh config (`mesh_extract_sdf.py` defaults to
  18000). The wrapper derives both from one field each.
- **Under `regular`, the mesh loop must start after `warn_until_iter` (3,000).** Until then the
  sampling helpers ask for a half-res camera set that only `train.py` builds (`KeyError: 2.0`).
- **Under `fast`, `regularization_from_iter` must be ≥ `densify_until_iter`** (both 3,000 by default).
  Otherwise densification reads `area_max`, which RaDe-GS does not return (`KeyError: 'area_max'`).
  `validate()` refuses the overlap.
- Under `fast`, the mask loss acts only from `regularization_from_iter`, because the Mini-Splatting2
  renderer returns no alpha.

## Extractors: `--extract tsdf|sdf`

- **`tsdf`** (default): `mesh_extract_regular_tsdf.py`.
  - Zeroes depth outside `gt_mask`. Scale-free: `depth_trunc = 2 × min camera-to-centre distance`,
    `voxel = depth_trunc / mesh_res`.
  - The range spans the **camera distance**, not the specimen. Upstream's `mesh_res 1024` left a
    turntable specimen ~150 voxels wide (98k faces on `UF_Herp_87980_cranium`). The wrapper's
    default gave 1.70M faces (7.6 min, ~56 GiB RSS).
- **`sdf`**: `mesh_extract_sdf.py` refines the SDF with the Gaussians frozen, then runs marching
  tetrahedra once more.
  - It **ignores masks** (`depth_fusion`'s `masks` argument is unused). Masks act only through the
    composited GT and the alpha loss.
  - Upstream never pairs it with the regular trainer.

## Masks and renders

- `--lambda_mask` (absent upstream) is an L1 between RaDe-GS alpha and the mask. GOF returns no alpha, so
  `validate()` refuses the pair.
- Render names are positional (`00000.png`) in sorted-name order. `nvs.pair_views` maps them back to
  stems.

Fixed training flags:

- `--data_device cpu`.
- `--test_iterations -1`: the final report would download LPIPS weights.
- `--checkpoint_iterations -1`: extraction reads `point_cloud/iteration_<N>/point_cloud.ply`, which
  keeps the occupancy fields.

## CUDA extensions

`gaussian_renderer/__init__.py` imports RaDe-GS and GOF at module level, so **both** must be built.

| Module | Source | Note |
|---|---|---|
| `diff_gaussian_rasterization_radegs` | `submodules/diff-gaussian-rasterization-radegs` | **renamed** (patch 8) |
| `diff_gaussian_rasterization_gof` | `submodules/diff-gaussian-rasterization_gof` | |
| `diff_gaussian_rasterization_ms`, `fused_ssim`, `tetranerf` | GW's `submodules/` | shared. Same code plus our compat edits |
| `simple_knn` | SuGaR's `submodules/simple-knn` | shared. Same code plus our `<cfloat>` include |

- `validate()` checks `tetranerf` before training, because upstream only
  warns and then fails at the first Delaunay.
- Both new extensions built **unpatched** on torch 2.9.1+cu130 / `cuda/13.0.2` / sm_120 (2026-10-24,
  job 47451128). They use `Tensor.data<T>()`, which 2.9 deprecates but keeps, and no `cub::Max`.

## Measured (2026-10-24, `UF_Herp_87980_cranium`, COLMAP input, rtx6000)

| Run | Wall time | Peak RSS | Mesh | Background vertices |
|---|---|---|---|---|
| `regular`, `--extract sdf` | 4,952 s (train 4,378 incl. 67 min mesh loop, extract 574) | 56 GiB | 2.88 M faces | 0.01 % |
| `--lambda_mask 0` | 3,953 s | 56 GiB | 2.50 M faces | **1.63 %** |

- Background = vertices on a zero mask pixel in ≥ half of the 48 views that see them. Same scene: PGSR
  0 %, GW 0.00 %, 2DGS 0.02 %. The mask loss keeps background geometry out of the Delaunay mesh.
- Decoded views dominate RSS, so `recon.sbatch`'s default memory leaves little headroom.
- Other backends with COLMAP input: 2dgs 1186 s, pgsr 2560 s, gw 2111 s, geosvr 3404 s.

## Licence

Research-only. The repo root and the rasterisers carry the Gaussian-Splatting licence (Inria/MPII,
non-commercial). `milo/LICENSE` is Apache-2.0.

## Vendoring

Copied in-tree from https://github.com/Anttwo/MILo at **`0c38aa65f8b768513964f13246ef1ae54f001c70`**
(2026-04-03).

- **Kept in `milo/`:** the 36 modules reachable from the two trainers, `render.py` and both extractors,
  plus `lpipsPyTorch/modules/`, `configs/` and `LICENSE`.
- **Dropped from `milo/`:** `blender/`, `eval/`, `scripts/`, `functional/`, `convert.py`, `metrics.py`,
  `mesh_extract_integration.py`, `render_blender_scene.py`, `gaussian_renderer/pgsr.py`,
  `utils/{adjacency,video}_utils.py`.
- **Dropped from the root:** `assets/`, `install.py`, `requirements.txt`, `.gitmodules`, the submodules
  `Depth-Anything-V2`, `nvdiffrast`, `diff-gaussian-rasterization_ms`, `fused-ssim`, `simple-knn`,
  `tetra_triangulation`, and `third_party/glm/{doc,test}` from both rasterisers.
- Do not install upstream's `requirements.txt`. The env already has every import, and that file pulls
  plain `opencv-python`.

### Local patches

`tests/test_recon_argv.py::test_milo_patches_present` guards these by grep.

| # | File | Change | Why |
|---|---|---|---|
| 1 | `scene/dataset_readers.py` `CameraInfo`, `readColmapCameras` | `mask_path` field. Resolve `masks/<stem>.png`. Print `Loaded N masks` | upstream takes masks only from an RGBA alpha |
| 2 | `utils/camera_utils.py` `loadCam` | read the mask at camera resolution into `Camera.gt_mask`. Composite GT onto the background | one composite for loss, GT export and report. No full-res RGBA decode (~45 GB at 432 × 24 MP) |
| 3 | `scene/dataset_readers.py` `readColmapSceneInfo` | `split.json` under `--eval`, filtered over the sorted list | shared held-out record. Keeps positional render order |
| 4 | `scene/dataset_readers.py` `readColmapSceneInfo`, `scene/__init__.py` | read an existing `points3D.ply`, else build in memory. `Scene` writes `input.ply` itself | upstream rewrote the scene's `points3D.ply` on every load (races, clobbers hull clouds) |
| 5 | `arguments/__init__.py` `read_config` | a CLI flag beats `configs/fast` | upstream overwrote every parsed value, so `--iterations 2000` trained 18000 |
| 6 | both trainers, `mesh_extract_sdf.py` | a mesh config ending `.yaml` is a path | custom schedules outside the vendored tree |
| 7 | `arguments/__init__.py` `OptimizationParams`, both trainers | `lambda_mask` + alpha-vs-mask L1 | mask parity with 2DGS/GW |
| 8 | `submodules/diff-gaussian-rasterization-radegs/` (dir, package, `setup.py`), `gaussian_renderer/radegs.py`, `gaussian_renderer/__init__.py` | rename to `diff_gaussian_rasterization_radegs` | the upstream name would replace SuGaR's rasteriser |
| 9 | both trainers | drop `network_gui.init` and the random port | array tasks on one node could collide on the port |
| 10 | `utils/regular_tsdf_utils.py` `post_process_mesh` | clamp the cluster index to the cluster count | `--num_cluster 50` on a 7-component mesh raised `IndexError` |

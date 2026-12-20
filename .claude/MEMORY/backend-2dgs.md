# `src/libs/2dgs/` — 2D Gaussian Splatting

Uses 2D surfels instead of 3D Gaussians for better surface geometry. Its CUDA rasterizer is
`submodules/diff-surfel-rasterization`. Run its `train.py` and `render.py` from `src/libs/2dgs`.

## Differences from vanilla 3DGS

Parameters are in `arguments/__init__.py`, defaults in brackets.

- **Surfel rasterization** of oriented disks. Outputs `rend_normal`, `rend_alpha`, `surf_depth`,
  `surf_normal`, `rend_dist`.
- **Normal consistency loss** (`lambda_normal`, 0.05): rendered normal vs. the depth-derived normal.
  Active after iteration 7000.
- **Distortion loss** (`lambda_dist`, 0.0): tightens the depth distribution along each ray. Active
  after iteration 3000.
- **`depth_ratio`** (0.0): blends expected (0) and median (1) depth. Use median for bounded scenes and
  expected for unbounded ones.
- **`opacity_cull`** (0.05): opacity pruning threshold.
- **Masks**: with `gt_alpha_mask`, GT background pixels become `bg_color`, and alpha is a 4th
  supervision channel.
- `render_items` lists what the GUI can show: RGB, Alpha, Normal, Depth, Edge, Curvature.

## Local additions: silhouette and hull losses

Added in `eb6d464`, off by default:

- **`lambda_mask_hull`**: the one-sided loss `relu(alpha - dilate(mask))` penalises opacity *outside* the
  GT silhouette. Max-pool dilation by `mask_dilate_kernel` removes floaters without eroding concavities.
  Needs masks.
- **`lambda_hull`** + **`hull_sdf_path`**: penalises Gaussian centres outside a precomputed visual-hull SDF,
  weighted by opacity. The weight falls linearly to 0 between the two `hull_anneal_*` iterations. The grid is
  an `.npz` with `sdf [D,H,W]` (z,y,x order) and `lo`/`hi` bounds. **Nothing in the tree writes one**:
  `sfm hull` emits a point cloud and a mesh.

Another local patch (unmarked): `utils/mesh_utils.py` limits `num_cluster` to the cluster count, and rejects an
empty mesh.

## Mesh extraction

`GaussianExtractor` (`utils/mesh_utils.py`) has two modes:

- **Bounded (default)**: TSDF fusion of rendered depth, with a bounding sphere estimated from the cameras.
  Writes the raw `fuse.ply` beside the final mesh. Negative values are automatic: `depth_trunc` = 2 ×
  bounding-sphere radius, `sdf_trunc` = 5 × `voxel_size`.
- **`--unbounded`** (experimental): marching cubes with spatial contraction (`utils/mcube_utils.py`).
  Writes `fuse_unbounded.ply`.

Wrapper facts:

- `--mesh_res` is 1024 upstream. At the wrapper's value, TSDF on a ~660-image scene peaked at 97 GiB RSS.
  `recon.sbatch`'s default memory was too small, 192 gb was enough.
- `--skip_train_export` skips the per-training-view PNGs (tens of GB at full resolution). Meshing is
  unaffected.
- The render stage gets `--skip_test` unless `--eval` is set.

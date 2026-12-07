# `src/libs/gaussian_wrapping/` — Gaussian Wrapping ("Blobs to Spokes")

Makes watertight, textured meshes by treating 3D Gaussians as stochastic oriented surface elements
(Gomez et al., 2026, arXiv:2604.07337). The vendored tree is trimmed to one path: every script accepts only
`--rasterizer ours`, which the wrapper passes.

`src/libs/gaussian_wrapping/` is the import root (`from scene.gaussian_model import ...`). The `gw`
backend calls each script by absolute path with **no `cwd`**. Python puts the script's directory on
`sys.path`, so the imports resolve. Flags that the wrapper does not know go **only to the training stage**.

## Stages

Under `--eval`, a held-out render (`render.py`) runs between stages 1 and 2.

1. **Training** (`train.py`). Fixed flags: `--data_device cpu` and `--exposure_compensation`. Under `--eval`
   compensation is off, because a held-out camera has no fitted exposure. `--max_gaussians` sets
   `--N_max_gaussians`. Uses multi-view NCC + geometric losses, normal-field densification (iterations
   ~22k–26k) and depth-normal regularization (`--rasterizer ours` sets `mask_depth_normal=True`).
2. **Pivot-based mesh extraction** (`pivot_based_mesh_extraction.py`). Fixed flags: `--sdf_mode ours`,
   `--dtype int32`, `--use_valid_mask`. Runs marching tetrahedra on a Delaunay tetrahedralisation of
   pivot points, then refines by binary search. `--postprocess` strips floaters.
3. **Texture refinement** (`texture_mesh.py`). Bakes per-vertex colours from rendered views with L1 +
   fused-SSIM, `sh_degree_for_texturing=0`.

## Outputs

```
<output_dir>/
├── point_cloud/iteration_<N>/point_cloud.ply   # trained Gaussians
├── cfg_args, time.txt, cameras.json, input.ply # scene metadata
├── mesh_ours_2pivots.ply                       # raw mesh
├── mesh_ours_2pivots_post.ply                  # floaters stripped
└── mesh_ours_2pivots_post_texture_refined_<iter-1>.ply
```

The names contain the SDF mode, the pivot count and the last texture iteration *index* (`texture_n_iter=1000`
→ `_999`). `get_mesh_path()` and `get_textured_mesh_path()` derive the names.

## Traps

- **A missing or wrong-size mask reports `Could not find Colmap scene info`.** A bare `except` in the reader hides
  the real error.
- **`--use_searched_pivots` breaks texturing.** Extraction then adds `_searched` to the mesh name, but
  `get_mesh_path()` does not, so the texture stage looks for a file that does not exist.
- **`--depth_order` fails by default.** `--depth_order_config` names a file that is not vendored. Pass
  `--depth_order_config default`. Its checkpoint path is relative to cwd.
- Standalone `pivot_based_mesh_extraction.py` needs an explicit `--sdf_mode ours`. Its default,
  `exact_computation`, raises `Invalid sdf mode`.
- "RaDe-GS/SOF rasterizer not installed" at import is harmless: those renderers are not vendored.

## Key components

| Path | Role |
|------|------|
| `train.py` | Optimisation loop. Loads YAML configs for multiview / depth-order / normal-field |
| `pivot_based_mesh_extraction.py` | `marching_tetrahedra_with_binary_search()`. The SDF comes from `integrate_ours`. `compute_valid_mask` reprojects pivots through every camera and ANDs `gt_mask` where present |
| `texture_mesh.py` | Optimises `_verts_colors` against rendered views with `ScalableMeshRenderer` / `MeshRenderer` (nvdiffrast) |
| `primal_adaptive_meshing_extraction.py` | Alternative extraction: sample an existing mesh, refine onto the occupancy isosurface, Delaunay reconstruct. `--bounding_box_method {scene,ground_truth,blender}` |
| `scripts/train_and_extract_gw_ours.py` | Upstream end-to-end driver |
| `scene/gaussian_model.py` | `GaussianModel`: `learn_occupancy`, `n_pivots_per_gaussian`, 3D Mip filter, exposure compensation, `densify_and_prune_radegs` |
| `scene/__init__.py` | COLMAP/Blender detection. Checkpoint load or `create_from_pcd` |
| `scene/mesh.py` | `Meshes`, `MeshRasterizer`, `MeshRenderer`, `ScalableMeshRenderer`, QEM utils, `return_delaunay_tets(method="tetranerf")` |
| `gaussian_renderer/ours.py` | `render_ours`, `integrate_ours`, `sample_depth_with_ours` (on `diff_gaussian_rasterization_gw`) |
| `extraction/pivots.py` | `get_intersecting_pivots_from_normals` (default), `get_pivots_by_scores`, `sample_random_pivots`, `get_searched_pivots` |
| `extraction/mesh.py` | `extract_mesh`, `compute_isosurface_value_from_depth` |
| `regularization/sdf/learnable.py` | `refine_intersections_with_binary_search`, SDF↔occupancy conversions |
| `regularization/sdf/depth_fusion.py` | `AdaptiveTSDF`, `evaluate_mesh_colors_all_vertices`, `frustum_cull_mesh` |
| `regularization/regularizer/multiview.py` | NCC patch matching + geometric consistency (`--multiview` defaults True) |
| `regularization/regularizer/normal_field.py` | Normal-field init, regularization, densification, non-maximal pruning |
| `regularization/regularizer/depth_order.py` | Depth-Anything-V2 supervision. Only with `--depth_order` |
| `arguments/__init__.py` | `ModelParams`, `PipelineParams`, `OptimizationParams`. `get_combined_args` merges the CLI with `cfg_args` from `model_path` |
| `configs/` | YAML presets: `mesh_in_the_loop/`, `multiview/`, `normal_field/`, `depth_order/`, `mesh/` |

## CUDA/C++ submodules (`submodules/`)

| Submodule | Purpose | When loaded | Built by setup |
|-----------|---------|-------------|---|
| `diff-gaussian-rasterization-gw` | Median-depth rasterizer | Always on the `ours` path | yes |
| `diff-gaussian-rasterization-ms` | Mini-Splatting2: fused-SSIM `_C` binding, `render_depth`/`render_simp` | Always (top-level import in `utils/loss_utils.py`) | yes |
| `fused-ssim` | Fast SSIM for the photometric loss | Always | yes |
| `warp-patch-ncc` | NCC patch matching for the multiview regularizer | Always | yes |
| `tetra_triangulation` | CGAL Delaunay tetrahedralisation | Pivot extraction | yes |
| `Depth-Anything-V2` (git submodule) | Monocular depth prior | `--depth_order` | no |

Texture refinement also needs `nvdiffrast`, which setup stage 6 installs from GitHub.

A change to a build here can affect MILo, which shares some of them ([backend-milo.md](backend-milo.md)).

## Local patches (unmarked)

Mask support also covers `train.py`, `pivot_based_mesh_extraction.py`, `texture_mesh.py`, `gaussian_renderer/ours.py`
and `utils/general_utils.py` (`d531485`).

# Reconstruction Backends (`augenblick recon`)

The synopses omit `--scene` and `--output`. They also omit these, which every backend except SuGaR takes:

- `-r -1`: input downscale. `-1` caps the long side at 1600 px. For Meshroom it sets only the held-out render size.
- `--eval` and `--no-score`: see [pipeline-evaluation.md](pipeline-evaluation.md).

A flag shown without a value has its default in the backend file or in `--help`.

```bash
# SuGaR: vanilla 3DGS → coarse SuGaR → mesh → refine → textured mesh (.obj)
augenblick recon sugar \
    [--gs_iterations 20000] [--gs_densify_grad_threshold] [--gs_densify_until_iter] \
    [--gs_lambda_dssim] [--gs_sh_degree] [--iteration_to_load 7000] \
    [--regularization dn_consistency] [--surface_level] [--n_vertices] \
    [--gaussians_per_triangle] [--refinement_iterations] [--low_poly] [--high_poly] \
    [--refinement_time short|medium|long] [--square_size] [--postprocess_mesh] [--white_background] [--gpu]

# 2DGS: training + TSDF mesh extraction
augenblick recon 2dgs \
    [--iterations 30000] [--test_iterations ...] [--save_iterations ...] \
    [--lambda_dist] [--lambda_normal] [--depth_ratio] \
    [--densify_grad_threshold] [--densify_until_iter] [--opacity_cull] [--white_background] \
    [--voxel_size -1.0] [--depth_trunc -1.0] [--sdf_trunc -1.0] [--num_cluster 50] \
    [--unbounded] [--mesh_res 4096] [--skip_mesh] [--skip_train_export] \
    [--lambda_mask_hull 0] [--mask_dilate_kernel 9] \
    [--hull_sdf_path <grid.npz>] [--lambda_hull 0] [--hull_anneal_start_iter 500] [--hull_anneal_end_iter 15000]

# PGSR: training + TSDF mesh extraction
augenblick recon pgsr \
    [--iterations 30000] [--test_iterations ...] [--save_iterations ...] \
    [--max_abs_split_points 0] [--opacity_cull_threshold 0.05] \
    [--lambda_dssim] [--single_view_weight] [--multi_view_ncc_weight] [--multi_view_geo_weight] \
    [--multi_view_num] [--densify_grad_threshold] [--densify_until_iter] [--white_background] \
    [--max_depth 10.0] [--voxel_size 0.001] [--num_cluster] [--use_depth_filter] [--skip_mesh]

# Gaussian Wrapping: training → pivot mesh extraction → texture refinement
augenblick recon gw \
    [--iterations 30000] [--sh_degree 3] [--max_gaussians 6000000] \
    [--densify_until_iter] [--densify_grad_threshold] [--lambda_depth_normal] \
    [--multiview_factor] [--<many>_lr ...] [--extract_iteration] \
    [--n_pivots 2] [--std_factor 3.0] [--n_binary_steps 10] [--isosurface_value 0.0] \
    [--use_searched_pivots] [--use_smallest_axis_as_normal] \
    [--no-postprocess] [--no-filter_large_edges] \
    [--texture_n_iter 1000] [--texture_lambda_dssim] [--texture_lr 0.0025] [--texture_sh_degree]

# GeoSVR: sparse-voxel training (yacs preset + flags) → render → TSDF mesh
augenblick recon geosvr \
    [--preset dtu|tnt|none] [--sche_mult 1.0] [--lambda_depthanythingv2 0.1] \
    [--no-da2_uncertainty] [--power_level_uncertainty 1.0] [--voxel_dropout_min 0.5] \
    [--multi_view_ncc_weight 0.05] [--multi_view_geo_weight 0.01] \
    [--lambda_rectify 1e-5] [--lambda_scaling_penalty 1e-6] [--lambda_mask 0.5] \
    [--white_background] [--tsdf fixed|auto] [--radius_scale 2.0] \
    [--voxel_size 0.001] [--max_depth 5.0] [--sdf_trunc_scale 4.0] \
    [--num_cluster 1] [--use_depth_filter] [--evaluation_resolution -1]

# MILo: Gaussians with a Delaunay mesh extracted inside training → TSDF mesh (or `--extract sdf`)
augenblick recon milo \
    [--densification regular|fast] [--iterations] [--densify_until_iter] \
    [--regularization_from_iter] [--mesh_config <name|path.yaml>] [--rasterizer radegs|gof] \
    [--imp_metric indoor|outdoor] [--dense_gaussians] [--decoupled_appearance] \
    [--lambda_mask 0.1] [--white_background] [--extract tsdf|sdf] [--refine_iter 1000] \
    [--remove_oof_vertices] [--mesh_res 4096] [--num_cluster 50]

# NeuS2: hash-grid SDF → marching cubes
augenblick recon neus2 \
    [--n_steps 30000] [--ek_loss_weight 0.01] [--mask_loss_weight 0.0] [--log2_hashmap_size 22] \
    [--n_levels 14] [--top_resolution 2048] [--mc_res 1024] \
    [--num_cluster 1] [--color_query radial|camera] [--bound_percentile 1.0] [--bound_margin 1.1] \
    [--evaluation_resolution -1] [--keep_staged]

# Meshroom: dense stages on the shared SfM → textured mesh (.obj)
augenblick recon meshroom \
    [--sfmdata <scene>/alicevision.sfm] [--template <scene>/meshroom_template.mg] \
    [--meshroom_root $MESHROOM_ROOT] [--meshroom_python $MESHROOM_PYTHON] \
    [--alicevision_root $ALICEVISION_ROOT] [--keep_cache]
```

## Requirements and mesh paths

`validate()` or `prepare()` checks most of these before training.

| Backend | Extra requirements | Final mesh under `<output>/` |
|---------|--------|------|
| [SuGaR](backend-sugar.md) | — | `sugar/refined_mesh/<scene>/` (textured `.obj`) |
| [2DGS](backend-2dgs.md) | — | `train/ours_<iter>/fuse_post.ply` |
| [PGSR](backend-pgsr.md) | — | `mesh/tsdf_fusion_post.ply` |
| [GW](backend-gaussian-wrapping.md) | masks if `masks/` exists | `mesh_ours_<n>pivots_post.ply`, and a textured copy |
| [GeoSVR](backend-geosvr.md) | masks if `--lambda_mask > 0` | `mesh/tsdf/tsdf_fusion_post.ply` |
| [MILo](backend-milo.md) | `tetranerf`. Masks and RaDe-GS if `--lambda_mask > 0` | `mesh_regular_tsdf_res<mesh_res>_post.ply`, or `mesh_learnable_sdf.ply` with `--extract sdf` |
| [NeuS2](backend-neus2.md) | `pyngp`, masks, pinhole cameras | `mesh/neus2_post.ply` |
| [Meshroom](baseline-meshroom.md) | AliceVision, SfMData that matches the COLMAP model | `textured_mesh/texturedMesh.obj` |

"Masks" means one mask per **registered** image.

## Local patches that several backends share

Most are unmarked. The backend files add only details that are specific to one method.

| Patch | Backends |
|---|---|
| Reads `masks/<stem>.png` | SuGaR, 2DGS, PGSR, GW, GeoSVR, MILo |
| Holds out the `split.json` views under `--eval` | SuGaR, 2DGS, PGSR, GW, GeoSVR, MILo |
| Records the views it used, for `eval.nvs --require-complete` (`record_selection`) | 2DGS, PGSR, GW, GeoSVR, MILo |
| Keeps an existing `points3D.ply` | PGSR, GW, MILo |
| Starts no GUI server | SuGaR, 2DGS, GW, MILo |

## Reference runtimes

138 images at 6240x4160 with masks, end to end on an A100 PCIe 40 GB: COLMAP+SuGaR ~80 min ·
COLMAP+2DGS ~40 min · COLMAP+PGSR ~70 min · COLMAP+GW ~65 min · Meshroom ~60 min.

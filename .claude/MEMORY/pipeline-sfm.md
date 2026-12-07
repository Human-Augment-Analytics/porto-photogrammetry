# Data Preparation and SfM Entry Points

Every method writes a [COLMAP scene](scene-format.md). `vggt` and `dvlt` also write `sparse/0/points.ply`. Their
flag semantics are in the linked backend files.

| Method | Cameras and points from | Tracks |
|---|---|---|
| [`vggt`](backend-vggt.md) | one forward pass, or BA with `--use_ba` | only with `--use_ba` |
| [`dvlt`](backend-dvlt.md) | one forward pass | no |
| `colmap`, `glomap` | masked SIFT, incremental or global mapping | yes |
| `turntable` | an exact turntable rig fitted to the input scene | yes |
| `hull` | the input scene, with a new init cloud | as the input |

## Data preparation

```bash
python pipeline/preparation/prepare_uf_dataset.py <input_dir> \
    [--out <output_dir>] [--mode {copy,move,symlink}] [--include-unmatched]
```

Splits mixed images and masks (`<stem>.JPG` + `<stem>.jpg.mask.png`) into `images/*.jpg` + `masks/<stem>.png`.

- It searches **recursively**, so one run merges all `cameraN/` folders of a specimen into one scene. Repeated
  stems get their folder name as a prefix.
- If subdirectories hold images, it ignores images at the top level.
- It drops images without a mask, unless you pass `--include-unmatched`.
- The default output is `<input_dir>_organized`, beside the input.

## VGGT (`augenblick sfm vggt`)

```bash
augenblick sfm vggt --scene <dir> --output <dir> \
    [--use_masks] [--mask_erode_px 3] [--seed 42] \
    [--conf_perc_thresh 25.0]    \  # depth-confidence percentile floor, both modes
    [--use_ba]                   \  # tracks + bundle adjustment
    [--shared_camera] [--camera_type SIMPLE_PINHOLE] \
    [--max_reproj_error 32.0] [--vis_thresh 0.2] \
    [--min_inlier_per_frame 16] [--min_valid_frames 0.6] \  # BA inlier floors
    [--query_frame_num 24] [--max_query_pts 4096] [--no-fine_tracking]
```

## DVLT (`augenblick sfm dvlt`)

```bash
augenblick sfm dvlt --scene <dir> --output <dir> \
    [--use_masks] [--mask_pose_fit] [--inference_steps 12] [--img_size 504] \
    [--conf_perc_thresh 25.0] [--max_points 100000] [--decode_chunk_size 32] \
    [--checkpoint nvidia/dvlt] [--seed 42]
```

## Masked COLMAP and GLOMAP (`augenblick sfm colmap|glomap`)

```bash
augenblick sfm {colmap,glomap} --scene <dir> --output <dir> \
    [--max_image_size 2400] [--camera_model SIMPLE_PINHOLE]
```

Uses the pycolmap API, not the `colmap` CLI: `extract_features` with `ImageReaderOptions.mask_path` →
`match_exhaustive` → mapping. It writes the model with the most registered images to `sparse/0/`.

- `colmap` uses `incremental_mapping`. `glomap` uses `pycolmap.global_mapping`. If pycolmap lacks that, it
  fails with `GLOMAP_UNAVAILABLE` (verified with PyCOLMAP 4.1.1).
- `camera_mode=PER_IMAGE`, one thread per available CPU, no undistortion.
- Logs `COLMAP_DONE` / `GLOMAP_DONE`. Fails with `COLMAP_FAIL` / `GLOMAP_FAIL` if no model reconstructs.

## Turntable refinement (`augenblick sfm turntable`)

Fits a fixed rotation axis and a constant angular step, then re-solves the poses on circular orbits.

```bash
augenblick sfm turntable --scene <existing_colmap_scene> --output <dir> \
    [--use_masks] [--camera_regex 'camera\d+'] [--step_deg <float>] \
    [--max_image_size 2400] [--retriangulate {auto,tracks,sift}] \
    [--max_reproj <px>] [--rig_ba {auto,on,off}] [--rig_ba_iters 3]
```

1. Group images into physical cameras by `--camera_regex`. Order each group by the last integer in the filename
   (`order_key`).
2. `fit_axis_step()` fits a plane to each group's camera centres (SVD) for the axis. The step is the
   least-squares slope of unwrapped angle vs. frame index, median across groups.
3. The step's **sign is ambiguous**. Fit `+step` and `-step` and keep the lower centre error (skipped with
   `--step_deg`).
4. `--retriangulate auto` picks `tracks` when the input's mean track length is ≥ 3.0, else `sift`.
5. `tracks`: optional rig-constrained BA (resection–intersection rounds) refines axis, step and rig. Then
   `apply_track_preserving()` re-triangulates the existing tracks against the fixed poses. The reprojection
   threshold defaults to 2.5x the median, at least 2 px. Cameras become SIMPLE_PINHOLE.
6. `sift`: masked SIFT + exhaustive matching, per-group shared focal (median), then
   `pycolmap.triangulate_points` against the fixed poses.

`--use_masks` turns on automatically when the input has `masks/`. `--rig_ba off` exists for ablations.

## Visual-hull initialisation (`augenblick sfm hull`)

```bash
augenblick sfm hull --scene <existing_colmap_scene_with_masks> --output <dir> \
    [--res 256] [--tau 0.92] [--min_seen_frac 0.5] [--mask_downscale 4] [--img_downscale 4] \
    [--pad 0.08] [--bbox_percentile 0.5] [--n_points 300000] [--mask_pool decimate|max] \
    [--soft_surface] [--component_frac 0.005] [--max_expansions 3] \
    [--no-save_mesh] [--no-use_split] [--no-occlusion_aware] [--no-auto_bounds] \
    [--no-refine_bounds] [--no-write_normals]
```

Carves the silhouettes through the input poses: a voxel survives when ≥ `tau` of
the cameras that see it vote inside the mask. It meshes the result, samples and colours `n_points` on it, and
writes them with normals as `sparse/0/points3D.ply`. It also writes `visual_hull.ply`.

Poses, intrinsics, `points3D.bin` and `split.json` pass through unchanged, which makes it a clean
initialisation ablation.

- The trimmed SfM cloud sizes the grid. `auto_bounds` grows it and re-carves when the hull touches the
  boundary. `refine_bounds` re-carves on a grid tightened onto the hull.
- With a `split.json` it uses **training views only**, so held-out views never leak into the init
  (`--no-use_split` overrides).
- `mask_pool max` is the conservative outer bound but measurably inflates the hull. The default is `decimate`.

## Reference runtimes

138 images at 6240x4160 with masks, B200 80 GB: COLMAP ~10 min · VGGT ~3 min · VGGT+BA ~15 min.

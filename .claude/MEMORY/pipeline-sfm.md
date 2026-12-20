# Data Preparation and SfM Entry Points

Every method writes a [COLMAP scene](scene-format.md). `vggt`, `dvlt` and `loopmap` also write
`sparse/0/points.ply`. Flag semantics are in the linked backend files.

| Method | Cameras and points from | Tracks |
|---|---|---|
| [`vggt`](backend-vggt.md) | one forward pass, or BA with `--use_ba` | only with `--use_ba` |
| [`dvlt`](backend-dvlt.md) | one forward pass | no |
| [`loopmap`](backend-loopmap.md) | one looped forward pass | no |
| `colmap`, `glomap` | masked SIFT, incremental or global mapping | yes |
| [`gluemap`](backend-gluemap.md) | VGGT predictions, global mapping, then BA | yes |
| [`blast3r`](backend-blast3r.md) | dense matches, then one GPU BA | yes |
| `turntable` | an exact turntable rig fitted to the input scene | yes |
| `hull` | the input scene, with a new init cloud | as the input |

## Rules that several methods share

- **Images:** `loopmap`, `gluemap` and `blast3r` need a flat `images/` with only `.jpg`, `.jpeg` or `.png` files
  (`gluemap` also reads `.bmp` and `.tiff`).
- **Shape:** `loopmap` and `blast3r` also need EXIF orientation 1 and one aspect ratio. Resolutions may mix.
  Their `--long_side` and `--size` must be multiples of 16.
- **Masks:** with `--use_masks`, these three leave out images that have no mask.
- **Exit codes:** they exit 2 with `<METHOD>_UNAVAILABLE` if the install or a checkpoint is missing, and with
  `<METHOD>_FAIL` if the run gives no usable model.
- **Databases:** `colmap`, `glomap` and `gluemap` build their SQLite database in `$TMPDIR` and copy results out.
  SQLite memory-maps its WAL index, and on Lustre (`/blue`) that mapping crashed GLOMAP extraction with SIGBUS.
- **Unsupported frames:** `colmap`, `glomap`, `gluemap` and `blast3r` deregister frames that observe no 3D
  point. Global mapping places such frames without constraint: up to 2.6e6 units away on a mandible whose
  cameras sit ~3.5 from it. Splatting backends size their scene from the camera spread, so one stray camera
  crashes GW (`compute_3D_filter`, empty `max()`). A camera with only a few points can still land far out. That
  is reported as a GLOMAP failure, not filtered.

## Check the poses before `recon`

**Camera check.** Project the core object points (in-mask, within the 90th-percentile distance of their median)
into every camera. Require ≥ 80% of them in frame for each camera. On scene 14 with `gluemap` poses, GW kept a mesh
fragment that about half the cameras miss. Its texture step then crashed on the first empty view:
`'NoneType' object has no attribute 'pix_to_face'`.

The check needs no reference, but it does not detect a missed flip (below) or a bad focal. A finished GW run does
not prove good poses either. Look at the mesh.

**Specimens turned over mid-scan.** Scenes 11 (`UF_Mammals_10941_skull`) and 14 (`UF_Mammals_1199_mandible`)
are two 360° turns at 8° per image. The specimen was turned over between them, after about image 46 of each
ring. `colmap` recovers the flip: 2717 / 1803 points are seen on both sides, with ~1 px error. **Use `colmap` as
the reference on such scenes, never `dvlt` or `gluemap`**, which miss the flip (2026-12).

| Method | Scene 14 | Scene 11 |
|---|---|---|
| `blast3r --use_masks --keep_far_kpts` | recovers the flip, focal ~30% low | fails |
| `loopmap --use_masks --mask_input` | recovers the flip, but GW gives no usable mesh | fails |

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

## LoopMap (`augenblick sfm loopmap`)

```bash
augenblick sfm loopmap --scene <dir> --output <dir> \
    [--use_masks] [--mask_input] [--mask_fill 1.0] [--long_side 512] \
    [--max_steps 32] [--stop_cutoff 0.2] [--quantize_weights] \
    [--accelerate {off,auto,balanced,sparse,low_vram}] \
    [--no-filter_edges] [--max_points 100000] [--seed 42]
```

## GLUEMAP (`augenblick sfm gluemap`)

```bash
augenblick sfm gluemap --scene <dir> --output <dir> \
    [--use_masks] [--mask_keep_frac 0.5] [--skip_doppelgangers] [--coarse_only] \
    [--camera_model {SIMPLE_PINHOLE,PINHOLE}] [--intrinsics_mode {SHARED,PER_FOLDER,PER_CAMERA}] \
    [--num_neighbors 100] [--num_track_per_img 1024] [--max_num_tracks N] [--batch_size 30] \
    [--valid_pose_threshold 0.05] [--keep_workdir]
```

## BLASt3R (`augenblick sfm blast3r`)

```bash
augenblick sfm blast3r --scene <dir> --output <dir> \
    [--use_masks] [--mask_fill 1.0] [--keep_far_kpts] [--size 512] [--kpt_spacing 8] \
    [--max_reproj_error 2.0] [--retrieval_mode coreset_fps_30] [--num_retrieved_images 40] \
    [--no-mono_cam] [--seed 0] [--save_scene]
```

## Masked COLMAP and GLOMAP (`augenblick sfm colmap|glomap`)

```bash
augenblick sfm {colmap,glomap} --scene <dir> --output <dir> \
    [--max_image_size 2400] [--camera_model SIMPLE_PINHOLE]
```

Uses the pycolmap API, not the `colmap` CLI: `extract_features` with `ImageReaderOptions.mask_path` →
`match_exhaustive` → mapping. It writes the model with the most registered images to `sparse/0/`.

- `colmap` uses `incremental_mapping`. `glomap` uses `pycolmap.global_mapping`. If pycolmap lacks that, it
  fails with `GLOMAP_UNAVAILABLE` (verified with PyCOLMAP 4.1.1). Its BA runs on CPU, because the wheel's Ceres
  has no CUDA.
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

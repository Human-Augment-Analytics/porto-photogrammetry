# Data Preparation and SfM Entry Points

All SfM paths emit the same COLMAP scene layout — see [scene-format.md](scene-format.md). Every
method takes `--scene <dir> --output <dir>`. Seven build a model from images alone (`vggt`,
`dvlt`, `loopmap`, `colmap`, `glomap`, `gluemap`, `blast3r`); two are `SceneRefiner`s that need an existing
`sparse/0/` (`turntable`, `hull`).

## Data preparation

```bash
python pipeline/preparation/prepare_uf_dataset.py <input_dir> \
    [--out <output_dir>] [--mode {copy,move,symlink}] [--include-unmatched]
```

Splits a flat directory of mixed images and masks (`<stem>.JPG` + `<stem>.jpg.mask.png`) into
`images/` + `masks/`. Images normalised to `.jpg`, masks to `.png` named after the image stem.

## VGGT → COLMAP (`augenblick sfm vggt`)

```bash
augenblick sfm vggt \
    --scene <dir>                \  # must contain images/
    --output <dir>               \
    [--use_masks] [--mask_erode_px 3] [--seed 42] \
    [--conf_perc_thresh 25.0]    \  # depth-confidence percentile floor, both modes
    [--use_ba]                   \  # VGGSfM tracker + pycolmap BA
    [--shared_camera] [--camera_type SIMPLE_PINHOLE] \
    [--max_reproj_error 32.0] [--vis_thresh 0.2] \
    [--min_inlier_per_frame 16] [--min_valid_frames 0.6] \  # BA inlier floors
    [--query_frame_num 24] [--max_query_pts 4096] [--no-fine_tracking]
```

Runs VGGT inference, writes `sparse/0/`, exports `points.ply`, and **symlinks** `images/` (plus
`masks/`, when the input has them) into the output rather than copying — so an output scene breaks
if its input moves. Logs per-stage runtimes (model load, inference, tracking+BA) and a total.

`--use_masks` does two things: masks zero VGGT's `depth_conf` outside the subject in both modes,
and under `--use_ba` they also filter the tracker's query points, dropping any that land on
background. `mask_erode_px` (default 3) shrinks the foreground first, so detectors firing on the
silhouette seam do not seed tracks that drift onto the turntable. A frame with no mask is
unconstrained, not empty. Loaders never composite masks into the image; RGBA inputs flatten onto
black — 0 reads as "nothing here" downstream — masked or not.

- **No BA (default):** VGGT depth + camera predictions directly; filter by `conf_perc_thresh`,
  random-subsample to 100k points, write PINHOLE cameras at 518 px, then rescale to original
  resolution.
- **With `--use_ba`:** VGGSfM tracker for correspondences, then `pycolmap.bundle_adjustment()`.
  Operates at 1024 px internally; supports SIMPLE_PINHOLE and shared-camera modes.

`conf_perc_thresh` (default 25) is a percentile of VGGT's `depth_conf` map, taken over pixels with
confidence > 0 (masking zeroes the background; VGGT's own confidence is > 1) and turned into one
absolute floor per run, read in both modes: without BA it selects which depth pixels become 3D
points; with BA the tracker samples the same map at each query point and drops the ones below it.
Two traps: the BA-path filter is skipped entirely unless more than 512 query points clear it, so a
low-confidence frame keeps all of them; and earlier runs used an absolute floor (hardcoded 1.2,
then `conf_thres_value` 2.0), so they are not comparable to percentile-filtered ones.

BA drops a frame with fewer than `min_inlier_per_frame` surviving tracks instead of aborting, and
skips BA outright unless `min_valid_frames` — a *fraction* of the frame count, not a count — still
clear that floor. Masking starves frames, so these are the knobs to reach for when
`--use_masks --use_ba` produces nothing. A dropped frame still lands in `sparse/0/` at its raw
VGGT pose with no observations, so `num_reg_images()` counts it.

README's benchmarked BA invocation overrides the defaults:
`--use_ba --shared_camera --max_reproj_error 32 --max_query_pts 1048576 --query_frame_num 8`.

Model/geometry internals: [backend-vggt.md](backend-vggt.md).

## DVLT → COLMAP (`augenblick sfm dvlt`)

```bash
augenblick sfm dvlt --scene <dir> --output <dir> \
    [--use_masks] [--mask_pose_fit] [--inference_steps 12] [--img_size 504] \
    [--conf_perc_thresh 25.0] [--max_points 100000] [--decode_chunk_size 32] \
    [--checkpoint nvidia/dvlt] [--seed 42]
```

NVIDIA's Deja View looping transformer: the same contract as VGGT *without* BA. One forward
pass gives camera-to-world poses, intrinsics and depth unprojected through those poses, written
as a PINHOLE, per-image-camera model plus `sparse/0/points.ply`; `images/` (and `masks/`) are
symlinked like VGGT.

- `--inference_steps` is the recurrent loop count K, a model-constructor argument; outside the
  evaluated 8–16 it warns and proceeds.
- `--img_size` is the long edge fed to the network, then **centre-cropped** to multiples of 14
  (not VGGT's square pad). `_to_original` maps cameras and 2D points back per image, so VGGT's
  rescale helper does not apply.
- `--conf_perc_thresh` is a percentile over *valid* pixels (finite, not padding and, with
  `--use_masks`, masked-in), so masking does not shift the cutoff. Same semantics as VGGT's.
- `--use_masks` only drops points; `--mask_pose_fit` (requires `--use_masks`) also weights the
  pose fit by the masks, via a vendored local patch.
- `--decode_chunk_size` exists because decoding all frames at once overflows CUDA 32-bit
  indexing on ~276-frame scenes; chunking does not change the output.
- Weights `nvidia/dvlt` come from the HF hub into `$HF_HOME`. Vendoring and licence:
  [backend-dvlt.md](backend-dvlt.md).

## LoopMap → COLMAP (`augenblick sfm loopmap`)

```bash
augenblick sfm loopmap --scene <dir> --output <dir> \
    [--use_masks] [--mask_input] [--mask_fill 1.0] [--long_side 512] [--max_steps 32] [--stop_cutoff 0.2] \
    [--accelerate {off,auto,balanced,sparse,low_vram}] [--quantize_weights] \
    [--no-filter_edges] [--max_points 100000] [--seed 42]
```

Meta's looped VGGT-Ω, with the same contract as `sfm dvlt`: one PINHOLE camera per image at its original
size, one observation per 3D point, plus `sparse/0/points.ply`. It needs a CUDA GPU and gated weights.

- `images/` flat, `.jpg .jpeg .png`, one aspect ratio (within 1%; resolutions may mix), EXIF
  orientation 1; `--long_side` a multiple of 16.
- `--use_masks` discards images without a mask (logged) and drops off-mask points. The network still
  sees the background, so poses change only through the discarded images.
- `--mask_input` (needs `--use_masks`) also blanks the background before the network sees it
  (`--mask_fill`: 1 white, 0 black), which does change the poses. It recovered the mid-scan flip on one of
  two scenes, but not accurately enough to mesh; without it the flip is missed on both.
- `--stop_cutoff 0` runs exactly `--max_steps` passes.
- The defaults run the exact model; `--accelerate` and `--quantize_weights` approximate it. Frame map,
  weights, results, licence (noncommercial, outputs included): [backend-loopmap.md](backend-loopmap.md).

## Masked COLMAP (`augenblick sfm colmap`)

```bash
augenblick sfm colmap --scene <dir> --output <dir> \
    [--max_image_size 2400] [--camera_model SIMPLE_PINHOLE]
```

pycolmap-based (not the `colmap` CLI): `extract_features` with
`ImageReaderOptions.mask_path` → `match_exhaustive` → `incremental_mapping`, then writes the
model with the most registered images to `sparse/0/`.

- `images/` and `masks/` are **symlinked** into the output dir, not copied.
- COLMAP expects a mask named `<image_name>.png` (i.e. `foo.jpg.png`), so the script builds a
  `masks_colmap/` dir of symlinks renamed `<stem>.jpg.png`. Same trick in the turntable script.
- `camera_mode=PER_IMAGE`, one thread per CPU in the job's affinity, no undistortion step.
- Prints `COLMAP_FAIL` and exits 2 if no model reconstructs; otherwise `COLMAP_DONE`.
- **`sfm glomap`** subclasses it and swaps only the mapper for `pycolmap.global_mapping`: the
  global mapper built into COLMAP 4.x, not standalone GLOMAP. Needs pycolmap >= 4 (both HPG envs
  carry 4.1.1); its bundle adjustment runs on CPU (Ceres has no CUDA in the wheel).
- **The database is built in `$TMPDIR`** and copied to `<output>/database.db` afterwards, even on
  failure. SQLite memory-maps its WAL index (`database.db-shm`), and on Lustre (`/blue`) that
  mapping SIGBUSed GLOMAP extraction.
- **Frames that observe no 3D point are deregistered before writing.** Global positioning places
  such images unconstrained — up to 2.6e6 units out on a mandible whose cameras sit ~3.5 from
  it — and splatting backends size their scene from the camera spread, so one stray camera
  makes GW's Gaussians leave every frustum (`compute_3D_filter` then crashes on an empty
  `max()`). Cameras with a handful of points can still land far out; that is reported as a
  GLOMAP failure, not filtered.

## GLUEMAP → COLMAP (`augenblick sfm gluemap`)

```bash
augenblick sfm gluemap --scene <dir> --output <dir> \
    [--use_masks] [--mask_keep_frac 0.5] [--skip_doppelgangers] [--coarse_only] \
    [--camera_model {SIMPLE_PINHOLE,PINHOLE}] [--intrinsics_mode {SHARED,PER_FOLDER,PER_CAMERA}] \
    [--num_neighbors 100] [--num_track_per_img 1024] [--max_num_tracks N] [--batch_size 30] \
    [--valid_pose_threshold 0.05] [--keep_workdir]
```

Global SfM over VGGT star predictions (vendored `src/libs/gluemap`, `vggt` backbone only). B200
env only; elsewhere `validate()` exits 2 with `GLUEMAP_UNAVAILABLE` before any GPU work. Writes
`sparse/0/` from GLUEMAP's `gluemap_aba/` (`coarse/` with `--coarse_only`) and keeps both under
`<output>/gluemap/`.

- `images/` must be flat, with suffixes GLUEMAP reads (`.png .jpg .jpeg .bmp .tiff`).
- `--use_masks` masks SIFT, filters tracks before each BA and weights pose scores by the masks,
  then drops points mostly observed off them; **images without a mask are skipped**, as in
  COLMAP. Masks do not fix turntable drift.
- Pinhole only: GLUEMAP sets no distortion.
- **Check camera/point consistency before `recon`**: on turntable scene 14 every GLUEMAP run
  failed it and GW's texture step crashed. Details, cost and patches:
  [backend-gluemap.md](backend-gluemap.md).

## BLASt3R → COLMAP (`augenblick sfm blast3r`)

```bash
augenblick sfm blast3r --scene <dir> --output <dir> \
    [--use_masks] [--mask_fill 1.0] [--keep_far_kpts] [--size 512] [--kpt_spacing 8] [--max_reproj_error 2.0] \
    [--retrieval_mode coreset_fps_30] [--num_retrieved_images 40] [--no-mono_cam] [--seed 0] [--save_scene]
```

BLASt3R's offline pipeline in-process (vendored `src/libs/blast3r`, installed **non-editable**: edits
there need a reinstall). B200 env only; elsewhere `validate()` exits 2 with `BLAST3R_UNAVAILABLE`.
Writes a track-backed `sparse/0/` with one PINHOLE camera at the original size; `--save_scene` also
keeps upstream's `blast3r/scene.pth` (network frame).

- `images/` flat, `.jpg .jpeg .png`, one size, EXIF orientation 1; `--size` a multiple of 16.
- `--max_reproj_error` is in **network** px (2.0 ≈ 24 original px at `--size 512`).
- `--use_masks` drops images without a mask (logged), blanks the background for retrieval and matching
  (`--mask_fill`: 1 white, -1 black, -1.1 BLASt3R's own value), and removes matches off the masks.
- **Use `--use_masks --keep_far_kpts` where the specimen was turned over mid-scan.** It recovers the
  flip on scene 14 (focal still ~30% low) but fails on scene 11, where only `colmap` does. The camera
  check does not detect a missed flip. Details, frame map, cost, patches:
  [backend-blast3r.md](backend-blast3r.md).

## Turntable refinement (`augenblick sfm turntable`, added `44d02b7`, BA in `0b5b069`)

Post-processes an **existing COLMAP scene** (it needs `sparse/0/` as input, so run VGGT/COLMAP
first) by fitting an exact turntable rig — fixed rotation axis, constant angular step — and
re-solving poses on circular orbits.

```bash
augenblick sfm turntable \
    --scene <existing_colmap_scene> --output <dir> \
    [--use_masks] [--camera_regex 'camera\d+'] [--step_deg <float>] \
    [--max_image_size 2400] [--retriangulate {auto,tracks,sift}] \
    [--max_reproj <px>] [--rig_ba {auto,on,off}] [--rig_ba_iters 3]
```

Flow:
1. Group images into physical cameras by `--camera_regex` (default `camera\d+`), order within a
   group by the last integer in the filename (`order_key`).
2. `fit_axis_step()` — SVD-fit a plane to each group's camera centres for the axis; angular step
   from a least-squares slope of unwrapped angle vs. frame index, median across groups.
3. Step **sign is ambiguous**: both `+step` and `-step` are fitted and the one with lower centre
   error wins (skipped when `--step_deg` is given).
4. Retriangulation mode: `auto` picks `tracks` when the input mean track length >= 3.0, else
   falls back to masked SIFT (`sift`).
5. `tracks` mode: optional rig-constrained BA (`rig_ba`, resection–intersection rounds) refines
   axis/step/rig, then `apply_track_preserving()` re-triangulates existing tracks against the
   fixed poses with an adaptive reprojection threshold (default `2.5x` the median). Cameras are
   rewritten as SIMPLE_PINHOLE.
6. `sift` mode: masked SIFT + exhaustive matching, per-group shared focal (median), then batched
   DLT triangulation.

`--use_masks` auto-enables when `<input>/masks/` exists. `--rig_ba off` exists for ablations.

## Visual-hull initialisation (`augenblick sfm hull`)

```bash
augenblick sfm hull --scene <existing_colmap_scene_with_masks> --output <dir> \
    [--res 256] [--tau 0.92] [--min_seen_frac 0.5] [--mask_downscale 4] [--img_downscale 4] \
    [--pad 0.08] [--bbox_percentile 0.5] [--n_points 300000] [--mask_pool decimate|max] \
    [--soft_surface] [--component_frac 0.005] [--max_expansions 3] \
    [--no-save_mesh] [--no-use_split] [--no-occlusion_aware] [--no-auto_bounds] \
    [--no-refine_bounds] [--no-write_normals]
```

A `SceneRefiner` that also **requires `masks/`**. It space-carves the silhouettes through the
input poses (a voxel survives when ≥ `tau` of the cameras that see it vote inside the mask),
meshes the result, samples and colours `n_points` on it, and writes them, with normals, as
`sparse/0/points3D.ply`. Poses, intrinsics, `points3D.bin` and `split.json` are copied through
unchanged and the media symlinked, so output differs from input **only in the init cloud**: an
initialisation ablation with everything else held fixed. `visual_hull.ply` is also written
unless `--no-save_mesh`.

- The grid is sized from the trimmed SfM cloud; `auto_bounds` grows and re-carves when the hull
  touches the boundary, and `refine_bounds` re-carves on a grid tightened onto the hull.
- With a `split.json` it carves and colours from **training views only** (`--no-use_split` to
  override), so held-out views never leak into the init.
- `mask_pool max` is the conservative outer bound but measurably inflates the hull; `decimate`
  is the default for that reason.
- **Which backends see the cloud:** 2DGS, SuGaR's 3DGS step and GW load
  `sparse/0/points3D.ply` in preference to `points3D.bin` (GW was patched not to overwrite it);
  PGSR reads `sparse/points3D.ply` from its flattened copy. **GeoSVR builds its points from
  `points3D.bin`**, which the hull leaves unchanged, and uses them only for the scene bound, so a
  hull scene trains GeoSVR exactly like its input SfM.


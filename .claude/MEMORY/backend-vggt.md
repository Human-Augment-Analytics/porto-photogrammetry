# `src/libs/vggt/` — VGGT

Meta's Visual Geometry Grounded Transformer. The weights (~4 GB) download from `facebook/VGGT-1B` on first
run. Install it editable from `src/libs/vggt`, and redo any editable install made from the old `src/`. Library
paths below are relative to the importable package, `src/libs/vggt/vggt/`.

Wrapper: `src/augenblick/sfm/vggt.py`.

`sfm gluemap` also loads this copy. Keep the parameters of `VGGT()` and the `pose_enc` output stable. After a
resync, repeat the parity check in [backend-gluemap.md](backend-gluemap.md#vendoring).

## Two modes

- **Without BA:** uses VGGT depth and cameras directly. Subsamples to 100k points and writes PINHOLE cameras
  at 518 px. `rename_colmap_recons_and_rescale_camera()` then rescales them to the original resolution.
- **With BA:** VGGSfM tracks, then `pycolmap.bundle_adjustment()`, at 1024 px internally. Supports
  SIMPLE_PINHOLE and shared cameras. The README's benchmark uses
  `--use_ba --shared_camera --max_reproj_error 32 --max_query_pts 1048576 --query_frame_num 8`.

### Masks

`--use_masks` zeroes `depth_conf` outside the subject in both modes. With BA it also drops tracker query
points on background.

- `--mask_erode_px` shrinks the foreground first, so that silhouette detections do not seed tracks that drift
  onto the turntable.
- A frame with no mask is unconstrained, not empty.
- Masks are never composited into the image. RGBA inputs flatten onto black, masked or not.

### Confidence filter

`--conf_perc_thresh` is a percentile of `depth_conf` over pixels with confidence > 0. It becomes one absolute
floor per run. Without BA it selects which depth pixels become points. With BA it drops query points below it.

- With BA, the filter is skipped unless more than 512 query points clear it, so a low-confidence frame keeps
  all of them.
- Earlier runs used an absolute floor (hardcoded 1.2, then `conf_thres_value` 2.0). Do not compare them with
  percentile-filtered runs.

### BA inlier floors

BA drops a frame with fewer than `--min_inlier_per_frame` surviving tracks. It is skipped entirely unless
`--min_valid_frames` (a *fraction* of the frames) clear that floor. Masking starves frames, so adjust these
when `--use_masks --use_ba` produces nothing. A dropped frame stays in `sparse/0/` at its raw VGGT pose with no
observations, so `num_reg_images()` counts it.

## Conventions

- Outputs are OpenCV (x-right, y-down, z-forward), camera-from-world `[R|t]`.
- COLMAP image, camera and point3D IDs are **1-indexed**: COLMAP ID = batch index + 1.

## Model (`models/`)

**`vggt.py`**: input is images `[B, S, 3, H, W]` in `[0, 1]` and optional query points `[B, N, 2]`.
Four heads read the aggregated tokens:

- `camera_head` → `pose_enc [B, S, 9]` (translation[3] + quaternion[4] + FoV[2])
- `depth_head` → `depth [B, S, H, W, 1]`, `depth_conf [B, S, H, W]`
- `point_head` → `world_points [B, S, H, W, 3]`, `world_points_conf [B, S, H, W]`
- `track_head` → `track [B, S, N, 2]`, `vis`, `conf` (only with query points)

**`aggregator.py`**:

- Frozen DINOv2 ViT-L/14 patch embedding (`dinov2_vitl14_reg`).
- 24 alternating blocks: frame attention `[B*S, P, C]` + global attention `[B, S*P, C]`.
- 2D RoPE (frequency 100). Each frame gets 1 camera token + 4 register tokens.
- Outputs concatenated frame+global intermediates `[B, S, P, 2*C]` (2048-dim) per block pair.
- Gradient checkpointing during training.

## Functions

| Module | Function | Role |
|---|---|---|
| `utils/load_fn.py` | `load_and_preprocess_images_square()` | The pipeline loader. Pads to a `max(W,H)` square, resizes to `target_size` (1024). Returns images `[N, 3, T, T]`, `original_coords [N, 6]` (x1, y1, x2, y2, W, H, to undo the pad) and **PIL** masks |
| | `load_and_preprocess_images()` | `crop`/`pad` loader at 518 px with no in-repo callers. Returns **tensor** masks `[1, H, W]` |
| `utils/pose_enc.py` | `pose_encoding_to_extri_intri()` | `[B, S, 9]` → extrinsic `[B, S, 3, 4]` + intrinsic `[B, S, 3, 3]` at `image_size_hw` (typically 518x518), with a centred principal point |
| | `extri_intri_to_pose_encoding()` | The inverse |
| `utils/geometry.py` | `unproject_depth_map_to_point_map()` | Depth + cameras → world points |
| | `closed_form_inverse_se3()` | Batch SE(3) inverse (numpy and torch) |
| `utils/helper.py` | `randomly_limit_trues()` | Subsamples the True entries of a mask to a budget |
| | `create_pixel_coordinate_grid()` | `[S, H, W, 3]` grid of (x, y, frame_idx) |
| `dependency/track_predict.py` | `predict_tracks()` | VGGSfM tracker over the query frames. Takes `masks [S, H, W]` at the loader's resolution. `_erode_masks` is a chunked `max_pool2d` dilation of the background |
| `dependency/np_to_pycolmap.py` | `batch_np_matrix_to_pycolmap()` | Conversion **with** tracks, for BA. Filters by reprojection error and builds Point2D↔Point3D associations |
| | `batch_np_matrix_to_pycolmap_wo_track()` | Conversion without tracks. Each point belongs to the frame it was unprojected from. **Do NOT use this for BA** |
| | `pycolmap_to_batch_np_matrix()` | The inverse |

## Local edits

All are unmarked. Keep them when you sync from upstream.

In `requirements.txt`:

- `numpy==1.26.4` is unpinned. The pin aborted numpy-2 installs with `ResolutionImpossible`.
- `onnxruntime` is removed. Setup installs VGGT after the top-level `requirements.txt`, so it overwrote
  `onnxruntime-gpu` ([environment-and-gpu.md](environment-and-gpu.md#masking-dependencies)). Nothing under
  `src/libs/vggt/` imports it.
- `opencv-python` is removed ([environment-and-gpu.md](environment-and-gpu.md#opencv)).

In the package:

| File | Change |
|---|---|
| `dependency/np_to_pycolmap.py` | pycolmap ≥ 4 API (trivial rigs and frames). The BA inlier floors above |
| `dependency/track_predict.py` | the query-point filters above |
| `dependency/vggsfm_utils.py` | no `invalid_mask` argument to `extractor.extract()` |
| `models/aggregator.py` | keeps only the layers the heads read (4, 11, 17, 23). Other list entries are `None` |
| `utils/load_fn.py` | the mask and RGBA handling above |

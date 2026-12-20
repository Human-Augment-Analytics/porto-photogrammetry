# `src/libs/pgsr/` — PGSR (Planar-based Gaussian Splatting Reconstruction)

3DGS with planar Gaussian primitives. Its CUDA rasterizer is `submodules/diff-plane-rasterization`.

## Training

Run `train.py` and `render.py` from `src/libs/pgsr`. Differences from vanilla 3DGS:

- **Plane rasterization** renders `plane_depth`, `rendered_normal` and `rendered_distance` with RGB.
- **AppModel** (`scene/app_model.py`) compensates per-image exposure. Off by default (`exposure_compensation`).
- **Single-view loss** (after iteration 7000): rendered vs. depth-derived normals.
- **Multi-view loss** (after iteration 7000): reprojection error + NCC patch matching between
  neighbours. Scene init picks neighbours by distance and viewing angle.
- **Virtual cameras**: perturbed poses for multi-view training. Off by default (`use_virtul_cam`, upstream's
  spelling).
- **Multi-view trimming**: every 1000 iterations until `densify_until_iter`, prunes Gaussians that fewer than
  2 cameras see.

| Parameter (`arguments/__init__.py`) | Default | Description |
|-----------|---------|-------------|
| `multi_view_num` | 8 | Nearest views for the multi-view loss |
| `multi_view_max_angle` | 30 | Max neighbour angle (deg) |
| `multi_view_max_dis` | 1.5 | Max neighbour distance |
| `single_view_weight` | 0.015 | Normal consistency weight |
| `multi_view_ncc_weight` | 0.15 | NCC patch-matching weight |
| `multi_view_geo_weight` | 0.03 | Geometric consistency weight |
| `scale_loss_weight` | 100.0 | Min-scale regularization weight |
| `ncc_scale` | 1.0 | Resolution scale for NCC patch sampling |

## Mesh extraction

`render.py` renders all views and TSDF-fuses the depths. It writes the raw `tsdf_fusion.ply` beside the final
mesh, which has small disconnected clusters removed. Upstream's defaults are `--max_depth 5.0 --voxel_size
0.002`.

## Wrapper facts

- PGSR expects a flat `sparse/` with no `0/`. `prepare()` builds `<output>/scene/` with symlinked media and
  model files and a copy of `split.json`. It refreshes this on every run.
- The render stage takes only `-m`. `--skip_mesh` maps to upstream's `--skip_train`.

## Local patches

- `scene/colmap_loader.py`: both point readers keep points with error > 2.0, and the binary reader also keeps
  track length < 3. VGGT's depth-derived points have no multi-view tracks, so upstream dropped them all and
  crashed on zero Gaussians.
- `requirements.txt` (unmarked): `opencv-python` is removed.

# `src/libs/geosvr/` — GeoSVR (sparse-voxel surface reconstruction)

GeoSVR (Li et al., NeurIPS 2025, `li2025geosvr`) extends NVIDIA's SVRaster. The scene is a sparse-voxel
octree, not Gaussians, drawn by the CUDA extension `svraster_cuda`. GeoSVR adds an uncertainty-weighted
Depth-Anything-V2 (DA2) depth prior and voxel-surface regularisers: PGSR's multi-view losses, surface
rectification and a scaling penalty. The mesh comes from TSDF fusion of rendered depth.

SfM points set **only the scene bound** (`bound_mode: pcd`) and never seed primitives.

Wrapper: `src/augenblick/reconstruction/geosvr.py`.

## Config: yacs, preset + flags

Precedence, low to high: `src/config.py` defaults, `--cfg_files` yamls, CLI flags. The wrapper loads
`cfg/<preset>_mesh.yaml`, then passes **every** exposed field as a flag (bools as `--x`/`--no-x`).

- The default preset is `dtu`, the only object-centric one: `outside_level: 1`, `bound_mode: pcd`,
  black background.
- The wrapper always passes `--blend_mask` (the DTU preset turns it off), `--[no-]eval` and
  `--res_downscale`. `-r -1` becomes long side / 1600. Upstream's own default caps at 1024² pixels.
- Training writes the resolved config to `<output>/config.yaml`. `render.py` and the TSDF scripts read
  it back, scene path included.
- `procedure.sche_mult` scales `n_iter` (20k at 1.0) and most schedule fields, but **not**
  `rectifiy_from`, `scaling_penalty_*`, `W_enlarge_from` or `level_uncertainty_from`. A `0.1` smoke run
  never reaches `rectifiy_from: 5000`.

## Masks and the alpha loss

`--lambda_mask` (off upstream) is an L2 between rendered transmittance `T` and `1 - mask`. It gives parity with
2DGS/GW, which supervise alpha. Upstream reads `cam.mask.cuda()` unguarded, hence the wrapper's mask check.

## Outputs

| Path | What |
|---|---|
| `checkpoints/iter<n>_model.pt` | voxel model |
| `mono_priors/depthanythingv2/` | cached DA2 depths |
| `train/ours_<iter>_r<res_downscale>/renders` | train-view renders |
| `test/ours_<iter>_r<res_downscale>/{renders,gt}` | held-out renders with `--eval`, at `--evaluation_resolution` |
| `cameras.json` | COLMAP camera snapshot for the benchmark lineage check |

- `--tsdf fixed` (default) runs `tsdf_mesh.py` with absolute `--voxel_size`, `--max_depth` and
  `--sdf_trunc_scale` (truncation = scale × voxel). These depend on the SfM's arbitrary scale.
- `--tsdf auto` runs `tsdf_mesh_360.py`, which is scale-free: `max_depth = radius_scale × min
  camera-to-focus distance`, `voxel = max_depth / 1536`, truncation 5 × voxel.

## Default choices

Defaults follow upstream's README, which differs from `cfg/dtu_mesh.yaml` in `lambda_scaling_penalty`
(1e-6, not 5e-7). Two deliberate departures:

- `lambda_mask 0.5`: picked by eye from 0.5/0.75/1.0 for clutter removal on UF_Mammals_1769_cranium.
- `voxel_size 0.001`: half of upstream's 0.002, for a finer mesh. 0.0005 gives ~12M vertices on that
  scene, so RAM and disk costs grow fast.

Upstream suggests `power_level_uncertainty 0.2` for NVS.

## Runtime gotchas

- **The DA2 prior must be masked on masked scenes** (patch 7). Unpatched, PSNR on
  UF_Herp_87980_cranium reached 30 at iteration 1000, then fell to 17 when the prior started. With the
  mask, smoke training stays at ~26, about 3 dB under a no-prior run (`--lambda_depthanythingv2 0`).
  Whether the prior helps the *mesh* is untested.
- **The DA2 prior has two consumers.** The DTU preset's mono-normal loss also reads it. With
  `--lambda_depthanythingv2 0` the wrapper therefore passes `--lambda_normal_dmono 0` too. Otherwise
  training crashes when that loss starts.
- **`render.py` must run before meshing, on every run.** The TSDF scripts load colour from its `train/`
  renders. Without them Open3D fails with "RGB image size (0 0)". The wrapper renders with
  `--skip_test`, or both splits under `--eval`.
- **Host RAM:** every decoded image and mask stays in memory. 432 × 24 MP views peaked at ~71 GiB, so
  `recon.sbatch`'s default is OOM-killed. Submit with `--mem=128gb`.
- **Every script needs a GPU, even for `--help`.** `svraster_cuda/marching_cubes.py` allocates a CUDA
  tensor at import. A login node fails with "Found no NVIDIA driver".
- **DA2-Large weights** (`depth-anything/Depth-Anything-V2-Large-hf`, 1.3 GB) download on the first run
  with `lambda_depthanythingv2 > 0`. On HPG they are already cached.
- **Multi-view neighbours are scale-dependent:** `data_pack.py` keeps up to 8 neighbours within an
  absolute distance of 1.5 and 30°.
- Cameras must be PINHOLE or SIMPLE_PINHOLE. The SfM methods emit these by default.

## Licence

NVIDIA Source Code License for SVRaster (§3.3: non-commercial research/evaluation only), plus
`LICENSE_inria.md` for files from 3DGS. DA2-Large weights: CC-BY-NC-4.0.

## Vendoring

Upstream `https://github.com/Fictionarry/GeoSVR`, commit `44bf7e74471e4cbeb2a11a7f86870208a2861bd1`
(2026-01-02).

**Dropped:** `asset/`, `scripts/` (DTU/TnT/360 drivers; the TnT one wants `open3d==0.9.0`), `eval.py`,
`render_fly_through.py`, `render_mesh.py`, `environment.yml`.

**Local patches** (10 is unmarked). `tests/test_recon_argv.py::test_geosvr_patches_present` and
`test_geosvr_config_cli_patch` fail if 3–9 are lost, or the `data_pack.py` half of 1.

| # | File · function | Change | Why |
|---|---|---|---|
| 1 | `src/dataloader/reader_colmap_dataset.py` · `read_cameras_from_colmap`. `src/dataloader/data_pack.py` · `instantiate_a_camera` | load `masks/<stem>.png` into `cam_info.mask`, print `Loaded N masks`. Set `mask = None` in the non-RGBA branch of `instantiate_a_camera` | upstream hard-coded `mask = None`. Use a separate field, not `putalpha`: `DataPack` rejects alpha + mask. Copying the mask in the non-RGBA branch raised "Duplicated mask" |
| 2 | `reader_colmap_dataset.py` · `read_colmap_dataset` | `split.json` partitions train/test when present | upstream used `idx % test_every`. This keeps the held-out set identical across backends |
| 3 | `train.py` (DA2 + MASt3R calls), `render.py` (DA2 call), `src/dataloader/data_pack.py`, `src/dataloader/colmap_loader.py` · `read_colmap_ply` | priors cached under `model_path`. No `multi_view.json` write. `points3D.ply` + `points_correspondent.json` built in memory | upstream wrote all of these into the input scene |
| 4 | `src/config.py` · `update_argparser`, `update_config` | bools use `BooleanOptionalAction`. `update_config` parses with `argument_default=SUPPRESS` and applies every flag given | upstream made every bool `store_true`, so a `True` default could not be turned off. It also ignored a flag equal to the `config.py` default, so the preset won silently. `set_defaults(k=SUPPRESS)` does **not** work: argparse type-converts the sentinel |
| 5 | `src/config.py` (`SHORT_FLAGS`), `render.py`, `mesh_extract/tsdf_mesh{,_360}.py` | `-s`/`-m` aliases for training. `-m/--model_path` replaces the positional. Mesh scripts put the repo root on `sys.path` | same invocation as the other backends, no `PYTHONPATH` |
| 6 | `train.py` · `training_report` (pg_view) | skip the mono-normal panel when the camera has no DA2 prior | any run with `lambda_depthanythingv2 0` crashed at iteration 1 |
| 7 | `src/utils/loss_utils.py` · `outside_specimen`, `DepthAnythingv2UncertaintyLoss`, `DepthAnythingv2Loss_old` | the DA2 depth loss ignores pixels outside the mask | on black backgrounds DA2 hallucinates a surface, which grew an opaque blob in front of the cameras |
| 8 | `mesh_extract/tsdf_mesh{,_360}.py` | depths stay a list, with a size per view | upstream stacked them, which fails when a scene mixes image sizes |
| 9 | `src/utils/bounding_utils.py` | bound by the whole cloud when density never falls to the target | a compact masked cloud made upstream index an empty array |
| 10 | `src/dataloader/data_pack.py` · `select_neighbor_indices` | the neighbour cap is local to each camera | upstream shrank the cap for all later cameras once one had fewer neighbours |

`svraster_cuda` built unpatched on torch 2.9.1+cu130 / `cuda/13.0.2` / sm_120 (2026-10-15).

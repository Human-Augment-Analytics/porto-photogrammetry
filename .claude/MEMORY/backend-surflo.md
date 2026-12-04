# `augenblick recon surflo` — Surflo (feed-forward)

Status: argv, staging and the mask filter are unit-tested (`tests/test_surflo_contract.py`, `test_surflo_diagnostics.py`). `recon surflo` has run end to end on PACE H100 and H200 (fresh install, sample scene, repeatability, memory up to 120 views, failure paths).
Upstream: `Anttwo/Surflo`, audited at commit `02d67cd` (arXiv 2606.13644). Not vendored: it needs its
own conda env (torch 2.3.1 + cu121) and compiled extensions.

## What differs from the other backends

- **Defaults are the input that worked:** `--crop pad --crop_pad 0.15` and the mask filter (`--mask_filter`,
  on by default; `--no-mask_filter` to skip). `prepare()` also writes staged masks to `<output>/scene_masks/`;
  the filter stage runs `scripts/surflo_clean.py` and the backend's mesh is `<output>/surflo/mesh_clean.ply`
  (raw `mesh.ply` beside it). Inference goes through `scripts/surflo_export.py`, not `infer.py`, because the
  filter needs the cameras. Staging with different settings into a used output directory is refused.

- **Images only.** Surflo estimates cameras itself (frozen VGGT), so `validate()` needs no `sparse/0`.
- **No mask input.** `prepare()` writes `<output>/scene/` with the train-split images (from `split.json`
  if present) and the specimen composited onto a flat grey (`--background`, default 128).
- **Optional crop.** `--crop bbox` crops each staged image to the mask's square bounding box (`--crop_pad`, default 10%);
  it gives every view its own focal length and an off-centre principal point. `--crop center` instead crops all
  views to one image-centred rectangle that holds every mask, keeping both consistent. `--crop pad` centres the
  whole frame on a larger grey canvas (`--crop_pad` per side) to widen the field of view. Surflo's encoder runs at 518 px, and our specimens fill only ~20-30% of a 1600 px frame, so uncropped bone gets very few pixels. Staging lives in `surflo_staging.py`, which has no augenblick imports.
- **Own interpreter.** Config `--surflo_dir/--python/--ckpt` (env `SURFLO_DIR`, `SURFLO_PYTHON`,
  `SURFLO_CKPT`); the CLI itself runs in the normal augenblick env.
- **No held-out renders** (`test_renders_root` is None), so `--eval` NVS scoring does not apply.
- **Mesh frame:** first-camera frame at VGGT scale, not the COLMAP frame, not metric. Compare shape-only
  (similarity-aligned) or mesh-to-mesh.

## Run

```bash
augenblick recon surflo --scene <dir with images/ [masks/]> --output <out> \
    --preset default --n_images 16     # presets: minimal short default long
```

PACE: `scripts/surflo_prepare_pace.sh` (login node: clone, env, weights), `scripts/surflo_build_pace.sbatch`
(H100: compile extensions, uses the system gcc 12.3 because the conda g++ cannot find `cc1plus` there),
then `pace_slurm/surflo_recon.sbatch`. The build targets `TORCH_CUDA_ARCH_LIST=8.0;8.6;8.9;9.0`: an H100-only
(9.0) build runs no kernels on an L40S and fails later with a bogus `CUDA out of memory ... 67371012 GiB`.
Measured on H100 at n = 8 / 48 / 120 views: 11 / 18.5 / 36.7 GiB peak, 80-107 s once warm. Compute nodes may lack internet, so weights are fetched beforehand
(`HF_HUB_OFFLINE=1`).

## Upstream facts (from reading the code at 02d67cd)

- `SceneState.extrinsics` are VGGT world-to-camera; `build_refined_cameras_from_guided_result` gives the
  per-view corrected cameras the mesh was extracted against. `infer.py` does not save either.
- Portrait images are auto-rotated 90 degrees (`rotate_portrait=True`), which changes the frame.

## Scoring a Surflo mesh

`scripts/surflo_export.py` (Surflo env) runs the guided inference through the Python API and also saves
`cameras.json` (VGGT and refined world-to-camera per selected view) and `run.json` (timings, peak VRAM).
The mesh is in Surflo's own frame with no metric scale, so use the similarity (default) fit in
`eval.mesh`, never `--rigid`.

## Input findings

Measured on two museum skulls (n=16, default preset, one seed): **do not use `--crop bbox`**: field-of-view error
23 deg (Surflo estimates about 46 deg; the full frame is truly 36-37 deg) and about 30% of points near the
specimen. **`--crop pad --crop_pad 0.15` plus the mask filter** was best: chamfer 1.1-1.4% of the bbox
diagonal against the 2DGS and PGSR meshes (1.3% vs NeuS2 on one skull; the other skull's NeuS2 mesh is not a
usable reference). Without the mask filter the same meshes score 32-37%.

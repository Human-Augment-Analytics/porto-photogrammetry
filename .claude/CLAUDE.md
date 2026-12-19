# CLAUDE.md

Guidance for Claude Code (claude.ai/code) working in this repository.

**Keep this file short.** It is orientation only: what the project is, which entry point to
reach for, and the gotchas that change what you type. All depth — full flag lists, backend
internals, parameter tables, algorithm walk-throughs — lives in `.claude/MEMORY/`. When you
document something new, put the detail in the matching MEMORY file (or add one and index it
below); only add to CLAUDE.md if it changes how the repo is invoked or navigated.

**`.claude/MEMORY/` is the durable record of how this repo works.** When you learn something
about it that would still be true next session and is not already obvious from the code — a
non-obvious flag interaction, a backend quirk, a path that must match elsewhere, a trap that
cost real debugging time — offer to write it to the matching MEMORY file. Verify it before
writing, and say what you verified it against. These files are committed, so propose the edit
rather than making it silently, and keep the entry to the shortest form that stays useful.

Not everything belongs here: one-off session state, personal preferences, and anything the code
or git history already records stay out. A fact about *the repo* goes in `MEMORY/`; a fact about
*how the user works* is Claude's own per-user memory and never lands in this tree.

## MEMORY index

| File | Contents |
|------|----------|
| [environment-and-gpu.md](MEMORY/environment-and-gpu.md) | Install via `scripts/`, per-GPU wrappers, numpy/build gotchas, submodules, GPU notes |
| [data-morphosource.md](MEMORY/data-morphosource.md) | MorphoSource downloader: flags, project 000381689 contents, API gotchas |
| [pipeline-masking.md](MEMORY/pipeline-masking.md) | The `mask` stage: contract, `rembg`/`threshold`/`sam3` methods, `--images` input, why it exists |
| [pipeline-sfm.md](MEMORY/pipeline-sfm.md) | Data prep + all nine SfM entry points with full flags (incl. turntable algorithm, hull carving) |
| [pipeline-reconstruction.md](MEMORY/pipeline-reconstruction.md) | The five reconstruction wrappers, their flags, and output paths |
| [pipeline-evaluation.md](MEMORY/pipeline-evaluation.md) | The `eval` package: split, masked NVS metrics, mesh scoring, registration modes |
| [pipeline-scale.md](MEMORY/pipeline-scale.md) | Metric scale from printed scale bars: inputs, windows, acceptance gates |
| [scene-format.md](MEMORY/scene-format.md) | COLMAP scene layout, mask naming, end-to-end data flow |
| [backend-vggt.md](MEMORY/backend-vggt.md) | VGGT architecture, utils, COLMAP conversion, coordinate conventions |
| [backend-dvlt.md](MEMORY/backend-dvlt.md) | DVLT install, trimmed vendoring + local patches, weights licence |
| [backend-gluemap.md](MEMORY/backend-gluemap.md) | GLUEMAP stages, B200-only build (stage 8c), vendoring + local patches, weights, turntable drift, cost |
| [backend-blast3r.md](MEMORY/backend-blast3r.md) | BLASt3R stages, non-editable B200-only build (stage 8d), frame map, patches, weights, turntable results, cost |
| [backend-loopmap.md](MEMORY/backend-loopmap.md) | LoopMap install, gated weights, frame map, patches, turntable results, cost, noncommercial licence |
| [backend-sugar.md](MEMORY/backend-sugar.md) | SuGaR four-stage pipeline, extraction, components |
| [backend-2dgs.md](MEMORY/backend-2dgs.md) | 2DGS surfels, losses, TSDF/marching-cubes extraction |
| [backend-pgsr.md](MEMORY/backend-pgsr.md) | PGSR planar Gaussians, multi-view losses, TSDF meshing |
| [backend-gaussian-wrapping.md](MEMORY/backend-gaussian-wrapping.md) | GW three stages, components, CUDA submodule matrix |
| [backend-geosvr.md](MEMORY/backend-geosvr.md) | GeoSVR sparse voxels, yacs CLI fixes, outputs, vendoring + local patches |
| [backend-neus2.md](MEMORY/backend-neus2.md) | NeuS2 hash-grid SDF: four stage scripts in the vendored tree, unit-sphere normalisation, `pyngp` CMake build, local patches |
| [backend-milo.md](MEMORY/backend-milo.md) | MILo mesh-in-the-loop: two recipes, extractors, shared GW/SuGaR builds, RaDe-GS rename, local patches |
| [baseline-meshroom.md](MEMORY/baseline-meshroom.md) | Meshroom wrapper + reference runtimes |
| [repo-conventions.md](MEMORY/repo-conventions.md) | Doc rule, repo layout, legacy code, ID/naming and commit conventions |
| [cluster-slurm.md](MEMORY/cluster-slurm.md) | SLURM job scripts for HiPerGator + PACE ICE, partitions/accounts, GPU switch, timing CSV, batch-env gotchas |
| [augenblick-package.md](MEMORY/augenblick-package.md) | The `src/augenblick` package: ABCs, registry, config bridge, CLI, adding a backend |

`.claude/PLANS/` holds implementation specs for landed refactors — the reasoning and constraints
behind a change, kept as a record of *why* the tree looks as it does. They are historical: where
a plan and the code disagree, the code wins. See [repo-conventions.md](MEMORY/repo-conventions.md).

## Project overview

**Augenblick** is a two-stage photogrammetry pipeline producing 3D meshes from multi-view
images: an SfM initialiser feeds a Gaussian- or sparse-voxel-based surface reconstructor. The research
question is how different SfM initialisations interact with each mesh extractor.

| Stage | Options |
|-------|---------|
| Data acquisition | `scripts/download_morphosource_project.py` (MorphoSource project 000381689) |
| Data preparation | `pipeline/preparation/prepare_uf_dataset.py` |
| Masking | `augenblick mask {rembg,threshold,sam3}` — produces `masks/` from a flat images folder |
| SfM | `augenblick sfm {vggt,dvlt,colmap,glomap,gluemap,blast3r,loopmap,turntable,hull}` (VGGT takes `--use_ba`) |
| Reconstruction | `augenblick recon {sugar,2dgs,pgsr,gw,geosvr,milo,neus2}` |
| Baselines | Meshroom (`baseline/benchmark_meshroom.py`; `--from_sfm` reuses a COLMAP scene), RealityScan (external) |
| Evaluation | `python -m augenblick.eval.{nvs,mesh,scale}` — not on the `augenblick` CLI |

Everything between the stages is a COLMAP scene: `images/` + optional `masks/` + `sparse/0/`.

## Quick start

```bash
conda create --name augenblick python=3.10 && conda activate augenblick
git submodule update --init --recursive
bash scripts/auto_setup.sh                  # detects GPU, dispatches to setup_<gpu>.sh
pip install -e . --no-deps --no-build-isolation   # the CLI (setup's last stage does it too); flags are mandatory

augenblick mask rembg --images <images> --output <scene>   # only if the scene has no masks/
augenblick sfm vggt --scene <scene> --output <sfm> --use_ba
augenblick recon 2dgs --scene <sfm> --output <out>
```

There is **no `environment.yml`** — `scripts/auto_setup.sh` (or the manual pip sequence in
README) is the install path. Details and knobs (`BACKENDS`, `SKIP_TETRA`, `NUMPY_GENERATION`,
stale `build/` dirs): [environment-and-gpu.md](MEMORY/environment-and-gpu.md).

## Gotchas worth knowing before you type

- `augenblick mask` takes **`--images`** (a flat folder), not `--scene`: it produces a scene
  rather than consuming one. `sfm`/`recon` still take `--scene`. See pipeline-masking.md.
- `augenblick sfm turntable` and `sfm hull` refine an **existing** COLMAP scene; they are
  post-SfM steps, not standalone SfM. The `SceneRefiner` base class enforces this; `hull` also
  needs `masks/`. Its init cloud (`sparse/0/points3D.ply`) reaches every backend but GeoSVR,
  which reads `points3D.bin`.
- Both HPG envs (`GPU=rtx6000`, `GPU=b200`) carry SAM 3, DVLT and GeoSVR. Both are cu130, so
  rembg's onnxruntime runs on CPU there. See environment-and-gpu.md.
- The `augenblick` CLI comes from `pip install -e . --no-deps --no-build-isolation` and must be
  installed into **each** per-GPU conda env — the SLURM jobs call the bare console script.
- A new job on **either** cluster sources `common.sh` (torch) or `meshroom_common.sh`
  (AliceVision); both then source `scene_common.sh`, which is what every job shares and no job
  sources directly. See [cluster-slurm.md](MEMORY/cluster-slurm.md).
- COLMAP wants masks named `<image_name>.png` (`foo.jpg.png`); the pycolmap scripts build a
  `masks_colmap/` symlink dir for this.
- Per-backend quirks (GW's no-`cwd` + passthrough, PGSR's `sparse/0/` flattening, SuGaR's
  `--flag True` string booleans) are now class properties — see
  [augenblick-package.md](MEMORY/augenblick-package.md).
- Evaluation is **not** on the `augenblick` CLI: the stage subparsers come from the registries,
  so scoring runs as `python -m augenblick.eval.{nvs,mesh,scale}`. `recon --eval` holds views
  out and scores them inline; `sugar` has no `--eval`. See pipeline-evaluation.md.
- `eval.mesh --rigid` on an unscaled COLMAP mesh scores **F = 0.000** at every tolerance — the
  gauge is ~0.15-0.20x a millimetre reference. Recover scale first (pipeline-scale.md) or drop
  `--rigid` and make no metric-scale claim.
- `python -m augenblick.eval.scale` exits 0 **only** when the scale passes its acceptance gates,
  and writes no metric mesh otherwise.
- COLMAP IDs are 1-indexed — `+1` offset from VGGT batch indices.
- numpy/scipy/scikit-* versions live in `constraints/numpy{1,2}.txt`, not `requirements.txt`.
  The generation must match the GPU's torch wheel, or imports break at runtime, not install.
- `download_morphosource_project.py` defaults to a **seeded 3-specimen sample** (~3.2 GB), not
  the whole 869 GB project; `--dry-run` costs nothing and needs no API key.
- All third-party backends live under `src/libs/` (`2dgs`, `pgsr`, `sugar`,
  `gaussian_wrapping`, `geosvr`, `milo`, `neus2`, `vggt`, `dvlt`, `gluemap`, `blast3r`, `loopmap`, `light_glue`, `pytorch3d`, `sam3`). First-party code is
  `src/augenblick/` (the package), `pipeline/preparation/`, and `src/utils/`.
- `src/libs/{sam3,dvlt,geosvr,milo,gluemap,blast3r,loopmap,neus2}` carry marked `LOCAL PATCH (augenblick)` edits (sam3,
  dvlt, blast3r and loopmap are also trimmed to inference, gluemap to the SfM path; neus2 also adds its own stage scripts) — never sync them wholesale
  from upstream; re-apply the patches listed in pipeline-masking.md, backend-dvlt.md,
  backend-geosvr.md, backend-milo.md, backend-gluemap.md, backend-blast3r.md, backend-loopmap.md, backend-neus2.md. Do not delete sam3's
  `perflib/fa3.py`, lazily imported on Hopper.
- On HPG only `GPU=b200` carries GLUEMAP (`vggt` backbone); `gluemap_sfm.sbatch` defaults to B200.
  On turntable scenes its poses drift: check every camera sees the object before `recon`
  (backend-gluemap.md).
- `src/libs/blast3r` is installed **non-editable** (its CUDA `.so`s would otherwise land in the
  shared tree): after editing it, rerun stage 8d or `pip install --no-deps --no-build-isolation
  src/libs/blast3r`. B200 env only. Where a specimen was turned over mid-scan, pass
  `--use_masks --keep_far_kpts` and still check the poses (backend-blast3r.md).
- `augenblick sfm loopmap` needs **gated** HF weights (`facebook/loopmap`); its outputs are
  noncommercial. Where a specimen was turned over mid-scan, no setting gave a usable mesh
  (backend-loopmap.md).
- `augenblick mask sam3` is GPU-only and needs a checkpoint from the **gated** HF repo
  `facebook/sam3`; it takes a text `--prompt` (default `skeleton`).
- Only `src/libs/light_glue`, `src/libs/pytorch3d`, and `src/libs/gaussian_wrapping/submodules/Depth-Anything-V2`
  are git submodules — `src/libs/sugar` and the other backends are vendored in-tree.

# CLAUDE.md

Guidance for Claude Code (claude.ai/code) in this repository.

**Each fact has one home.** Detail grows down this hierarchy, and a lower file never repeats a higher one:

1. `CLAUDE.md`: which command to run, and gotchas that change what you type. Keep it short.
2. `MEMORY/pipeline-<family>.md`: one stage. Its flags, contracts, requirements and outputs.
3. `MEMORY/backend-<method>.md`: one method. Its internals, traps, measurements, patches and licence.

The other `MEMORY/` files each own one cross-cutting topic. Link to a fact instead of copying it.

**`.claude/MEMORY/` is the durable record of how this repo works.** When you learn a fact that will
still be true next session and that the code does not make obvious, offer to record it. Examples are
a flag interaction, a backend quirk, a path that must match elsewhere, or a trap that cost debugging
time.

- Verify the fact first, and say what you verified it against.
- These files are committed. Propose the edit, do not make it silently, and keep it short.
- Leave out session state, personal preferences, and anything the code or git history records. Facts
  about *how the user works* belong in Claude's per-user memory, never in this tree.

## MEMORY index

**Pipeline families**

| File | Contents |
|------|----------|
| [pipeline-masking.md](MEMORY/pipeline-masking.md) | `mask`: mask contract, flags, cost |
| [pipeline-sfm.md](MEMORY/pipeline-sfm.md) | Data prep, `sfm` flags, shared rules, pose checks, and the COLMAP, GLOMAP, turntable and hull methods |
| [pipeline-reconstruction.md](MEMORY/pipeline-reconstruction.md) | `recon`: flags, requirements and mesh path of each backend |
| [pipeline-evaluation.md](MEMORY/pipeline-evaluation.md) | Held-out split, masked NVS metrics, mesh scoring, registration |
| [pipeline-scale.md](MEMORY/pipeline-scale.md) | Metric scale from printed scale bars |

**Methods**

| Family | Files |
|------|----------|
| Masking | [sam3](MEMORY/backend-sam3.md) |
| SfM | [vggt](MEMORY/backend-vggt.md), [dvlt](MEMORY/backend-dvlt.md), [loopmap](MEMORY/backend-loopmap.md), [gluemap](MEMORY/backend-gluemap.md), [blast3r](MEMORY/backend-blast3r.md) |
| Reconstruction | [sugar](MEMORY/backend-sugar.md), [2dgs](MEMORY/backend-2dgs.md), [pgsr](MEMORY/backend-pgsr.md), [gw](MEMORY/backend-gaussian-wrapping.md), [geosvr](MEMORY/backend-geosvr.md), [milo](MEMORY/backend-milo.md), [neus2](MEMORY/backend-neus2.md), [meshroom](MEMORY/baseline-meshroom.md) |

**Cross-cutting topics**

| File | Contents |
|------|----------|
| [scene-format.md](MEMORY/scene-format.md) | COLMAP scene layout, mask naming, which init cloud each backend reads |
| [augenblick-package.md](MEMORY/augenblick-package.md) | `src/augenblick`: ABCs, registry, config bridge, exit codes, adding a method |
| [environment-and-gpu.md](MEMORY/environment-and-gpu.md) | Install scripts, dependency pins, prebuilt envs, submodules, GPU faults |
| [cluster-slurm.md](MEMORY/cluster-slurm.md) | SLURM jobs for HiPerGator and PACE ICE |
| [data-morphosource.md](MEMORY/data-morphosource.md) | MorphoSource downloader and API gotchas |
| [repo-conventions.md](MEMORY/repo-conventions.md) | `PLANS/`, comment style, repo layout, commits |

## Project overview

**Augenblick** is a two-stage photogrammetry pipeline that makes 3D meshes from multi-view images. An
SfM initialiser feeds a surface reconstructor (Gaussian, sparse-voxel or SDF). The research question
is how different SfM initialisations interact with each mesh extractor.

| Stage | Options |
|-------|---------|
| Data acquisition | `scripts/download_morphosource_project.py` (a small sample by default) |
| Data preparation | `pipeline/preparation/prepare_uf_dataset.py` |
| Masking | `augenblick mask {rembg,threshold,sam3}` |
| SfM | `augenblick sfm {vggt,dvlt,loopmap,colmap,glomap,gluemap,blast3r,turntable,hull}` |
| Reconstruction | `augenblick recon {sugar,2dgs,pgsr,gw,geosvr,milo,neus2,meshroom}` |
| Baselines | Meshroom (`baseline/benchmark_meshroom.py`, `--from_sfm` reuses a COLMAP scene), RealityScan (external) |
| Evaluation | `python -m augenblick.eval.{nvs,mesh,scale}` |
| Benchmark sweeps | Snakemake `workflow/` and `python -m augenblick.bench` (`docs/benchmark-trees.md`) |

The stages exchange a COLMAP scene: `images/` + optional `masks/` + `sparse/0/`.

## Quick start

```bash
conda create --name augenblick python=3.10 && conda activate augenblick
git submodule update --init --recursive
bash scripts/auto_setup.sh                        # detects the GPU, runs setup_<gpu>.sh
pip install -e . --no-deps --no-build-isolation   # the CLI (setup's last stage also does it)

augenblick mask rembg --images <images> --output <scene>   # only if the scene has no masks/
augenblick sfm vggt --scene <scene> --output <sfm> --use_ba
augenblick recon 2dgs --scene <sfm> --output <out>
```

There is **no `environment.yml`**.

## Gotchas worth knowing before you type

- `augenblick mask` takes **`--images`** (a flat folder). `sfm` and `recon` take `--scene`.
- `sfm turntable` and `sfm hull` refine an **existing** COLMAP scene. `hull` also needs `masks/`, and only
  some backends read its init cloud (scene-format.md).
- A finished `sfm` run can still have wrong poses. Check them before `recon` (pipeline-sfm.md).
- Evaluation is **not** on the `augenblick` CLI, but `recon --eval` holds views out and scores them inline.
- `eval.mesh --rigid` is valid only on a mesh with metric scale. Run `eval.scale` first.
- `eval.scale` checks its result only with `--check`. Without it, exit 0 does not mean "accepted".
- Install the `augenblick` CLI into **each** per-GPU conda env, always with both `pip` flags above.
- On HPG, `sfm gluemap` and `sfm blast3r` need `GPU=b200`, and `recon neus2` needs `GPU=rtx6000`
  (environment-and-gpu.md).
- An edit under `src/libs/blast3r` has no effect until you reinstall it (backend-blast3r.md).
- Pin numpy/scipy/scikit-* in `constraints/`, not `requirements.txt`.
- Never sync a `src/libs/` tree wholesale from upstream. Most carry local edits, usually marked
  `LOCAL PATCH (augenblick)`. Re-apply the patches that the backend file and
  pipeline-reconstruction.md list.

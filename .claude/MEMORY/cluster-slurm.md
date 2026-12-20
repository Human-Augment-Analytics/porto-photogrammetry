# Cluster execution (SLURM)

Job scripts live in `hpg_slurm/` (HiPerGator) and `pace_slurm/` (PACE ICE). The shared jobs use the same
logic, but HPG has extra jobs and options, marked below. Account, partition, GPU selection, modules, conda
root and data roots differ. Each dir has a README.

## Site facts

### HiPerGator (`hpg_slurm/`)

- Slurm 25.11.6. Account `arthur.porto` (`arthur.porto-phenomics` also exists).
- Partitions in use: `hpg-rtx6000` (45 nodes, `gpu:rtx_pro_6000:8`, max 14 days) and `hpg-b200` (60 nodes,
  `gpu:b200:8`). Others: `hpg-default`, `hpg-milan`, `hpg-turin`, `bigmem`, `hpg-dev` (12 h).
- Select a GPU with `--gpus=1` plus a per-model **partition**. `scene_common.sh` only warns when `GPU=`
  and the partition disagree.
- Conda root is `/blue/arthur.porto/srizvi63.gatech/conda/`. It also holds `gaussian_wrapping` and `meshroom`.
- **Meshroom is half-installed** (verified 2026-09-21). AliceVision is complete at
  `/blue/arthur.porto/srizvi63.gatech/alicevision`, but `$MESHROOM_ROOT` does not exist.
  `meshroom_common.sh` exits 2 and points at `meshroom-setup.md`.

### PACE ICE (`pace_slurm/`)

- No `--account` line: ICE assigns `coc-ice`. Partitions: `ice-gpu` (16 h), `ice-bw-gpu` (18 h, Blackwell).
- Select a GPU with `--gres=gpu:<model>:1`, **not** a partition. Availability: `pace_slurm/README.md`.
- Never submit a bare `--gres=gpu:1`. The `mi210` nodes are AMD, and every CUDA backend fails there.
- Conda root is `$HOME/scratch/conda` (home is capped at 30 GB). `common.sh` sources `conda.sh` from the PACE
  anaconda install (override: `CONDA_SH`).
- PACE has no `xerces`/`yasm` modules, and nothing here needs them.

## Files

Both dirs carry the same set unless a row says otherwise.

| File | Role |
|------|------|
| `scene_common.sh` | Roots, scene discovery, banner, timing CSV. Sourced by the two setup files below, never by a job |
| `common.sh` | GPU switch, modules, `HF_HOME`/`TORCH_HOME`, conda activate, then `scene_common.sh`. On HPG an exported `CONDA_ENV=<prefix>` overrides the per-GPU env. The banner's `conda env :` line shows which ran |
| `meshroom_common.sh` | AliceVision env + sm gate (`MESHROOM_MAX_SM`), then `scene_common.sh` |
| `template.sbatch` | Copy-and-edit starting point |
| `mask.sbatch` | `MASK_METHOD=rembg\|threshold\|sam3`. Consumes `<scene>/images`, emits a scene |
| `vggt_sfm.sbatch`, `vggt_ba_sfm.sbatch` | VGGT → COLMAP, without and with `--use_ba` |
| `dvlt_sfm.sbatch` | DVLT → COLMAP. **HPG only**, refuses any `GPU` but `rtx6000`. The guard is older than the B200 rebuild |
| `gluemap_sfm.sbatch`, `blast3r_sfm.sbatch`, `loopmap_sfm.sbatch` | The method → COLMAP. **HPG only**, default `GPU=b200` |
| `colmap_sfm.sbatch` | Masked COLMAP SfM |
| `turntable_sfm.sbatch` | Turntable refinement |
| `hull_sfm.sbatch` | Visual-hull init |
| `recon.sbatch` | `BACKEND=2dgs\|sugar\|pgsr\|gw\|geosvr\|milo\|neus2`, `SFM=<name>` picks the input SfM |
| `meshroom_benchmark.sbatch` | Meshroom baseline |
| `setup_env.sbatch` | Builds `augenblick_<card>` on a node of that GPU. Refuses an arch mismatch |
| `scale_markers.sbatch` | Marker detection + metric scale for one scene, CPU-only (HPG only) |
| `geometry_eval.sbatch` | `eval.mesh` for one mesh, CPU-only (HPG only) |
| `prepare_neurips.sbatch` | Flattens raw NeurIPS objects into `<scene>/{images,masks}` (HPG only) |

Discovery, the array-index mapping and the timing CSV must be identical across methods for results to
compare, so they live in `scene_common.sh`. Env setup stays in its callers, which set `GPU` and
`CONDA_ENV` first and may set `BANNER_EXTRA`.

## Job behaviour

- The pipeline jobs build `--scene`/`--output` from the roots and forward `"$@"` to the CLI.
- `turntable_sfm` and `hull_sfm` take `SFM=colmap|vggt|vggt_ba` (default `colmap`) and run that SfM first
  when its output is missing.
- On HPG, every `*_sfm` job except `colmap`, `turntable` and `hull` takes `SFM_TAG=` (default: the method
  name). It names the output dir and the timing method, so runs with different flags stay separate
  (`SFM_TAG=vggt-p50 ... --conf_perc_thresh 50`). `recon.sbatch`'s `SFM=` then selects that tag.
- On HPG, `SCENE_ROOT=<dir>` makes `recon` and `meshroom_benchmark` read `<dir>/<scene>` instead of
  `<scene>/<SFM>/`. `SFM=` still names the output.
- On HPG, `meshroom_benchmark` with `SFM=<name>` runs `--from_sfm` and writes `<scene>/<name>-meshroom/`.
- `mask` writes `$RESULT_ROOT/<method>/<scene>/`, or `$RESULT_ROOT/<scene>/` with `OUT_LAYOUT=flat`.
- Scenes are **sorted**, so an array index maps to the same scene across submissions. Discovery must
  therefore skip none. It matches `images/` with `-type d -o -xtype d`, because skipping a symlinked
  `images/` would shift every later index.

For a script that chains mask → SfM → recon:

- Flat scene sets are detected automatically, but export a non-default `DATA_ROOT` *before* sourcing.
- Key outputs by GPU (`<root>/<gpu>/<scene>/...`) so that runs on several cards do not overwrite each
  other.
- Reuse a converged `sparse/0`. COLMAP on ~660 images costs 1-3 h.

## Data roots

Set in `scene_common.sh`, overridable in the environment.

| | HiPerGator | PACE ICE |
|---|---|---|
| `DATA_ROOT` | `/blue/arthur.porto/data/datasets/photogrammetry/neurips/prepared` | `$REPO_ROOT/data/main` |
| `RESULT_ROOT` | `/blue/arthur.porto/srizvi63.gatech/results/neurips` | `$REPO_ROOT/output` |

- In: `<scene>/prepared/{images,masks}` (nested) or `<scene>/{images,masks}` (flat), auto-detected.
- Out: `<scene>/<sfm>[-<backend>]/`. Current scripts do not discover older `<scene>/all/<sfm>/` runs.
- **`DATA_ROOT` must be the dir whose immediate children are the scenes.** The HPG `main` set is
  `.../photogrammetry/main/specimens`. With `main/` itself, discovery finds nothing. On disk 2026-09-21: 6
  scenes under `main/specimens`, 76 under `neurips/prepared`.

## Timing rows

Jobs that call `start_timing` append one row to `$RESULT_ROOT/_timing/sfm_timings.csv`: `mask`, `colmap`,
`vggt`, `vggt_ba`, `meshroom`, and on HPG also `dvlt`, `gluemap`, `blast3r`, `loopmap` and `recon`. `turntable`
and `hull` write none. Schema and the MIG caveat: either dir's `README.md`. Notes are `UNSUPPORTED_ARCH`,
`GPU_OOM`, `HOST_OOM`, `KILLED_OR_TIMEOUT` or `FAILED`.

On HPG the same EXIT trap also prints `RESULT scene=... sfm=... exit=... seconds=...`. It pairs with the
`SCENE_INFO` line of the SfM jobs that write timing rows, so logs can be scraped. This is why
`start_timing` takes an optional third argument (the method) there.

Two traps when you edit it:

- **The header is written only when the file does not exist.** A schema change silently misaligns every
  existing CSV. Migrate them.
- **A timeout is invisible by exit code.** Slurm sends SIGTERM and the EXIT trap sees status 0. The trap
  greps the job's `.err` for `DUE TO TIME LIMIT` first. Put any new classification *before* the
  `$status -ne 0` check.

## GPU switch

`GPU=<name>` selects the env, CUDA module and `TORCH_CUDA_ARCH_LIST`. It does **not** change the partition
or gres. Pass those too.

| Cluster | GPU | Env | CUDA module |
|---|-----|-----|-------------|
| HPG | `rtx6000` (default) | `augenblick_rtx_pro_6000` | `cuda/13.0.2` |
| HPG | `b200` | `augenblick_b200` | `cuda/13.0.2` |
| PACE | `a100` (default), `l40s`, `a40`, `h100`, `h200`, `rtx_pro_6000` | `augenblick_<GPU>` | `cuda/12.9.1` |

- The arch matches `GPU_ARCH` in the GPU's setup wrapper (environment-and-gpu.md). `common.sh` exits 2 with a
  build hint if the env is absent.
- **On PACE, `colmap`, `vggt` and `mask` request an L40S, but `GPU` still defaults to `a100`.** Submit them with
  `GPU=l40s`, or they load the A100 env.
- PACE `rtx_pro_6000` also needs `--partition=ice-bw-gpu`.
- The RTX 6000 Ada is a *different* card from the Blackwell RTX Pro 6000 on `hpg-rtx6000`.

## Memory

| Job | `--mem` |
|---|---|
| `turntable` | 24 gb |
| `mask`, `loopmap` | 32 gb |
| `hull`, `dvlt` | 48 gb |
| `colmap`, `blast3r`, `recon`, `meshroom`, `template` | 64 gb |
| `vggt`, `vggt_ba`, `gluemap` | 96 gb |
| `setup_env` | PACE 10 gb, HPG 64 gb |

- 2DGS and GeoSVR can need more than `recon`'s default, and MILo comes close. Their backend files give the
  measured peaks.
- Nodes carry 515–2063 gb, so headroom is free.
- A host-RAM OOM shows state `OUT_OF_MEMORY`, return code `-9`/SIGKILL and `Detected 1 oom_kill event`. It
  is **not** a CUDA OOM.
- `scontrol update MinMemoryNode=` wants **megabytes with no suffix** (`196608`, not `192G`).

## Batch-environment facts

- **There is no COLMAP module**, and nothing here needs one.
- A batch shell inherits no `~/.bashrc`. The scripts therefore run `module purge`, source `conda.sh` before
  `conda activate`, and export `HF_HOME`/`TORCH_HOME` (PACE `$HOME/scratch/`, HPG
  `/blue/arthur.porto/srizvi63.gatech/cache/`). Without those exports, multi-GB checkpoints download again
  into the home quota.
- **rembg needs `LD_LIBRARY_PATH`.** `common.sh` prepends the `site-packages/nvidia/*/lib` dirs after
  `conda activate`. torch preloads those libraries itself, but rembg imports onnxruntime without torch.
  Without the hook ORT falls back to CPU.
- **Slurm snapshots the batch script at submit time.** Save first, then submit. Later edits do not affect
  the job.
- Slurm copies the script to `/var/spool`, so `$0` cannot locate the repo. Scripts find `common.sh` through
  `$SLURM_SUBMIT_DIR`. Submit from the repo root.
- Logs go to `<dir>/logs/%x-%A_%a.{out,err}` (`%x-%j` for non-array jobs), gitignored.

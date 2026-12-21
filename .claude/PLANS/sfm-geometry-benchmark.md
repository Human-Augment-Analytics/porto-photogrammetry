# Plan: benchmark SfM methods by the geometry a fixed Gaussian Wrapping reconstruction reaches

**Target:** HiPerGator. **Branch:** create `syed/sfm-experiments` (`git switch -c syed/sfm-experiments`)
before any code or config change.

## Question

Hold the reconstructor fixed and vary only the SfM initialisation. How close does each mesh get
to a structured-light reference?

| Factor | Setting |
|---|---|
| **Varied: SfM arm** | `colmap`, `glomap`, `vggt`, `vggt_ba` (`vggt --use_ba`), `vggt_ba_masks` (`vggt --use_ba --use_masks`), `dvlt`, `gluemap_masks` (`gluemap --use_masks`), `blast3r_masks` (`blast3r --use_masks --keep_far_kpts`) |
| Images | `data/photogrammetry/neurips/prepared/<s>/images` (unmasked, 24 MP, ~276 per specimen) |
| Masks | `prepared/<s>/masks`, used by GW for every arm. In SfM `colmap`, `glomap` and the `*_masks` arms use them; `vggt`, `vggt_ba` and `dvlt` ran without |
| Reconstructor | `gw`, wrapper defaults (30k iterations, 2 pivots, postprocess on), all views, no split |
| Reference | `neurips/gt_20261118/<gt>/mesh.obj`: high-poly Artec scans, in mm |
| Metric scale | Re-estimated **in each arm's own model**, from the cached marker detections and the recipe in `neurips_eval/<s>/scale.json` |
| Scoring | `augenblick.eval.mesh`, exact point-to-triangle, 100k samples, seeds 0 1 2 |

Out of scope: refiners (`turntable`, `hull`) and the 8 low-poly meshes.

## Job specifications

| | GPU rules (`sfm`, `train`) | CPU rules (`scales`, `metric_mesh`, `geometry_*`) |
|---|---|---|
| Account / QOS | `arthur.porto-phenomics` / `arthur.porto-phenomics` | `arthur.porto-phenomics` / `arthur.porto-phenomics` |
| Partition / GPU | `hpg-b200`, `--gpus=1` (B200, sm_100) | `hpg-milan`, none |
| CPUs / RAM | 14 / 96 GB | the rules' existing requests |
| Env | `/blue/arthur.porto/srizvi63.gatech/conda_sfm_cu130/augenblick_b200`, a new build (see below) | same |

**The QOS limits throughput.** `arthur.porto-phenomics` allows cpu=30, gpu=3, mem=240 GB, so at
14 CPUs **two GPU jobs run at a time**, leaving 2 CPUs: a 4-CPU CPU rule waits for a GPU job to
end. The profile runs `jobs: 4`. Estimated cost: 125 GW runs × 0.51 h median (1.15 h max, measured on the RTX)
≈ 65 GPU-h, plus SfM: ~3–4 days serially. The burst QOS `-b` is not used: it has gpu=0, and
`sbatch --test-only` put a 4-CPU job's start ~8 days out, against an immediate start on
`hpg-milan` under the main QOS.

**The existing `conda/augenblick_b200` cannot run this.** Checked 2026-11-29, it lacks:
- `dvlt`
- GLOMAP support: it has pycolmap 3.10.0, which has no `global_mapping`
- GW's `fused_ssim`, `warp_patch_ncc` and `tetranerf`
- `lightglue`

A fresh build gets everything: `requirements.txt` pins `pycolmap-cuda12==4.1.1`, and
`setup_common.sh` always installs vggt, light_glue and dvlt.

- **`setup_b200.sh` is fixed** to `cuda/13.0.2` with cu130 torch. Before, it loaded `cuda/12.8`
  with cu130 torch, and pytorch3d refused to build on the mismatch. Not cu129: its torchvision
  wheel stops at sm_90, so `deform_conv2d` (LightGlue's ALIKED, VGGT+BA) has no B200 kernel.
- **`BACKENDS=gw` builds `simple_knn`**, which GW imports but only the `sugar` case built.
- **Build from a separate checkout.** `tetra_triangulation` is built in place and installed
  editable, and the RTX env's `tetranerf` points at the main checkout's copy. Building there
  would overwrite it.
- **Use a separate `CONDA_ROOT`** so the existing env is left alone.

```bash
git worktree add --detach /blue/arthur.porto/srizvi63.gatech/worktrees/porto-photogrammetry-b200-cu130
cd /blue/arthur.porto/srizvi63.gatech/worktrees/porto-photogrammetry-b200-cu130   # copy in the fixed setup_b200.sh
GPU=b200 BACKENDS=gw RECREATE=1 CONDA_ROOT=/blue/arthur.porto/srizvi63.gatech/conda_sfm_cu130 \
  sbatch --partition=hpg-b200 --gpus=1 --account=arthur.porto-phenomics \
         --qos=arthur.porto-phenomics --cpus-per-task=16 --mem=96gb --time=8:00:00 \
         hpg_slurm/setup_env.sbatch
```

Then repoint the env's editable `augenblick` at the main checkout:
`pip install -e . --no-deps --no-build-isolation`, run from the `syed/sfm-experiments`
checkout. Snakemake then runs with
`python=/blue/arthur.porto/srizvi63.gatech/conda_sfm_cu130/augenblick_b200/bin/python`; the workflow
derives `AUGENBLICK` from it.

## Roster: 25 specimens

These have a high-poly GT, a prepared scene and an accepted published scale:

```
UF_Mammals_22565_mandible  UF_Mammals_22565_skull    UF_Mammals_23549_mandible
UF_Mammals_23549_skull     UF_Mammals_33203_cranium  UF_Mammals_33203_mandible
UF_Mammals_35798_mandible  UF_Mammals_35798_skull    UF_Mammals_35907_mandible
UF_Mammals_35907_skull     UF_Mammals_36342_mandible UF_Mammals_36342_skull
UF_Mammals_4001_mandible   UF_Mammals_4001_skull     UF_Mammals_4925_skull
UF_Mammals_4930_skull      UF_Mammals_4991_mandible  UF_Mammals_4991_skull
UF_Mammals_601_mandible    UF_Mammals_601_skull      UF_Mammals_638_mandible
UF_Mammals_638_skull       UF_Mammals_7813_cranium   UF_Mammals_7813_mandible
UF_Mammals_7956_mandible
```

Excluded: `4925_dentary` and `7956_cranium` have no `scale.json`; the three 8437 meshes have
no prepared scene.

## Data facts that shape the design

- **GT directory names → specimen name.** Use the regex
  `UF_[Mm]ammals_(\d+)_(.*?)(?:_mesh)?_(high|low)_?poly` → `UF_Mammals_<n>_<part>`.
- **Link `mesh.obj` by name, never glob `*.obj`.** `UF_Mammals_36342_mandible_high_poly/` also
  holds a stray `UF_mammals_35907_dentary Sharp Fusion 1.obj`.
- **Published scales are a cross-check only.** Each one is locked by SHA-256 to one COLMAP
  model, and none of those is a model this tree builds. For the 12 mandibles it is
  `results/neurips/<s>/colmap`; for the 13 skulls and crania, `colmap_sam_masks_v1`.
- **Detections are reusable.** They are 2D image positions, so they don't depend on any
  model's gauge. `benchmark/geom_full/markers/<s>/` holds stamped copies for all 25, identical
  to what the published scales used. The `predeclared` recipes (`1139`/`1907`, 50 mm) match
  `geom_full/recipes.json`.
- **GW needs no gauge normalisation.** Extraction is pivot-based marching tetrahedra.
  `znear` and the frustum limits scale with `scene_radius`, and postprocessing keeps the
  largest component. The training multiview configs have no absolute-length thresholds.
- **Three markers are copied, not linked.** For `35798_skull`, `35907_skull` and
  `638_mandible`, frames were removed from the images folders after detection (2026-10-29), so
  a symlinked marker looks stale to Snakemake, which would try to rerun detection into
  `geom_full`. The tree holds byte-identical copies, each with a `COPIED.txt` note.
  `eval.scale --allow-unregistered` drops detections of the removed frames.
- **Masks pair one-to-one with images for all 25.** The 13 skull/cranium folders also hold a
  `_provenance.json`, which COLMAP's mask linking warns about and skips.
- **The lineage check holds for every arm.** GW writes `cameras.json`; `image_token()` keys on
  `IMG_\d+`; VGGT and DVLT rename cameras back to the original image names. Its tolerance is
  relative (1e-5 of the camera spread): VGGT/DVLT quaternions are float32-origin and not exactly
  unit, so pycolmap and GW place the same camera ~1e-7 apart.
- **COLMAP/GLOMAP drop frames with no 3D point** before writing. GLOMAP's global positioning
  placed 9 trackless mandible cameras up to 2.6e6 units out; GW's scene radius followed, the
  Gaussians left every frustum and training crashed in `compute_3D_filter`.
- **The COLMAP database is built in `$TMPDIR`** and copied out: SQLite's WAL `-shm` mmap on
  Lustre SIGBUSed GLOMAP extraction.

## Tree

Location: `/blue/arthur.porto/srizvi63.gatech/results/neurips_sfm_benchmarks/` is the tree
root, so every path below is relative to it. The smoke tree goes in
`neurips_sfm_benchmarks_smoke/` next to it, so its outputs never mix with the full run's.

```text
config.json  recipes.json
inputs/images/<s>            -> neurips/prepared/<s>/images
inputs/masks/<s>             -> neurips/prepared/<s>/masks
inputs/gt_artec/<s>/mesh.obj -> neurips/gt_20261118/<gt dir>/mesh.obj
markers/<s>                  -> benchmark/geom_full/markers/<s>
work/sfm_input/<s>/{images,masks}
sfm/<arm>/<s>/               augenblick sfm output (sparse/0)
scales/<arm>/<s>/scale.json  measured in sfm/<arm>/<s>/sparse/0
gw/<arm>/<s>/                GW model; mesh_ours_2pivots_post.ply, cameras.json
eval/gw/<arm>/<s>/           mesh_mm.ply, geometry_{similarity,rigid}_scores.json
analysis/sfm_geometry.csv
```

`config.json`:

```json
{
  "name": "sfm_geom_hp25",
  "roster": {"keep": ["<25 names>"]},
  "references": {"<s>": "mesh.obj"},
  "sfm_arms": {
    "colmap":  {"method": "colmap", "args": []},
    "glomap":  {"method": "glomap", "args": []},
    "vggt":    {"method": "vggt",   "args": []},
    "vggt_ba": {"method": "vggt",   "args": ["--use_ba"]},
    "dvlt":    {"method": "dvlt",   "args": []}
  },
  "backends": ["gw"],
  "train": true,
  "split": null,
  "gpu_resources": {"cpus": 14, "mem_mb": 96000, "minutes": 480,
                    "slurm_extra": "--partition=hpg-b200 --gpus=1"},
  "repo": "<checkout on syed/sfm-experiments>",
  "toolkit": "/blue/arthur.porto/ivilkhovyi3.gatech/tools/pgt-toolkit"
}
```

## Code changes (on `syed/sfm-experiments`)

**`workflow/Snakefile`.** Everything is gated on `"sfm_arms" in CONF`. A tree without it must
produce the same DAG and paths as today.

1. **Arm-aware paths.** Build every pattern from `ARM = "{arm}/" if ARMS else ""`.
   `scene()`, `model()` and `mesh_of()` take an `arm`; rules read it as
   `getattr(w, "arm", None)`; constrain with `arm="|".join(ARMS)`. In armed mode the model is
   `sfm/{arm}/{specimen}/sparse/0`.
2. **New `sfm` rule** (armed mode only).
   - Stage `work/sfm_input/{specimen}` from `inputs/{images,masks}`.
   - Run `{AUGENBLICK} sfm {method} --scene work/sfm_input/{specimen} --output sfm/{arm}/{specimen} {args}`
     under `augenblick.bench.timing --method {arm}-sfm`.
   - Stamp the `sparse/0` digests.
   - Resources: `gpu_resources`.
3. **`markers` is unchanged** and stays per specimen; every arm's `scales` reads it.
4. **`scales`, `train` and `metric_mesh`** keep their commands and take arm-aware paths.
   - `train` stages `work/scenes/gw/{arm}/{specimen}`, takes its resources from
     `gpu_resources` (falling back to `training_resources`), and times as `--method {arm}-gw`.
5. **Split geometry in armed mode** so the shape score doesn't depend on scale:
   - `geometry_similarity` scores the raw `gw/{arm}/{s}/mesh_ours_2pivots_post.ply`.
   - `geometry_rigid` scores `mesh_mm.ply`, and only for accepted scales.
   - Registration is `eval.mesh`'s own search only (PCA starts plus a dense SO(3) search, selected by
     capped Chamfer); no `--initial-transforms`. Scores in `eval/gw` come from that search
     (`work/rescore/`; earlier scores in `backup_pre_dense.tar.gz`).

   Legacy mode keeps the single `geometry` rule.
6. **Targets are all arm × specimen pairs**, not filtered by `has_model()`. The profile's
   `keep-going` limits each failure to its own downstream jobs.

**`workflow/profiles/hipergator-phenomics/config.yaml`.** Copy of `hipergator/` with
`--account=arthur.porto-phenomics --qos=arthur.porto-phenomics`, CPU rules defaulting to
`--partition=hpg-milan`, and `jobs: 4`. `status-sacct.sh` is a symlink to the one in
`hipergator/`.

**`tools/make_sfm_geometry_tree.py`.**
- Writes `config.json`.
- Writes `recipes.json` from each `neurips_eval/<s>/scale.json["predeclared"]`.
- Creates the input links.
- Adopts `markers/` with `adopt()` from `tools/instantiate_tree.py`.

**`tools/collect_sfm_geometry.py`** → `analysis/sfm_geometry.csv`, one row per (specimen, arm):

- **status**: `ok`, `sfm_failed`, `scale_rejected`, `recon_failed` or `lineage_mismatch`
- **SfM**: registered / input images, seconds
- **scale**: accepted, mm/unit, `relative_spread`; for the `colmap` arm also the ratio to the
  published value
- **similarity**: accuracy, completeness and chamfer (% of diag), F@0.5% and F@1%, seed spread,
  and the fitted scale on `mesh_mm.ply` (that arm's residual metric-scale error)
- **rigid**: chamfer in mm; F@0.25/0.5/1.0 mm
- the reference `diag` for each specimen

**Tests** (`tests/test_benchmark_workflow.py`):
- A legacy tree's `-n` DAG is unchanged.
- An armed tree plans `sfm → scales → train → metric_mesh → geometry_{similarity,rigid}` for
  each arm.
- A rejected scale still schedules `geometry_similarity`.

## Steps

1. `git switch -c syed/sfm-experiments`.
2. Make the code changes and tests above; run `pytest tests/test_benchmark_workflow.py`.
3. **Build the B200 env** as above. Inside a B200 job, confirm these import: `dvlt`, `vggt`,
   `lightglue`, `fused_ssim`, `warp_patch_ncc`, `tetranerf.utils.extension` and
   `diff_gaussian_rasterization_gw`. Also confirm that `pycolmap.global_mapping` is callable.
4. **Pre-flight:** check that `masks/` pairs one-to-one with `images/` for all 25.
5. **Build the tree.** `snakemake -n` should list 125 `sfm`, 125 `scales`, 125 `train` and
   250 geometry jobs, and 0 `markers`.
6. **Smoke run:** a 2-specimen tree (`4001_mandible`, `4001_skull`), all 5 arms, then the checks
   below.
7. **Full run:** `--profile workflow/profiles/hipergator-phenomics`.
8. **Write-up:** collect the CSV; document `sfm_arms` and `gpu_resources` in
   `docs/benchmark-trees.md` and the armed geometry split in `MEMORY/pipeline-evaluation.md`.

## Smoke checks

| Check | Pass condition |
|---|---|
| Legacy DAG | `snakemake -n` on `geom_gt8` lists the same jobs before and after the change |
| Job specs | `sacct` shows `arthur.porto-phenomics`, 14 CPUs, 96 GB, 1 `b200` for `sfm`/`train` |
| SfM | Every arm writes `sparse/0`; registered/276 recorded |
| Lineage | `metric_mesh` passes for every arm |
| Scale, `colmap` | Accepted; within ~1% of the published value on `4001_mandible`; recorded but not gated on `4001_skull` (different masks) |
| Scale, other arms | `scale.json` written whether accepted or not; a rejection still yields a similarity score |
| Geometry | `colmap` similarity F@0.5% close to the existing `results/neurips/<s>/colmap-gw`; fitted scale on `mesh_mm.ply` ≈ 1.0 where the scale was accepted |

## Reading the results

- **Primary:** similarity F@0.5% and chamfer %, all arms. These don't depend on scale.
- **Secondary:** rigid F@0.5 mm and the fitted scale, on accepted scales only. Report the
  acceptance count per arm.
- Compare per specimen against `colmap`, with a Wilcoxon signed-rank test across specimens.
  Report skulls/crania and mandibles separately too. Treat differences below
  `fscore_seed_spread@0.5pct` as ties.

## Risks

- **The B200 build is unvalidated.** `setup_b200.sh` says "Not validated here (no B200)". The
  GW CUDA submodules and the CGAL `tetra_triangulation` build ("fragile") must compile for
  sm_100 under `cuda/12.8`. A failed tetra build leaves GW with no mesh extraction, so step 3
  is a hard gate.
- **Runtimes are RTX numbers.** The 0.51 h GW and SfM timings were measured on the RTX PRO
  6000; set `gpu_resources.minutes` from the smoke run.
- **VGGT memory at 276 views.** A `GPU_OOM` was recorded on the RTX's 96 GB (job 43807181);
  the B200's 180 GB should clear it. If it doesn't, add a frame cap to the `vggt`/`vggt_ba`
  arm `args`, as a declared part of the arm.
- **96 GB of host RAM may be tight for GW at 24 MP.** GW holds images with
  `--data_device cpu`. Check peak RSS in the smoke run before the full run.
- **Expect scale rejections** for `vggt` (no BA, 2 px gates at 24 MP) and `dvlt` (focal biased
  high: fx 20–24k px against ~17.4k from EXIF). Step 5 of the Snakefile changes keeps their
  similarity scores.
- **Arms register different view subsets.** For example, `4001_mandible/colmap` registers
  273/276. Report this; don't filter on it.
- **Each arm is registered to the GT independently.** ICP can land in a different basin on
  near-symmetric specimens, so inspect any arm whose F differs from `colmap` by more than ~0.1.
- **Completeness is a lower bound** (no observability mask), equally for every arm.

## No retries

A failed job is not retried. Its output goes in `work/no_retry.txt`; `work/run_full.sh` passes each
line to `--omit-from`, which also skips everything downstream. The collector reports the failure.

## Later arms: GLUEMAP, BLASt3R, masked VGGT+BA

Added to the same tree, so roster, GT, markers, recipes, GW and scoring are shared.

- **Flags.** Masked only: `gluemap_masks` (`--use_masks`), `blast3r_masks` (`--use_masks
  --keep_far_kpts`) and `vggt_ba_masks` (`--use_ba --use_masks`). BLASt3R's flags are the ones
  `backend-blast3r.md` recommends for specimens turned over mid-scan, chosen on `10941_skull` and
  `1199_mandible`, neither in the roster.
- **`vggt_ba_masks`** differs from `vggt_ba` only in `--use_masks`, which filters depth confidence
  and BA query points. VGGT itself still sees the full images, so BA starts from the same poses.
- **Env.** `conda/augenblick_b200`, the only one carrying both. Its torch, pycolmap and GW rasteriser
  versions equal those of the env that ran the first five arms.
- **Pinned code.** `repo` is the worktree `worktrees/porto-photogrammetry-sfm-bench`. GLUEMAP's
  editable install still points at the main checkout's `src/libs/gluemap`, so that checkout must
  stay on a branch that has it while `sfm` jobs run.
- **Mixed image sizes.** `33203_cranium`, `33203_mandible` and `7956_mandible` mix 6240x4160 and
  2400x1600. The sizes share BLASt3R's network frame, so its wrapper writes one camera per size.
- **Launch.** `work/run_arms.sh <specimens|all> [-n]` names only these arms' targets; the finished
  arms are never replanned.

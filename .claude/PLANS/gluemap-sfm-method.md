# Plan: add `gluemap` as an SfM method

Implementation spec. Once landed, the code wins and the durable description moves to
[pipeline-sfm.md](../MEMORY/pipeline-sfm.md) and a new `MEMORY/backend-gluemap.md`.

- **Target:** HiPerGator, `GPU=b200`, installed into
  `/blue/arthur.porto/srizvi63.gatech/conda/augenblick_b200`. No new environment.
- **Backbone:** `vggt` only, served by the existing `src/libs/vggt`. Pi3, Pi3X and MapAnything
  come later as their own `src/libs/<name>` (separate plans).
- **Verification output:** everything goes under `output/results/neurips_verify/gluemap/`
  (see Verification).
- **Branch:** `syed/sfm-experiments`. **Checked against:** its `ca15935`; upstream `colmap/gluemap` @ `adc9e4b`
  and its submodule pins; the built `augenblick_b200` env and PyPI/conda-forge metadata
  (2026-12-05).
- **Pinned revisions:** dinov2 `7764ea0`, `facebook/VGGT-1B` `860abec`, `facebook/VGGSfM`
  `643a1eb`, `doppelgangers25/doppelgangers_plusplus` `a274834` (constants in `sfm/gluemap.py`).
- **Out of scope:** other backbones, the RTX env, PACE, multi-GPU `torchrun`, multi-sequence mode,
  `gluemap-benchmark`, GPU Ceres, retraining.
- **Name clash:** `gluemap` is not `glomap`. `sfm glomap` is COLMAP's GLOMAP via
  `pycolmap.global_mapping`.

## Status

| Step | State |
|---|---|
| 1 Deps + weights | Done; additions only, `h5py` removed again |
| 2 Vendor a minimal `src/libs/gluemap/` + patches | Done: `628d48f` (113 files), patches `95261fd` |
| 3 Build `pygluemap` + verify | Done; 3b log in `_install/verify.log` |
| 4 `requirements.txt` + `setup_common.sh` stage 8c | Done (`ea9cfa9`); dry run empty |
| 5 `drop_unsupported_frames` → `sfm/base.py` | Done (`8c2d7cf`) |
| 6 Adapter `sfm/gluemap.py` | Done (`ea9cfa9`) |
| 7 `tests/test_gluemap.py` | Done; 3 pre-existing `test_geosvr_benchmark_contract` failures on this branch |
| 8 sbatch + Snakemake arm | sbatch + README done; the arm goes in the run tree's `config.json` |
| Verification | 2b trace + VGGT parity (bitwise) passed on RTX 6000; checks 0–10 run, reports in `$VERIFY/_checks/check<N>.txt`; 4 and 9 fail (see Outcome) |
| Masks inside GLUEMAP (patches 8–10) | Done (`965c836`) |

## Outcome on turntable scene 14

GLUEMAP's poses drift on the turntable: each camera sees only ~40–59% of the object's core
points (dvlt and `colmap`: 100%), so GW keeps a mesh fragment that ~half the cameras miss and
its texture step crashes (check 9). The drift is born in global mapping, which averages VGGT's
star poses and reads no tracks. Every mask lever was tried on scene 14 against dvlt
(pairwise rotation / translation-direction error, median):

| Run | Masks used | Final model |
|---|---|---|
| `gluemap` | none | 3.4° / 7.8° |
| `gluemap-masks-ba` | SIFT + pre-BA filter (patches 8–9) | 8.8° / 6.2° |
| `gluemap-masks-score` | + mask-only pose scores (patch 10) | 8.7° / 7.2° |
| `gluemap-maskimg` | + white background before VGGT (adapter, reverted) | 21.8° / 7.6° |

On white backgrounds VGGT's coarse focal was 8.8k px against ~17.4k EXIF, so the image arm was
dropped. Patches 8–10 stay; none removes the drift. `colmap` and dvlt disagree on scene 14's
rotations (pairwise median 170°), so treat neither as ground truth there. Full numbers:
`$VERIFY/_checks/check4.txt`, `check7.txt`, `check9.txt`.

## Goal

`augenblick sfm gluemap --scene <dir> --output <dir>` produces the standard scene: `images/`
(+ `masks/`) symlinked, plus one model in `sparse/0/` whose image names resolve under `images/`.
Every `recon` backend and the `turntable`/`hull` refiners consume it unchanged.

## GLUEMAP

"GLUEMAP: Global Structure-from-Motion Meets Feedforward Reconstruction" (Pan, Schönberger,
Pollefeys; CVPR 2026, arXiv 2605.26103). Its stages:

1. **Retrieval:** SALAD.
2. **Covisibility (optional):** Doppelgangers++, based on MASt3R.
3. **Star inference:** the backbone (VGGT) predicts poses and depth on local subgraphs; the
   VGGSfM tracker supplies tracks.
4. **Global mapping:** rotation, intrinsics and similarity averaging, then global BA, in
   `pygluemap` (C++/pybind11: Ceres, Eigen, METIS, Boost).
5. **Refinement:** SIFT track snapping, then augmented BA.

The output is a COLMAP model.

### Upstream facts the adapter depends on

Re-check these on any re-vendor.

| Fact | Source |
|---|---|
| Entry point `gluemap-demo = gluemap.cli:demo_main`; **default `--chosen_model pi3`** | `pyproject.toml`, `utils/cli.py` |
| Final model `{write_path}/gluemap_aba/`; coarse `{write_path}/coarse/`; one model per run | `global_refinement.py`, `utils/colmap.py`, `cli.py` |
| `write_path` also holds `database_{sift,empty,tracks,merged}.db`, `pairs.txt`, `salad_descriptors.pt`, `{twoview,star}_result.pth`, `pipeline_timing.pth`; `--temp_path` is multi-GPU only | `global_refinement.py`, `gluemap_impl.py`, `utils/cli.py` |
| Images globbed **recursively**; suffixes `.png .jpg .jpeg .bmp .tiff` (any case) | `datasets/utils.py` |
| `--camera_model` → `pycolmap.CameraModelId`; focal and principal point from K; **distortion never set** | `utils/colmap.py` |
| `--intrinsics_mode {SHARED,PER_FOLDER,PER_CAMERA}`, default `SHARED` (one camera per image shape) | `utils/cli.py` |
| No mask input; refined points have **no colours**; no seed flag; CLI overrides `configs/base.yaml` | `utils/cli.py`, `global_refinement.py` |
| Weights are four path flags, each read with `torch.load` (no directory convention) | `utils/model_loader.py` |
| `requires-python >=3.11`; build needs `scikit-build-core>=0.10`, `pybind11>=3.0`; `wheel.packages = ["gluemap", "benchmark"]`; `pygluemap` needs no CUDA | `pyproject.toml`, `gluemap/pybind/CMakeLists.txt` |
| Submodules: salad @ `6aede13`, doppelgangers-plusplus @ `f58d86a`, pi3 @ `b412c3b`, vggt @ `44b3afb`, mapanything @ `f7ebafb`. `path_to_thirdparty.py` **prepends** each to `sys.path` and **raises `ImportError`** if one is missing; `model_loader.py` imports it unconditionally | `.gitmodules`, `thirdparty/path_to_thirdparty.py` |
| Backbone wrappers (`ff_inference/*_inference.py`) and backbone classes are imported **lazily**, per `chosen_model` | `ff_inference/local_inference.py`, `utils/model_loader.py` |
| The VGGSfM tracker is in-tree `thirdparty/vggsfm/` (not a submodule) | `utils/model_loader.py` |
| The VGGT path uses only `VGGT()` (strict `load_state_dict`), `model(images)` under bf16 autocast, and `pose_encoding_to_extri_intri(predictions["pose_enc"])` | `utils/model_loader.py`, `ff_inference/vggt_inference.py` |
| SALAD runs `torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14')`, fetching **unpinned `main`** code and weights into `$TORCH_HOME` | salad `models/backbones/dinov2.py` |
| GLUEMAP imports `pyceres`, `faiss`, `imagesize`, `networkx`, `lightglue`; SALAD imports `pytorch_lightning` | grep of `gluemap/`, salad |

No 3.11-only syntax or imports, and no `flash_attn`/`xformers`, appear in the files that were
read. The unread modules (`augmented_bundle_adjustment.py`, `global_merger.py`,
`datasets/{twoview,star,multi_sequence_twoview}.py`, `estimators/`, `math/`, salad,
doppelgangers) are covered by step 3b and check 1.

### `src/libs/vggt` vs GLUEMAP's pin `44b3afb`

| File | Difference |
|---|---|
| `utils/pose_enc.py` | identical |
| `models/vggt.py` | no `enable_*` flags (all heads always built, which is what `VGGT()` gets with defaults); no `pose_enc_list` (unused) |
| `models/aggregator.py` | caches only layers `(4, 11, 17, 23, last)`, which the heads read |
| heads | cosmetic |

No parameter differs, so `model.pt` loads strictly. 2b confirms the outputs match.

## Environment: `augenblick_b200` vs GLUEMAP's pins

| Package | Env | Upstream | Action |
|---|---|---|---|
| Python | 3.10.22 | `>=3.11` | patch `requires-python` |
| torch / torchvision | 2.9.1+cu130 / 0.24.1+cu130 | 2.4.1 / 0.19.1 | keep env |
| numpy / scipy / scikit-learn | 2.2.6 / 1.15.3 / 1.6.1 (`constraints/numpy2.txt`) | 2.4.3 / 1.17.1 / 1.8.0 | keep env |
| networkx | 3.1 | 3.6.1 (py ≥ 3.11) | keep env; 3.4.2 is the py-3.10 fallback |
| pycolmap-cuda12 | 4.1.1 | 4.0.4 | keep env (fine with pyceres 2.6) |
| hydra-core, omegaconf, huggingface_hub, safetensors, opencv-python, Pillow, tqdm, PyYAML, kornia, einops, plyfile | env versions | various | keep env |
| lightglue / vggt | editable `src/libs/light_glue` @ `eb42fee` / `src/libs/vggt` | `@eb42fee` / submodule | reuse |
| pybind11 | 2.7.1 | `>=3.0` at build | build with isolation |
| pyceres 2.6, faiss-cpu 1.13.2, imagesize 2.0.0 | absent | same | install |
| pytorch-lightning | absent | 2.6.1 | install **2.6.6** (2.6.1 has CVE-2026-58659, RCE) |
| pytorch-metric-learning 2.9.0, h5py 3.16.0 | absent | same | install for the trace; keep only if imported |
| uniception | absent | 0.1.7 | not installed (MapAnything only) |
| Eigen / eigen-abi / Boost (conda) | 5.0.1 / 5.0.1.80 / 1.90.0 | 3.4.0 / — / 1.85.0 | keep env, **held** |
| ceres-solver, metis (conda) | absent | 2.2.0, 5.1.0 | install the conda-forge Ceres 2.2.0 `cpugpl` build compiled against Eigen 5.0.1 |

- **cp310 wheels:** every package being installed has one.
- **CUDA:** `common.sh` loads `cuda/12.8` for `b200`; GLUEMAP needs no CUDA toolkit.
- **RTX env:** gains GLUEMAP only on a rebuild through stage 8c. Until then `validate()` refuses
  with `GLUEMAP_UNAVAILABLE`.

## Step 1 — Deps and weights

- **Where:** an `hpg-b200` node with `GPU=b200`.
- **Snapshot first:** save `pip freeze` and `conda list` to `$VERIFY/_install/before.{pip,conda}.txt`.
- **Dry-run every install.** Stop if any existing package would change.

**1a. Conda C++ deps**

```bash
conda install -n augenblick_b200 -c conda-forge \
    "ceres-solver=2.2.0=cpugpl*" metis=5.1.0 \
    eigen=5.0.1 "eigen-abi=5.0.1.80" "libboost=1.90.0"
```

- **Eigen and Boost are held:** conda-forge's Ceres 2.2.0 builds from 2026-05-19 on use
  `eigen >=5.0.1,<5.0.2`, and naming Eigen/Boost keeps any Eigen 3.4 build out.
- **`cpugpl` build:** CPU with SuiteSparse. `gpu*` builds pin `cuda-version`; `cpulgpl` builds lack
  SuiteSparse, which slows global BA.
- **Expected additions:** `ceres-solver`, `metis`, `glog`, `suitesparse`, `libcxsparse`,
  BLAS/LAPACK.
- **Do not install `compilers`:** it sets `CC`/`CXX` env-wide. Use `common.sh`'s `gcc/12.2.0`.

**1b. Python deps**

```bash
pip install pyceres==2.6 faiss-cpu==1.13.2 imagesize==2.0.0 pytorch-lightning==2.6.6 \
    pytorch-metric-learning==2.9.0 h5py==3.16.0
```

- **Lightning's extras:** it adds `torchmetrics`, `lightning-utilities` and `fsspec`; `torch` must
  not move.
- **After step 2:** uninstall any 1b package that no kept file imports.

**1c. Weights in the existing caches**

The caches are `TORCH_HOME=/blue/arthur.porto/srizvi63.gatech/cache/torch` and
`HF_HOME=/blue/arthur.porto/srizvi63.gatech/cache/huggingface`, both exported by `common.sh`.
URL downloads go to torch's cache and Hub files to HF's, with no renaming. Prefetch with the same
calls the adapter uses (step 6).

| Flag | Weight | Location | Fetched with |
|---|---|---|---|
| `--path_feedforward` | VGGT-1B `model.pt` | `$TORCH_HOME/hub/checkpoints/` | `torch.hub.load_state_dict_from_url(".../facebook/VGGT-1B/resolve/main/model.pt")`, the file `sfm vggt` already uses |
| `--path_retrieval` | `dino_salad.ckpt` | `$TORCH_HOME/hub/checkpoints/` | `torch.hub.download_url_to_file` from `github.com/serizba/salad/releases/download/v1.0.0/` |
| (SALAD backbone) | dinov2 code + `dinov2_vitb14` | `$TORCH_HOME/hub/` | `torch.hub.load("facebookresearch/dinov2:<sha>", "dinov2_vitb14")` (patch 5) |
| `--path_tracker` | `vggsfm_v2_tracker.pt` | `$TORCH_HOME/hub/checkpoints/` | the file `sfm vggt --use_ba` already loads; fetched from `resolve/<sha>/` if absent |
| `--path_dg` | `checkpoint-dg+visym.pth` | `$HF_HOME/hub/` | `hf_hub_download("doppelgangers25/doppelgangers_plusplus", ..., revision=<sha>)` |
| (track snapping) | LightGlue `aliked-n16.pth` | `$TORCH_HOME/hub/checkpoints/` | LightGlue's own `torch.hub` fetch; already cached |

VGGT is likewise fetched from `resolve/<sha>/` if absent. Never commit weights.

## Step 2 — Vendor a minimal `src/libs/gluemap/`

Keep **only what `gluemap-demo --chosen_model vggt` executes or loads**. Trim before the first
commit, so removed code never enters git history.

**2a. Stage.** Clone `colmap/gluemap --recursive` into `$VERIFY/_trace/upstream/` and record the
top-level SHA. This clone is not committed.

**2b. Trace and parity.** Outputs go to `$VERIFY/_trace/`.

1. **Install the clone temporarily:** the 3a command with `--ignore-requires-python`,
   `-C build-dir=$VERIFY/_trace/build` and `-e $VERIFY/_trace/upstream`. Patches 5 and 6 are
   applied to the clone before tracing.
2. **Traced runs:** run `gluemap-demo --chosen_model vggt` on a 30-image subset of scene 14
   (`pipeline/preparation/subsample_scene.py` → `$VERIFY/_trace/subset/`) three ways:
   Doppelgangers++ on, Doppelgangers++ off, and `--coarse_only`.
   - Each run uses a `sitecustomize.py` whose `sys.addaudithook` logs every `open`/`import` under
     the clone, `$TORCH_HOME` or `$HF_HOME`.
   - Cache hits must be exactly the 1c table.
3. **Static closure:** union the logs with a `modulefinder` closure from `gluemap.cli`, excluding
   the lazy pi3/pi3x/map_anything branches.
4. **VGGT parity:** load `model.pt` strictly into `VGGT()` from the clone's `thirdparty/vggt` and
   from `src/libs/vggt`, and run both on the same 8 images under bf16 autocast.
   - `pose_enc`, `depth` and `world_points` must agree within bf16 tolerance. Write the report to
     `$VERIFY/_trace/vggt_parity.txt`.
   - If they differ, keep a trimmed `thirdparty/vggt` instead; never modify `src/libs/vggt` for
     GLUEMAP.

**2c. Keep set.** The trace union, plus:

- all `LICENSE`/`NOTICE`/`COPYING` files;
- `pyproject.toml`;
- `gluemap/pybind/` whole, including `vendor/colmap/`;
- `thirdparty/path_to_thirdparty.py` and `thirdparty/vggsfm/`;
- the traced parts of `thirdparty/{salad,doppelgangers-plusplus}/`;
- `__init__.py` files along kept paths.

**Expected removals:**

- `thirdparty/{pi3,mapanything,vggt}/`;
- `ff_inference/{pi3,mapanything}_inference.py` (imported lazily, so no patch needed);
- `benchmark/`, `tests/`, `gluemap/eval/`, `configs/example.yaml`;
- docs, assets, notebooks, CI and scripts;
- salad/doppelgangers training, eval, dataset, demo and visualisation code.

**2d. Commit.**

- Copy the keep set into `src/libs/gluemap/` (flattened, no `.git*`), then uninstall the
  temporary install.
- Commit "vendor GLUEMAP @ <sha>, trimmed to the SfM path (vggt backbone)". The message records
  the salad/doppelgangers SHAs and "vggt @ 44b3afb replaced by src/libs/vggt".
- Commit the patches separately.
- Copy the kept-file manifest to `$VERIFY/_trace/manifest.txt` and into `backend-gluemap.md`.

**2e. Local patches** (`LOCAL PATCH (augenblick)`):

1. `pyproject.toml`: `requires-python = ">=3.10"`.
2. `pyproject.toml`: `dependencies = []`, pointing at `requirements.txt`. This stops `pip check`
   noise and stops an accidental deps install from downgrading torch.
3. `pyproject.toml`: `wheel.packages = ["gluemap"]`; drop the `gluemap-benchmark` script.
4. `thirdparty/path_to_thirdparty.py`: delete the `pi3`, `vggt` and `mapanything` `SUBMODULES`
   entries. `import vggt` then resolves to `src/libs/vggt`.
5. `thirdparty/salad/models/backbones/dinov2.py`: pin `'facebookresearch/dinov2:<sha>'`.
6. `mast3r/model.py`, `dust3r/dust3r/model.py`: `torch.load(..., weights_only=False)`. torch ≥ 2.6
   defaults to `True`, and the Doppelgangers++ checkpoint pickles `argparse.Namespace`.
7. Only if needed: make a top-level import of removed code lazy.
8. Masks (`--mask_path`, COLMAP-named; the adapter passes it with `--use_masks`):
   - `utils/cli.py`: the flag. `datasets/twoview.py`: skip images without a mask, as COLMAP's
     feature extractor does.
   - `utils/colmap.py` + `gluemap_impl.py`: `ImageReaderOptions.mask_path` for SIFT extraction.
   - `global_refinement.py`: before each BA, drop real and virtual observations on masked-out
     pixels (via `filter_observations_by_error`), then tracks left under 2 views.
9. `global_refinement.py`: before each BA, drop virtual observations outside the image frame,
   with or without masks. Upstream keeps them deliberately (`math/geometry.py` `project_tracks`).
10. Mask-only pose scores. Global mapping reads no tracks: it averages VGGT's star poses, with edges
    weighted by `pose_scores`, the depth round-trip overlap over all pixels. With `--mask_path`,
    `datasets/star.py` warps each mask onto the model grid (`images_change`) as `batch["masks"]`,
    and `covisibility_extraction.py` scores each pair over the reference view's mask pixels only.
    Poses are unchanged; only edge weights and the `valid_pose_threshold` cut move. The inlier
    mask that seeds virtual tracks stays unmasked.

## Step 3 — Build and verify

**3a. Build**

```bash
DEPS="$CONDA_PREFIX/var/augenblick/gluemap-deps"
pip install --no-deps --target "$DEPS/pybind11" pybind11==3.0.2
CMAKE_PREFIX_PATH="$CONDA_PREFIX" pip install --no-deps -e src/libs/gluemap \
    -C build-dir="$CONDA_PREFIX/var/augenblick/gluemap-build" \
    -C cmake.define.pybind11_DIR="$DEPS/pybind11/pybind11/share/cmake/pybind11"
```

- **`pybind11_DIR`:** `CMAKE_PREFIX_PATH` otherwise finds the env's pybind11 2.7.1, whose
  `eigen.h` fails on Eigen 5 (`MappedSparseMatrix`).
- **3.0.x, not 3.1:** `pygluemap` returns Ceres cost functions to `pyceres`. That needs a shared
  pybind11 internals ABI: v11 for pyceres 2.6 and pycolmap 4.1.1, v12 for 3.1 ("Unregistered
  type: ceres::AutoDiffCostFunction").
- **Eigen 5:** `pygluemap` and the conda Ceres both build against it unpatched.
- **`thirdparty`:** importable as a namespace package via the editable install's `.pth`.
- **Per-env build dir:** follows the NeuS2 `pyngp` precedent.

**3b. Verify.** Log everything to `$VERIFY/_install/verify.log`.

```bash
python -m compileall -q src/libs/gluemap/gluemap src/libs/gluemap/thirdparty
python - <<'PY'                         # every kept gluemap module imports on py 3.10
import importlib, pkgutil, gluemap
bad = []
for m in pkgutil.walk_packages(gluemap.__path__, "gluemap."):
    try: importlib.import_module(m.name)
    except Exception as e: bad.append((m.name, repr(e)))
print("\n".join(map(str, bad)) or "all gluemap modules import"); assert not bad
PY
python -c "import pygluemap, pycolmap, pyceres, torch; assert torch.__version__ == '2.9.1+cu130'"
ldd "$(python -c 'import pygluemap;print(pygluemap.__file__)')" | grep -E 'ceres|metis|cholmod|stdc\+\+'   # all under $CONDA_PREFIX/lib
conda list | grep -E '^(eigen|eigen-abi|libboost) '   # 5.0.1 / 5.0.1.80 / 1.90.0
python -c "import gluemap.utils.model_loader, vggt; assert 'src/libs/vggt' in vggt.__file__"
gluemap-demo --help >/dev/null
pip check
```

Save the `after.{pip,conda}.txt` snapshots and their diffs against `before` to
`$VERIFY/_install/`. The diffs must contain additions only.

## Step 4 — `requirements.txt` and setup stage

**`requirements.txt`** (matched to the env's `pip freeze`):

- **GLUEMAP block:** add `# GLUEMAP (src/libs/gluemap @ <sha>, trimmed; vggt backbone)`, pinning
  `==` only the packages the kept tree imports: `pyceres`, `faiss-cpu`, `imagesize`,
  `pytorch-lightning` (+ `torchmetrics`, `lightning-utilities`, `fsspec`), and
  `pytorch-metric-learning`/`h5py` if kept.
- **Existing pins:** change any `==`/`~=` pin the env does not satisfy to the env's version, and
  list each change in the commit message. Unpinned lines and `constraints/` are unchanged.
- **Acceptance:** `pip install --dry-run -r requirements.txt -c constraints/numpy2.txt` reports
  nothing to install.

**`setup_common.sh` stage 8c "GLUEMAP"**, after 8b (`SKIP_GLUEMAP=1` skips it):

- runs 1a, holding Eigen and Boost at the versions `conda list` reports;
- runs the 3a build;
- treats a failure as a `WARN`, like stages 8/8b, and adds a WARN-level `pygluemap` import check.

**Licences** (research use only):

| Component | Licence |
|---|---|
| GLUEMAP | BSD |
| VGGT | Meta VGGT licence |
| VGGSfM tracker | CC BY-NC 4.0 |
| Doppelgangers++ | CC BY-NC-SA 4.0 |
| SALAD | **GPL-3.0** |
| DINOv2 | Apache-2.0 |
| SuiteSparse | GPL |

## Step 5 — `drop_unsupported_frames`

Move `ColmapSfM._drop_unsupported` to `sfm/base.py` as
`drop_unsupported_frames(reconstruction, label) -> int` and call it from `colmap.py`.

- **Why:** global mappers can place trackless frames far away, and GW sizes its scene from the
  camera spread.
- **Regression test:** `test_glomap.py::test_frames_without_3d_points_are_dropped_before_writing`.

## Step 6 — `src/augenblick/sfm/gluemap.py`

`GluemapSfM(SfMMethod)`, `name = "gluemap"`, with heavy imports function-local. It runs
`Path(sys.executable).parent / "gluemap-demo"` as a subprocess via `core.process.run`. That
isolates GLUEMAP's `sys.path` prepend, its `torch.distributed` init and its GPU memory, and gives
a full argv to pin in tests.

```python
@dataclass(frozen=True)
class GluemapConfig:
    chosen_model: Literal["vggt"] = "vggt"   # grows as src/libs/<backbone> lands
    camera_model: Literal["SIMPLE_PINHOLE", "PINHOLE"] = "SIMPLE_PINHOLE"
    intrinsics_mode: Literal["SHARED", "PER_FOLDER", "PER_CAMERA"] = "SHARED"
    num_neighbors: int = 100
    skip_doppelgangers: bool = False
    coarse_only: bool = False
    num_track_per_img: int = 1024
    max_num_tracks: Optional[int] = None
    batch_size: int = 30
    valid_pose_threshold: float = 0.05
    use_masks: bool = False
    mask_keep_frac: float = 0.5
    keep_workdir: bool = False
```

**Field rationale:**

- `camera_model`: pinhole only, because GLUEMAP sets no distortion and the splatting loaders
  accept only these.
- `intrinsics_mode`: `SHARED` merges physical cameras that share a resolution (check 6).
- `skip_doppelgangers`: off, because turntable objects are near-symmetric.
- No seed upstream, so runs are non-deterministic.

**`validate(scene)`** (CPU, before GPU work):

- `super().validate`;
- `find_spec` succeeds for `gluemap`, `pygluemap` and `vggt`, and `gluemap-demo` exists next to
  `sys.executable`, else `SceneError("GLUEMAP_UNAVAILABLE: ...")` naming stage 8c;
- every image has a GLUEMAP-visible suffix;
- `images/` has no subdirectories;
- `use_masks` requires `masks/`.

**`run(scene, output_dir)`:**

1. **Inputs:** `validate`, then `link_dir` `images/` (and `masks/`).
2. **Weights:** resolve them with the 1c calls (torch.hub for VGGT/SALAD; `hf_hub_download` at the
   pinned revisions for the tracker and, unless skipped, Doppelgangers++). Download only if
   missing; on failure raise `GLUEMAP_UNAVAILABLE`. Log the paths and revisions.
3. **Work dir:** `work = mkdtemp(prefix="gluemap_", dir=$TMPDIR)`, logged. It is node-local
   because SQLite WAL on Lustre SIGBUSes (`colmap.py`).
4. **Run** under a `StageTimer`, with `cwd=<work>` and every owned flag explicit:
   ```
   gluemap-demo
     --images_path <scene.images_dir> --write_path <work>/out --temp_path <work>/tmp
     --chosen_model vggt --camera_model SIMPLE_PINHOLE --intrinsics_mode SHARED
     --num_neighbors 100 --num_track_per_img 1024 --batch_size 30 --valid_pose_threshold 0.05
     --path_feedforward $TORCH_HOME/hub/checkpoints/model.pt
     --path_retrieval $TORCH_HOME/hub/checkpoints/dino_salad.ckpt
     --path_tracker $TORCH_HOME/hub/checkpoints/vggsfm_v2_tracker.pt
     --[no-]skip_doppelgangers --[no-]coarse_only --no-force_load --no-is_sequential
     --no-is_multi_sequence [--path_dg <HF cache>/checkpoint-dg+visym.pth] [--max_num_tracks N]
   ```
   No `--config`, so upstream's argparse defaults apply (`base.yaml` sets `force_load: true`).
   `--path_dg` is passed only when Doppelgangers++ runs; skipping it never loads the model.
5. **Copy out (`finally`):** copy `gluemap_aba/`, `coarse/`, `pairs.txt` and
   `pipeline_timing.pth` → `output_dir/gluemap/`. Copy everything on failure or with
   `keep_workdir`. Then `rmtree(work)`.
6. **Model:** `gluemap_aba/` (or `coarse/` with `coarse_only`). If missing or empty, raise
   `SceneError("GLUEMAP_FAIL: ...")` (exit 2). A non-zero GLUEMAP exit is a `BackendError`.
7. **Post-process** (pycolmap):
   - rewrite image names relative to `images_dir`, raising on zero or several matches;
   - `drop_unsupported_frames`, skipped when the model has no points (`coarse/` is pose-only);
     `GLUEMAP_FAIL` if no image stays registered;
   - `extract_colors_for_all_images(images_dir)`;
   - with `use_masks`, drop points whose in-mask observation fraction is below `mask_keep_frac`:
     - only masked images vote, and points with no votes are kept;
     - masks are read as `Image.open(p).convert("L") > 127`, paired by stem;
     - counts are logged.

   Then write binary `sparse/0/`, with no `points3D.ply`.
8. **Finish:** log `GLUEMAP_DONE <n>img <m>pts in <s>s -> <out>` and return `SfMResult`.

**Masks:** they never affect poses (masked COLMAP/GLOMAP's do), so state that confound wherever
arms are compared. `sfm hull` on a `gluemap` scene gives a mask-shaped init cloud.

**Registration:** add `gluemap` to the `sfm/__init__.py` import line.

## Step 7 — `tests/test_gluemap.py` (CPU)

Use a fake `pycolmap` (the `test_glomap.py` pattern), a mocked `process.run`, a stubbed
`find_spec`, and mocked `torch.hub`/`hf_hub_download`. Cover:

- **Argv:** the full argv for the default config (`--chosen_model vggt`) and for one with
  `skip_doppelgangers`, `coarse_only` and `max_num_tracks`.
- **`validate`** fails before `process.run` on: a missing gluemap/pygluemap/vggt, a `.tif`
  image, a subdirectory in `images/`, and `use_masks` without `masks/`.
- **Weights:** paths land under `TORCH_HOME`/`HF_HOME`; HF calls carry the pinned revisions;
  Doppelgangers++ is not fetched when skipped; a failed fetch raises `GLUEMAP_UNAVAILABLE`
  before `process.run`.
- **Work dir:** under `$TMPDIR`, removed afterwards, and the model is copied out even on a raise.
- **Model:** a missing `gluemap_aba/` raises `GLUEMAP_FAIL`; `coarse_only` reads `coarse/`.
- **Names and masks:** the name rewrite and the mask-filter voting rules.
- **CLI:** `--help` lists every field; `--chosen_model pi3` is rejected; `sfm --list` includes
  `gluemap`. Update any registry-set test.

## Step 8 — SLURM and Snakemake

**`hpg_slurm/gluemap_sfm.sbatch`** (from `dvlt_sfm.sbatch`):

- **Resources:** `--job-name=gluemap-sfm --partition=hpg-b200 --gpus=1 --array=0-75%8
  --cpus-per-task=16 --mem=96gb --time=6:00:00`. Tune from check 5.
- **GPU:** set `GPU="${GPU:-b200}"` before `source common.sh`. No weight variables are needed;
  `common.sh` already exports `TORCH_HOME`/`HF_HOME`.
- **Run:** `SFM_TAG="${SFM_TAG:-gluemap}"`, `start_timing`, `SCENE_INFO`, then
  `augenblick sfm gluemap --scene "$SCENE" --output "$OUT" "$@"`.
- **Docs and downstream:** add a row to `hpg_slurm/README.md`. Downstream recon is
  `BACKEND=gw`, the only splatting backend built in this env.

**Snakemake:** no `Snakefile` change. Add the arm
`"sfm_arms": {"gluemap": {"method": "gluemap", "args": []}}`, set
`gpu_resources.sfm_minutes.gluemap`, and use a B200 profile whose `python` is `augenblick_b200`'s
and whose jobs see the same `TORCH_HOME`/`HF_HOME`.

## Verification

### Output location

All output goes under `output/results/neurips_verify/gluemap/`. `output/results` →
`/blue/arthur.porto/srizvi63.gatech/results/`; the `milo/` and `neus2/` verifications sit beside
it with the same layout. Submit from the repo root:

```bash
export VERIFY="$PWD/output/results/neurips_verify/gluemap"
export RESULT_ROOT="$VERIFY"          # sbatch scene outputs + $VERIFY/_timing/sfm_timings.csv
export GPU=b200
mkdir -p "$VERIFY"/{_install,_trace,_checks,logs}
LOG=(--output="$VERIFY/logs/%x-%A_%a.out" --error="$VERIFY/logs/%x-%A_%a.err")
```

Pass `"${LOG[@]}" --partition=hpg-b200` to every `sbatch`. Slurm does not create `logs/`, which
is why the `mkdir` comes first.

| Path under `$VERIFY` | Contents |
|---|---|
| `_install/` | env snapshots, diffs, 3b log |
| `_trace/` | upstream clone, subset, audit logs, `manifest.txt`, `vggt_parity.txt` |
| `_checks/` | check reports (`check<N>.txt`) and check-1 runs (`smoke/<config>/`) |
| `_timing/` | `sfm_timings.csv`, from `scene_common.sh` |
| `logs/` | Slurm stdout/stderr |
| `<scene>/{gluemap,gluemap-nodg,gluemap-masks,vggt,gluemap-gw}/` | sbatch outputs, named by `SFM_TAG` |

### Scenes and baselines

- **Scenes:** `--array=14` `UF_Mammals_1199_mandible` (276 images, all masked) and `--array=11`
  `UF_Mammals_10941_skull` (271 of 276 masked).
- **Baselines** are read-only, from `output/results/neurips/<scene>/`:
  - scene 14: `colmap`, `vggt`, `dvlt`;
  - scene 11: `colmap`, `dvlt`.

### Checks

0. **The env only gained packages.**
   - `_install/` diffs are additions only, and torch, numpy, pycolmap, pybind11, Eigen and Boost
     are unchanged.
   - `import vggt` resolves to `src/libs/vggt` both inside and outside GLUEMAP.
   - `pytest tests/` passes and the `requirements.txt` dry run is empty.
   - `sbatch --array=14 hpg_slurm/vggt_sfm.sbatch` → `$VERIFY/<scene14>/vggt` matches the baseline
     `vggt`.
1. **Trimmed tree complete.** Re-run the three 2b configs from `src/libs/gluemap/`, without the
   hook, into `_checks/smoke/`. Each yields a model. On a failure, restore the missing file;
   don't patch around it.
2. **Older deps.** Those runs pass on networkx 3.1 and scikit-learn 1.6.1. The fallbacks are
   3.4.2 and 1.7.2; ask before bumping scikit-learn, which is in `constraints/numpy2.txt`.
3. **Scene contract** (`sbatch --array=14 hpg_slurm/gluemap_sfm.sbatch`):
   - every name resolves;
   - colours vary;
   - no camera sits more than 10× the median centre distance from the centroid.
4. **Poses.** The turntable rings are visible. After Sim(3) alignment to baseline `colmap`, the
   per-image error is within a few degrees.
5. **Cost.** Record stage times, peak GPU memory, and `work/` disk use against `$TMPDIR`. Use
   them to set `--time`/`--mem`.
6. **Intrinsics.** Compare the cameras in `cameras.bin` with EXIF `Model`/`SerialNumber`. Revisit
   `SHARED` only after reading what `PER_CAMERA` keys on.
7. **Masks.** Run with `SFM_TAG=gluemap-masks ... --use_masks` on scenes 14 and 11.
   - Scene 14 drops background points.
   - Scene 11 keeps and logs the points from its unmasked frames.
8. **Doppelgangers++.** `SFM_TAG=gluemap-nodg ... --skip_doppelgangers` on scene 14. Compare
   its time and check 4's error with the `gluemap` run.
9. **Recon smoke.** `SFM=gluemap BACKEND=gw sbatch --array=14 hpg_slurm/recon.sbatch` writes
   `$VERIFY/<scene14>/gluemap-gw/` with a mesh at GW's `mesh_path()`. Smoke only; don't quote it.
10. **Refusal.** `GPU=rtx6000 sbatch "${LOG[@]}" --partition=hpg-rtx6000 ...` exits 2 with
    `GLUEMAP_UNAVAILABLE` in seconds.

A `GPU_OOM`/`HOST_OOM` row is a result to record, not a run to retry.

## Risks

| Risk | Mitigation |
|---|---|
| Trim removes a lazily used path | Trace over every config, plus a static closure (2b); check 1 |
| `src/libs/vggt` drifts from GLUEMAP's VGGT | Re-run the 2b parity check on any resync of either |
| Shared-env contamination | Dry runs, then stop on any change; additions-only diffs; snapshots for rollback; check 0 |
| Undeclared runtime download | 2b audit of `$TORCH_HOME`/`$HF_HOME`; pinned dinov2 and HF revisions |
| py-3.11 behaviour or older deps | `compileall`, import sweep, checks 1–4 |
| `pygluemap` fails on Eigen 5 | 3a fallbacks; the env's Eigen never changes |
| `gluemap_aba` is an internal path | Upstream-facts table and trace redone on re-vendor; `GLUEMAP_FAIL` |
| Lustre SIGBUS | Node-local work dir |
| Masks do not affect poses | Patch 10 reweights edges only; the white-background arm made poses worse (see Outcome) |
| NC weights; GPL SALAD and SuiteSparse | Research use only; licences recorded |

## Open decisions

The recommended option is listed first.

1. **Masks:** decided. `--use_masks` masks SIFT, the pre-BA filter and the pose scores (patches
   8–10). Compositing images onto a plain background before GLUEMAP was tried (white) and
   dropped: VGGT's intrinsics and rotations got far worse.
2. **Stage 8c:** on by default (`SKIP_GLUEMAP=1` to skip), **or** opt-in via `BACKENDS`. On by
   default means the RTX env gains GLUEMAP, Ceres and METIS on its next rebuild.

## Adding a backbone later (Pi3, Pi3X, MapAnything)

1. Vendor it as `src/libs/<name>`, editable-installed.
2. Restore its `ff_inference/<name>_inference.py` from the pinned SHA.
3. Extend `chosen_model` and the weight resolution.
4. Add its deps (MapAnything: `uniception --no-deps`, since its unpinned `torchaudio` would move
   torch).
5. Re-run the 2b trace and a parity check.

`path_to_thirdparty.py` needs no change.

## Documentation on landing

- **New `MEMORY/backend-gluemap.md`**:
  - the stages and the upstream-facts table with SHAs;
  - the trim procedure and manifest, and the local patches;
  - the version table, the isolated build and the per-env build dir;
  - Eigen-5 Ceres with Eigen held;
  - `gluemap_aba` → `sparse/0`, recolouring and post-hoc masks;
  - the weight table with cache locations and pinned revisions;
  - licences, and the backbone recipe.

  Index it in CLAUDE.md.
- **[pipeline-sfm.md](../MEMORY/pipeline-sfm.md)**: an `sfm gluemap` section; also document
  `sfm glomap` and update the method count.
- **[environment-and-gpu.md](../MEMORY/environment-and-gpu.md)**: stage 8c/`SKIP_GLUEMAP`, the
  `requirements.txt` block, the isolated `pygluemap` build, no `compilers`, holding Eigen when
  installing Ceres, and `src/libs/gluemap` in the deps list.
- **[backend-vggt.md](../MEMORY/backend-vggt.md)**: `src/libs/vggt` also serves GLUEMAP. Keep
  `VGGT()` params and `pose_enc` stable, and re-run 2b parity after a resync.
- **[cluster-slurm.md](../MEMORY/cluster-slurm.md)**: a `gluemap_sfm.sbatch` row (B200 default;
  weights from `TORCH_HOME`/`HF_HOME`).
- **[augenblick-package.md](../MEMORY/augenblick-package.md)**: `drop_unsupported_frames` in
  `sfm/base.py`.
- **[repo-conventions.md](../MEMORY/repo-conventions.md)**: `src/libs/gluemap/` in the layout; this
  plan in "Landed".
- **CLAUDE.md**:
  - `gluemap` in the SfM row, the `src/libs/` list, and the `LOCAL PATCH` list ("trimmed to the
    SfM path");
  - a gotcha: "On HPG only `GPU=b200` carries GLUEMAP (`vggt` backbone); its sbatch defaults to
    B200."

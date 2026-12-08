# Plan: add BLASt3R as an SfM method

Implementation spec. Once landed, the code wins and the durable description moves to
[pipeline-sfm.md](../MEMORY/pipeline-sfm.md) and a new `MEMORY/backend-blast3r.md`.

- **Target:** HiPerGator, `GPU=b200`, installed into
  `/blue/arthur.porto/srizvi63.gatech/conda/augenblick_b200`. No new environment. B200 is chosen so
  BLASt3R and GLUEMAP compare in one env.
- **Mode:** offline reconstruction of an unordered image set (`scripts/run_offline.py`'s path)
  only.
- **Verification output:** everything goes under `output/results/neurips_verify/blast3r/`
  (see Verification).
- **Branch:** `syed/sfm-experiments`. **Checked against:** its `ea9cfa9`; upstream `naver/blast3r`
  @ `a5ab1a7` (2026-09-11), which has no submodules; the `asmk` fork `lojzezust/asmk` @ `f561c11`;
  the built `augenblick_b200` env, PyPI, the PyG wheel index and HF Hub metadata (2026-12-06).
- **Pinned revisions:** `naver/blast3r-matcher` `6fdb6db`, `naver/blast3r-depth` `a28c2f6`
  (constants in `sfm/blast3r.py`), `asmk` `f561c11`.
- **Out of scope:**
  - online/SLAM mode (`run_online.py`) and the Gradio demo and viser viewer;
  - `eval/` and the benchmark scripts;
  - the RTX env, PACE and multi-scene batching;
  - `--optim_memory` (it needs `xformers`);
  - a dense-depth init cloud, and retraining.
- **Name clash:** BLASt3R is not MASt3R/DUSt3R. GLUEMAP's Doppelgangers++ vendors MASt3R; the
  two share no code.

## Status

| Step | State |
|---|---|
| 1 Deps + weights | Done |
| 2 Vendor a minimal `src/libs/blast3r/` + patches | Done (`7a79cea`, `a0f4cc1`) |
| 3 Build + verify | Done |
| 4 `requirements.txt` + `setup_common.sh` stage 8d | Done |
| 5 Shared mask pairing → `sfm/base.py` | Done |
| 6 Adapter `sfm/blast3r.py` | Done, with deviations below |
| 7 `tests/test_blast3r.py` | Done |
| 8 sbatch + Snakemake arm | sbatch done; Snakemake arm not applied to the live run trees |
| Verification | Done 2026-12-08; checks 4 and 7 pass on scene 14 with masks, fail on scene 11, see below |

### Deviations and results (2026-12-08)

- **Model builder:** the adapter builds the COLMAP model itself (`build_reconstruction`), not with
  VGGT's `batch_np_matrix_to_pycolmap`: that writer loops in Python over frames × tracks and its
  depth-sign check fires too late. The `backend-vggt.md` note below is therefore moot.
- **Check 1:** the 0.5 % / 0.1° tolerance is unattainable: same-seed upstream runs differ by up to
  3 % focal and 22°. Adapter and upstream share identical BA inputs; passed on that basis.
- **Check 2:** `cy` is 2073.9, not 2080 (crop offset 2; 170·4160/341).
- **Check 4:** fails. `colmap` is the right baseline after all: the specimen was turned over halfway
  through scenes 11 and 14, and dvlt, GLUEMAP and BLASt3R miss it. The earlier dvlt-based numbers are void.
- **Check 7:** `track_filter` (2e, step 6) was replaced by `StoredFlows.apply_masks`, on the flows before
  keypoint selection. `--use_masks` alone still disconnects the track graph, because upstream's
  `remove_far_kpts` drops ~99 % of specimen tracks; `--keep_far_kpts` was added to the adapter.
- **Checks 4 and 7, follow-up:** the matcher input is now blanked off the masks (`--mask_fill`, white)
  and the masked scale test is tolerant. `--use_masks` runs alone on both scenes (tried with fill -1.1); with
  `--keep_far_kpts` scene 14 recovers the flip, scene 11 still fails. Open decision 3's white fill is
  therefore the default. See [backend-blast3r.md](../MEMORY/backend-blast3r.md).
- **Licence of roma:** BSD-3-Clause (`pip show`).
- **asmk pin:** in `requirements.txt` without a comment header, as GLUEMAP's block was in `965c836`.
- **pytest:** not in the env; side-installed under `$VERIFY/_install/pytest-target`.

Reports: `$VERIFY/_checks/check<N>.txt`.

## Goal

`augenblick sfm blast3r --scene <dir> --output <dir>` produces the standard scene: `images/`
(+ `masks/`) symlinked, plus one model in `sparse/0/`. That model has track-backed 3D points, and
its cameras are expressed in the **original** image frame. Every `recon` backend and the
`turntable`/`hull` refiners consume it unchanged.

## BLASt3R

"BLASt3R: Bundle Adjustment of Any Image Set with Multi-View Matching and Monocular Priors"
(Leroy, Weinzaepfel, Zust, Cabon, Revaud; ECCV 2026, arXiv 2609.05210). Its offline stages:

1. **Monocular depth:** `MonoDepth` (DINOv3-initialised ViT-L) predicts, per image, a raymap
   (from which a focal follows) and 16 log-depth channels. The depth used in BA is
   `exp(alpha·F + beta)`, with `alpha`/`beta` free per image.
2. **Retrieval:** ASMK over the matcher's features (codebook shipped in the checkpoint),
   `coreset_fps_30`, 40 candidates per query.
3. **Multi-view matching:** a causal matcher with a token memory bank, coarse patch scoring then
   dense flow inside the selected patches, aggregated into multi-view tracks.
4. **Pose init:** a maximum spanning tree over the match graph, with relative poses from
   Kabsch–Umeyama on the predicted pointmaps. No RANSAC anywhere.
5. **Bundle adjustment:** one GPU Levenberg–Marquardt with Huber loss, Schur complement and sparse
   Cholesky, over focals, poses, 3D tracks and depth coefficients. Each observation adds a
   log-depth residual weighted by `omega` (`--weight_z`, default `1e-4`). The Jacobians are a
   custom CUDA extension.

The output is a `.pth` per scene, **not** a COLMAP model.

### Upstream facts the adapter depends on

Re-check these on any re-vendor.

| Fact | Source |
|---|---|
| No console script; `scripts/run_offline.py::run` runs `load_dataset` → `load_depth_model`/`load_match_model` → per scene `torch.manual_seed(seed)` + `run_inference` → `prepare_results` → `torch.save` | `scripts/run_offline.py` |
| `run_inference` returns only the per-view dicts: the tracks and the bundle-adjusted 3D points (`new_pts3d`) are **discarded** | `inference/pipeline.py` |
| Output `.pth`: `views[<basename>] = {K, cam2w (4×4 camera-to-world), depth, conf, img}`; `--export_mode pose` keeps `K`, `cam2w`. No COLMAP writer (`eval/colmap.py` only reads benchmark GT) | `inference/results.py`, `eval/colmap.py` |
| Images: **non-recursive** `iterdir`, suffixes `.jpg .jpeg .png` (any case), sorted; other files are silently skipped | `inference/loading.py`, `image.py` |
| Preprocessing: `ImageOps.exif_transpose`, then resize the long edge to `--size` (512), then centre-crop each side to a multiple of 16; `--force_ar` optionally crops first | `image.py::resize_and_crop` |
| Mixed image sizes fail: views are `np.stack`ed | `loading.py::load_scene`, `utils/device.py` |
| Pixel centres at **+0.5** (`xy_grid(..., offset=0.5)`, flow ids `xy_grid + 0.5`), the COLMAP convention | `utils/geometry.py`, `inference/tracks.py` |
| K: principal point fixed at the crop centre `(W/2, H/2)`; BA optimises `fx` and `fy` **separately** (`N_FOC = 2`); `--mono_cam` starts from the median focal and shares one camera | `inference/rigs.py`, `inference/ba_solver.py` |
| Tracks: `(n_tracks, n_views, 2)`, NaN where unobserved, every track ≥ 2 views; `new_pts3d[i]` is track `i` | `inference/tracks.py::gather_data_from_dense_tracks`, `pipeline.py` |
| Weights: `snapshot_download(repo)` at **unpinned `main`**; `--ckpt_*` also takes a local dir. No other runtime download (no `torch.hub`) | `inference/loading.py` |
| Retrieval needs `asmk` **and** `faiss`; without them a warning is printed and a much weaker heuristic is used. `faiss-cpu` is enough: the codebook search moves to a torch GPU index | `inference/loading.py`, `retrieval/processor.py` |
| Two `CUDAExtension`s (`curope.cuda_rope`, `cujac.ba_with_rigs_cuda_kernels`); a missing build only **warns at import** and raises at first use. BA is CUDA-only | `setup.py`, `extensions/*/__init__.py`, `inference/engine.py` |
| `--optim_memory` asserts `xformers` | `models/blocks.py` |
| BA defaults live in the CLI parser (`weight_z=[1e-4]`, `n_zcfs=[1]`, `max_iters=100`, `huber_delta=0.5`, …), **not** in `bundle_adjustment`'s signature (`weight_z=0.1`) | `inference/args.py`, `inference/engine.py` |
| Not bit-reproducible: BA kernels accumulate with atomics; the stop test can fall either side on another GPU or CUDA build | `inference/args.py`, `docs/BENCHMARKS.md` |
| `requires-python >=3.11`; deps include unpinned `asmk @ git+…`, `torch-scatter`, plus `evo`, `gradio`, `viser`, `pandas`, `tabulate` (eval/demo only) | `pyproject.toml` |
| Python imports on the inference path: `torch`, `torchvision`, `numpy`, `scipy`, `cv2`, `PIL`, `tqdm`, `timm`, `roma`, `torch_scatter`, `safetensors`, `huggingface_hub`, `asmk`, `faiss`, optionally `xformers` | static closure (step 2) |

The closure parses under the Python 3.10 grammar and uses no 3.11-only stdlib names (checked with
the env's Python on the upstream clone).

### Why in-process, unlike GLUEMAP

GLUEMAP runs as a subprocess because it prepends to `sys.path` and initialises
`torch.distributed`. BLASt3R does neither, and the adapter needs objects that `run_offline.py`
never writes out (the tracks and 3D points). So the adapter imports BLASt3R and calls the same
functions as `run_offline.run`, as `sfm vggt` and `sfm dvlt` do with their libraries.

## Environment: `augenblick_b200` vs BLASt3R's needs

| Package | Env | Upstream | Action |
|---|---|---|---|
| Python | 3.10.22 | `>=3.11` | patch `requires-python` |
| torch / torchvision | 2.9.1+cu130 / 0.24.1+cu130 | any (README: cu126) | keep env |
| numpy / scipy | 2.2.6 / 1.15.3 (`constraints/numpy2.txt`) | unpinned | keep env |
| timm, safetensors, huggingface_hub, opencv-python, Pillow, tqdm, PyYAML | 1.0.31, 0.8.0, 1.28.0, 4.11.0.86, 12.3.0, 4.62.3, 6.0.4 | unpinned | keep env |
| faiss-cpu | 1.13.2 (GLUEMAP's) | `faiss-gpu` or `faiss-cpu` | keep env; never add `faiss-gpu` (same module) |
| roma | absent | unpinned | install `roma==1.8.0` (pure Python) |
| torch-scatter | absent | unpinned | install `2.1.2+pt29cu130` from `data.pyg.org/whl/torch-2.9.1+cu130.html` (a cp310 wheel exists) |
| asmk | absent | `git+…/lojzezust/asmk` (unpinned) | install `@f561c11`, `--no-build-isolation`; with no Cython it compiles the shipped `cython/hamming.c` |
| pyaml | absent | asmk dep | install `pyaml==26.7.0`, only so `pip check` stays clean (asmk imports `yaml` itself) |
| xformers, evo, gradio, viser, tabulate | absent | listed | not installed |

- **CUDA:** `common.sh` loads `cuda/13.0.2` and exports `TORCH_CUDA_ARCH_LIST=10.0` for `b200`. That
  matches torch's cu130, as `torch.utils.cpp_extension` requires; the arch list lets the build
  run without a visible GPU.
- **No conda changes:** BLASt3R has no C++ deps beyond torch's.
- **RTX env:** gains BLASt3R only on a rebuild through stage 8d. Until then `validate()` refuses
  with `BLAST3R_UNAVAILABLE`.

## Step 1 — Deps and weights

- **Where:** an `hpg-b200` node with `GPU=b200` and `common.sh` sourced. The build itself needs no
  GPU, but check 0 does.
- **Snapshot first:** save `pip freeze` and `conda list` to `$VERIFY/_install/before.{pip,conda}.txt`.
- **Dry-run every install.** Stop if any existing package would change.

**1a. Python deps** (all `--no-deps`, so torch and numpy cannot move)

```bash
pip install --no-deps roma==1.8.0 pyaml==26.7.0
pip install --no-deps torch-scatter==2.1.2 -f https://data.pyg.org/whl/torch-2.9.1+cu130.html
pip install --no-deps --no-build-isolation \
    "asmk @ git+https://github.com/lojzezust/asmk.git@f561c1101c6fa561f25e01eb9a4d89cf3ef676b7"
```

- **torch-scatter wheel:** PyG's wheel may lack sm_100 kernels; check 0 runs `scatter_max` on a B200.
  The fallback is a source build under the same `--no-build-isolation` and arch list.
- **asmk without isolation:** an isolated build would pull the latest numpy and Cython into the
  build env. Building in place uses the env's numpy 2.2.6 headers and the pre-generated C.

**1b. Weights in the existing cache**

`snapshot_download` writes to `$HF_HOME/hub/` (`HF_HOME=/blue/arthur.porto/srizvi63.gatech/cache/huggingface`,
exported by `common.sh`). Prefetch with the same call the adapter uses (step 6). Neither repo is
gated.

| Repo | Revision | Files | Size |
|---|---|---|---|
| `naver/blast3r-matcher` | `6fdb6db1db2cd874458dd009fb5f2be0505dbec5` | `config.json`, `model.safetensors`, `retrieval.json`, `retrieval.safetensors` | 2.2 GB + 0.28 GB |
| `naver/blast3r-depth` | `a28c2f67d97f3175639765246b8df2651264be20` | `config.json`, `model.safetensors` | 1.3 GB |

Never commit weights.

## Step 2 — Vendor a minimal `src/libs/blast3r/`

Keep **only what offline inference imports or builds**. Trim before the first commit, so removed
code never enters git history.

**2a. Stage.** Clone `naver/blast3r` into `$VERIFY/_trace/upstream/` and record the SHA. This clone
is not committed.

**2b. Closure and trace.** Outputs go to `$VERIFY/_trace/`.

1. **Static closure:** an AST walk from `blast3r.inference.{pipeline,loading,args,results,timing}`
   and `blast3r.extensions.{curope,cujac}`, written to `closure.txt`. On `a5ab1a7` it yields 38
   modules:
   - top level: `__init__`, `image`;
   - `inference/`, `models/`, `retrieval/` and `extensions/`: every module;
   - `utils/`: all but `atomic`.
2. **Runtime trace:** install the clone temporarily (the 3a command pointed at
   `$VERIFY/_trace/upstream`), then run `scripts/run_offline.py --mono_cam` on a 30-image subset of
   scene 14 (`pipeline/preparation/subsample_scene.py` → `$VERIFY/_trace/subset/`).
   - The run uses a `sitecustomize.py` whose `sys.addaudithook` logs every `open`/`import` under
     the clone and `$HF_HOME`.
   - Cache hits must be exactly the 1b table.
   - Every module imported from the clone must be in the closure.
3. **Reference output:** keep the trace run's `.pth` as `$VERIFY/_trace/reference.pth` for check 1.

**2c. Keep set.** The closure, plus:

- `LICENSE`, `NOTICE`, `docs/licenses/DINOv3_LICENSE.md`;
- `pyproject.toml`, `setup.py`;
- the extension sources `extensions/curope/{rope.cpp,kernels.cu}`, `extensions/cujac/sfm_jacobian_rigs.cu`.

**Expected removals:**

- `scripts/`, which includes `run_offline.py`: the adapter replaces it;
- `src/blast3r/eval/`, `src/blast3r/viz.py`, `src/blast3r/utils/atomic.py`;
- `assets/`, `docs/BENCHMARKS.md`, `README.md`, `.gitignore`.

**2d. Commit.**

- Copy the keep set into `src/libs/blast3r/` (keeping upstream's `src/` layout, no `.git*`), then
  uninstall the temporary install.
- Commit "vendor BLASt3R @ a5ab1a7, trimmed to offline inference".
- Commit the patches separately.
- Copy the manifest to `$VERIFY/_trace/manifest.txt` and into `backend-blast3r.md`.

**2e. Local patches** (`LOCAL PATCH (augenblick)`):

1. `pyproject.toml`: `requires-python = ">=3.10"`.
2. `pyproject.toml`: `dependencies = []`, pointing at `requirements.txt`. This stops `pip check`
   noise and stops a deps install from moving torch or pulling `gradio`/`viser`/`evo`.
3. `inference/pipeline.py::run_inference`: two keyword arguments, both off by default so upstream
   behaviour is unchanged:
   - `return_sparse=False`: if true, also return `(tracks, new_pts3d)` on the host. `tracks` is the
     NaN-padded `(n_tracks, n_views, 2)` array in the network frame.
   - `track_filter=None`: a callable `tracks -> tracks`, applied right after `compute_tracks`. It
     may set observations to NaN. Tracks left with fewer than 2 views are then dropped, because
     `gather_data_from_dense_tracks` asserts ≥ 2. This backs `--use_masks`.
4. Only if 2b shows it is needed: make a top-level import of removed code lazy.

Do not patch `loading.py`'s silent retrieval fallback; the adapter checks for it instead (step 6).

## Step 3 — Build and verify

**3a. Build** (non-editable)

```bash
rm -rf src/libs/blast3r/build          # objects from another arch are silently reused
pip install --no-deps --no-build-isolation src/libs/blast3r
```

- **Why non-editable:** a setuptools editable install compiles the extensions **into the source
  tree**. The RTX and B200 envs share a checkout, so one env's `.so` would replace the other's. A
  regular install puts them in each env's `site-packages`.
- **The cost:** editing `src/libs/blast3r` takes effect only after reinstalling. Check 0 diffs the
  installed package against the tree.
- **`CUDA_HOME`:** set by the `cuda/13.0.2` module that `common.sh` loads.

**3b. Verify.** Log everything to `$VERIFY/_install/verify.log`.

```bash
python -m compileall -q src/libs/blast3r/src/blast3r
python - <<'PY'                         # every kept module imports on py 3.10
import importlib, pkgutil, blast3r
bad = []
for m in pkgutil.walk_packages(blast3r.__path__, "blast3r."):
    try: importlib.import_module(m.name)
    except Exception as e: bad.append((m.name, repr(e)))
print("\n".join(map(str, bad)) or "all blast3r modules import"); assert not bad
PY
python -c "import blast3r.extensions.curope.cuda_rope, blast3r.extensions.cujac.ba_with_rigs_cuda_kernels"
python -c "import asmk.hamming, faiss, roma, torch_scatter, torch; assert torch.__version__ == '2.9.1+cu130'"
python -c "from blast3r.inference import loading; assert loading.RetrievalModel is not None"
cuobjdump --list-elf "$(python -c 'import blast3r.extensions.cujac.ba_with_rigs_cuda_kernels as m;print(m.__file__)')" | grep sm_100
pip check
```

Import the extension submodules directly. `extensions/*/__init__.py` swallow the `ImportError`, so
importing the package proves nothing.

Save the `after.{pip,conda}.txt` snapshots and their diffs against `before` to
`$VERIFY/_install/`. The diffs must contain additions only.

## Step 4 — `requirements.txt` and setup stage

**`requirements.txt`** (matched to the env's `pip freeze`):

- **BLASt3R block:** add `# BLASt3R (src/libs/blast3r @ a5ab1a7, trimmed; offline inference)`:
  - `roma==1.8.0`, `pyaml==26.7.0`;
  - `asmk @ git+https://github.com/lojzezust/asmk.git@f561c11…`.

  `torch-scatter` is **not** listed: its wheel is torch- and CUDA-specific, so it lives in the
  setup stage, like the rasterizers. `faiss-cpu`, `timm` and the rest are already pinned.
- **Acceptance:** `pip install --dry-run -r requirements.txt -c constraints/numpy2.txt` reports
  nothing to install.

**`setup_common.sh` stage 8d "BLASt3R"**, after 8c (`SKIP_BLAST3R=1` skips it):

- installs `torch-scatter` from the PyG index matching the installed torch: `torch.__version__`
  and its CUDA tag, falling back to a source build;
- installs `asmk` (if `requirements.txt` didn't), then runs the 3a build;
- treats a failure as a `WARN`, like stages 8/8b/8c;
- adds WARN-level import checks for the two extension submodules, `asmk.hamming` and
  `torch_scatter`.

**Licences** (research use only):

| Component | Licence |
|---|---|
| BLASt3R code **and** checkpoints | NAVER non-commercial; keep `LICENSE` + `NOTICE` with every copy |
| `naver/blast3r-depth` | additionally the DINOv3 Licence (`docs/licenses/DINOv3_LICENSE.md`) |
| `models/pos_embed.py` (from MAE) | CC BY-NC 4.0 |
| asmk | MIT |
| torch-scatter, faiss | MIT |
| roma | record at step 1 (PyPI metadata has no licence field) |

## Step 5 — Shared mask pairing

`gluemap.py::_load_masks` pairs masks to images by stem (`foo.png` ↔ `foo.jpg`). Move that
pairing to `sfm/base.py` as `masks_by_stem(masks_dir) -> dict[str, Path]`, and call it from
`gluemap.py` and `blast3r.py`.

- **Regression test:** the existing `test_gluemap.py` mask tests pass unchanged.

## Step 6 — `src/augenblick/sfm/blast3r.py`

`Blast3rSfM(SfMMethod)`, `name = "blast3r"`, with heavy imports function-local.

```python
@dataclass(frozen=True)
class Blast3rConfig:
    size: int = 512                    # long edge fed to the networks; multiple of 16
    mono_cam: bool = True              # -> --mono_cam / --no-mono_cam
    retrieval_mode: str = "coreset_fps_30"
    num_retrieved_images: int = 40
    kpt_spacing: int = 8
    max_reproj_error: float = 2.0      # network-frame pixels
    use_masks: bool = False
    seed: int = 0
    save_scene: bool = False
```

**Field rationale:**

- **The BA settings are not re-declared.** The adapter takes `max_iters`, `pnorm`, `weight_z`,
  `n_zcfs`, `optim_K`, `optim_P`, `huber_delta` and `min_loss_delta` from upstream's
  `base_parser("").parse_args([...])`, so they stay the published values. A test pins that dict,
  so an upstream change is noticed.
- **`mono_cam` on:** each scene is one camera, as the README recommends for single-camera input.
  Check 6 confirms it.
- **`max_reproj_error` in network pixels:** this keeps it independent of the original resolution.
  At 512 px on 6240×4160 images, one network pixel is about 12 original pixels.
- **`size`:** larger values are supported, because RoPE is rescaled by `auto_resize`. Check 6b
  measures the trade-off.
- **No `camera_model` field:** the output is always `PINHOLE`. BA fits `fx ≠ fy` and the per-axis
  remap below makes them differ further, so `SIMPLE_PINHOLE` would throw that away.

**`validate(scene)`** (CPU, before GPU work, no `torch` import):

- `super().validate`;
- `find_spec` succeeds for `blast3r`, `asmk`, `faiss`, `roma` and `torch_scatter`, and both
  extension `.so` files exist under `blast3r`'s package dir. Otherwise raise
  `SceneError("BLAST3R_UNAVAILABLE: ...")` naming stage 8d;
- every file in `images/` has a BLASt3R-visible suffix, so none is silently skipped;
- all images share one size, and none has an EXIF orientation other than 1. BLASt3R
  `exif_transpose`s, but COLMAP and the splatting loaders do not, so frames would disagree. This
  reads headers only;
- `size` is a positive multiple of 16, and `num_retrieved_images`, `kpt_spacing` and
  `max_reproj_error` are positive;
- `use_masks` requires `masks/` and at least 2 images with a mask.

**`run(scene, output_dir)`:**

1. **Inputs:** `validate`, then `link_dir` `images/` (and `masks/`). With `use_masks`, BLASt3R
   reads a node-local dir of symlinks (`mkdtemp(dir=$TMPDIR)`, removed in a `finally`) to the
   images that have a mask; see **Masks** below.
2. **Weights:** `snapshot_download(repo, revision=<sha>)` for both repos. Download only if missing;
   on failure raise `BLAST3R_UNAVAILABLE`. Log the paths and revisions.
3. **Load**, as `run_offline.run` does:
   - `opts = vars(base_parser("").parse_args([... config flags ...]))`;
   - `load_dataset(<images_dir, or the masked-subset dir>, size=size, name=scene)`;
   - `load_depth_model(depth_dir)` and `load_match_model(match_dir)`.
   - Call the matcher loader once up front. If its retriever is `None`, raise
     `BLAST3R_UNAVAILABLE`; upstream would continue with weak retrieval.
4. **Run** under a `StageTimer`:
   - `torch.manual_seed(seed)`, `timer.reset()`, then
     `run_inference(views, depther, matcher, **ba_opts, return_sparse=True, track_filter=...)`;
   - log `timer.summary()` (`depth_pred`, `flow_pred`, `ba_init`, `ba`);
   - let CUDA OOM propagate as-is so the job records `GPU_OOM`.
5. **Model in the network frame** with VGGT's `batch_np_matrix_to_pycolmap`:
   - extrinsics `inv(cam2w)[:3]`, intrinsics `K`, `tracks` transposed to `(N, P, 2)`, and validity
     masks from `isfinite`;
   - `camera_type="PINHOLE"`, `shared_camera=mono_cam`, `max_reproj_error=max_reproj_error`;
   - `max_points3D_val=inf`, because BLASt3R's scale is arbitrary and the default 3000 is a
     coordinate cut;
   - a `None` result raises `SceneError("BLAST3R_FAIL: ...")` (exit 2).
6. **Remap to the original frame:**
   - Get the crop offsets from upstream's own transform:
     `resize_and_crop(Image.new("RGB", (W, H)), size, return_transform=True)`, once per image size.
   - Use per-axis scales `sx = round(W·s)/W`, `sy = round(H·s)/H`. PIL resizes per axis; upstream's
     single `scaling` is off by up to 0.5 px in the short axis.
   - Map `x_orig = (x_net + off_x) / sx`, and the same for y.
   - Add **no** +0.5: unlike DVLT, BLASt3R already uses pixel-centre coordinates.
   - Apply the map to `K` (`fx/sx, fy/sy, (cx+off_x)/sx, (cy+off_y)/sy`), to camera width/height
     and to every `points2D`. Rename images to `Path(instance).name`.
7. **Post-process** (pycolmap):
   - `drop_unsupported_frames`; raise `BLAST3R_FAIL` if no image stays registered;
   - `extract_colors_for_all_images(images_dir)`;
   - write binary `sparse/0/`, with no `points3D.ply`.
8. **`save_scene`:** also write upstream's `prepare_results(..., export_mode="full")` plus timing
   to `output_dir/blast3r/scene.pth`. That lets `scripts/visualize.py` from an upstream checkout
   open the run.
9. **Finish:** free GPU memory, log `BLAST3R_DONE <n>img <m>pts in <s>s -> <out>` and return
   `SfMResult`.

BLASt3R writes nothing during a run, so the Lustre/SQLite concern from `colmap.py` and GLUEMAP
does not arise. The only temp dir is the symlink dir that `use_masks` creates.

**Masks (`use_masks`):**

- **Images without a mask are discarded.** They never reach BLASt3R, so they are not in the model,
  as COLMAP's feature extractor skips them. The output `images/` still links the full folder.
  - Images pair to masks by stem (step 5).
  - The discarded count and names are logged as a warning, as GLUEMAP's `--mask_images` does.
  - BLASt3R loads images by `iterdir` of one directory, hence the symlink dir. Each link keeps
    the image's basename, so `Path(instance).name` still resolves under `images/`.
- **Observations outside the mask are dropped.** `track_filter` maps each observation to the
  original frame (step 6's map). It sets the observation to NaN if it falls outside that image's
  mask. Every input image has a mask, so the filter has no mask-less case.
  - Masks are read as `Image.open(p).convert("L") > 127`, scaled when their resolution differs.
  - Per-image counts of dropped observations are logged.

Pose init and BA see only object tracks, so **masks do affect poses** here, as with masked COLMAP
and unlike default GLUEMAP. State that wherever the two are compared. The dense depth maps passed
to BA stay unmasked; check 7 shows whether that matters.

**Registration:** add `blast3r` to the `sfm/__init__.py` import line.

## Step 7 — `tests/test_blast3r.py` (CPU)

Use a fake `pycolmap` (the `test_glomap.py` pattern), stubbed `find_spec` and `snapshot_download`,
and a stubbed `run_inference` that returns a synthetic ring of cameras with exact tracks. Cover:

- **`validate`** fails before any load on:
  - a missing `blast3r`/`asmk`/`faiss`/`roma`/`torch_scatter` or extension `.so`;
  - a `.tif` image;
  - mixed image sizes;
  - EXIF orientation 6;
  - `size=500`;
  - `use_masks` without `masks/`, or with fewer than 2 images that have a mask.
- **Weights:** `snapshot_download` gets the pinned revisions; a failed fetch raises
  `BLAST3R_UNAVAILABLE`; a `None` retriever raises `BLAST3R_UNAVAILABLE`.
- **Options:** the BA dict from `base_parser` equals the pinned upstream defaults, and config
  fields reach `run_inference`.
- **Frame remap:** on a 6240×4160 synthetic ring at `size=512`, points project onto the
  original-frame `points2D` within 1e-6 px.
  - Taking the offsets from upstream's `resize_and_crop` needs `blast3r.image`. Skip with a reason
    if `blast3r` is not importable.
- **Masks:**
  - a mask-less image is absent from BLASt3R's input dir and from the model, and is logged;
  - the symlink dir is removed even when the run raises;
  - observations outside a mask become NaN, and tracks under 2 views are removed.
- **Model:** a `None` writer result raises `BLAST3R_FAIL`; names resolve under `images/`; the
  cameras are `PINHOLE` at the original size; one camera with `mono_cam`.
- **CLI:** `--help` lists every field, `--no-mono_cam` exists, and `sfm --list` includes
  `blast3r`. Update any registry-set test.

## Step 8 — SLURM and Snakemake

**`hpg_slurm/blast3r_sfm.sbatch`** (from `gluemap_sfm.sbatch`):

- **Resources:** `--job-name=blast3r-sfm --partition=hpg-b200 --gpus=1 --array=0-75%8
  --cpus-per-task=8 --mem=64gb --time=2:00:00`. Tune from check 5.
- **GPU:** set `GPU="${GPU:-b200}"` before `source common.sh`. `HF_HOME` already comes from
  `common.sh`.
- **Run:** `SFM_TAG="${SFM_TAG:-blast3r}"`, `start_timing`, `SCENE_INFO`, then
  `augenblick sfm blast3r --scene "$SCENE" --output "$OUT" "$@"`.
- **Docs and downstream:** add a row to `hpg_slurm/README.md` and add `blast3r_sfm` to its
  `SFM_TAG` sentence. Downstream recon is `BACKEND=gw`.

**Snakemake:** no `Snakefile` change. Add the arm
`"sfm_arms": {"blast3r": {"method": "blast3r", "args": []}}` and set
`gpu_resources.sfm_minutes.blast3r`, using the same B200 profile as GLUEMAP.

## Verification

### Output location

All output goes under `output/results/neurips_verify/blast3r/`, beside `gluemap/`, `milo/` and
`neus2/`, with the same layout. Submit from the repo root:

```bash
export VERIFY="$PWD/output/results/neurips_verify/blast3r"
export RESULT_ROOT="$VERIFY"          # sbatch scene outputs + $VERIFY/_timing/sfm_timings.csv
export GPU=b200
mkdir -p "$VERIFY"/{_install,_trace,_checks,logs}
LOG=(--output="$VERIFY/logs/%x-%A_%a.out" --error="$VERIFY/logs/%x-%A_%a.err")
```

Pass `"${LOG[@]}" --partition=hpg-b200` to every `sbatch`.

| Path under `$VERIFY` | Contents |
|---|---|
| `_install/` | env snapshots, diffs, 3b log |
| `_trace/` | upstream clone, subset, `closure.txt`, audit log, `reference.pth`, `manifest.txt` |
| `_checks/` | check reports (`check<N>.txt`), reprojection overlays |
| `_timing/` | `sfm_timings.csv`, from `scene_common.sh` |
| `logs/` | Slurm stdout/stderr |
| `<scene>/{blast3r,blast3r-masks,blast3r-1024,blast3r-gw}/` | sbatch outputs, named by `SFM_TAG` |

### Scenes and baselines

- **Scenes:** `--array=14` `UF_Mammals_1199_mandible` (276 images, 276 masks) and `--array=11`
  `UF_Mammals_10941_skull` (271 images, 271 masks; this differs from the GLUEMAP plan's count). All
  are `.jpg`, 6240×4160, EXIF orientation 1, as checked on 2026-12-06.
- **Baselines** are read-only:
  - scene 14: `colmap`, `vggt`, `dvlt` from `output/results/neurips/<scene>/`, plus `gluemap` and
    `gluemap-masks` from `neurips_verify/gluemap/<scene>/`;
  - scene 11: `colmap`, `dvlt`.

### Checks

0. **The env only gained packages.**
   - `_install/` diffs are additions only, and torch, numpy, pycolmap, faiss-cpu and timm are
     unchanged.
   - `torch_scatter.scatter_max` runs on a CUDA tensor on the B200.
   - The installed `blast3r` matches `src/libs/blast3r/src/blast3r`
     (`diff -r --exclude='*.so' --exclude=__pycache__`).
   - `pytest tests/` passes and the `requirements.txt` dry run is empty.
1. **Trim and patches change nothing.** Run the adapter on the 2b subset with `save_scene`. Its
   `K`/`cam2w` match `_trace/reference.pth`:
   - focal within 0.5 %;
   - rotation within 0.1° after Sim(3).

   The tolerance allows for the BA atomics. On a failure, restore the missing file; don't patch
   around it.
2. **Scene contract** (`sbatch --array=14 hpg_slurm/blast3r_sfm.sbatch`):
   - every name resolves;
   - colours vary;
   - one `PINHOLE` camera at 6240×4160 with `cx ≈ 3120`, `cy ≈ 2080`;
   - no camera sits more than 10× the median centre distance from the centroid.
3. **Frame remap.** Reproject `points3D` into the original images:
   - the median error is at most `max_reproj_error / s`, about 24 px;
   - overlays on 4 images land on the object, written to `_checks/overlay_*.png`.

   This catches half-pixel, crop and axis-swap errors.
4. **Poses.** The turntable rings are visible. After Sim(3) alignment to baseline `colmap`, the
   per-image error is within a few degrees. Report it beside `gluemap`'s from the same alignment.
5. **Cost.** Record the `timer` stages, peak GPU memory and host RSS. Use them to set
   `--time`/`--mem`.
6. **Intrinsics and resolution.**
   - (a) Compare `cameras.bin` with EXIF `Model`/`SerialNumber` to confirm one camera per scene.
   - (b) `SFM_TAG=blast3r-1024 ... --size 1024` on scene 14: compare time, memory and check 4's
     error with the 512 run.
7. **Masks.** `SFM_TAG=blast3r-masks ... --use_masks` on scenes 14 and 11:
   - background points drop, and the dropped-observation counts are logged;
   - poses move relative to the unmasked run. Report check 4's error for both.
   - Both scenes are fully masked, so neither exercises the discard path. Run once more on a copy
     of the 2b subset with 3 masks removed: those 3 images are logged and absent from
     `images.bin`, and every other image registers.
8. **Repeatability.** Two scene-14 runs with the same seed: report the pose spread after Sim(3).
   It is not expected to be bitwise.
9. **Recon smoke.** `SFM=blast3r BACKEND=gw sbatch --array=14 hpg_slurm/recon.sbatch` writes
   `$VERIFY/<scene14>/blast3r-gw/` with a mesh at GW's `mesh_path()`. Smoke only; don't quote it.
10. **Refusal.** `GPU=rtx6000 sbatch "${LOG[@]}" --partition=hpg-rtx6000 ...` exits 2 with
    `BLAST3R_UNAVAILABLE` in seconds.

A `GPU_OOM`/`HOST_OOM` row is a result to record, not a run to retry.

## Risks

| Risk | Mitigation |
|---|---|
| Trim removes a lazily used path | Static closure plus runtime audit (2b); check 1 |
| Retrieval silently degrades without asmk/faiss | `validate` `find_spec`s; the adapter refuses a `None` retriever; 3b asserts `RetrievalModel` |
| Extension missing or built for the wrong arch | Import the submodules, not the packages (3b); `cuobjdump` for `sm_100`; clean `build/` first |
| PyG torch-scatter wheel lacks sm_100 | Check 0 runs it on a B200; source-build fallback |
| Shared-env contamination | `--no-deps` everywhere; dry runs; additions-only diffs; snapshots; check 0 |
| Installed copy drifts from the tree (non-editable) | Check 0 `diff -r`; stage 8d always reinstalls |
| Wrong frame mapping (crop offset, per-axis scale, half pixel, EXIF) | Offsets from upstream's own transform; EXIF ≠ 1 refused; test at 1e-6 px; check 3 overlays |
| BA scale makes the writer's coordinate cut wrong | `max_points3D_val=inf`; reprojection filter instead |
| Upstream BA defaults change | Defaults read from `base_parser`, pinned by a test |
| Non-deterministic poses | Seeded; check 8 measures the spread |
| Masks affect poses here, not in default GLUEMAP | Documented confound |
| Redistribution of NC code in this repo | `LICENSE` + `NOTICE` kept in-tree; research use only |

## Open decisions

The recommended option is listed first.

1. **Init cloud:** BA tracks with observations (as specified), **or** also offer dense depth points
   like `sfm dvlt` (`--conf_perc_thresh`/`--max_points`). Tracks give real 2D–3D observations,
   which `hull` and the mask filter use.
2. **Stage 8d:** on by default (`SKIP_BLAST3R=1` to skip), **or** opt-in via `BACKENDS`. On by
   default means the RTX env gains BLASt3R on its next rebuild. It needs no conda changes, so this
   is cheaper than GLUEMAP.
3. **Masks:** pre-BA track filtering (as specified), **or** additionally GLUEMAP's `--mask_images`
   white-fill arm. That arm is out-of-distribution input for the matcher.

## Documentation on landing

- **New `MEMORY/backend-blast3r.md`**:
  - the stages and the upstream-facts table with SHAs;
  - the trim manifest and the local patches;
  - the non-editable build and why;
  - the network → original frame map;
  - weights with revisions and cache location;
  - licences.

  Index it in CLAUDE.md.
- **[pipeline-sfm.md](../MEMORY/pipeline-sfm.md)**: an `sfm blast3r` section, and update the method
  count.
- **[environment-and-gpu.md](../MEMORY/environment-and-gpu.md)**:
  - stage 8d/`SKIP_BLAST3R`;
  - the `requirements.txt` block;
  - torch-scatter from the PyG index;
  - asmk without isolation;
  - `src/libs/blast3r` in the deps list.
- **[backend-vggt.md](../MEMORY/backend-vggt.md)**: `batch_np_matrix_to_pycolmap` also serves
  BLASt3R; keep its signature stable.
- **[cluster-slurm.md](../MEMORY/cluster-slurm.md)**: a `blast3r_sfm.sbatch` row (B200 default;
  weights from `HF_HOME`).
- **[augenblick-package.md](../MEMORY/augenblick-package.md)**: `masks_by_stem` in `sfm/base.py`.
- **[repo-conventions.md](../MEMORY/repo-conventions.md)**: `src/libs/blast3r/` in the layout; this
  plan in "Landed".
- **CLAUDE.md**:
  - `blast3r` in the SfM row, the `src/libs/` list, and the `LOCAL PATCH` list ("trimmed to offline
    inference");
  - a gotcha: "`src/libs/blast3r` is installed **non-editable** (its CUDA extensions would otherwise
    build into the shared tree); reinstall after editing it."

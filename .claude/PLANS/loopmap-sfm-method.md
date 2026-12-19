# Plan: add LoopMap as an SfM method

Implementation spec. Once landed, the code wins and the durable description moves to
[pipeline-sfm.md](../MEMORY/pipeline-sfm.md) and a new `MEMORY/backend-loopmap.md`.

- **Target:** HiPerGator, `GPU=b200`, so LoopMap compares with GLUEMAP and BLASt3R on one card. No new
  environment.
- **Verification env:** `/blue/arthur.porto/srizvi63.gatech/conda_sfm_cu130/augenblick_b200` ("the
  verification env"; see Environment). The production envs, `conda/augenblick_b200` and
  `conda/augenblick_rtx_pro_6000`, are not touched until verification passes (step 8).
- **SLURM account:** `arthur.porto` for every compute job.
- **Mode:** one offline pass over an unordered image set, single GPU.
- **Verification output:** everything goes under `output/results/neurips_verify/loopmap/`.
- **Branch:** `syed/sfm-experiments`. **Checked against:** its `847eccd` plus the uncommitted
  `sfm/blast3r.py` edits; upstream `facebookresearch/loopmap` @ `7b8a2a7` (2026-12-18, no
  submodules); the built envs; HF Hub metadata; arXiv 2612.10865 (2026-12-18).
- **Pinned weights:** `facebook/loopmap` @ `62fda9617533dc0da792a8ac0062b5fb86dfd051` (constant in
  `sfm/loopmap.py`).
- **Out of scope:**
  - keyframe SLAM (`slam.py`), the Gradio demo, video input;
  - multi-GPU sequence parallelism, and the MLX, ROCm and XPU backends;
  - bundle adjustment after LoopMap (see Open decisions);
  - PACE, retraining.

## Status

| Step | State |
|---|---|
| 1 Weights | Done; SHA-256 matches |
| 2 Vendor a trimmed `src/libs/loopmap/` + patches | Done (`84a757c`, `53d6994`) |
| 3 Install + verify | Done; one added package |
| 4 `setup_common.sh` stage 4 | Done (`d584970`) |
| 5 Adapter `sfm/loopmap.py` | Done (`b587737`); matches upstream's CLI to 2e-7 |
| 6 `tests/test_loopmap.py` | Done (`b587737`) |
| 7 sbatch + Snakemake arm | sbatch done; no arm added, because neither candidate gives a usable mesh on scene 14 |
| Verification | Done on scenes 11 and 14; results in [backend-loopmap.md](../MEMORY/backend-loopmap.md). Check 3's 0.01 px limit was exceeded on some runs (max 0.013 px), attributed to float32 output. Check 4: flip recovered on scene 14 only, with `--mask_input` |
| 8 Production envs | Done; scene 14 matches the verification run to 0.00° (B200) and 0.03° (RTX), median |

**Checked while planning, on CPU only** (before the steps above ran)**:**

- Upstream's closure imports in the verification env and in `conda/augenblick_b200` (both Python
  3.10.22, torch 2.9.1+cu130). The only failing module is `utils/glb_http.py` (needs `starlette`),
  which is trimmed.
- Seven upstream test files pass in the RTX env (64 passed, 1 skipped, CUDA tests deselected).
- A trimmed copy passes six of them. The one failure launches the removed `demo/demo.py`.
- **Nothing has run on a GPU, and the real weights have not been downloaded.**

## Goal

`augenblick sfm loopmap --scene <dir> --output <dir>` produces the standard scene: `images/`
(+ `masks/`) symlinked, plus one model in `sparse/0/` with cameras in the **original** image frame.
Every `recon` backend and the `turntable`/`hull` refiners consume it unchanged.

It is a feed-forward method like `sfm dvlt`: each 3D point has **one** observation. It is not a
track-backed model like BLASt3R's.

## LoopMap

"Structure-from-Motion by Looping a Feedforward Transformer" (Pan et al., Meta / CMU, arXiv
2612.10865). It loops VGGT-Ω, reusing its weights:

1. **Encode** every image once with a DINOv3 ViT-L into patch tokens.
2. **Loop** *fuse → aggregate*: fuse the previous latent state with the image encodings, then run the
   24-block frame/global attention trunk.
3. **Stop** when the latent state settles: camera-token plus patch-token RMSE change below 0.2,
   at most 32 passes.
4. **Decode** one 9-D camera encoding per view (translation, quaternion, two FoVs) and a depth map.

1.15 B parameters, FP32 checkpoint of 4.58 GB. No tracks, no confidence, no BA.

It is the closest relative of `sfm dvlt`, which also loops a feed-forward model, and that adapter
([dvlt.py](../../src/augenblick/sfm/dvlt.py)) is the template here.

### Upstream facts the adapter depends on

Re-check these on any re-vendor.

| Fact | Source |
|---|---|
| API: `load_image_sequence(paths, long_side=512, resize_policy="strict")`, `LoopMapper.from_checkpoint(path, device, accelerate, memory_efficient, model_config)`, `.loop(images, max_steps, adaptive_stopping)` | `inference.py` |
| `LoopResult.primary` is the stop pass; `stop_step`, `stopped` and `signals` describe the loop | `inference.py` |
| `Reconstruction`: `camera_to_world (V,4,4)` **camera-to-world**, OpenCV axes, view 0 = identity; `intrinsics (V,3,3)`; z-`depth (V,H,W)`; world `points (V,H,W,3)`. Scale arbitrary | `inference.py`, `docs/api.md` |
| Resize, **no crop**: long side to `long_side`, each side rounded to a multiple of 16. 6240×4160 → 512×336, so the two axes scale differently (0.08205, 0.08077) | `inference_size_hw` |
| Every image is resized to the **first** image's grid; aspect ratios more than 1 % off raise | `load_image_sequence` |
| EXIF orientation is applied; per-image `ImageTransform.source_to_inference` records the resize | `inference.py` |
| Pixel centres at **integers**; COLMAP's are at +0.5 | `utils/camera.py`, `utils/colmap.py` |
| `fx` and `fy` predicted separately per view; principal point fixed at `(W/2, H/2)` in the integer convention. FoV is `relu + 0.01` rad, so there is no focal cap like DVLT's | `utils/camera.py`, `heads/camera_head.py` |
| Nonfinite or nonpositive depth, or an invalid camera, raises `ValueError` | `decode_cameras_and_points`, `encoding_to_camera` |
| **No confidence map**: the head's confidence weights are untrained and dropped at load | `models/loopmap.py::from_checkpoint` |
| **The defaults approximate the model.** `accelerate="auto"` switches to sampled global attention above 53,248 tokens, and `memory_efficient="auto"` stores trunk weights as INT8. A 276-image scene at 512×336 is 276 × 689 = 190,164 tokens | `accelerated/config.py`, `docs/api.md` |
| With `accelerate="off"` and FP32 weights, the chunked schedule is bitwise identical to the plain model on CUDA | `docs/benchmarks.md` |
| Triton compiles at run time, only for acceleration or INT8 weights; if its probe fails, `auto` falls back to a PyTorch backend **silently** | `accelerated/config.py`, `weight_quantization.py` |
| The COLMAP exporter writes inference-resolution PNGs named `frame_000001.png`, so it is unusable here | `utils/colmap.py` |
| Trained on 2–128 views, 100K–255K pixels, height/width 0.5–2; evaluated to 2,048 views | paper, App. B, Tab. 1 |
| Imports on the inference path: `torch`, `numpy`, `PIL`, `safetensors`, `huggingface_hub`; optionally `triton`, `flash_attn`. `einops`, `scipy` and `cv2` are declared but unused there | static closure (step 2) |

### Why in-process

LoopMap changes neither `sys.path` nor `torch.distributed` on one GPU, so the adapter imports it,
as `sfm vggt`, `dvlt` and `blast3r` do.

## Environment

**Verification env: `conda_sfm_cu130/augenblick_b200`.** Compared with `conda/augenblick_b200` on
2026-12-18 (`pip list`, `conda-meta`, torch's arch list):

| | `conda_sfm_cu130` (chosen) | `conda_sfm` |
|---|---|---|
| torch / torchvision | 2.9.1+cu130 / 0.24.1+cu130, **identical** | 2.9.1+cu129 / 0.24.1+cu129 |
| CUDA wheels | identical (13.0) | 12.9 |
| Matches the `cuda/13.0.2` module `common.sh` loads | yes | no |
| `vggt`, `dvlt` source | identical files | not compared |

- **Version differences** from `conda/augenblick_b200`: only `grpcio`, `humanfriendly`, `idna`,
  `narwhals` and `wcwidth`, each by a minor release, plus a few low-level conda libraries. LoopMap
  imports none of them directly.
- **Missing there:** GLUEMAP and BLASt3R with their deps, and the SuGaR, 2DGS, PGSR, MILo and GeoSVR
  rasterisers. LoopMap needs none of them. GW's extensions are present, so check 10 runs.
- **Not in use by the live benchmark.** Its running jobs use `conda/augenblick_b200`; `conda_sfm_cu130`
  belongs to `run_full.sh`, which ran the first five arms. Don't rerun that script during
  verification.
- **No pytest**, as in `conda/augenblick_b200`; see step 6.

| Package | All three envs | Upstream | Action |
|---|---|---|---|
| Python | 3.10 | `>=3.10` | none |
| torch | 2.9.1+cu130 | `>=2.4` | keep |
| numpy / safetensors / huggingface_hub / Pillow | 2.2.6 / 0.8.0 / 1.28.0 / 12.3.0 | unpinned | keep |
| triton | 3.5.1 (from torch) | optional | keep |
| setuptools | 84.0.0 | `>=77` | keep |
| opencv-python-headless | both B200 envs | listed, unused by the closure | not installed |

- **The only new package is `loopmap` itself.** No `requirements.txt` change.
- **Nothing is compiled**, unlike BLASt3R. An editable install is therefore safe in the checkout
  the envs share, and edits take effect without a reinstall.

## Step 1 — Weights

The repo is **gated with manual approval**. Both the metadata call and `auth_check` were run on
2026-12-18: the token in `$HF_HOME` already has access.

```bash
source <(grep '^export HF_HOME' hpg_slurm/common.sh)
hf download facebook/loopmap config.json model.safetensors \
    --revision 62fda9617533dc0da792a8ac0062b5fb86dfd051
```

- No `--local-dir`: it writes outside the cache layout.
- Check the SHA-256 of `model.safetensors`:
  `7ac34169981e2846142595f1a4080a22134b68b6a9e8f41e391d103ed3621e57`.
- Read `config.json` (254 bytes, unreadable without access, not yet inspected) and record it in
  `backend-loopmap.md`. Its keys become `LoopMap` constructor arguments.
- Never commit the weights or copy them outside `$HF_HOME`.

## Step 2 — Vendor a minimal `src/libs/loopmap/`

Trim before the first commit, so removed code never enters git history.

**2a. Stage.** Clone into `$VERIFY/_trace/upstream/`, check out `7b8a2a7`, record the SHA. Not
committed.

**2b. Keep set** (35 files, ~11.9k lines, found by an AST walk from `loopmap.inference` and tested):

- `loopmap/{__init__,_version,inference}.py`;
- `loopmap/models/`, all of it. The acceleration code stays because `models/loopmap.py` imports it
  at top level and `--accelerate` uses it;
- `loopmap/utils/{__init__,camera,edges}.py`. `edges.py` is outside the closure, but backs
  `--filter_edges`; it needs only numpy;
- `LICENSE`, `pyproject.toml`.

**Removed:** `mlx/`, `cli/`, `slam.py`, `sequence_parallel.py`, `_sp_worker.py`,
`utils/{colmap,export,glb_http,sky,visualization}.py`, `utils/{viewer.html,demo.css}`, `demo/`,
`scripts/`, `docs/`, `assets/`, `tests/`, `.github/`, `README.md`, `AGENTS.md`, `MANIFEST.in` and the
lint configs.

**2c. Local patches** (each marked `LOCAL PATCH (augenblick)`):

1. `loopmap/__init__.py`: drop the `ParallelLoopMapper` import and `__all__` entry.
2. `pyproject.toml`: `dependencies = []`, pointing at `requirements.txt`; no `readme`, `scripts`,
   optional extras or package data.

The lazy `device="mlx"` branches in `inference.py` stay. They raise a clear `ImportError`, and the
adapter never takes them.

**2d. Commit.** "vendor LoopMap @ 7b8a2a7, trimmed to offline inference", then the patches
separately. Copy the manifest to `$VERIFY/_trace/manifest.txt`.

## Step 3 — Install and verify

In the **verification env** only. Snapshot `pip freeze` to `$VERIFY/_install/before.txt`, then:

```bash
conda activate /blue/arthur.porto/srizvi63.gatech/conda_sfm_cu130/augenblick_b200
pip install --dry-run --no-deps --no-build-isolation -e src/libs/loopmap   # only "loopmap-1.0.0"
pip install --no-deps --no-build-isolation -e src/libs/loopmap
python - <<'PY'                          # every kept module imports on py 3.10
import importlib, pkgutil, loopmap
for m in pkgutil.walk_packages(loopmap.__path__, "loopmap."):
    importlib.import_module(m.name)
print("all loopmap modules import from", loopmap.__file__)
PY
pip check
```

- Run from the main checkout, where the env's `augenblick` already points. Its `vggt` comes from
  `worktrees/porto-photogrammetry-b200-cu130`, whose files match the main checkout's.
- The freeze diff must be exactly one added `loopmap` line.

## Step 4 — `setup_common.sh`

Add to stage 4/9, beside SAM 3 and DVLT (also pure Python), and extend its banner:

```bash
$PIP install -e src/libs/loopmap --no-deps --no-build-isolation
```

Add `"loopmap": "loopmap (LoopMap SfM)"` to the import checks. No new stage or `SKIP_` knob.

**Licences** (research use only):

| Component | Licence |
|---|---|
| LoopMap code **and** weights | FAIR Noncommercial Research License |

- It also covers **outputs**: meshes built on LoopMap poses are noncommercial too.
- Redistributing the code requires passing on the licence, so `LICENSE` stays in-tree.
- Publications must acknowledge LoopMap.

## Step 5 — `src/augenblick/sfm/loopmap.py`

`LoopMapSfM(SfMMethod)`, `name = "loopmap"`, with heavy imports function-local.

```python
@dataclass(frozen=True)
class LoopMapConfig:
    long_side: int = 512               # multiple of 16
    max_steps: int = 32
    stop_cutoff: float = 0.2           # 0 runs exactly max_steps passes
    accelerate: Literal["off", "auto", "balanced", "sparse", "low_vram"] = "off"
    quantize_weights: bool = False     # INT8 trunk weights
    use_masks: bool = False
    mask_input: bool = False           # needs use_masks
    mask_fill: float = 1.0             # 0 black .. 1 white
    filter_edges: bool = True
    max_points: int = 100_000
    seed: int = 42
```

**Field rationale:**

- **Exact model by default** (`accelerate="off"`, FP32 weights). Upstream's defaults trade accuracy
  for memory and speed we don't need: scaling its H200 table to 190k tokens gives about 10 s per pass
  and 17–21 GiB. This also avoids Triton's run-time compilation. Check 6 measures `auto`.
- **`max_steps` and `stop_cutoff`** are upstream's values, pinned by a test.
- **`filter_edges`** replaces the confidence percentile that VGGT and DVLT use: it drops pixels on
  both a depth and a normal edge, where silhouettes smear into space. Upstream's demo enables it by
  default.
- **No `camera_model` or `shared_camera`.** Each view gets its own `PINHOLE` camera. Averaging the
  intrinsics would break the agreement between cameras and points.
- **`max_points` and `seed`** match `sfm dvlt`. The seed only affects point sampling.

**`validate(scene)`** (CPU, no `torch` import):

- `super().validate`;
- `find_spec("loopmap")` succeeds, else `SceneError("LOOPMAP_UNAVAILABLE: ...")` naming stage 4;
- every entry in `images/` is `.jpg`, `.jpeg` or `.png`, so none is silently skipped;
- aspect ratios are within 1 % of the first sorted image's. Mixed sizes are fine: the
  6240×4160 + 2400×1600 scenes (`33203_*`, `7956_mandible`) qualify;
- no EXIF orientation other than 1. LoopMap rotates such images; COLMAP and the splatting loaders
  don't;
- `long_side` is a positive multiple of 16; warn above 608, beyond the trained pixel count;
- `max_steps >= 1`, `stop_cutoff >= 0`, `max_points >= 1`, `mask_fill` in [0, 1];
- `mask_input` needs `use_masks`; `use_masks` needs `masks/` and at least 2 images with a mask.

**`run(scene, output_dir)`:**

1. **Inputs:** `validate`, `link_dir` for `images/` (and `masks/`), then the sorted image list. With
   `use_masks`, images without a mask are left out and logged.
2. **Weights:** `resolve_pretrained_checkpoint("facebook/loopmap", revision=<sha>)`, upstream's own
   resolver. Any failure raises `LOOPMAP_UNAVAILABLE`, and the message says the repo is gated.
3. **Load images:** `load_image_sequence(paths, long_side=long_side)`. With `mask_input`, set pixels
   off the mask to `mask_fill`.
4. **Run** under a `StageTimer`:
   - `LoopMapper.from_checkpoint(weights, device="cuda", accelerate=..., memory_efficient={"quantize_weights": ...}, model_config=config)`;
   - `.loop(images, adaptive_stopping=AdaptiveStoppingConfig(cutoff=stop_cutoff, max_steps=max_steps)).primary.to_numpy()`;
   - log `stop_step`, `stopped`, `signals` and the **resolved** schedule
     (`mapper.accelerated_inference`), so a silent fallback is visible. Warn if the rule never fired;
   - a `ValueError` from decoding becomes `SceneError("LOOPMAP_FAIL: ...")` (exit 2);
   - let CUDA OOM propagate, so the job records `GPU_OOM`.
5. **Select points:** finite, inside the mask (`use_masks`), not an edge
   (`non_edge_masks(points, camera_to_world)`), then `randomly_limit_trues(..., max_points)`. No
   point left raises `LOOPMAP_FAIL`.
6. **Remap to the original frame**, per image:
   - `K_colmap = S · inv(source_to_inference) · K`, with `S` the +0.5 shift;
   - `x = (u + 0.5) / sx`, `y = (v + 0.5) / sy` for integer pixel `(u, v)`.
7. **Write:** invert to world-to-camera; `batch_np_matrix_to_pycolmap_wo_track(...,
   camera_type="PINHOLE")` from `src/libs/vggt` with the original-frame `K` and points; then set each
   camera's width and height and each image's name. Write `sparse/0/` and, like DVLT, `points.ply`.
8. **Finish:** free GPU memory, log `LOOPMAP_DONE <n>img <m>pts K=<k> in <s>s -> <out>`, return
   `SfMResult`.

**Frame map, already checked:** random cameras and depth through upstream's decoder, remapped as in
step 6 at 6240×4160 and 2400×1600, put each point back on its own pixel within 0.003 original px
(float32 rounding). At 6240×4160 the principal point is **(3126.1, 2086.2), not (3120, 2080)**:
upstream's `(W/2, H/2)` sits half a network pixel off centre. Keep it; recentring would shift every
point.

**Masks.** LoopMap has no mask input, so there are two separate levers:

| Flags | Network sees | Effect |
|---|---|---|
| (none) | full images | points mostly on the backdrop |
| `--use_masks` | full images | object points only; poses change only if mask-less images are discarded |
| `--use_masks --mask_input` | object on a flat fill | **poses change too** |

- Pair masks with `masks_by_stem`. Resize each to the network grid with a `BOX` filter after
  thresholding at 127, as `blast3r.network_mask` does.
- **Why `--mask_input`:** the backdrop is static while the specimen turns, and in scenes 11 and 14 the
  specimen was also turned over mid-scan. Blanking let BLASt3R recover that flip on scene 14.
- It is out-of-distribution input, so it is off by default until check 4 supports it.
- Mask-less images are discarded, as in `colmap`, `gluemap` and `blast3r`. Keeping them, as DVLT does,
  let one unmasked image supply 67 % of the points.

**Registration:** add `loopmap` to the `sfm/__init__.py` import line.

## Step 6 — `tests/test_loopmap.py` (CPU)

Stub `_infer` with a synthetic ring of cameras, depth and points. Skip with a reason where upstream
code is needed and `loopmap` is not importable. The verification env has no pytest, so install it
beside the env, as for BLASt3R: `pip install --target "$VERIFY/_install/pytest-target" pytest`, then run
with that directory on `PYTHONPATH`. Cover:

- **`validate`** fails before any load on: missing `loopmap`; a `.tif`; a 3:2 + 4:3 mix; EXIF
  orientation 6; `long_side=500`; `mask_input` without `use_masks`; `use_masks` without `masks/` or
  with under 2 masks. The 6240×4160 + 2400×1600 mix passes.
- **Weights:** the pinned revision is requested; a gated or network error raises
  `LOOPMAP_UNAVAILABLE`.
- **Options:** config fields reach `from_checkpoint` and `.loop`; `max_steps` and `stop_cutoff`
  equal upstream's `AdaptiveStoppingConfig()`.
- **Frame remap:** with synthetic float64 cameras and depth at 6240×4160 and 2400×1600, every point
  reprojects onto its `points2D` within 1e-6 px.
- **Poses** are world-to-camera: camera centres equal the input `camera_to_world` translations.
- **Masks:** off-mask points are gone; a mask-less image is absent and logged; `mask_input` changes
  only off-mask pixels.
- **Model:** one `PINHOLE` camera per image at its original size; names resolve under `images/`; an
  empty point set raises `LOOPMAP_FAIL`.
- **CLI:** `--help` lists every field, `--no-filter_edges` exists, `sfm --list` includes `loopmap`.

## Step 7 — SLURM and Snakemake

**`hpg_slurm/loopmap_sfm.sbatch`** (from `blast3r_sfm.sbatch`):

- `--job-name=loopmap-sfm --account=arthur.porto --partition=hpg-b200 --gpus=1 --array=0-75%8
  --cpus-per-task=8 --mem=64gb --time=2:00:00`. Tune from check 5. The account's group limit (64 CPUs,
  8 GPUs, 500 GB, shared with other users) allows at most 7 such tasks at once; the rest queue.
- `GPU="${GPU:-b200}"` before `source common.sh`. Once step 8 is done, `GPU=rtx6000 sbatch
  --partition=hpg-rtx6000` also works.
- No env path in the script: `common.sh` already honours `CONDA_ENV`, which verification sets.
- `export TRITON_CACHE_DIR="${TMPDIR:-/tmp}/triton"`, so accelerated array tasks don't share a cache
  in `$HOME`.
- `SFM_TAG="${SFM_TAG:-loopmap}"`, `SCENE_INFO`, `start_timing`, then
  `augenblick sfm loopmap --scene "$SCENE" --output "$OUT" "$@"`.
- Update `hpg_slurm/README.md`: the Submit block, the Files table and the `SFM_TAG` sentence.

**Snakemake:** no `Snakefile` change. Choose the arm from check 4, then add it to `ARMS` in
`tools/make_sfm_geometry_tree.py`, for example
`"loopmap_masks": {"method": "loopmap", "args": ["--use_masks", "--mask_input"]}`, plus
`gpu_resources.sfm_minutes`.

The live tree's `repo` is a worktree pinned at `f34e797`, without this adapter. Don't move that
worktree while its jobs run.

## Verification

### Output location

```bash
export VERIFY="$PWD/output/results/neurips_verify/loopmap"
export RESULT_ROOT="$VERIFY"
export GPU=b200
export CONDA_ENV=/blue/arthur.porto/srizvi63.gatech/conda_sfm_cu130/augenblick_b200
mkdir -p "$VERIFY"/{_install,_trace,_checks,logs}
LOG=(--output="$VERIFY/logs/%x-%A_%a.out" --error="$VERIFY/logs/%x-%A_%a.err")
```

Submit every job, `srun` included, from the repo root with
`--account=arthur.porto --partition=hpg-b200 "${LOG[@]}"`. The live benchmark runs under
`arthur.porto-phenomics`, so the two don't compete for quota. Layout as for BLASt3R:
`_install/`, `_trace/`, `_checks/check<N>.txt`, `_timing/`, `logs/`, `<scene>/<SFM_TAG>/`.

`sbatch` passes `CONDA_ENV` on to the job. Check that each log's banner names `conda_sfm_cu130`: without
the export, the job runs in `conda/augenblick_b200` and stops with `LOOPMAP_UNAVAILABLE`. `unset
CONDA_ENV` afterwards, or later jobs from that shell use this env too.

### Scenes and baselines

- **Scenes:** `--array=14` `UF_Mammals_1199_mandible` (276 images) and `--array=11`
  `UF_Mammals_10941_skull` (271 images), all masked, 6240×4160.
- **`colmap` is the pose reference**, in `output/results/neurips/<scene>/`. The specimen was turned
  over mid-scan in both scenes; only `colmap` recovers that on both, so never score against dvlt or
  GLUEMAP. Report `dvlt`, `gluemap` and `blast3r` beside LoopMap.
- **Scripts:** reuse `eval_scene.py`, `pairwise.py`, `flip_check.py`, `ring_check.py` and `cam_check.py`
  from `neurips_verify/blast3r/_checks/`.

### Checks

Run 0 and 1 first. After them, 2–9 are independent apart from sharing scene outputs, so submit those
jobs together.

0. **The env only gained `loopmap`.** One-line freeze diff, and `pip check` still reports no broken
   requirements. `pytest tests/` fails only where it did before the install.
1. **The trim and adapter change nothing.** On BLASt3R's 30-image subset
   (`neurips_verify/blast3r/_trace/subset`), run upstream's clone through `PYTHONPATH` with
   `python -m loopmap.cli.infer --accelerate off --memory-efficient on --no-quantize-weights`, on the
   same node as the adapter.
   - Same `stop_step`; centres and rotations agree within 1e-4 (relative, radians).
   - `K`, mapped to the original frame, agrees within 1e-4 relative.
2. **Scene contract** (scene 14): 276 images registered; names resolve; colours vary; one 6240×4160
   `PINHOLE` camera per image; no camera beyond 10× the median centre distance.
3. **Frame remap.** Every point reprojects onto its `points2D` within 0.01 px. Overlays on 4 images
   land on the object. Project each view's masked points into **other** views too: self-reprojection
   can't reveal a wrong pose.
4. **Poses**, both scenes, `loopmap` and `loopmap-maskin` (`--use_masks --mask_input`):
   - `flip_check.py` vs `colmap`: within a ring, across rings, and **across the flip**;
   - `cam_check.py`: every camera sees at least 80 % of the object's core. It does not detect a missed
     flip;
   - if the flip is recovered, repeat with `--mask_fill 0` and `0.5`. The fill mattered for BLASt3R.
5. **Cost.** Stage times, passes, peak GPU memory and host RSS, with nothing else on the GPU. Use
   them to set `--time`/`--mem`.
6. **Approximations.** Scene 14 with `--accelerate auto --quantize_weights`: pose change, time and
   memory against the exact run. Confirm from the log that the Triton backend was used.
7. **Focal and stopping.** Compare `fx`, `fy` with `colmap`'s 25.3–25.7k px on scene 14 and report
   their spread across views. Report `stop_step` and the signals. If the rule never fires, also run
   `--max_steps 8 --stop_cutoff 0`.
8. **Discard path.** On a copy of the subset with 3 masks removed, `--use_masks` logs and omits those 3
   images and registers the other 27.
9. **Repeatability.** The same scene-14 command twice. The two should match closely: the exact path
   samples nothing.
10. **Recon smoke.** `SFM=<best tag> BACKEND=gw sbatch --array=14 hpg_slurm/recon.sbatch` writes a mesh.
    Smoke only; don't quote it. Run it only if check 4's camera check passes.

Record a `GPU_OOM`/`HOST_OOM` row as a result, and don't resubmit failed jobs without asking.

## Step 8 — Production envs

Only after the checks pass:

1. Repeat step 3 in `conda/augenblick_b200`, between the live benchmark's jobs, and in
   `conda/augenblick_rtx_pro_6000`. Snapshot each as `before.<env>.txt`.
2. With `CONDA_ENV` unset, run scene 14 once in each. The B200 run must match check 9's spread; report
   the RTX run's pose difference and cost.

## Risks

| Risk | Mitigation |
|---|---|
| Poses follow the static backdrop, or miss the flip, as DVLT and GLUEMAP did | `--mask_input`; check 4 against `colmap` |
| 276 views exceed the 128 seen in training | The paper reports stable accuracy to 2,048 views; check 4 |
| Very narrow FoV (~20° from EXIF) biases focals, as for DVLT | Check 7; no focal cap in the decoder |
| Wrong frame mapping (half pixel, per-axis scale) | Upstream's own transform; 1e-6 px test; check 3 |
| Approximate inference compared as if it were LoopMap | Exact by default; resolved schedule logged; check 6 |
| Weight access revoked, or the repo changes | Revision and SHA-256 pinned; cached on `/blue` |
| One-observation points | Same as DVLT: `turntable` uses its `sift` mode, not `tracks` |
| Upstream is weeks old and moving fast | Vendored at a pinned SHA; facts table re-checked on resync |
| Shared-env contamination during a live benchmark | Verified in `conda_sfm_cu130`; production envs only in step 8, with `--no-deps`, a dry run and a one-line freeze diff |
| A check silently runs in the wrong env | `CONDA_ENV` exported; the log banner is checked |

## Open decisions

The recommended option is listed first.

1. **Inference schedule:** exact by default (as specified), **or** upstream's `auto`. `auto` is faster,
   and upstream reports it within 0.1 AUC@5° of exact, but the result then depends on Triton and on
   sampling.
2. **Production envs:** both (as specified), **or** B200 only. Nothing is compiled, so the RTX env costs
   one install command.
3. **Bundle adjustment:** none (as specified), **or** a later `--use_ba`. The paper's fixed-focal COLMAP
   BA lowers LoopMap's average over 23 datasets (AUC@5° 78.3 → 75.1), but on DTU, the object-scale
   set closest to ours, it reaches the best LoopMap AUC@1° (67.2, against 63.5 without BA). Worth a
   separate plan if check 4 shows poses that are close but not tight. BA cannot recover a missed flip.

## Documentation on landing

- **New `MEMORY/backend-loopmap.md`**, indexed in CLAUDE.md: the facts table with SHAs, keep set and
  patches, frame map, weights and gating, mask results, cost, licence.
- **[pipeline-sfm.md](../MEMORY/pipeline-sfm.md)**: an `sfm loopmap` section; method counts.
- **[environment-and-gpu.md](../MEMORY/environment-and-gpu.md)**: stage 4/9 and the deps list.
- **[cluster-slurm.md](../MEMORY/cluster-slurm.md)**: a `loopmap_sfm.sbatch` row.
- **[augenblick-package.md](../MEMORY/augenblick-package.md)**: the method list.
- **[repo-conventions.md](../MEMORY/repo-conventions.md)**: `src/libs/loopmap/`; this plan in "Landed".
- **CLAUDE.md**: the SfM row, the `src/libs/` and `LOCAL PATCH` lists, "eight SfM entry points" → nine,
  and the `--mask_input` advice if check 4 supports it.

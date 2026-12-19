# Environment, Install, and GPU Notes

## Install (canonical)

There is **no `environment.yml`** (removed; older docs referencing it are stale). Create the
env yourself, then run the per-GPU installer:

```bash
conda create --name augenblick python=3.10
conda activate augenblick
git submodule update --init --recursive
bash scripts/auto_setup.sh          # detects GPU via nvidia-smi, dispatches to a wrapper
```

Every wrapper but one builds the **same toolchain** — `cuda/12.9.1` + torch 2.9.1 (cu129) +
numpy 2 — and differs only in `GPU_ARCH`. One CUDA generation is deliberate: `onnxruntime-gpu`
links CUDA 12 sonames, so a cu130 torch leaves its GPU provider unloadable (see below). `nvcc`
12.9 compiles sm_80 through sm_120, so no arch needs a different module. **`setup_b200.sh` is
the outlier**: `cuda/13.0.2` + cu130 torch. The cu129 torchvision 0.24.1 wheel ships kernels only
up to sm_90, so `deform_conv2d` (LightGlue's ALIKED, i.e. `sfm vggt --use_ba`) fails with "no
kernel image" on a B200; the cu130 wheel carries sm_100. The price is the onnxruntime CUDA
provider (below): rembg runs on CPU on B200.

**The prebuilt HPG envs are cu130**, so neither matches the cu129 alignment (checked 2026-12-05):

| Env | torch | numpy | `common.sh` module | Notes |
|---|---|---|---|---|
| `augenblick_rtx_pro_6000` | 2.9.1+cu130 | 2.2.6 | `cuda/13.0.2` | carries every backend incl. GeoSVR, DVLT, MILo |
| `augenblick_b200` | 2.9.1+cu130 | 2.2.6 | `cuda/13.0.2` | rebuilt 2026-12-05 from its setup script; every default backend, no NeuS2 |

`augenblick_b200` was built from the worktree `/blue/arthur.porto/srizvi63.gatech/worktrees/porto-photogrammetry-b200-default`:
its editable vggt, dvlt, pytorch3d, sam3 and `tetranerf` point there, so that worktree must stay.
A build from the main checkout would rebuild `tetra_triangulation` in place under the RTX env's
editable `tetranerf`; build each env from its own worktree.

`hpg_slurm/common.sh` loads the module each env was *built* with, not the wrapper's. Rebuilding
either with `setup_env.sbatch` (`RECREATE=1`) moves it to the wrapper's toolchain; update
`common.sh`'s `CUDA_MODULE` in the same change.

| Script | GPU | sm |
|--------|-----|----|
| `auto_setup.sh` | detect + dispatch | — |
| `setup_l40s.sh` | L40S / L40 / RTX 6000 Ada | 8.9 |
| `setup_a100.sh` | A100 | 8.0 |
| `setup_a40.sh` | A40 (48 GB) | 8.6 |
| `setup_h100.sh` | H100 / H200 | 9.0 |
| `setup_b200.sh` | B200 (original target) | 10.0 |
| `setup_rtx_pro_6000.sh` | RTX Pro 6000 Blackwell | 12.0 |

Wrappers export only `GPU_LABEL / GPU_ARCH / CUDA_MODULE / TORCH_SPEC / TORCH_INDEX_URL /
NUMPY_GENERATION`, then `exec` into `scripts/setup_common.sh`, which does the work (9 stages +
import verification): torch → `requirements.txt` → VGGT + LightGlue → SAM 3 + DVLT + LoopMap → pytorch3d
→ nvdiffrast → backend CUDA extensions → `tetra_triangulation` → the `augenblick` package itself
(so the separate `pip install -e .` in the quick start is a no-op after a full setup). The
import check covers the SuGaR/2DGS/PGSR/MILo rasterizers and `tetranerf` but **not** GW's,
`svraster_cuda`, SAM 3 or DVLT — a broken build of those surfaces at run time. `auto_setup.sh` exits 2 with a copy-this-wrapper hint on an unknown
compute capability.

### `setup_common.sh` knobs

- `BACKENDS` (default `"sugar 2dgs pgsr gw geosvr milo"`) — subset of CUDA extensions to build
  (`geosvr` builds `src/libs/geosvr/cuda`, i.e. `svraster_cuda`; `milo` builds its RaDe-GS and
  GOF rasterisers, plus SuGaR's `simple-knn` and GW's `_ms`/`fused-ssim` when `sugar`/`gw` are
  not also selected, so `BACKENDS=milo` alone is complete). `gw` likewise builds SuGaR's
  `simple-knn`, which GW imports, unless `sugar` is selected. `neus2` is **opt-in**, not in the
  default: it builds NeuS2's `pyngp` (below).
- `SKIP_TETRA=1` — skip the fragile CGAL `tetra_triangulation` build. That disables GW pivot
  extraction **and MILo**, whose Delaunay step uses it (`recon milo` refuses to start without it).
- **Module-name collision:** MILo's RaDe-GS rasteriser installs upstream as
  `diff_gaussian_rasterization`, SuGaR's vanilla 3DGS module name, and would silently replace it.
  The vendored copy is renamed `diff_gaussian_rasterization_radegs`; keep it renamed on any
  resync, and check any new backend's extension names against the env before building.
- `PYTORCH3D_WHEEL=<url>` — install a prebuilt pytorch3d instead of the source build.
- `SKIP_GLUEMAP=1` — skip stage 8c, which installs conda Ceres 2.2.0 `cpugpl` + METIS with the
  env's Eigen and Boost held, and builds `pygluemap` against an off-path pybind11 3.0.2. A
  failure is a WARN. Only `augenblick_b200` carries it today ([backend-gluemap.md](backend-gluemap.md)).
- `SKIP_BLAST3R=1` — skip stage 8d: `torch-scatter` from the PyG wheel index for the installed
  torch (source build as fallback), then a **non-editable** `pip install --no-deps
  --no-build-isolation src/libs/blast3r` after `rm -rf src/libs/blast3r/build`. Non-editable
  because an editable build writes the CUDA `.so` files into the shared source tree, where the
  other env's build would replace them; edits under `src/libs/blast3r` therefore need a
  reinstall. A failure is a WARN ([backend-blast3r.md](backend-blast3r.md)).

### NeuS2: `pyngp` is a CMake build, per env

`BACKENDS=neus2` (arm 8b of `setup_common.sh`, non-fatal like tetra) configures `src/libs/neus2`
into `$CONDA_PREFIX/var/augenblick/neus2-build` with `TCNN_CUDA_ARCHITECTURES=${GPU_ARCH/./}`,
builds only the `pyngp` target (`Release`) and copies `pyngp*.so` into site-packages. Out of tree because the
checkout is shared by every env and the build is arch-specific. `pyngp` links no torch, so the
torch/CUDA drift that constrains the other extensions does not touch it. On the rtx6000 env
(`cuda/13.0.2`, gcc 12.2, `cmake/3.30.5`) a cold build takes ~3 min on 16 CPUs.

- **pybind11 must be ≥ 2.12** for numpy 2: upstream bundled 2.7, which reads numpy 1's
  `PyArray_Descr` layout and can return wrong strides silently. The vendored copy is 2.13.6.
- **`PYBIND11_FINDPYTHON ON`** is patched in; without it pybind11 2.13 linked
  `/usr/lib64/libpython3.9.so` although CMake had found the env's 3.10.
- **A failed build only warns** (`WARN: NeuS2 pyngp build failed`), so setup still exits 0. It
  surfaces later as `validate()` rejecting `recon neus2` ("needs the pyngp module"). Check
  `python -c 'import pyngp'` after any setup run with `BACKENDS=neus2`.
- Since 2026-12-04 `pyngp` is in production `augenblick_rtx_pro_6000`, built in place by arm 8b
  (`Release`, from the trimmed tree; job 54233990). The earlier test clone
  `augenblick_rtx_pro_6000_neus2` no longer exists. `augenblick_b200` has no `pyngp`.

### Cloning an env for a risky install

`conda create -p <new> --clone <env> --offline` copies pip-installed packages too and rewrote
every shebang and text prefix on the 7.7 GB rtx6000 env (2026-11-26). Checks that matter:
`head -1 <new>/bin/augenblick`; a grep for the **old prefix not followed by the new suffix**
(`augenblick_rtx_pro_6000(?!_neus2)`) — a plain grep matches the new prefix, which contains the
old one; and ELF RUNPATHs (none named either env). Editable installs still point at the same
checkout: re-run `pip install -e . --no-deps --no-build-isolation` from a git worktree to give the
clone its own `augenblick`, and point jobs at it with `CONDA_ENV=<new>` (cluster-slurm.md).

### GeoSVR dependencies: keep `transformers` aligned with the hub pin

`yacs`, `natsort`, `pytorch-msssim`, `imageio-ffmpeg` and `transformers==5.17.0` are `requirements.txt` entries for GeoSVR (`lpips` was already pinned). `imageio-ffmpeg` is never imported by name: imageio loads it to write `train.py`'s `.mp4` test-report video, and without it falls back to a TIFF writer that crashes on `fps` *after* training finishes. **`transformers` must stay compatible with `huggingface_hub==1.28.0`**, which SAM3 and DVLT load weights through. An unpinned `transformers` resolves 5.19.0 and silently upgrades the hub to 2.2.0. 4.x is no fallback either: 4.49 needs `huggingface_hub < 1.0`.

### Masking dependencies live in `requirements.txt`

`rembg==2.0.68` + `onnxruntime-gpu==1.23.2` + `opencv-python-headless==4.11.0.86` are ordinary
`requirements.txt` entries, so **every** env carries them. Two pins are load-bearing and must
not be "tidied" back to their obvious names:

- **`onnxruntime-gpu`, not `onnxruntime`.** Different distributions unpacking into the same
  `onnxruntime/` dir. Listing both installs both with no pip error, last one wins — which is
  how the GPU provider silently disappears.
- **`opencv-python-headless`, not `opencv-python`.** Same story for `cv2/`. Keep 4.11.0.86
  pinned: `rembg`'s unpinned floor otherwise pulls 5.0.0.93, the 5.x major this repo avoids.
- **`onnxruntime-gpu` 1.23.2 links CUDA 12 and the cu130 toolchain does not satisfy it** — the
  state of both HPG envs (the provider `.so` NEEDs `libcufft.so.11` and `libcublas.so.12`; the
  env ships `libcufft.so.12`, checked 2026-12-05). It
  needs `libcufft.so.11` and `libcudnn.so.9`; `cuda/13.0.1` (and the `nvidia-*` wheels torch
  drags in) ship `.so.12`, so the CUDA provider fails to `dlopen` and ORT silently runs on CPU.
  This is why the wrappers pin **cu129, not cu130**: torch 2.9.1+cu129 bundles
  `nvidia-cudnn-cu12` 9.10.2.21 and `nvidia-cufft-cu12` 11.4.1.4, which *are* the `.so.9` and
  `.so.11` ORT links. Same CUDA generation for torch and ORT means no extra wheels, no
  `LD_LIBRARY_PATH` hook and no second CUDA module — keep them aligned when bumping either.
- **Do not "just bump" `onnxruntime-gpu`: 1.23.2 is the last release with a cp310 wheel.**
  Every release from 1.24.1 onward ships cp311–cp314 only (`requires_python >=3.11`), so on this
  repo's Python 3.10 pip silently resolves no further than 1.23.2. Those newer releases are also
  **CUDA 13** (`nvidia-cuda-runtime~=13.0`, `nvidia-cudnn-cu13~=9.0`), so the cu129 pin above is
  a consequence of the Python floor, not a preference — upstream has moved on. **If this repo
  ever moves to Python 3.11+, the alignment flips**: bump ORT past 1.24 and move every wrapper
  back to `cuda/13.x` + a cu130 torch index. Verified against PyPI wheel tags and
  `requires_dist` on 2026-09-13.
- **`get_available_providers()` is not proof.** It lists providers compiled into the wheel even
  when the .so cannot load, reporting `CUDAExecutionProvider` on a broken install while rembg
  runs 4x slower with no error. Check the *session* instead:
  `python -c "from rembg import new_session; print(new_session('isnet-general-use').inner_session.get_providers())"`
  — on a **GPU node**, since a login node fails with `CUDA failure 35 / GPU=-1` regardless.
  Worth a pre-flight guard in any masking job. `masking/rembg.py` logs this check at session
  creation (a warning, not a hard failure).
- `rembg` being an ordinary `requirements.txt` entry means every env has the masking stage —
  there is no special-purpose masking env to build or keep in sync.

### Gotchas encoded in `setup_common.sh`

- **numpy generation follows the torch wheel** — see [numpy generations](#numpy-generations)
  below. `setup_common.sh` exports `PIP_CONSTRAINT` for the whole install so no transitive dep
  can drift numpy.
- **Stale `build/` dirs**: each rasterizer build does `rm -rf <pkg>/build <pkg>/*.egg-info`
  first — objects left from another arch are silently reused, ignoring `TORCH_CUDA_ARCH_LIST`.
- **No concurrent setups against one checkout** — they race on those `build/` dirs. Use a
  separate checkout per parallel build.
- `TORCH_CUDA_ARCH_LIST` is set to the wrapper's `GPU_ARCH`; import checks only validate the
  arch of the node the script ran on.
- nvdiffrast and tetra_triangulation failures are `WARN`-only (non-fatal).

### numpy generations

PyTorch wheels compile against a specific numpy C-ABI, and `scipy` / `scikit-learn` /
`scikit-image` (plus `imageio`, via scikit-image's floor) must match it. Those versions live in
`constraints/`, **not** `requirements.txt`; each wrapper picks one via `NUMPY_GENERATION`, which
`setup_common.sh` resolves to `constraints/numpy<N>.txt`:

| File | numpy | scipy | sklearn | skimage | imageio | Wrappers | torch |
|------|-------|-------|---------|---------|---------|----------|-------|
| `numpy2.txt` | 2.2.6 | 1.15.3 | 1.6.1 | 0.25.2 | 2.37.0 | **all six** | 2.9.1 (cu129) |
| `numpy1.txt` | 1.26.4 | 1.10.1 | 1.3.0 | 0.20.0 | 2.16.2 | *none* | 2.3.1 (cu121) |

`numpy1.txt` has **no consumers** — every wrapper is `NUMPY_GENERATION=2` since h100 moved off
torch 2.3.1. Kept for pinning an older torch back; delete only once that is ruled out.

A mismatch surfaces two ways, both at import, never at resolve time (the pins are lower bounds,
so pip accepts either):

- numpy 2 + numpy-1-built scipy/skimage → `ValueError: numpy.dtype size changed` or
  `AttributeError: _ARRAY_API not found`
- numpy-2-built torch + numpy 1 → `TypeError: expected np.ndarray (got numpy.ndarray)` from
  `torch.from_numpy`

`torch` is immovable: it cannot be rebuilt, so numpy follows it and the scipy family follows
numpy. The verification block checks the numpy major against `NUMPY_GENERATION` and exercises
`torch.from_numpy`, which plain imports miss. When adding a wrapper, set `NUMPY_GENERATION` to
match its torch wheel.

### Dependencies declared inside `src/libs/`

The editable installs carry their own dependency lists, which the constraint file must override:

- `src/libs/vggt/requirements.txt` (via `pyproject.toml` `dynamic = ["dependencies"]`) —
  upstream hard-pinned `numpy==1.26.4` here, which made the numpy-2 wrappers abort at stage 3
  with `ResolutionImpossible`. It is now unpinned locally; **keep it unpinned when syncing from
  upstream VGGT.** Upstream also listed plain `onnxruntime`, which was **removed locally** —
  stage 3/9 installs VGGT *after* stage 2/9's `requirements.txt`, so that entry silently
  reinstalled the CPU onnxruntime over `onnxruntime-gpu` and cost `CUDAExecutionProvider` (both
  share one `onnxruntime/` directory, so uninstalling the CPU package alone breaks the import
  entirely). Nothing under `src/libs/vggt/` imports it, and the top-level `requirements.txt`
  pin still serves `visual_util.py`'s skyseg path. **Keep it out when syncing from upstream.**
- `src/libs/light_glue/requirements.txt` — `kornia>=0.6.11`, `opencv-python`, unpinned `torch`.
- `src/libs/sam3` — stage 4/9, `--no-deps`: its upstream list would pull torch/numpy and break
  the pins. Its three real deps (`timm`, `ftfy`, `regex`) install explicitly, also `--no-deps`,
  and are mirrored in `requirements.txt`.
- `src/libs/dvlt` — stage 4/9, `--no-deps` for the same reason; every dep it lists is already a
  `requirements.txt` entry (backend-dvlt.md).
- `src/libs/loopmap` — stage 4/9, `dependencies = []` (local patch); everything it imports is already
  a `requirements.txt` entry. Nothing is compiled, so the editable install is safe in every env.
- `src/libs/pytorch3d` — `install_requires=["iopath"]`.
- `src/libs/gluemap` — `dependencies = []` (local patch); its Python deps are a
  `requirements.txt` block, and its C++ deps (Ceres, METIS) come from conda in stage 8c.
- `src/libs/blast3r` — `dependencies = []` (local patch). `roma`, `pyaml` and `asmk` (pinned git
  SHA; builds its shipped `hamming.c` without Cython) are `requirements.txt` lines; `torch-scatter`
  comes from stage 8d, because its wheel is per torch/CUDA build.
- `tetra_triangulation` — `trimesh>=3.20.2`.
- The CUDA extensions (ten rasterizers plus `svraster_cuda`) declare **no** Python deps; they are unaffected by numpy pins
  (though they must be rebuilt against the installed torch).

`torch`/`torchvision` look unpinned in the vggt and lightglue lists, but stage 1 installs the
arch-specific `+cuXXX` wheel first, which satisfies those lower bounds and so is not replaced.

**OpenCV: `requirements.txt` and the vendored libs ask for `opencv-python-headless`; the two
submodules still ask for plain `opencv-python`.** `constraints/` therefore pins **both** at
4.11.0.86. That is not redundancy:

- All three OpenCV distributions install the same `cv2/` namespace and silently overwrite each
  other — only the version cap makes the outcome predictable whichever lands last.
- `light_glue` declares `opencv-python` **unpinned**, so uncapped it resolves to 5.0.0.93. A
  real cp310 5.x wheel does exist (`cp37-abi3`), so "no wheel" is not the reason to avoid it —
  the vendored backends are simply unaudited against a major bump. `gaussian_wrapping` pins
  4.11.0.86 itself.
- Both are **submodules**, so their requirements cannot be changed from this repo — the cap in
  `constraints/` is the only lever. Drop either pin and a backend install drags in 5.x.

No code here uses contrib-only APIs (`SIFT_create` moved into the base build in 4.4), and
headless is safe: the only `imshow`/`waitKey` calls are commented out or sit in
`src/libs/pytorch3d/docs/examples/`, which nothing imports.

### Manual setup

The manual pip sequence the scripts wrap is in [README.md](../../README.md) ("Manual setup").
VGGT installs editable from `src/libs/vggt` (the root holding `pyproject.toml`; the importable
package is the inner `vggt/`). An editable install made from the old `src/` must be redone.

## Submodules

`.gitmodules` lists exactly three: `src/libs/light_glue`, `src/libs/pytorch3d`,
`src/libs/gaussian_wrapping/submodules/Depth-Anything-V2`, and those are the only gitlinks in the
index (`git ls-files --stage | awk '$1=="160000"'`); edits inside them do not commit with this
repo. **`src/libs/sugar` is not a submodule** (older docs claimed it was); it is vendored
in-tree, as are `src/libs/2dgs`, `src/libs/pgsr`, `src/libs/gaussian_wrapping`, `src/libs/vggt`,
and the trimmed, locally patched `src/libs/sam3`, `src/libs/dvlt`, `src/libs/geosvr`,
`src/libs/milo`, `src/libs/gluemap`, `src/libs/blast3r` and `src/libs/loopmap`.

## GPU notes

- Mixed precision: bfloat16 on Ampere+ (SM >= 8.0), float16 otherwise.
- Blackwell (B200, SM >= 10.0): `torch.compile(mode="max-autotune")` applied automatically.
- VGGT wants >= 80 GB VRAM for large scenes; COLMAP and the reconstruction backends run on
  32–40 GB (validated on an A100 PCIe 40 GB).
- Crash dumps (`core.colmap-*.ufhpc.*`) in the repo root are HPC artifacts — safe to delete.

### A faulty GPU imitates a broken install

An ECC-faulted card makes ORT's CUDA init fail **silently, with no dlopen error**, so rembg
falls back to CPU exactly as a CUDA-generation mismatch would — but the env is fine and
rebuilding fixes nothing. Observed on PACE node `atl1-1-03-004-21-0`: one bad card among good
ones, 311,614 `uncorrectable ECC error encountered` lines in one job.

Distinguish them before touching the env; the fixes are opposite:

| Symptom | Bad card | Env/CUDA mismatch |
|---|---|---|
| dlopen error in the log | **absent** | names the missing `.so` |
| `nvidia-smi -q -d ECC` / job log | ECC errors | clean |
| Same env on another card | works | fails identically |

The same card also aborts COLMAP outright — `colmap::SetBestCudaDevice(int)` SIGABRT, exit 134,
host RAM barely touched. **Exit 134 with low MaxRSS is a hardware suspicion, not an OOM.**
Recover with `--exclude=<node>` and report the card: a node with one bad GPU is not drained and
keeps accepting jobs.

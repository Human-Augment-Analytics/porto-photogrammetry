# Environment, Install, and GPU Notes

## Install

`scripts/auto_setup.sh` chooses a wrapper by compute capability (sm), and exits 2 with a hint on an unknown
one. The manual pip sequence is in [README.md](../../README.md) ("Manual setup").

| Script | GPU | sm |
|--------|-----|----|
| `setup_l40s.sh` | L40S / L40 / RTX 6000 Ada | 8.9 |
| `setup_a100.sh` | A100 | 8.0 |
| `setup_a40.sh` | A40 (48 GB) | 8.6 |
| `setup_h100.sh` | H100 / H200 | 9.0 |
| `setup_b200.sh` | B200 (original target) | 10.0 |
| `setup_rtx_pro_6000.sh` | RTX Pro 6000 Blackwell | 12.0 |

Every wrapper but one builds the **same toolchain**: `cuda/12.9.1` + torch 2.9.1 (cu129) + numpy 2. Only
`GPU_ARCH` differs. `nvcc` 12.9 compiles sm_80 through sm_120. The single CUDA generation is deliberate
(see [Masking dependencies](#masking-dependencies)). **`setup_b200.sh` is the outlier**: cu130
with `cuda/13.0.2`. The cu129 torchvision 0.24.1 wheel has kernels only up to sm_90, so `deform_conv2d`
(LightGlue's ALIKED, used by `sfm vggt --use_ba`) fails on a B200 with "no kernel image". The cu130 wheel
carries sm_100.

**Both prebuilt HPG envs are cu130** (checked 2026-12-20):

| Env | torch | numpy | Notes |
|---|---|---|---|
| `augenblick_rtx_pro_6000` | 2.9.1+cu130 | 2.2.6 | no GLUEMAP or BLASt3R. `pyngp` since 2026-12-04 |
| `augenblick_b200` | 2.9.1+cu130 | 2.2.6 | no `pyngp`. The only env with GLUEMAP and BLASt3R. Rebuilt 2026-12-05 from its setup script |

**Do not delete the worktree** `/blue/arthur.porto/srizvi63.gatech/worktrees/porto-photogrammetry-b200-default`.
The B200 env's editable vggt, lightglue, dvlt, pytorch3d, sam3 and `tetranerf` point there. Its `gluemap`,
`loopmap` and `augenblick` point at the main checkout.

`hpg_slurm/common.sh` loads the module each env was *built* with. A rebuild of the RTX env with
`setup_env.sbatch` (`RECREATE=1`) moves it to its wrapper's cu129 toolchain. Update `CUDA_MODULE` in
`common.sh` in the same change.

### `setup_common.sh`

Wrappers export `GPU_LABEL / GPU_ARCH / CUDA_MODULE / TORCH_SPEC / TORCH_INDEX_URL / NUMPY_GENERATION`, then
`exec` into `scripts/setup_common.sh`. Its 9 stages:

1. torch
2. `requirements.txt`
3. VGGT + LightGlue
4. SAM 3 + DVLT + LoopMap
5. pytorch3d
6. nvdiffrast
7. backend CUDA extensions
8. `tetra_triangulation` (8b: NeuS2 `pyngp`, 8c: GLUEMAP, 8d: BLASt3R)
9. the `augenblick` package

A final import check covers the SuGaR/2DGS/PGSR/MILo rasterizers, `tetranerf`, LoopMap and the GLUEMAP and
BLASt3R extensions, but **not** GW's,
`svraster_cuda`, SAM 3 or DVLT. A broken build of those shows up at run time.

Knobs:

- `BACKENDS` (default `"sugar 2dgs pgsr gw geosvr milo"`): which CUDA extensions to build. `gw` and
  `milo` also build the extensions they share with other backends if those are not selected. `neus2` is **opt-in**
  ([backend-neus2.md](backend-neus2.md)).
- `SKIP_TETRA=1`: skips the fragile CGAL build. This disables GW pivot extraction **and MILo**.
- `SKIP_GLUEMAP=1`, `SKIP_BLAST3R=1`: skip stages 8c and 8d ([backend-gluemap.md](backend-gluemap.md),
  [backend-blast3r.md](backend-blast3r.md)).
- `PYTORCH3D_WHEEL=<url>`: installs a prebuilt pytorch3d instead of the source build.

Gotchas:

- **Stale `build/` dirs:** pip silently reuses objects from another arch and ignores
  `TORCH_CUDA_ARCH_LIST`. Each rasterizer build first runs `rm -rf <pkg>/build <pkg>/*.egg-info`.
- **Build each env from its own worktree.** Concurrent setups race on those dirs. Even a later build replaces
  the in-place `tetra_triangulation` library that another env's editable `tetranerf` loads.
- Import checks validate only the arch of the node that ran the script.
- Failures of nvdiffrast, `tetra_triangulation`, `pyngp`, GLUEMAP and BLASt3R only print `WARN`.
- **Module-name collisions:** two backends can install the same extension name, and the last one wins
  silently. Check a new backend's names against the env. MILo's patch 8 is an example.

### Cloning an env for a risky install

`conda create -p <new> --clone <env> --offline` also copies pip packages. On the 7.7 GB rtx6000 env it
rewrote every shebang and text prefix (2026-11-26). Check the clone:

- `head -1 <new>/bin/augenblick`.
- Grep for the **old prefix not followed by the new suffix** (`augenblick_rtx_pro_6000(?!_neus2)`). A plain
  grep also matches the new prefix.
- ELF RUNPATHs (none named either env).

Editable installs still point at the same checkout. To give the clone its own `augenblick`, install it again
from a git worktree. Point jobs at the clone with `CONDA_ENV=<new>`.

## Dependency pins

### numpy generations

Each torch wheel compiles against one numpy C-ABI. `scipy`, `scikit-learn`, `scikit-image` and `imageio` must
match it. Each wrapper selects `constraints/numpy<N>.txt` with `NUMPY_GENERATION`, and `setup_common.sh`
exports it as `PIP_CONSTRAINT` for the whole install.

| File | numpy | scipy | sklearn | skimage | imageio | Wrappers | torch |
|------|-------|-------|---------|---------|---------|----------|-------|
| `numpy2.txt` | 2.2.6 | 1.15.3 | 1.6.1 | 0.25.2 | 2.37.4 | **all six** | 2.9.1 (cu129, `b200`: cu130) |
| `numpy1.txt` | 1.26.4 | 1.10.1 | 1.3.0 | 0.20.0 | 2.16.2 | *none* | 2.3.1 (cu121) |

`numpy1.txt` is kept only for pinning an older torch. When you add a wrapper, match `NUMPY_GENERATION` to
its torch wheel: numpy follows torch, and the scipy family follows numpy.

pip accepts a mismatch. It fails later:

- numpy 2 + numpy-1-built scipy/skimage → `ValueError: numpy.dtype size changed` or
  `AttributeError: _ARRAY_API not found`.
- numpy-2-built torch + numpy 1 → `TypeError: expected np.ndarray (got numpy.ndarray)` from
  `torch.from_numpy`. Plain imports miss this, so setup's verification calls it.

### Masking dependencies

`rembg==2.0.68`, `onnxruntime-gpu==1.23.2` and `opencv-python-headless==4.11.0.86` are in
`requirements.txt`, so every env has the masking stage.

- **Use `onnxruntime-gpu`, never `onnxruntime`.** Both unpack into `onnxruntime/`. If both install, the
  last one wins with no pip error, and the GPU provider can disappear. Uninstalling only one then breaks the
  import.
- **Keep torch and ORT on the same CUDA generation.** ORT 1.23.2 links CUDA 12 (`libcufft.so.11`,
  `libcudnn.so.9`). torch 2.9.1+cu129 bundles exactly those. With cu130, `cuda/13.0.1` and the torch
  wheels ship `libcufft.so.12`, the provider fails to `dlopen`, and ORT silently runs on CPU.
- **rembg runs on CPU in both HPG envs.** `augenblick_b200` has that cu130 mismatch.
  `augenblick_rtx_pro_6000` has the CPU-only `onnxruntime` package.
- **Do not bump `onnxruntime-gpu`.** 1.23.2 is the last release with a cp310 wheel. From 1.24.1 it needs
  Python ≥3.11 and CUDA 13. **If this repo moves to Python 3.11+, the alignment flips**: bump ORT and move
  every wrapper to `cuda/13.x` + cu130. Verified against PyPI on 2026-09-13.
- **`get_available_providers()` is not proof.** It lists `CUDAExecutionProvider` even when the library cannot
  load and rembg runs on CPU with no error. Check the *session*, on a **GPU node** (a login node always fails
  with `CUDA failure 35 / GPU=-1`):
  `python -c "from rembg import new_session; print(new_session('isnet-general-use').inner_session.get_providers())"`.
  `masking/rembg.py` logs this check as a warning, not a failure.

### OpenCV

All OpenCV distributions install the same `cv2/` and silently overwrite each other. `requirements.txt` and
DVLT ask for `opencv-python-headless`. The `light_glue` and `Depth-Anything-V2` submodules and
`gaussian_wrapping/requirements.txt` (which setup never installs) ask for plain `opencv-python`.
`constraints/` therefore pins **both** at 4.11.0.86. Keep both pins:

- `rembg` and `light_glue` are uncapped and would pull 5.0.0.93. The vendored backends are unaudited
  against 5.x.
- Submodule requirements cannot be changed from this repo, so the constraint is the only control.

Headless is safe: no imported code uses `imshow`/`waitKey` or contrib-only APIs.

### GeoSVR dependencies

`yacs`, `natsort`, `pytorch-msssim`, `imageio-ffmpeg` and `transformers==5.17.0` are in `requirements.txt`
for GeoSVR.

- **`transformers` must stay compatible with `huggingface_hub==1.28.0`**, which SAM 3 and DVLT use to load
  weights. Unpinned, it resolves to 5.19.0 and silently upgrades the hub to 2.2.0. 4.49 needs
  `huggingface_hub < 1.0`.
- `imageio-ffmpeg` is never imported by name, but imageio needs it to write `train.py`'s `.mp4`. Without it
  a TIFF fallback crashes on `fps` *after* training finishes.

### Dependencies declared inside `src/libs/`

- `vggt/requirements.txt`: edited locally ([backend-vggt.md](backend-vggt.md)).
- `light_glue/requirements.txt`: `kornia>=0.6.11`, `opencv-python`, unpinned `torch`.
- `sam3`: installed `--no-deps`, because its list would break the torch/numpy pins. Its real deps (`timm`,
  `ftfy`, `regex`) install explicitly and are in `requirements.txt`.
- `dvlt`: installed `--no-deps` for the same reason. `requirements.txt` covers its deps.
- `loopmap`, `gluemap`, `blast3r`: declare none. `requirements.txt` covers their Python deps. Stages 8c and 8d
  install the compiled ones.
- `pytorch3d`: `iopath`. `tetra_triangulation`: `trimesh>=3.20.2`.
- The CUDA extensions declare no Python deps, but must be rebuilt for the installed torch.

vggt and light_glue list `torch` unpinned. Stage 1 installs the `+cuXXX` wheel first, so pip keeps it.

## Submodules

`.gitmodules` lists three: `src/libs/light_glue`, `src/libs/pytorch3d` and
`src/libs/gaussian_wrapping/submodules/Depth-Anything-V2`. Edits inside them do not commit with this repo.
Everything else under `src/libs/`, including `sugar`, is vendored in-tree.

## GPU notes

- Mixed precision: bfloat16 on Ampere+ (SM ≥ 8.0), float16 otherwise.
- VGGT wants ≥ 80 GB VRAM for large scenes. COLMAP and the reconstruction backends run on 32–40 GB
  (validated on an A100 PCIe 40 GB).
- `core.colmap-*.ufhpc.*` files in the repo root are crash dumps. They are safe to delete.

### A faulty GPU imitates a broken install

An ECC-faulted card makes ORT's CUDA init fail **silently**, so rembg falls back to CPU exactly as with a
CUDA mismatch. Rebuilding the env fixes nothing. Observed on PACE node `atl1-1-03-004-21-0`: one bad card
among good ones, 311,614 `uncorrectable ECC error encountered` lines in one job. Tell them apart first:

| Symptom | Bad card | Env/CUDA mismatch |
|---|---|---|
| dlopen error in the log | **absent** | names the missing `.so` |
| `nvidia-smi -q -d ECC` / job log | ECC errors | clean |
| Same env on another card | works | fails identically |

The same card also aborts COLMAP: SIGABRT in `colmap::SetBestCudaDevice(int)`, exit 134. **Exit 134 with
low MaxRSS suggests hardware, not an OOM.** Resubmit with `--exclude=<node>` and report the card. Slurm does
not drain a node with one bad GPU.

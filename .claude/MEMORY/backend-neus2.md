# `src/libs/neus2/` — NeuS2 (hash-grid SDF, marching cubes)

NeuS2 (Wang et al., ICCV 2023, `neus2`) is NeuS rebuilt inside instant-ngp. The surface is the zero
level set of an SDF MLP over a multi-resolution hash grid, volume-rendered with NeuS's weights and
trained with an Eikonal loss. It is all CUDA. Python reaches it only through the pybind11 module
**`pyngp`**.

Only poses, intrinsics and masks reach training. SfM points only place a bounding sphere.

Wrapper: `src/augenblick/reconstruction/neus2.py` (only `Neus2Backend` and `Neus2Config`).

## Stages: one first-party script each

Upstream's `scripts/run.py` is not vendored: it writes relative to cwd, stops in `pdb` on its test path,
and imports tensorboard and `termcolor`. Our scripts sit at the tree root, run with
`cwd = src/libs/neus2`, and hand over through files in the output dir.

| Stage | Script | Does |
|---|---|---|
| NeuS2 staging | `prepare.py` | bound, RGBA training images, `transforms_{train,test}.json`, `normalization.json` |
| NeuS2 training | `train.py` | `configs/nerf/dtu.json` + overrides → `neus2/network.json`, then trains to `checkpoints/<n>.msgpack` |
| Mesh extraction | `extract_mesh.py` | marching cubes at SDF 0, vertices mapped back to the SfM frame, 2DGS's cluster filter |
| Held-out rendering | `render.py` (`--eval`) | upstream eval settings (spp 8, black bg, pixel-centre snap), sRGB PNGs + GT, selection manifest |

- `scene_io.py` (CPU helpers) and `ngp_session.py` (`open_testbed`, cwd preflight) are shared.
- `pyngp` is imported only inside functions, so the scripts load and their CPU tests run without it.
  None imports torch.
- `extract_mesh.py` and `render.py` load only the snapshot. It carries the dataset metadata, so no
  images reload.

## Building `pyngp`

`BACKENDS=neus2` in setup runs a CMake build **per env**. It configures `src/libs/neus2` into
`$CONDA_PREFIX/var/augenblick/neus2-build` with `TCNN_CUDA_ARCHITECTURES=${GPU_ARCH/./}`, builds only the
`pyngp` target (`Release`) and copies `pyngp*.so` into site-packages.

- The build is out of tree because every env shares the checkout and the build is arch-specific.
- `pyngp` links no torch, so torch/CUDA drift does not affect it.
- A cold build takes ~3 min on 16 CPUs (rtx6000 env, `cuda/13.0.2`, gcc 12.2, `cmake/3.30.5`). CUTLASS 2.10
  compiles for sm_120 with only `double4`-style deprecation warnings (2026-11-26).
- Check `python -c 'import pyngp'` after setup, which exits 0 even when this build fails. Without the module,
  `recon neus2` fails with "needs the pyngp module".

## Normalisation

NeuS2 needs the object inside the unit sphere (`scale 0.5`, `offset 0.5`, `aabb_scale 1` maps it onto
NGP's `[0,1]³`). Upstream leaves this to the caller. `prepare.py` computes:

- `c` = centre of the SfM points' 1–99 % box, `r_pts` = its half-diagonal.
- `r_mask` = 99.9th percentile of the mask-pixel rays' closest approach to `c`. Training views only, so
  held-out masks do not leak.
- `r = 1.1 · max(r_pts, r_mask)`. It **refuses** (exit 2) if a camera is within `1.5 r`.

Poses go in as OpenCV camera-to-world (`from_na`) with translation `(C − c)/r`. Meshes map back with
`x = c + r·(2v − 1)`, so `cameras.json` lineage holds.

## Traps

- **`from_na` is read by key presence only** (`nerf_loader.cu:346`): `"from_na": false` enables it.
- **Intrinsics must be per frame.** Top-level `cx`/`cy` are parsed, then ignored (`:708`).
- **A directory path loads every JSON in it as a dynamic-scene frame.** Pass the train JSON's path.
- **cwd:** geometric init reads `utils/mlp_weights.txt` relative to cwd and calls `exit(1)` in C++ if it
  is missing. `ngp_session.preflight()` raises first.
- **Masks become the alpha channel**, and random-background compositing turns that
  into alpha supervision (`mask_loss_weight` stays 0).
- Two harmless log artefacts: the `mask` value grows while `mask_loss_weight` is 0, and
  `load_training_data` prints `create_directory:` lines for a mkdir that fails.

## Outputs

| Path | What |
|---|---|
| `neus2/scene/transforms_{train,test}.json` | staged frames. `finalize()` deletes `neus2/scene/images/` (~1.5 GB at 432 views) unless `--keep_staged` |
| `neus2/normalization.json` | `centre`, `radius`, `r_pts`, `r_mask`, camera ratio, mask-ray miss fraction |
| `neus2/network.json` | the effective network config |
| `checkpoints/<n_steps>.msgpack` | snapshot |
| `mesh/neus2_raw.ply` | mesh before the cluster filter |
| `test/ours_<n_steps>/{renders,gt,render_protocol.json}` | held-out renders at the scorer's raster |
| `native_selections/render_<res>.json` | the partition `render.py` consumed. `eval.nvs --require-complete` needs it |

## Reference run (2026-11-26)

`UF_Mammals_19126_cranium`, COLMAP SfM, 432 views (378 train / 54 test) at 1600×1066, RTX PRO 6000.
Sphere `r = 0.772`, camera ratio 4.16, ~0.8 GB host RSS. NVS is masked, `canonical_raw_photo_v1`,
`--require-native-raster --require-complete`. Mesh scores use a similarity fit to the low-poly
reference, as in `_eval/gt_20261113`.

| Steps | Total | PSNR | F@0.5 % | F@0.1 % | Chamfer |
|---|---|---|---|---|---|
| 15k (upstream's recipe) | 246 s | 28.84 (SSIM 0.876, LPIPS 0.145) | 0.958 | 0.647 | 0.136 % |
| **30k (default)** | 391 s | 29.05 | 0.965 | 0.774 | 0.109 % |

- The 15k run splits into staging 17 s, training 142 s, meshing 13 s (`mc_res 1024`), rendering 69 s.
- 15k steps under-train fine detail at 432 views (fact 14 of the plan).
- `mc_res 512` on the 15k snapshot: 9 s, 686k faces, the same F-scores as 1024.
- Other backends on this specimen, F@0.5 %: pgsr 0.971, meshroom 0.965, gw 0.957, 2dgs 0.915, geosvr
  0.878, milo 0.804 (1337–4622 s each).

## Licence

NVIDIA Source Code License-NC (instant-ngp), §3.3: research or evaluation only. Vendored dependencies
keep their own licences (tiny-cuda-nn BSD-3, CUTLASS BSD-3, Eigen MPL-2, pybind11 BSD, imgui MIT).

## Vendoring

Flattened in-tree from three commits:

- `https://github.com/19reborn/NeuS2` at `081b8191d049158a8296bfcb15c7d9cf065540df` (2024-03-22)
- its submodule `neus2_tcnn` at `d3a12b91097ddca15f17b1b6dbacb36fa0c768b2`
- that fork's CUTLASS at `4db6a6140e45c4ffe6339c55b43b159602fa1f35` (2.10.0)

Commit `9680ede` is upstream apart from trimming, so `git diff 9680ede -- src/libs/neus2` shows every
local divergence. **If a new include breaks the build, restore the missing header from the pinned
upstream commit.**

**Dropped:**

- `scripts/`, `tools/`, `docs/`, `AnacondaBat.bat`, `requirements.txt`, fmt.
- GUI dependencies: `dlss`, `glfw`, `gl3w`, imgui and imguizmo sources.
- Code the headless build never compiles: `src/dlss.cu`, `src/rotation.cu`, `src/optix/`, `cmake/`
  (OptiX speeds only SDF mode, not NeRF mode), tcnn's torch `bindings/`.
- `stbi_wrapper` and `dependencies/stbi/` (everything includes `dependencies/stb_image/`), and the
  top-level `dependencies/pybind11_json/` (identical to tcnn's copy, which wins on the include path).
- pybind11's packaging scripts in `tools/`, and the tests, CI, docs and examples of args, tinyexr,
  tinyobjloader, tinylogger, filesystem and pybind11.
- CUTLASS sources, tests and examples.

**Kept as headers only:**

- `imgui.h`, `imconfig.h`, `ImGuizmo.h` (`camera_path.cu` includes them with the GUI off) and
  `args.hxx` (the `testbed` target).
- CUTLASS and Eigen: only the headers that `nvcc -M` reports over all 27 compiled sources (identical for
  `TCNN_MIN_GPU_ARCH` 70 and 120). From Eigen's `unsupported/`, only `MatrixFunctions`
  (`common_device.cu`).
- Eigen's `Core/arch/` is the exception, because the host CPU picks the SIMD backend. `SSE`, `AVX`,
  `AVX512`, `NEON`, `Default` and `GPU` stay whole. `AltiVec`, `MSA`, `ZVector`, `SVE`, `SYCL` and `HIP`
  are dropped: only PowerPC, MIPS, IBM Z, SYCL, HIP or `EIGEN_ARM64_USE_SVE` builds include them.

**Local patches.** `tests/test_neus2_backend.py::test_neus2_patches_present` fails if one is lost.

| # | Where | Change | Why |
|---|---|---|---|
| 2a | `CMakeLists.txt`, `dependencies/neus2_tcnn/CMakeLists.txt` | C++/CUDA standard 14 → 17 | CUDA 13's CCCL requires C++17 |
| 2b | same two files | GUI, Vulkan/DLSS and OptiX blocks removed, and turning one `ON` is a configure error. CUTLASS check looks for `include/cutlass/cutlass.h` | they need the dropped sources |
| 2c | `neus2_tcnn/CMakeLists.txt` | dropped the `/opt/cuda` hard-code and its `cublasLt` lookup | nothing links `cublasLt` |
| 2d | `dependencies/pybind11/` | upstream pybind11 v2.13.6 (trimmed) replaces 2.7 | numpy 2 needs ≥ 2.12. 2.7 reads numpy 1's `PyArray_Descr` and can silently return wrong strides |
| 2e | `CMakeLists.txt` | `set(PYBIND11_FINDPYTHON ON)` before `add_subdirectory(pybind11)` | otherwise pybind11's legacy search links `/usr/lib64/libpython3.9.so` |
| 2f | `nerf_network.h` (5×), `takikawa_encoding.cuh` (1×) | `parallel_for_gpu` → `tcnn::parallel_for_gpu` | CUDA 13 applies two-phase lookup inside templates |
| 2g | `src/testbed_nerf.cu` | `NEUS2_MESH_COLOR_QUERY=camera` queries vertex colors along the current camera's rays. Unset or `radial` keeps upstream | upstream's radial `normalize(pos − 0.5)` views most vertices from behind, so mesh colors wash out or darken |
| — | `prepare.py`, `train.py`, `extract_mesh.py`, `render.py`, `scene_io.py`, `ngp_session.py` | first-party files | the stage scripts above |

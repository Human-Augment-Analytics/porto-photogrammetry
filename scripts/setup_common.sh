#!/bin/bash
# Shared installer behind the per-GPU wrappers (setup_l40s/a100/b200.sh, auto_setup.sh).
# Wrappers must export: GPU_LABEL, GPU_ARCH, CUDA_MODULE, TORCH_SPEC, TORCH_INDEX_URL,
# NUMPY_GENERATION (1 or 2, matching the torch wheel's numpy C-ABI).
# Optional: BACKENDS (default "sugar 2dgs pgsr gw geosvr milo"; add neus2 to build NeuS2's pyngp),
# SKIP_TETRA=1, SKIP_GLUEMAP=1, SKIP_BLAST3R=1, PYTORCH3D_WHEEL=<url>.
set -euo pipefail

: "${GPU_LABEL:?set by wrapper}"
: "${GPU_ARCH:?set by wrapper}"
: "${CUDA_MODULE:?set by wrapper}"
: "${TORCH_SPEC:?set by wrapper}"
: "${TORCH_INDEX_URL:?set by wrapper}"
: "${NUMPY_GENERATION:?set by wrapper}"
BACKENDS="${BACKENDS:-sugar 2dgs pgsr gw geosvr milo}"
SKIP_TETRA="${SKIP_TETRA:-0}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"
cd "$REPO_ROOT"

banner() { printf '\n========== %s ==========\n' "$*"; }
have()   { command -v "$1" >/dev/null 2>&1; }

banner "Augenblick setup — $GPU_LABEL (sm_$GPU_ARCH)"
echo "Repo:        $REPO_ROOT"
echo "CUDA module: $CUDA_MODULE"
echo "Torch:       $TORCH_SPEC  ($TORCH_INDEX_URL)"
echo "Backends:    $BACKENDS"

# --- CUDA toolkit + arch flags ------------------------------------------------
module load "$CUDA_MODULE" 2>/dev/null || echo "WARN: 'module load $CUDA_MODULE' failed (no Lmod?); ensure nvcc is on PATH."
export TORCH_CUDA_ARCH_LIST="$GPU_ARCH"
if ! have nvcc; then echo "ERROR: nvcc not found after loading $CUDA_MODULE."; exit 1; fi
export CUDA_HOME="${CUDA_HOME:-$(dirname "$(dirname "$(command -v nvcc)")")}"
echo "nvcc:        $(nvcc --version | grep -oP 'release \K[0-9.]+')   CUDA_HOME=$CUDA_HOME"
echo "TORCH_CUDA_ARCH_LIST=$TORCH_CUDA_ARCH_LIST"

# --- Python env sanity --------------------------------------------------------
if ! have python; then echo "ERROR: no 'python' on PATH. Create & activate a py3.10 conda env first."; exit 1; fi
PYV="$(python -c 'import sys;print("%d.%d"%sys.version_info[:2])')"
echo "python:      $(python --version) @ $(command -v python)"
[ "$PYV" = "3.10" ] || echo "WARN: Python $PYV (repo targets 3.10)."
PIP="python -m pip"

# torch and scipy/scikit-* must agree on the numpy C-ABI, so the wrapper's torch
# wheel picks the constraint file; applied globally to catch transitive upgrades.
CONSTRAINTS="$REPO_ROOT/constraints/numpy${NUMPY_GENERATION}.txt"
[ -f "$CONSTRAINTS" ] || { echo "ERROR: no constraints file $CONSTRAINTS"; exit 1; }
export PIP_CONSTRAINT="$CONSTRAINTS"
echo "Constraints: $CONSTRAINTS"

# --- Submodules (light_glue + pytorch3d are git submodules) -------------------
banner "Submodules"
git submodule update --init src/libs/light_glue src/libs/pytorch3d

# --- 1. PyTorch (arch-specific wheel index) -----------------------------------
banner "1/9 PyTorch"
$PIP install $TORCH_SPEC --index-url "$TORCH_INDEX_URL"

# --- 2. PyPI dependencies (repo requirements.txt) -----------------------------
banner "2/9 requirements.txt"
$PIP install -r requirements.txt

# --- 3. Editable source packages: VGGT + LightGlue ----------------------------
banner "3/9 VGGT + LightGlue (editable)"
$PIP install -e src/libs/vggt       --no-build-isolation
$PIP install -e src/libs/light_glue --no-build-isolation

# --- 4. SAM 3 (concept-prompted masking) + DVLT, LoopMap (feed-forward SfM) --
banner "4/9 SAM 3 + DVLT + LoopMap (editable, --no-deps)"
$PIP install -e src/libs/sam3 --no-deps --no-build-isolation
$PIP install -e src/libs/dvlt --no-deps --no-build-isolation
$PIP install -e src/libs/loopmap --no-deps --no-build-isolation

# --- 5. pytorch3d (source build, arch-agnostic; or prebuilt wheel) ------------
banner "5/9 pytorch3d"
if [ -n "${PYTORCH3D_WHEEL:-}" ]; then
    $PIP install fvcore iopath
    $PIP install --no-index --no-cache-dir pytorch3d -f "$PYTORCH3D_WHEEL"
else
    $PIP install -e src/libs/pytorch3d --no-build-isolation
fi

# --- 6. nvdiffrast (SuGaR texture export + GW mesh rasterisation) -------------
banner "6/9 nvdiffrast"
$PIP install git+https://github.com/NVlabs/nvdiffrast.git --no-build-isolation || \
    echo "WARN: nvdiffrast install failed (texture export will fall back)."

# --- 7. Per-backend CUDA rasterizers (compiled at sm_$GPU_ARCH) ---------------
banner "7/9 Backend CUDA rasterizers"
# Clean any stale build/ first: leftover object files from an earlier build
# (e.g. a different GPU arch) are reused and silently ignore TORCH_CUDA_ARCH_LIST.
# NOTE: do not run two setups against the SAME checkout concurrently — they race
# on these build/ dirs. Use a separate checkout per parallel build.
build() {
    echo "-- building $1"
    rm -rf "$1/build" "$1"/*.egg-info
    $PIP install "$1" --no-cache-dir --no-build-isolation
}

# 3DGS base rasterizers — needed by SuGaR (and the vanilla 3DGS step).
case " $BACKENDS " in *" sugar "*)
    build src/libs/sugar/gaussian_splatting/submodules/diff-gaussian-rasterization
    build src/libs/sugar/gaussian_splatting/submodules/simple-knn
    ;;
esac
case " $BACKENDS " in *" 2dgs "*)
    build src/libs/2dgs/submodules/diff-surfel-rasterization ;;
esac
case " $BACKENDS " in *" pgsr "*)
    build src/libs/pgsr/submodules/diff-plane-rasterization ;;
esac
case " $BACKENDS " in *" geosvr "*)
    build src/libs/geosvr/cuda ;;
esac
case " $BACKENDS " in *" gw "*)
    build src/libs/gaussian_wrapping/submodules/diff-gaussian-rasterization-gw
    build src/libs/gaussian_wrapping/submodules/diff-gaussian-rasterization-ms
    build src/libs/gaussian_wrapping/submodules/fused-ssim
    build src/libs/gaussian_wrapping/submodules/warp-patch-ncc
    # GW's GaussianModel imports SuGaR's simple_knn (distCUDA2); build it unless sugar did.
    case " $BACKENDS " in *" sugar "*) ;; *)
        build src/libs/sugar/gaussian_splatting/submodules/simple-knn ;;
    esac
    ;;
esac
# MILo: its own RaDe-GS (renamed so it cannot replace SuGaR's diff_gaussian_rasterization) and
# GOF rasterisers, plus the SuGaR/GW extensions it shares, when those backends are not selected.
case " $BACKENDS " in *" milo "*)
    build src/libs/milo/submodules/diff-gaussian-rasterization-radegs
    build src/libs/milo/submodules/diff-gaussian-rasterization_gof
    case " $BACKENDS " in *" sugar "*|*" gw "*) ;; *)
        build src/libs/sugar/gaussian_splatting/submodules/simple-knn ;;
    esac
    case " $BACKENDS " in *" gw "*) ;; *)
        build src/libs/gaussian_wrapping/submodules/diff-gaussian-rasterization-ms
        build src/libs/gaussian_wrapping/submodules/fused-ssim ;;
    esac
    ;;
esac

# --- 8. CGAL / tetra_triangulation (GW pivot extraction, MILo's Delaunay; fragile) ---
case " $BACKENDS " in *" gw "*|*" milo "*)
    if [ "$SKIP_TETRA" = "1" ]; then
        echo "Skipping tetra_triangulation (SKIP_TETRA=1)."
    else
        banner "8/9 tetra_triangulation (CGAL)"
        CONDA="${CONDA_EXE:-conda}"
        if have "$CONDA"; then
            "$CONDA" install -y cmake || true
            "$CONDA" install -y -c conda-forge gmp cgal || true
        else
            echo "WARN: conda not found; assuming cmake/gmp/cgal already present."
        fi
        export CPATH="$CUDA_HOME/targets/x86_64-linux/include:${CPATH:-}"
        TETRA="src/libs/gaussian_wrapping/submodules/tetra_triangulation"
        ( cd "$TETRA"
          cmake . -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
                  -DCGAL_DIR="${CONDA_PREFIX:-/usr}/lib/cmake/CGAL" \
                  -DTorch_DIR="$(python -c "import torch,os;print(os.path.join(os.path.dirname(torch.__file__),'share/cmake/Torch'))")" \
          && make \
          && python -m pip install -e . --no-build-isolation
        ) || echo "WARN: tetra_triangulation build failed (GW pivot extraction and MILo unavailable; other backends fine)."
    fi
    ;;
esac

# --- 8b. NeuS2's pyngp (CMake, no torch linkage; opt-in via BACKENDS) -----------
case " $BACKENDS " in *" neus2 "*)
    banner "8b/9 NeuS2 pyngp (CMake)"
    # Per-env build dir: the checkout is shared by every env, and the build is arch-specific.
    NEUS2_BUILD="${CONDA_PREFIX:?activate the env first}/var/augenblick/neus2-build"
    ( TCNN_CUDA_ARCHITECTURES="${GPU_ARCH/./}" cmake -S src/libs/neus2 -B "$NEUS2_BUILD" \
          -DCMAKE_BUILD_TYPE=Release -DNGP_BUILD_WITH_GUI=OFF -DNGP_BUILD_WITH_VULKAN=OFF \
          -DCMAKE_POLICY_VERSION_MINIMUM=3.5 -DPython_EXECUTABLE="$(command -v python)" \
      && cmake --build "$NEUS2_BUILD" --target pyngp -j "${SLURM_CPUS_PER_TASK:-8}" \
      && cp "$NEUS2_BUILD"/pyngp*.so "$(python -c 'import sysconfig;print(sysconfig.get_paths()["platlib"])')/"
    ) || echo "WARN: NeuS2 pyngp build failed (neus2 unavailable; other backends fine)."
    ;;
esac

# --- 8c. GLUEMAP's pygluemap (`sfm gluemap`; SKIP_GLUEMAP=1 skips) ----------------
if [ "${SKIP_GLUEMAP:-0}" = "1" ]; then
    echo "Skipping GLUEMAP (SKIP_GLUEMAP=1)."
else
    banner "8c/9 GLUEMAP pygluemap (Ceres, CPU)"
    (
      : "${CONDA_PREFIX:?activate the env first}"
      CONDA="${CONDA_EXE:-conda}"
      # Hold Eigen and Boost at whatever the env already has, so Ceres cannot move them.
      held=()
      for pkg in eigen eigen-abi libboost; do
          v="$("$CONDA" list -p "$CONDA_PREFIX" "^$pkg\$" 2>/dev/null | awk '!/^#/ {print $2; exit}')"
          [ -n "$v" ] && held+=("$pkg=$v")
      done
      echo "Holding: ${held[*]:-nothing (fresh env)}"
      # cpugpl: CPU Ceres with SuiteSparse; not `compilers`, which sets CC/CXX env-wide.
      "$CONDA" install -y -p "$CONDA_PREFIX" -c conda-forge \
          "ceres-solver=2.2.0=cpugpl*" metis=5.1.0 "${held[@]}"
      # Off sys.path, past the env's Eigen-5-incompatible 2.x; 3.0.x shares pyceres' internals ABI (v11).
      GLUEMAP_DEPS="$CONDA_PREFIX/var/augenblick/gluemap-deps"
      $PIP install --no-deps --upgrade --target "$GLUEMAP_DEPS/pybind11" "pybind11==3.0.2"
      CMAKE_PREFIX_PATH="$CONDA_PREFIX" $PIP install --no-deps -e src/libs/gluemap \
          -C build-dir="$CONDA_PREFIX/var/augenblick/gluemap-build" \
          -C cmake.define.pybind11_DIR="$GLUEMAP_DEPS/pybind11/pybind11/share/cmake/pybind11"
    ) || echo "WARN: GLUEMAP build failed (sfm gluemap unavailable; other methods fine)."
fi

# --- 8d. BLASt3R's CUDA extensions (`sfm blast3r`; SKIP_BLAST3R=1 skips) ------------
if [ "${SKIP_BLAST3R:-0}" = "1" ]; then
    echo "Skipping BLASt3R (SKIP_BLAST3R=1)."
else
    banner "8d/9 BLASt3R (torch-scatter + CUDA extensions, non-editable)"
    (
      # torch-scatter wheels are per torch+CUDA build; take the PyG index matching this torch.
      PYG_TAG="$(python -c 'import torch;v=torch.__version__.split("+");print(v[0]+"+"+(v[1] if len(v)>1 else "cpu"))')"
      $PIP install --no-deps torch-scatter==2.1.2 -f "https://data.pyg.org/whl/torch-${PYG_TAG}.html" \
        || $PIP install --no-deps --no-build-isolation torch-scatter==2.1.2
      # Non-editable: an editable setuptools build compiles the .so files into the shared
      # tree, where another GPU env's build would replace them. Stale objects from another
      # arch would be silently reused, hence the clean build/.
      rm -rf src/libs/blast3r/build
      $PIP install --no-deps --no-build-isolation src/libs/blast3r
    ) || echo "WARN: BLASt3R build failed (sfm blast3r unavailable; other methods fine)."
fi

# --- 9. The augenblick package itself (the `augenblick` console script) -------
banner "9/9 augenblick (editable)"
$PIP install -e . --no-deps --no-build-isolation

# --- Verify -------------------------------------------------------------------
banner "Verifying imports"
NUMPY_GENERATION="$NUMPY_GENERATION" python - <<'PY'
import importlib, os, numpy, torch
print("torch", torch.__version__, "| cuda", torch.version.cuda,
      "| dev cap", torch.cuda.get_device_capability(0) if torch.cuda.is_available() else "no-GPU-here")

want = int(os.environ["NUMPY_GENERATION"])
got = int(numpy.__version__.split(".")[0])
if got != want:
    print(f"WARN: numpy {numpy.__version__} but this torch wheel needs numpy {want}.x — ABI mismatch")

# torch rejects arrays from a foreign numpy ABI, which import checks alone miss.
try:
    torch.from_numpy(numpy.zeros((2, 2), dtype=numpy.uint8))
    print("numpy", numpy.__version__, "<-> torch interop OK")
except Exception as e:
    print(f"FAIL: torch.from_numpy | {type(e).__name__}: {e}")

checks = {
    "augenblick": "augenblick (CLI package)",
    "scipy.spatial": "scipy", "sklearn": "scikit-learn", "skimage": "scikit-image",
    "pycolmap": "pycolmap", "open3d": "open3d", "vggt": "vggt", "pytorch3d": "pytorch3d",
    "trimesh": "trimesh",
    "diff_gaussian_rasterization": "diff_gaussian_rasterization (SuGaR/3DGS)",
    "simple_knn._C": "simple_knn (SuGaR/3DGS)",
    "diff_surfel_rasterization": "diff_surfel_rasterization (2DGS)",
    "diff_plane_rasterization": "diff_plane_rasterization (PGSR)",
    "diff_gaussian_rasterization_radegs": "diff_gaussian_rasterization_radegs (MILo)",
    "diff_gaussian_rasterization_gof": "diff_gaussian_rasterization_gof (MILo)",
    "tetranerf.utils.extension": "tetranerf (GW/MILo)",
    "loopmap": "loopmap (LoopMap SfM)",
    "pygluemap": "pygluemap (GLUEMAP)",
    # extensions/*/__init__.py swallow ImportError, so check the compiled modules directly.
    "blast3r.extensions.curope.cuda_rope": "BLASt3R cuRoPE",
    "blast3r.extensions.cujac.ba_with_rigs_cuda_kernels": "BLASt3R BA kernels",
    "asmk.hamming": "asmk (BLASt3R retrieval)",
    "torch_scatter": "torch_scatter (BLASt3R)",
}
ok, miss = [], []
for mod, label in checks.items():
    try: importlib.import_module(mod); ok.append(label)
    except Exception as e: miss.append(f"{label}: {type(e).__name__}")
print("OK   :", ", ".join(ok) or "none")
print("MISS :", " | ".join(miss) or "none (all good)")
PY

have augenblick || echo "WARN: the 'augenblick' console script is not on PATH"

banner "Done — $GPU_LABEL environment ready"
echo "Note: GPU import checks only validate the arch of the node you ran on."
echo "If you compiled fat binaries for multiple arches, smoke-test the others via a short sbatch job."

#!/bin/bash
# Login-node step: clone Surflo at the audited commit, create its conda env, pre-fetch weights.
# Run on a PACE ICE login node (compute nodes may lack outbound internet). Then submit
# scripts/surflo_build_pace.sbatch to compile the CUDA extensions on a GPU node.
set -euo pipefail

SURFLO_ROOT="${SURFLO_ROOT:-$HOME/scratch/surflo}"
SURFLO_COMMIT="${SURFLO_COMMIT:-02d67cd7781d5caf984782fc6259e548e27a4fae}"
CUDA_FAMILY="${CUDA_FAMILY:-cu121}"
CONDA_SH="${CONDA_SH:-/usr/local/pace-apps/manual/packages/anaconda3/2023.03/etc/profile.d/conda.sh}"

mkdir -p "$SURFLO_ROOT/hf" "$SURFLO_ROOT/checkpoints"
cd "$SURFLO_ROOT"

if [ ! -d Surflo/.git ]; then
    git clone --recursive https://github.com/Anttwo/Surflo.git Surflo
fi
cd Surflo
git fetch --all --quiet
git checkout "$SURFLO_COMMIT"
git submodule update --init --recursive

set +u  # conda activate hooks (gcc) read unset vars
source "$CONDA_SH"
ENV_PREFIX="$SURFLO_ROOT/env-$CUDA_FAMILY"
if [ ! -d "$ENV_PREFIX" ]; then
    conda env create -p "$ENV_PREFIX" -f "install/environment-$CUDA_FAMILY.yml"
fi
conda activate "$ENV_PREFIX"
set -u
pip install -e ".[demo,texture,train]" --no-build-isolation || pip install -e ".[demo,texture,train]"

export HF_HOME="$SURFLO_ROOT/hf"
hf download AntoineGuedon/Surflo-v0 surflo_v0.pt --local-dir "$SURFLO_ROOT/checkpoints"
python - <<'PY'
from huggingface_hub import snapshot_download
for repo in ("facebook/VGGT-1B", "depth-anything/da3mono-large"):
    print("fetching", repo, snapshot_download(repo))
PY
echo "prepared: $SURFLO_ROOT (env $ENV_PREFIX, ckpt $SURFLO_ROOT/checkpoints/surflo_v0.pt)"

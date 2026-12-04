#!/bin/bash
# Surflo feed-forward reconstruction, one array task per scene. UNTESTED on the cluster until
# the Surflo build passes; see .claude/MEMORY/backend-surflo.md.
# Unlike recon.sbatch it reads the prepared dataset (images/ + masks/) directly: Surflo does its
# own pose estimation, so no SfM result or sparse/0 is needed.
# The augenblick CLI runs in the usual per-GPU env; Surflo itself runs as a subprocess in its own
# env (SURFLO_PYTHON) with compiled extensions, installed by scripts/surflo_{prepare,build}_pace.*.
# Env: SURFLO_DIR, SURFLO_PYTHON, SURFLO_CKPT (defaults below); PRESET, N_IMAGES for the run.
#SBATCH --job-name=surflo
#SBATCH --partition=ice-gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=64gb
#SBATCH --time=1:00:00
#SBATCH --array=0-5
#SBATCH --output=pace_slurm/logs/%x-%A_%a.out
#SBATCH --error=pace_slurm/logs/%x-%A_%a.err

set -euo pipefail

SLURM_DIR="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}/pace_slurm"
if [ ! -f "$SLURM_DIR/common.sh" ]; then
    echo "ERROR: cannot find common.sh at $SLURM_DIR; submit from the repo root" >&2
    exit 2
fi
# Surflo's gres/arch must match the compiled extensions (sm_90): use GPU=h100 or GPU=h200.
GPU="${GPU:-h100}"
source "$SLURM_DIR/common.sh"

export SURFLO_ROOT="${SURFLO_ROOT:-$HOME/scratch/surflo}"
export SURFLO_DIR="${SURFLO_DIR:-$SURFLO_ROOT/Surflo}"
export SURFLO_PYTHON="${SURFLO_PYTHON:-$SURFLO_ROOT/env-cu121/bin/python}"
export SURFLO_CKPT="${SURFLO_CKPT:-$SURFLO_ROOT/checkpoints/surflo_v0.pt}"
export HF_HOME="${HF_HOME:-$SURFLO_ROOT/hf}" HF_HUB_OFFLINE=1
# The module-loaded system CUDA must not leak into Surflo's own torch/nvcc.
unset CUDA_HOME CUDA_PATH

PRESET="${PRESET:-default}"
N_IMAGES="${N_IMAGES:-16}"

discover_scenes
select_scene
OUT="$RESULT_ROOT/$SCENE_NAME/surflo-$PRESET-n$N_IMAGES"

echo "scene      : $SCENE_NAME ($SCENE_INDEX of ${#SCENES[@]})"
echo "backend    : surflo preset=$PRESET n_images=$N_IMAGES"
echo "input      : $SCENE"
echo "output     : $OUT"

for p in "$SURFLO_DIR/scripts/infer.py" "$SURFLO_PYTHON" "$SURFLO_CKPT"; do
    [ -e "$p" ] || { echo "ERROR: missing $p (run scripts/surflo_prepare_pace.sh first)" >&2; exit 2; }
done

mkdir -p "$OUT"
start_timing "$SCENE_NAME" "$N_IMAGES"
augenblick recon surflo --scene "$SCENE" --output "$OUT" \
    --preset "$PRESET" --n_images "$N_IMAGES" "$@"

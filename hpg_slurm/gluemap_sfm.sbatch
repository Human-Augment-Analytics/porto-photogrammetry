#!/bin/bash
# GLUEMAP -> COLMAP (vggt backbone) for every scene under DATA_ROOT, one array task per scene.
# Usage: sbatch hpg_slurm/gluemap_sfm.sbatch [extra flags]
# One scene: sbatch --array=N ...   (N indexes the sorted scene list)
# B200 only. If arthur.porto has no B200 free: sbatch --account=arthur.porto-phenomics ...
#SBATCH --job-name=gluemap-sfm
#SBATCH --account=arthur.porto
#SBATCH --partition=hpg-b200
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus=1
#SBATCH --mem=96gb
#SBATCH --time=6:00:00
#SBATCH --array=0-75%8
#SBATCH --output=hpg_slurm/logs/%x-%A_%a.out
#SBATCH --error=hpg_slurm/logs/%x-%A_%a.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=srizvi63@gatech.edu

# Own set -e: common.sh's is moot if the source itself fails.
set -euo pipefail

# Slurm runs this from /var/spool, so $0 cannot find the repo; use the submit dir.
SLURM_DIR="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}/hpg_slurm"
if [ ! -f "$SLURM_DIR/common.sh" ]; then
    echo "ERROR: cannot find common.sh at $SLURM_DIR; submit from the repo root" >&2
    exit 2
fi
# GLUEMAP is built only into the B200 env; common.sh defaults to rtx6000.
GPU="${GPU:-b200}"
source "$SLURM_DIR/common.sh"

# SFM_TAG names the output dir and timing method, so differently-flagged runs coexist.
SFM_TAG="${SFM_TAG:-gluemap}"

discover_scenes
select_scene
OUT="$RESULT_ROOT/$SCENE_NAME/$SFM_TAG"
mkdir -p "$OUT"

N_IMAGES=$(ls -1 "$SCENE/images" 2>/dev/null | wc -l)
N_MASKS=$( (ls -1 "$SCENE/masks" 2>/dev/null || true) | wc -l)

echo "scene      : $SCENE_NAME ($SCENE_INDEX of ${#SCENES[@]}) -> $OUT"
echo "images     : $N_IMAGES"
echo "work dir   : ${TMPDIR:-/tmp} (node-local; GLUEMAP's SQLite databases SIGBUS on Lustre)"

# Machine-readable marker for log scraping; keep the prefix and fields stable.
echo "SCENE_INFO scene=$SCENE_NAME sfm=$SFM_TAG images=$N_IMAGES masks=$N_MASKS"

# One CSV row per scene, written even if the job dies.
start_timing "$SCENE_NAME" "$N_IMAGES" "$SFM_TAG"

augenblick sfm gluemap --scene "$SCENE" --output "$OUT" "$@"

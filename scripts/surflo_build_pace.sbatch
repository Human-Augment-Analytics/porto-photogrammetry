#!/bin/bash
# Compile Surflo's CUDA extensions against the env made by surflo_prepare_pace.sh, then verify.
# H100/H200 are sm_90, supported by every CUDA family Surflo ships (not Blackwell).
#SBATCH --job-name=surflo-build
#SBATCH --partition=ice-gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4  # GPU nodes are CPU-starved (often 2-12 of 64 cores free); 8 left the job pending for hours
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=64gb
#SBATCH --time=2:00:00
#SBATCH --output=surflo-build-%j.out
#SBATCH --error=surflo-build-%j.err

set -eo pipefail  # no -u: conda activate hooks read unset vars

SURFLO_ROOT="${SURFLO_ROOT:-$HOME/scratch/surflo}"
CUDA_FAMILY="${CUDA_FAMILY:-cu121}"
CONDA_SH="${CONDA_SH:-/usr/local/pace-apps/manual/packages/anaconda3/2023.03/etc/profile.d/conda.sh}"
ENV_PREFIX="$SURFLO_ROOT/env-$CUDA_FAMILY"

source "$CONDA_SH"
conda activate "$ENV_PREFIX"
cd "$SURFLO_ROOT/Surflo"

# The conda hook pins CUDA_HOME to the env's own nvcc so rebuilds match torch.
bash install/activate_cuda.sh
conda deactivate
conda activate "$ENV_PREFIX"

# conda gcc cannot find cc1plus on PACE (prefix relocation), use the system Spack gcc 12.3 as host compiler
module load gcc/12.3.0 2>/dev/null || true
export CC=$(command -v gcc) CXX=$(command -v g++)
export NVCC_PREPEND_FLAGS="-ccbin $CXX"
export MAX_JOBS="${SLURM_CPUS_PER_TASK:-4}"  # parallel nvcc/ninja compiles
# A100/A30 8.0, A40/RTX A6000 8.6, L40S 8.9, H100/H200 9.0. A 9.0-only build launches no kernels on L40S
# and fails later with a nonsense "CUDA out of memory. Tried to allocate 67371012 GiB".
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.0;8.6;8.9;9.0}"
export HF_HOME="$SURFLO_ROOT/hf"
nvidia-smi --query-gpu=name,memory.total --format=csv
bash install/build_extensions.sh --all
python install/verify_install.py --check-isolation

#!/bin/bash
# Setup for NVIDIA B200 (compute capability 10.0) — the repo's original target.
# CUDA 13.0 toolkit / torch 2.9.1 (cu130 wheels). Not cu129: the torchvision 0.24.1+cu129
# wheel ships kernels only up to sm_90, so its CUDA ops (deform_conv2d, used by LightGlue's
# ALIKED in VGGT --use_ba) fail on sm_100; the cu130 wheel carries sm_100. The toolkit must
# match torch's CUDA, or source builds (pytorch3d first) refuse to compile.
# Override CUDA_MODULE if your site uses a different module name.
set -euo pipefail
export GPU_LABEL="B200"
export GPU_ARCH="10.0"
export CUDA_MODULE="${CUDA_MODULE:-cuda/13.0.2}"
export TORCH_SPEC="torch==2.9.1 torchvision==0.24.1"
export TORCH_INDEX_URL="https://download.pytorch.org/whl/cu130"
export NUMPY_GENERATION="2"
exec bash "$(dirname "${BASH_SOURCE[0]}")/setup_common.sh"

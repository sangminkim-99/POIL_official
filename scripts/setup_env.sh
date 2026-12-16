#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

ENV_NAME="${ENV_NAME:-poil}"
BENCHMARK_ONLY=0
[[ "${1:-}" == "--benchmark-only" ]] && BENCHMARK_ONLY=1

source "$(conda info --base)/etc/profile.d/conda.sh"
conda env list | awk '{print $1}' | grep -qx "$ENV_NAME" || conda create -n "$ENV_NAME" python=3.11 -y
conda activate "$ENV_NAME"

pip install -r requirements.txt
if [[ "$BENCHMARK_ONLY" -eq 0 ]]; then
    pip install open3d transformers accelerate timm kornia hydra-core viser huggingface_hub gdown
    pip install "git+https://github.com/facebookresearch/sam2.git"
fi
echo "Done. Activate with: conda activate $ENV_NAME"

#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TARGET="$ROOT_DIR/third_party/graspnet-baseline"
mkdir -p "$ROOT_DIR/third_party" "$ROOT_DIR/checkpoints/graspnet"

[[ -d "$TARGET/.git" ]] || git clone https://github.com/graspnet/graspnet-baseline.git "$TARGET"
pip install -r "$TARGET/requirements.txt" graspnetAPI
(cd "$TARGET/pointnet2" && python setup.py install)
(cd "$TARGET/knn" && python setup.py install)
echo "Done. Place checkpoint-rs.tar at checkpoints/graspnet/checkpoint-rs.tar"

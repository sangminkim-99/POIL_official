#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

WITH_IP=0; FORCE=0
for arg in "$@"; do
    case "$arg" in
        --with-ip) WITH_IP=1 ;;
        --force)   FORCE=1 ;;
    esac
done

dl() {
    local url="$1" dst="$2"
    mkdir -p "$(dirname "$dst")"
    [[ -f "$dst" && "$FORCE" -eq 0 ]] && { echo "[skip] $dst"; return 0; }
    curl -fL --retry 3 -o "$dst.tmp" "$url" && mv "$dst.tmp" "$dst"
}

dl "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_small.pt" \
   "checkpoints/sam2/sam2.1_hiera_small.pt"
dl "https://huggingface.co/ethz-vlg/mvtracker/resolve/main/mvtracker_200000_june2025.pth" \
   "checkpoints/mvtracker/mvtracker_200000_june2025.pth"

if [[ "$WITH_IP" -eq 1 && ( ! -f checkpoints/instant_policy/model.pt || "$FORCE" -eq 1 ) ]]; then
    mkdir -p checkpoints/instant_policy
    TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
    (cd "$TMP" && gdown --folder "https://drive.google.com/drive/folders/1hfyQ0DhZ8sCLrrH7dmE4WLMIibxZGVpI?usp=sharing")
    mv "$(find "$TMP" -name model.pt | head -n 1)" checkpoints/instant_policy/model.pt
fi

for p in \
    checkpoints/sam2/sam2.1_hiera_small.pt \
    checkpoints/mvtracker/mvtracker_200000_june2025.pth \
    checkpoints/instant_policy/model.pt \
    checkpoints/graspnet/checkpoint-rs.tar \
    checkpoints/benchmark/{pick_place,insertion,shelf_relocation,handbag_hanging}/point_policy_{1,50}demo/point_policy_final.pt; do
    [[ -f "$p" ]] && printf "[OK]      %s\n" "$p" || printf "[MISSING] %s\n" "$p"
done

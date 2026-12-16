#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PYTHON="${PYTHON:-python}"
N_EVAL="${N_EVAL:-100}"
SEED="${SEED:-123}"
WORKERS="${WORKERS:-1}"
# shellcheck disable=SC2206
METHODS_ARR=(${METHODS:-bcsdm pp1 pp50})

mkdir -p "$ROOT_DIR/results/table2"
LOG_FILE="$ROOT_DIR/results/table2/table2_$(date +%Y%m%d_%H%M%S).txt"

"$PYTHON" -m benchmark.reproduce_table2 \
    --methods "${METHODS_ARR[@]}" \
    --n-eval "$N_EVAL" --seed "$SEED" --workers "$WORKERS" \
    "$@" 2>&1 | tee "$LOG_FILE"

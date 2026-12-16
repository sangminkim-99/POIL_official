#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PYTHON="${PYTHON:-python}"
IP_PYTHON="${IP_PYTHON:-$PYTHON}"
N_EVAL="${N_EVAL:-100}"
SEED="${SEED:-123}"
WORKERS="${WORKERS:-1}"

PY_VER="$("$IP_PYTHON" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
if [[ "$PY_VER" != "3.10" ]]; then
    echo "ERROR: Instant Policy requires Python 3.10, got $PY_VER (set IP_PYTHON=...)." >&2
    exit 1
fi

mkdir -p "$ROOT_DIR/results/table2"
LOG_FILE="$ROOT_DIR/results/table2/table2_ip_$(date +%Y%m%d_%H%M%S).txt"

"$PYTHON" -m benchmark.reproduce_table2 \
    --methods ip --n-eval "$N_EVAL" --seed "$SEED" --workers "$WORKERS" \
    --ip-python "$IP_PYTHON" "$@" 2>&1 | tee "$LOG_FILE"

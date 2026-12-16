#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

if [[ $# -lt 1 ]]; then
    echo "Usage: $0 <pick_place|insertion|shelf_relocation|handbag_hanging> [bcsdm|pp1|pp50|ip] [far|near] [args...]"
    exit 1
fi

TASK="$1"
METHOD="${2:-bcsdm}"
REGIME="${3:-far}"
shift $(( $# >= 3 ? 3 : $# ))

PYTHON="${PYTHON:-python}"
IP_PYTHON="${IP_PYTHON:-$PYTHON}"
CMD_ARGS=(--demo-npz "$ROOT_DIR/data/benchmark/${TASK}/demo_trajectories_1demo.npz" --seed 123)

case "$METHOD" in
    bcsdm) PY_BIN="$PYTHON"; CMD_ARGS+=(--method bcsdm --eta 15.0) ;;
    pp1)   PY_BIN="$PYTHON"; CMD_ARGS+=(--method point_policy --checkpoint "$ROOT_DIR/checkpoints/benchmark/${TASK}/point_policy_1demo/point_policy_final.pt") ;;
    pp50)  PY_BIN="$PYTHON"; CMD_ARGS+=(--method point_policy --checkpoint "$ROOT_DIR/checkpoints/benchmark/${TASK}/point_policy_50demo/point_policy_final.pt") ;;
    ip)    PY_BIN="$IP_PYTHON"; CMD_ARGS+=(--method instant_policy --checkpoint "$ROOT_DIR/checkpoints/instant_policy/model.pt") ;;
    *)     echo "Unknown method: $METHOD" >&2; exit 1 ;;
esac

[[ "$TASK" != "handbag_hanging" ]] && CMD_ARGS+=(--velocity-control --max-lin-vel 0.3 --max-ang-vel 3.0)
[[ "$REGIME" == "far" ]] && CMD_ARGS+=(--wide-eval)

exec "$PY_BIN" -m "benchmark.tasks.${TASK}.run" "${CMD_ARGS[@]}" "$@"

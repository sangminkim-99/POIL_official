#!/usr/bin/env bash
set -euo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

PYTHON="${PYTHON:-python}"
FORCE=0
[[ "${1:-}" == "--force" ]] && FORCE=1
export MUJOCO_GL="${MUJOCO_GL:-egl}"

rec() {
    local out="$1"; shift
    [[ -d "$out/frames" && "$FORCE" -eq 0 ]] && { echo "[skip] $out"; return 0; }
    "$PYTHON" "$@" --record-demo "$out"
}

rec data/end2end/grasp_invariance/demo \
    end2end/grasp_invariance/mug_rack_waypoint_demo.py --scene scene.xml --tcp-offset 0.1524
rec data/end2end/goal_transfer/cube_box/demo \
    end2end/goal_transfer/waypoint_demo.py --scene cube_box_short
rec data/end2end/goal_transfer/mug_rack/demo \
    end2end/goal_transfer/waypoint_demo.py --scene mug_rack_straight
rec data/end2end/goal_transfer/plate_rack/demo \
    end2end/goal_transfer/waypoint_demo.py --scene plate_rack_vertical

#!/usr/bin/env bash
set -euo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
exec "${PYTHON:-python}" end2end/run_example.py --task goal_cube_box --grasp-mode "${GRASP_MODE:-cached}" "$@"

#!/usr/bin/env bash
set -euo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
exec "${PYTHON:-python}" end2end/run_example.py --task grasp_invariance --grasp-mode "${GRASP_MODE:-cached}" "$@"

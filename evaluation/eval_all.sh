#!/usr/bin/env bash
set -euo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

bash evaluation/eval_table2.sh
bash evaluation/eval_mug_hanging.sh "$@"
bash evaluation/eval_goal_transfer_all.sh "$@"

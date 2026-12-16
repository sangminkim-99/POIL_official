#!/usr/bin/env bash
set -euo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

declare -A STATUS
FAIL=0
for task in cube_box mug_rack plate_rack; do
    if bash "evaluation/eval_goal_${task}.sh" "$@"; then
        STATUS["$task"]="PASS"
    else
        STATUS["$task"]="FAIL"
        FAIL=1
    fi
done

printf "\n%-16s | %-6s\n" "Task" "Status"
printf "%s\n" "-------------------------"
for task in cube_box mug_rack plate_rack; do
    printf "%-16s | %-6s\n" "goal_${task}" "${STATUS[$task]}"
done
exit "$FAIL"

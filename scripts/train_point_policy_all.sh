#!/usr/bin/env bash
set -euo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

PYTHON="${PYTHON:-python}"
TOTAL_STEPS="${TOTAL_STEPS:-10000}"
# shellcheck disable=SC2206
TASKS_ARR=(${TASKS:-pick_place insertion shelf_relocation handbag_hanging})

for task in "${TASKS_ARR[@]}"; do
    NPZ_1="data/benchmark/${task}/demo_trajectories_1demo.npz"
    NPZ_50="data/benchmark/${task}/demo_trajectories_50demo.npz"
    [[ -f "$NPZ_50" ]] || "$PYTHON" -m "benchmark.tasks.${task}.demo_generator" --n-demos 50 --seed 42 --output "$NPZ_50"

    for nd in 1 50; do
        NPZ="$NPZ_1"; [[ "$nd" == "50" ]] && NPZ="$NPZ_50"
        PKL="results/benchmark/${task}/point_policy_${nd}demo.pkl"
        OUT="checkpoints/benchmark/${task}/point_policy_${nd}demo"
        mkdir -p "$(dirname "$PKL")" "$OUT"
        "$PYTHON" -m benchmark.generate_point_policy_data --demo-npz "$NPZ" --output "$PKL"
        "$PYTHON" -m benchmark.train_point_policy --data "$PKL" --output-dir "$OUT" --total-steps "$TOTAL_STEPS"
    done
done

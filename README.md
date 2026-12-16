# POIL: Point-based One-Shot Imitation Learning with Stable Dynamical Systems

Official simulation code for **POIL** ([Project Page](https://sangminkim-99.github.io/poil/) | [arXiv](https://arxiv.org/abs/2609.30404)).

- **`poil/bcsdm/`**: Shared Point-set BCSDM controller used across both the 4-task benchmark and end-to-end MuJoCo + MVTracker runs.
- **`benchmark/`**: 4-task control benchmark (Table II) comparing Point-set BCSDM, Point Policy, and Instant Policy.
- **`end2end/`**: End-to-end grasp-invariance mug hanging (Fig. 7b) and 3 goal-geometry transfer tasks with clicked correspondences `.npy` (Fig. 8).
- **`evaluation/` & `scripts/`**: One-command setup, download, demo recording, and reproduction scripts.

## Quickstart

```bash
bash scripts/setup_env.sh
conda activate poil
bash scripts/download_checkpoints.sh
bash scripts/record_end2end_demos.sh
bash evaluation/eval_all.sh --headless
```

## Setup

```bash
bash scripts/setup_env.sh                     # Core + perception env (or --benchmark-only)
bash scripts/setup_graspnet.sh                # Optional: open-source graspnet-baseline (license-free)
bash scripts/download_checkpoints.sh          # SAM 2.1 + MVTracker (add --with-ip for Instant Policy)
bash scripts/record_end2end_demos.sh          # Regenerate 4 MuJoCo multi-view RGB-D demos
bash scripts/train_point_policy_all.sh        # Optional: re-train Point Policy 1/50-demo checkpoints
```

## 1. Table II — 4-Task Control Benchmark

```bash
bash evaluation/eval_table2.sh                                                   # BCSDM + Point Policy (1 & 50 demos)
IP_PYTHON=/path/to/ip_env/bin/python bash evaluation/eval_table2_ip.sh           # Instant Policy (Python 3.10)
bash evaluation/eval_benchmark_single.sh insertion bcsdm far --n-eval 3 --viewer # Single task with viewer
```

## 2. End-to-End Mug Hanging (Fig. 7b)

Upright mug demo → side-lying target mug with Rex-Omni + SAM2 + MVTracker + Point-set BCSDM:

```bash
bash evaluation/eval_mug_hanging.sh                          # MuJoCo viewer + cached grasp
GRASP_MODE=geometric bash evaluation/eval_mug_hanging.sh     # Open-source geometric grasp server
GRASP_MODE=graspnet bash evaluation/eval_mug_hanging.sh      # Open-source graspnet-baseline server
```
*(Add `--headless` for offscreen EGL runs.)*

## 3. End-to-End Goal-Geometry Transfer (Fig. 8)

Clicked correspondences (`user_correspondence.npy`, shape `(K, 2, 3)`) are included for all 3 tasks:

| Task | Goal Change | Clicked Correspondences | Command |
|---|---|---|---|
| `goal_cube_box` | Short → Tall box | `data/end2end/goal_transfer/cube_box/oareg/images/user_correspondence.npy` | `bash evaluation/eval_goal_cube_box.sh` |
| `goal_mug_rack` | Straight → L-hook rod | `data/end2end/goal_transfer/mug_rack/oareg/images/user_correspondence.npy` | `bash evaluation/eval_goal_mug_rack.sh` |
| `goal_plate_rack` | Vertical → 30°-tilted slot | `data/end2end/goal_transfer/plate_rack/oareg/images/user_correspondence.npy` | `bash evaluation/eval_goal_plate_rack.sh` |

Run all 3 sequentially: `bash evaluation/eval_goal_transfer_all.sh --headless`.

## Disclaimer

This README is AI-generated. Please submit an issue if you find any problem.

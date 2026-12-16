#!/usr/bin/env python3
"""One-command launcher for POIL end-to-end MuJoCo + MVTracker + Point-set BCSDM examples.

Supported tasks (Paper Sec. IV-C):
  - grasp_invariance : Upright mug demo -> side-lying mug hanging (Fig. 7b)
  - goal_cube_box    : Short box demo -> tall box target via clicked-point OAReg + TPS (Fig. 8)
  - goal_mug_rack    : Straight rod demo -> L-hook rod target via clicked-point OAReg + TPS (Fig. 8)
  - goal_plate_rack  : Vertical slot demo -> tilted slot target via clicked-point OAReg + TPS (Fig. 8)

Grasp modes (--grasp-mode):
  - geometric (default): Open-source, zero-compile antipodal grasp server
  - graspnet           : Open-source graspnet-baseline server (requires checkpoint-rs.tar)
  - cached             : Reuses verified selected_grasp.npz (tests MVTracker + transfer + BCSDM directly)

Usage:
    python end2end/run_example.py --task grasp_invariance --grasp-mode cached --headless
    python end2end/run_example.py --task grasp_invariance --grasp-mode geometric --headless
    python end2end/run_example.py --task goal_mug_rack --grasp-mode cached --headless
"""

import argparse
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

TASK_SPECS = {
    "grasp_invariance": {
        "sim_cmd": [
            "end2end/grasp_invariance/run_sim.py",
            "--scene", "scene.xml",
            "--sim-config", "end2end/grasp_invariance/sim_config.yaml",
            "--lying", "--mug-x", "0.45", "--mug-yaw", "229.306",
            "--fps", "10",
        ],
        "config": "end2end/grasp_invariance/configs/grasp_invariance.yaml",
        "cached_grasp": "data/end2end/grasp_invariance/cached/selected_grasp.npz",
    },
    "goal_cube_box": {
        "sim_cmd": [
            "end2end/goal_transfer/run_sim.py",
            "--scene", "scene_cube_box_tall.xml",
            "--fps", "10",
        ],
        "config": "end2end/goal_transfer/configs/cube_box.yaml",
        "cached_grasp": "data/end2end/goal_transfer/cube_box/cached/selected_grasp.npz",
    },
    "goal_mug_rack": {
        "sim_cmd": [
            "end2end/goal_transfer/run_sim.py",
            "--scene", "scene_mug_rack_L.xml",
            "--fps", "10",
        ],
        "config": "end2end/goal_transfer/configs/mug_rack.yaml",
        "cached_grasp": "data/end2end/goal_transfer/mug_rack/cached/selected_grasp.npz",
    },
    "goal_plate_rack": {
        "sim_cmd": [
            "end2end/goal_transfer/run_sim.py",
            "--scene", "scene_plate_rack_tilted.xml",
            "--fps", "10",
        ],
        "config": "end2end/goal_transfer/configs/plate_rack.yaml",
        "cached_grasp": "data/end2end/goal_transfer/plate_rack/cached/selected_grasp.npz",
    },
}


def main():
    parser = argparse.ArgumentParser(description="Run POIL end-to-end simulation example")
    parser.add_argument("--task", required=True, choices=list(TASK_SPECS.keys()))
    parser.add_argument("--grasp-mode", choices=["geometric", "graspnet", "cached"], default="geometric")
    parser.add_argument("--graspnet-root", type=str, default="third_party/graspnet-baseline")
    parser.add_argument("--graspnet-checkpoint", type=str, default="checkpoints/graspnet/checkpoint-rs.tar")
    parser.add_argument("--graspnet-python", type=str, default=sys.executable,
                        help="Python executable for graspnet-baseline server")
    parser.add_argument("--headless", action="store_true", help="Run MuJoCo headless (EGL)")
    parser.add_argument("--auto-exit", action="store_true", help="Exit automatically after convergence")
    parser.add_argument("--output", type=str, default=None, help="Output directory")
    parser.add_argument("--extra-pipeline-args", nargs="*", default=[])
    args = parser.parse_args()

    spec = TASK_SPECS[args.task]
    out_dir = Path(args.output or f"results/end2end/{args.task}")
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.grasp_mode == "cached":
        src_grasp = ROOT / spec["cached_grasp"]
        if not src_grasp.exists():
            raise FileNotFoundError(f"Cached grasp not found: {src_grasp}")
        shutil.copy2(src_grasp, out_dir / "selected_grasp.npz")
        print(f"[run_example] Copied cached grasp -> {out_dir / 'selected_grasp.npz'}")

    env = os.environ.copy()
    if args.headless:
        env.setdefault("MUJOCO_GL", "egl")

    procs = []
    try:
        # 1. Launch MuJoCo sim driver (writes end2end/configs/sim_config.yaml)
        sim_cmd = [sys.executable, *spec["sim_cmd"]]
        if args.headless:
            sim_cmd.append("--headless")
        sim_log = open(out_dir / "sim.log", "w")
        print(f"[run_example] Starting sim: {' '.join(sim_cmd)}")
        p_sim = subprocess.Popen(sim_cmd, cwd=str(ROOT), env=env, stdout=sim_log, stderr=subprocess.STDOUT)
        procs.append(("sim", p_sim, sim_log))

        # Wait for sim_config.yaml to be written
        sim_cfg_path = ROOT / "end2end" / "configs" / "sim_config.yaml"
        for _ in range(60):
            if sim_cfg_path.exists() and p_sim.poll() is None:
                break
            time.sleep(0.5)
        time.sleep(1.5)
        if p_sim.poll() is not None:
            raise RuntimeError(f"Sim exited early (code {p_sim.returncode}); check {out_dir / 'sim.log'}")

        # 2. Launch open-source grasp server if needed
        if args.grasp_mode in ("geometric", "graspnet"):
            g_py = args.graspnet_python if args.grasp_mode == "graspnet" else sys.executable
            g_cmd = [
                g_py, "-m", "poil.grasp.grasp_server",
                "--backend", args.grasp_mode,
                "--config", str(sim_cfg_path),
            ]
            if args.grasp_mode == "graspnet":
                g_cmd += [
                    "--graspnet-root", args.graspnet_root,
                    "--checkpoint", args.graspnet_checkpoint,
                ]
            g_log = open(out_dir / "grasp_server.log", "w")
            print(f"[run_example] Starting grasp server ({args.grasp_mode}): {' '.join(g_cmd)}")
            p_grasp = subprocess.Popen(g_cmd, cwd=str(ROOT), env=env, stdout=g_log, stderr=subprocess.STDOUT)
            procs.append(("grasp_server", p_grasp, g_log))
            time.sleep(2.0)

        # 3. Run POIL closed-loop pipeline (MVTracker + Point-set BCSDM)
        pipe_cmd = [
            sys.executable, "-m", "poil.pipeline.run_pipeline",
            "--config", spec["config"],
            "--auto-start",
            *(["--auto-exit"] if (args.headless or args.auto_exit) else []),
            "--output", str(out_dir),
            *args.extra_pipeline_args,
        ]
        print(f"[run_example] Starting pipeline: {' '.join(pipe_cmd)}")
        res = subprocess.run(pipe_cmd, cwd=str(ROOT), env=env)
        print(f"[run_example] Pipeline finished with exit code {res.returncode}")
        if not args.headless and args.auto_exit and res.returncode == 0:
            time.sleep(5.0)
        sys.exit(res.returncode)
    finally:
        for name, p, fh in reversed(procs):
            if p.poll() is None:
                p.send_signal(signal.SIGINT)
                try:
                    p.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    p.kill()
            fh.close()


if __name__ == "__main__":
    main()

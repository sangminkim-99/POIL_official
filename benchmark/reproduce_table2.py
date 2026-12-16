#!/usr/bin/env python3
"""Reproduce Table II of POIL (Sec. IV-B: Pose-Robust Control with Point-set BCSDM).

Evaluates all 4 simulation tasks (PnP Cube, Mug Insertion, Reshelving, Hanging Bag)
across Near and Far initial-pose regimes for:
  - Point-set BCSDM (Ours, 1 demo)
  - Point Policy (1 demo & 50 demos)
  - Instant Policy (1 demo; runs under --ip-python for Python 3.10 ABI)

Usage:
    python -m benchmark.reproduce_table2 --n-eval 100
    python -m benchmark.reproduce_table2 --methods bcsdm pp1 pp50 --n-eval 100
    python -m benchmark.reproduce_table2 --methods ip --ip-python /path/to/ip_env/bin/python
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

TASKS = [
    ("pick_place", "PnP Cube", True),
    ("insertion", "Mug Insert.", True),
    ("shelf_relocation", "Reshelving", True),
    ("handbag_hanging", "Hanging Bag", False),
]

PAPER_TABLE2 = {
    "pp1":   {"pick_place": (100, 54), "insertion": (33, 25), "shelf_relocation": (71, 31), "handbag_hanging": (51, 45)},
    "pp50":  {"pick_place": (100, 100), "insertion": (100, 84), "shelf_relocation": (100, 57), "handbag_hanging": (100, 100)},
    "ip":    {"pick_place": (100, 100), "insertion": (0, 0), "shelf_relocation": (4, 3), "handbag_hanging": (23, 19)},
    "bcsdm": {"pick_place": (100, 100), "insertion": (100, 100), "shelf_relocation": (100, 100), "handbag_hanging": (100, 100)},
}


def run_cell(task: str, method_key: str, regime: str, use_velctrl: bool,
             n_eval: int, seed: int, py_main: str, py_ip: str, eta: float) -> float:
    python_exe = py_ip if method_key == "ip" else py_main
    demo_npz = str(ROOT / "data" / "benchmark" / task / "demo_trajectories_1demo.npz")

    if method_key == "bcsdm":
        method_arg = "bcsdm"
        ckpt_args = ["--eta", str(eta)]
    elif method_key == "pp1":
        method_arg = "point_policy"
        ckpt = str(ROOT / "checkpoints" / "benchmark" / task / "point_policy_1demo" / "point_policy_final.pt")
        ckpt_args = ["--checkpoint", ckpt]
    elif method_key == "pp50":
        method_arg = "point_policy"
        ckpt = str(ROOT / "checkpoints" / "benchmark" / task / "point_policy_50demo" / "point_policy_final.pt")
        ckpt_args = ["--checkpoint", ckpt]
    elif method_key == "ip":
        method_arg = "instant_policy"
        ckpt = str(ROOT / "checkpoints" / "instant_policy" / "model.pt")
        ckpt_args = ["--checkpoint", ckpt]
    else:
        raise ValueError(method_key)

    cmd = [
        python_exe, "-m", f"benchmark.tasks.{task}.run",
        "--method", method_arg,
        "--demo-npz", demo_npz,
        "--n-eval", str(n_eval),
        "--seed", str(seed),
        "--save-suffix", f"_{method_key}_{regime}_n{n_eval}",
        *ckpt_args,
    ]
    if use_velctrl:
        cmd += ["--velocity-control", "--max-lin-vel", "0.3", "--max-ang-vel", "3.0"]
    if regime == "far":
        cmd.append("--wide-eval")

    print(f"[RUN] {task:18s} | {method_key:5s} | {regime:4s} ...", flush=True)
    proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
    if proc.returncode != 0:
        print(proc.stdout[-1500:])
        print(proc.stderr[-1500:])
        raise RuntimeError(f"Failed: {' '.join(cmd)}")

    m = re.findall(r"Success rate:\s*\d+\s*/\s*\d+\s*\(([\d.]+)%\)", proc.stdout)
    if not m:
        print(proc.stdout[-1000:])
        raise RuntimeError(f"Could not parse success rate for {task}/{method_key}/{regime}")
    rate = float(m[-1])
    print(f"      -> {rate:5.1f}%", flush=True)
    return rate


def main():
    parser = argparse.ArgumentParser(description="Reproduce POIL Table II")
    parser.add_argument("--methods", nargs="+", default=["bcsdm", "pp1", "pp50", "ip"],
                        choices=["bcsdm", "pp1", "pp50", "ip"])
    parser.add_argument("--tasks", nargs="+", default=[t[0] for t in TASKS],
                        choices=[t[0] for t in TASKS])
    parser.add_argument("--n-eval", type=int, default=100)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--eta", type=float, default=15.0)
    parser.add_argument("--python", type=str, default=sys.executable,
                        help="Python executable for BCSDM & Point Policy")
    parser.add_argument("--ip-python", type=str, default=sys.executable,
                        help="Python 3.10 executable for Instant Policy (instant_policy.so)")
    parser.add_argument("--workers", type=int, default=1,
                        help="Number of concurrent evaluation jobs")
    args = parser.parse_args()

    selected_tasks = [t for t in TASKS if t[0] in args.tasks]
    results = {m: {} for m in args.methods}

    jobs = [
        (m, task, regime, use_velctrl)
        for m in args.methods
        for task, _, use_velctrl in selected_tasks
        for regime in ("near", "far")
    ]
    cell_out = {}
    if args.workers <= 1:
        for m, task, regime, use_velctrl in jobs:
            cell_out[(m, task, regime)] = run_cell(
                task, m, regime, use_velctrl, args.n_eval, args.seed,
                args.python, args.ip_python, args.eta,
            )
    else:
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            fut_map = {
                ex.submit(
                    run_cell, task, m, regime, use_velctrl, args.n_eval, args.seed,
                    args.python, args.ip_python, args.eta,
                ): (m, task, regime)
                for m, task, regime, use_velctrl in jobs
            }
            for fut in as_completed(fut_map):
                key = fut_map[fut]
                cell_out[key] = fut.result()

    for m in args.methods:
        for task, _, _ in selected_tasks:
            results[m][task] = (cell_out[(m, task, "near")], cell_out[(m, task, "far")])

    print("\n" + "=" * 96)
    print(f"Table II Reproduction (n_eval={args.n_eval}, seed={args.seed})  [Reproduced / Paper]")
    print("=" * 96)
    header = f"{'Policy':10s}"
    for _, label, _ in selected_tasks:
        header += f" | {label:^19s}"
    print(header)
    sub = f"{'':10s}"
    for _ in selected_tasks:
        sub += f" | {'Near':^8s}   {'Far':^8s}"
    print(sub)
    print("-" * 96)
    for m in args.methods:
        row = f"{m:10s}"
        for task, _, _ in selected_tasks:
            n_val, f_val = results[m][task]
            pn, pf = PAPER_TABLE2[m][task]
            row += f" | {n_val:4.0f}({pn:3d})  {f_val:4.0f}({pf:3d})"
        print(row)
    print("=" * 96)


if __name__ == "__main__":
    main()

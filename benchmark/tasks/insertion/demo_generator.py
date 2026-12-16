"""
Generate mug-onto-rod insertion demo trajectories.

Two-phase trajectory:
  1. Approach: random initial pose → rod entrance (lerp + slerp)
  2. Insert:  rod entrance → deep along rod (linear slide)

Usage:
    conda run -n mvtrack2control python -m benchmark.tasks.insertion.demo_generator [--viewer] [--n-demos 10] [--seed 42]
"""

import os
import argparse
import numpy as np

from poil.bcsdm.rigid_body import slerp, euler_to_quat

from benchmark.tasks.insertion.keypoints import (
    SMALL_MUG_KEYPOINTS,
    KEYPOINT_NAMES,
    ROBOT_LOCAL_KEYPOINTS,
    ROBOT_KEYPOINT_NAMES,
    ROD_OBJECT_WORLD_KEYPOINTS,
    OBJECT_KEYPOINT_NAMES,
    get_world_keypoints,
)
from benchmark.tasks.insertion.geometry import (
    ROD_ENTRANCE_POS,
    ROD_INSERT_POS,
    ROD_HEIGHT,
    ROD_TIP_Y,
    ROD_BASE_Y,
    ROD_RADIUS,
    Q_HANDLE_TOWARD_ROD,
    TRAIN_X_RANGE,
    TRAIN_Y_RANGE,
    TRAIN_Z,
    WIDE_X_RANGE,
    WIDE_Y_RANGE,
)


def lerp(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    return a + t * (b - a)


def generate_initial_poses(n: int, seed: int = 42):
    """Generate n initial poses inside the training distribution box.

    Pose 0 is the canonical reference at the center of the sampling box,
    yaw = 0 (so demo_0 is a deterministic anchor for distance-from-demo
    metrics). Poses 1..N-1 are RNG-sampled.
    """
    rng = np.random.default_rng(seed)
    canonical_x = 0.5 * (TRAIN_X_RANGE[0] + TRAIN_X_RANGE[1])
    canonical_y = 0.5 * (TRAIN_Y_RANGE[0] + TRAIN_Y_RANGE[1])
    poses = []
    for i in range(n):
        if i == 0:
            x, y, yaw = canonical_x, canonical_y, 0.0
        else:
            x = rng.uniform(*TRAIN_X_RANGE)
            y = rng.uniform(*TRAIN_Y_RANGE)
            yaw = rng.uniform(-np.pi, np.pi)
        pos = np.array([x, y, TRAIN_Z])
        quat = euler_to_quat(0, 0, yaw)
        poses.append((pos, quat))
    return poses


def generate_wide_eval_poses(n: int, seed: int = 123):
    """Generate n eval poses **outside** the training box.

    Samples from the wider ``WIDE_*_RANGE`` box via rejection. Yaw covers
    [-π, π] in training already, so this is spatial-OOD only.
    """
    rng = np.random.default_rng(seed)
    poses = []
    attempts = 0
    max_attempts = max(n * 200, 10000)
    while len(poses) < n:
        if attempts >= max_attempts:
            raise RuntimeError(
                "generate_wide_eval_poses: rejection sampling exhausted "
                "after %d attempts; outer box may be too narrow." % attempts
            )
        attempts += 1

        x = rng.uniform(*WIDE_X_RANGE)
        y = rng.uniform(*WIDE_Y_RANGE)

        in_train = (
            TRAIN_X_RANGE[0] <= x <= TRAIN_X_RANGE[1]
            and TRAIN_Y_RANGE[0] <= y <= TRAIN_Y_RANGE[1]
        )
        if in_train:
            continue

        yaw = rng.uniform(-np.pi, np.pi)
        pos = np.array([x, y, TRAIN_Z])
        quat = euler_to_quat(0, 0, yaw)
        poses.append((pos, quat))
    return poses


def generate_trajectory(start_pos, start_quat, dt=0.005,
                        approach_duration=2.0, insert_duration=1.5):
    """Three-phase trajectory:

    1. Pre-approach: hold start z (low, below rod), lerp XY to the rod-entrance
       XY, slerp yaw to ``Q_HANDLE_TOWARD_ROD``. Eliminates the collision the
       single-segment lerp had when the start XY put the mug's path through
       the rod's plane while it was rising.
    2. Lift: pure +Z translation from low-z up to ``ROD_ENTRANCE_POS``,
       holding XY and orientation.
    3. Insert: linear slide along +Y from rod entrance to ``ROD_INSERT_POS``.

    ``approach_duration`` is split 50/50 between phases 1 and 2.
    """
    all_pos, all_quat, all_times = [], [], []
    t = 0.0

    pre_approach_pos = np.array([
        ROD_ENTRANCE_POS[0], ROD_ENTRANCE_POS[1], 0.13
    ])

    n_pre = max(int(0.5 * approach_duration / dt), 1)
    for i in range(n_pre):
        alpha = i / n_pre
        pos = lerp(start_pos, pre_approach_pos, alpha)
        quat = slerp(start_quat, Q_HANDLE_TOWARD_ROD, alpha)
        all_pos.append(pos)
        all_quat.append(quat)
        all_times.append(t)
        t += dt

    n_lift = max(int(0.5 * approach_duration / dt), 1)
    for i in range(n_lift):
        alpha = i / n_lift
        pos = lerp(pre_approach_pos, ROD_ENTRANCE_POS, alpha)
        all_pos.append(pos)
        all_quat.append(Q_HANDLE_TOWARD_ROD.copy())
        all_times.append(t)
        t += dt

    n_insert = max(int(insert_duration / dt), 1)
    for i in range(n_insert):
        alpha = i / n_insert
        pos = lerp(ROD_ENTRANCE_POS, ROD_INSERT_POS, alpha)
        all_pos.append(pos)
        all_quat.append(Q_HANDLE_TOWARD_ROD.copy())
        all_times.append(t)
        t += dt

    all_pos.append(ROD_INSERT_POS.copy())
    all_quat.append(Q_HANDLE_TOWARD_ROD.copy())
    all_times.append(t)

    return np.array(all_times), np.array(all_pos), np.array(all_quat)


def generate_trajectory_approach_only(start_pos, start_quat, dt=0.005,
                                      approach_duration=2.0):
    """Approach-only: pre-approach + lift, ending at the rod entrance."""
    all_pos, all_quat, all_times = [], [], []
    t = 0.0

    pre_approach_pos = np.array([
        ROD_ENTRANCE_POS[0], ROD_ENTRANCE_POS[1], 0.13
    ])

    n_pre = max(int(0.5 * approach_duration / dt), 1)
    for i in range(n_pre):
        alpha = i / n_pre
        pos = lerp(start_pos, pre_approach_pos, alpha)
        quat = slerp(start_quat, Q_HANDLE_TOWARD_ROD, alpha)
        all_pos.append(pos)
        all_quat.append(quat)
        all_times.append(t)
        t += dt

    n_lift = max(int(0.5 * approach_duration / dt), 1)
    for i in range(n_lift):
        alpha = i / n_lift
        pos = lerp(pre_approach_pos, ROD_ENTRANCE_POS, alpha)
        all_pos.append(pos)
        all_quat.append(Q_HANDLE_TOWARD_ROD.copy())
        all_times.append(t)
        t += dt

    all_pos.append(ROD_ENTRANCE_POS.copy())
    all_quat.append(Q_HANDLE_TOWARD_ROD.copy())
    all_times.append(t)

    return np.array(all_times), np.array(all_pos), np.array(all_quat)


def record_keypoints(positions, quaternions):
    """Compute trajectories for object/robot/rod keypoints.

    * Object/handle (legacy ``KEYPOINT_NAMES``): mug-handle in world; used
      by BCSDM and the success criterion.
    * Robot (``ROBOT_KEYPOINT_NAMES``, ``robot_*`` prefix): same handle
      points re-exposed under prefixed names so the data classifier sends
      them to Point Policy's robot channel.
    * Rod (``OBJECT_KEYPOINT_NAMES``, ``object_*`` prefix): three fixed
      world-frame points along the rod axis — Point Policy's object channel.
    """
    T = len(positions)
    kp_trajs = {name: np.zeros((T, 3)) for name in KEYPOINT_NAMES}
    rkp_trajs = {name: np.zeros((T, 3)) for name in ROBOT_KEYPOINT_NAMES}
    okp_trajs = {name: np.tile(pt, (T, 1)).astype(float)
                 for name, pt in ROD_OBJECT_WORLD_KEYPOINTS.items()}
    for t in range(T):
        for name, pos in get_world_keypoints(positions[t], quaternions[t], SMALL_MUG_KEYPOINTS).items():
            kp_trajs[name][t] = pos
        for name, pos in get_world_keypoints(positions[t], quaternions[t], ROBOT_LOCAL_KEYPOINTS).items():
            rkp_trajs[name][t] = pos
    return kp_trajs, rkp_trajs, okp_trajs


def main():
    parser = argparse.ArgumentParser(description="Generate mug-rod insertion demos")
    parser.add_argument("--viewer", action="store_true", help="Launch MuJoCo viewer")
    parser.add_argument("--n-demos", type=int, default=10, help="Number of demo trajectories")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dt", type=float, default=0.005)
    parser.add_argument("--mode", type=str, default="full",
                        choices=["full", "approach"],
                        help="full: approach + insertion, approach: stop at rod entrance")
    parser.add_argument("--approach-duration", type=float, default=2.0,
                        help="Seconds spent on the approach phase (both modes).")
    parser.add_argument("--insert-duration", type=float, default=1.5,
                        help="Seconds spent on the insertion phase (full mode only).")
    parser.add_argument("--output", type=str, default=None,
                        help="Output npz path. Defaults to "
                             "results/benchmark/insertion/demo_trajectories[_approach][_<n>demo].npz")
    parser.add_argument("--load", type=str, default=None,
                        help="Skip generation; load demos from this npz and "
                             "open the viewer. Implies --viewer.")
    args = parser.parse_args()

    if args.load is not None:
        npz = np.load(args.load, allow_pickle=True)
        n_demos = int(npz["n_demos"])
        all_demos = []
        for i in range(n_demos):
            demo = {
                "object_positions":   npz[f"demo_{i}_object_positions"],
                "object_quaternions": npz[f"demo_{i}_object_quaternions"],
            }
            all_demos.append(demo)
        print("Loaded %d demos from %s" % (n_demos, args.load))
        replay_in_viewer(all_demos, args.dt)
        return

    os.makedirs("results/benchmark", exist_ok=True)

    initial_poses = generate_initial_poses(args.n_demos, seed=args.seed)
    print("Generated %d initial poses (mode=%s)" % (args.n_demos, args.mode))

    all_demos = []
    for i, (start_pos, start_quat) in enumerate(initial_poses):
        if args.mode == "approach":
            times, positions, quaternions = generate_trajectory_approach_only(
                start_pos, start_quat, dt=args.dt,
                approach_duration=args.approach_duration,
            )
        else:
            times, positions, quaternions = generate_trajectory(
                start_pos, start_quat, dt=args.dt,
                approach_duration=args.approach_duration,
                insert_duration=args.insert_duration,
            )
        kp_trajs, rkp_trajs, okp_trajs = record_keypoints(positions, quaternions)

        demo = {
            "times": times,
            "object_positions": positions,
            "object_quaternions": quaternions,
        }
        for name in KEYPOINT_NAMES:
            demo[name] = kp_trajs[name]
        for name in ROBOT_KEYPOINT_NAMES:
            demo[name] = rkp_trajs[name]
        for name in OBJECT_KEYPOINT_NAMES:
            demo[name] = okp_trajs[name]

        all_demos.append(demo)
        print("  Demo %d: start=(%.2f, %.2f, %.2f) yaw=%.1f deg, %d frames, %.2fs" % (
            i, start_pos[0], start_pos[1], start_pos[2],
            np.degrees(np.arctan2(2*(start_quat[0]*start_quat[3] + start_quat[1]*start_quat[2]),
                                   1 - 2*(start_quat[2]**2 + start_quat[3]**2))),
            len(times), times[-1],
        ))

    save_dict = {"n_demos": args.n_demos}
    for i, demo in enumerate(all_demos):
        for key, val in demo.items():
            save_dict["demo_%d_%s" % (i, key)] = val
    save_dict["rod_entrance_pos"] = ROD_ENTRANCE_POS
    save_dict["rod_insert_pos"] = ROD_INSERT_POS
    save_dict["rod_height"] = ROD_HEIGHT
    save_dict["rod_tip_y"] = ROD_TIP_Y
    save_dict["rod_base_y"] = ROD_BASE_Y
    save_dict["rod_radius"] = ROD_RADIUS
    # Explicit name lists so generate_point_policy_data knows which fields
    # to send to Point Policy's robot vs object channels.
    save_dict["robot_keypoint_names"] = np.array(ROBOT_KEYPOINT_NAMES)
    save_dict["object_keypoint_names"] = np.array(OBJECT_KEYPOINT_NAMES)

    if args.output is not None:
        save_path = args.output
    else:
        mode_suffix = "_approach" if args.mode == "approach" else ""
        save_path = "results/benchmark/insertion/demo_trajectories%s_%ddemo.npz" % (
            mode_suffix, args.n_demos
        )
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    np.savez(save_path, **save_dict)
    print("\nSaved: %s" % save_path)

    if args.viewer:
        replay_in_viewer(all_demos, args.dt)

    save_plot(all_demos)


def replay_in_viewer(all_demos, dt):
    """Replay all demo trajectories sequentially in MuJoCo viewer."""
    import time
    import mujoco
    import mujoco.viewer

    scene_path = os.path.join(os.path.dirname(__file__), "assets", "benchmark_scene.xml")
    model = mujoco.MjModel.from_xml_path(scene_path)
    data = mujoco.MjData(model)

    mug_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "mug")
    mug_jnt_id = model.body_jntadr[mug_body_id]
    qpos_adr = model.jnt_qposadr[mug_jnt_id]
    dof_adr = model.jnt_dofadr[mug_jnt_id]

    demo_idx = 0
    frame_idx = 0

    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            demo = all_demos[demo_idx]
            positions = demo["object_positions"]
            quaternions = demo["object_quaternions"]

            if frame_idx < len(positions):
                data.qpos[qpos_adr:qpos_adr+3] = positions[frame_idx]
                data.qpos[qpos_adr+3:qpos_adr+7] = quaternions[frame_idx]
                data.qvel[dof_adr:dof_adr+6] = 0.0
                frame_idx += 1
            else:
                time.sleep(0.5)
                demo_idx = (demo_idx + 1) % len(all_demos)
                frame_idx = 0
                print("Playing demo %d / %d" % (demo_idx, len(all_demos)))
                continue

            mujoco.mj_forward(model, data)
            viewer.sync()
            time.sleep(dt)


def save_plot(all_demos):
    """Save 3D trajectory plot of all demos."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")

    colors = plt.cm.tab10(np.linspace(0, 1, min(len(all_demos), 10)))
    for i, demo in enumerate(all_demos):
        pos = demo["object_positions"]
        c = colors[i % len(colors)]
        ax.plot(pos[:, 0], pos[:, 1], pos[:, 2], color=c, alpha=0.6, linewidth=1)
        ax.scatter(*pos[0], color=c, marker="o", s=30)
        ax.scatter(*pos[-1], color=c, marker="*", s=50)

    rod_ys = np.linspace(ROD_TIP_Y, ROD_BASE_Y, 20)
    ax.plot(np.zeros_like(rod_ys), rod_ys, np.full_like(rod_ys, ROD_HEIGHT),
            "k-", linewidth=4, label="rod")

    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    ax.set_title("Mug Insertion Demo Trajectories (o=start, *=end)")
    ax.legend()
    fig.tight_layout()
    fig.savefig("results/benchmark/insertion/demo_trajectories_plot.png", dpi=150)
    plt.close(fig)
    print("Saved: results/benchmark/insertion/demo_trajectories_plot.png")


if __name__ == "__main__":
    main()

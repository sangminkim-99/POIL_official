"""
Generate shelf-relocation demo trajectories.

The book starts upright on a lower shelf board inside an open-front
cubby and must end up inserted into a slot between four static books
on the top shelf. The trajectory is the five-waypoint route a human
would take:

    start -> PULL_OUT -> LIFT -> OVER_SLOT -> GOAL

Goal pose is identical for every demo (per design, up to the book's
180° yaw symmetry): the book centered in the slot, upright. Initial
pose varies in position (inside the bay) and yaw.

A naive end-pose-only policy fails in two ways here: a direct
interpolant ``start -> goal`` cuts through the top board's front edge,
AND a policy that does not resolve yaw before descent will collide
with the static flanking books.

Usage:
    conda run -n mvtrack2control python -m benchmark.tasks.shelf_relocation.demo_generator [--viewer] [--n-demos 10] [--seed 42]
"""

import os
import argparse
import numpy as np

from poil.bcsdm.rigid_body import slerp, euler_to_quat

from benchmark.tasks.shelf_relocation.keypoints import (
    BOOK_KEYPOINTS,
    KEYPOINT_NAMES,
    ROBOT_LOCAL_KEYPOINTS,
    ROBOT_KEYPOINT_NAMES,
    SHELF_OBJECT_WORLD_KEYPOINTS,
    OBJECT_KEYPOINT_NAMES,
    get_world_keypoints,
)
from benchmark.tasks.shelf_relocation.geometry import (
    GOAL_POS,
    GOAL_QUAT,
    PULL_OUT_Y,
    LIFT_Z,
    START_Z,
    TRAIN_X_RANGE,
    TRAIN_Y_RANGE,
    TRAIN_Z,
    WIDE_X_RANGE,
    WIDE_Y_RANGE,
    TOP_BOARD_TOP_Z,
    LOWER_SHELF_TOP_Z,
    SHELF_FRONT_Y,
    SHELF_LEFT_X,
    SHELF_RIGHT_X,
)


def lerp(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    return a + t * (b - a)


def generate_initial_poses(n: int, seed: int = 42):
    """Sample n in-distribution start poses on the lower shelf board.

    Pose 0 is the canonical reference at the center of the sampling box,
    yaw = 0. Poses 1..N-1 are RNG-sampled.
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
    """OOD eval starts: rejection-sampled outside the training box."""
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


def _segment(start_pos, end_pos, start_quat, end_quat, n_steps):
    """Linear pos / spherical quat interpolation, exclusive of endpoint."""
    pos_seg = []
    quat_seg = []
    for i in range(n_steps):
        alpha = i / n_steps
        pos_seg.append(lerp(start_pos, end_pos, alpha))
        quat_seg.append(slerp(start_quat, end_quat, alpha))
    return pos_seg, quat_seg


def _yaw_of(q):
    """Yaw (rotation about world Z) from a [w, x, y, z] quaternion."""
    return float(np.arctan2(2 * (q[0] * q[3] + q[1] * q[2]),
                            1 - 2 * (q[2] ** 2 + q[3] ** 2)))


def _nearest_yaw_goal(start_quat, goal_quat):
    """Pick the goal quaternion (yaw_goal or yaw_goal+π) that is closest
    to start_yaw in the wrapped sense. The book has 180° symmetry about
    its vertical axis, so either is a valid goal orientation; rotating
    the short way avoids passing through yaw = ±π/2 where the book's
    cover-to-cover axis aligns with the narrow slot direction and
    would collide with the flanking books on descent.
    """
    start_yaw = _yaw_of(start_quat)
    goal_yaw = _yaw_of(goal_quat)
    candidates = [goal_yaw, goal_yaw + np.pi]
    diffs = [(start_yaw - cand + np.pi) % (2 * np.pi) - np.pi for cand in candidates]
    best = int(np.argmin(np.abs(diffs)))
    return euler_to_quat(0, 0, candidates[best])


def generate_trajectory(start_pos, start_quat, dt=0.005,
                        pull_out_duration=1.0,
                        lift_duration=1.0,
                        over_top_duration=1.0,
                        place_duration=0.7):
    """Five-waypoint trajectory:

    W0 start  -> W1 PULL_OUT -> W2 LIFT -> W3 OVER_SLOT -> W4 GOAL

    Yaw is resolved across W0→W3 (one third per segment) so that the
    descent W3→W4 happens at the goal yaw — otherwise the book would
    rotate through orientations that collide with the static flanking
    books. The goal yaw is chosen as the nearer of {GOAL_QUAT,
    GOAL_QUAT rotated by π} since the book is 180°-symmetric.
    """
    w0_pos = np.asarray(start_pos, dtype=float)
    w0_quat = np.asarray(start_quat, dtype=float)

    aligned_goal_quat = _nearest_yaw_goal(w0_quat, GOAL_QUAT)

    # W1: pull straight out of the bay along -Y, same x and z as start.
    w1_pos = np.array([w0_pos[0], PULL_OUT_Y, w0_pos[2]])
    # W2: lift up in front of the shelf (clears the static books on top).
    w2_pos = np.array([w0_pos[0], PULL_OUT_Y, LIFT_Z])
    # W3: translate over to above the slot (at lift height).
    w3_pos = np.array([GOAL_POS[0], GOAL_POS[1], LIFT_Z])
    # W4: descend into the slot.
    w4_pos = GOAL_POS.copy()

    # Yaw resolved across the first three segments; segment 4 is pure
    # descent at the (aligned) goal yaw.
    q_thirds = [
        slerp(w0_quat, aligned_goal_quat, i / 3.0)
        for i in range(4)
    ]

    seg_specs = [
        (w0_pos, w1_pos, q_thirds[0], q_thirds[1], pull_out_duration),
        (w1_pos, w2_pos, q_thirds[1], q_thirds[2], lift_duration),
        (w2_pos, w3_pos, q_thirds[2], q_thirds[3], over_top_duration),
        (w3_pos, w4_pos, q_thirds[3], q_thirds[3], place_duration),
    ]

    all_pos, all_quat, all_times = [], [], []
    t = 0.0
    for s_pos, e_pos, s_q, e_q, dur in seg_specs:
        n_steps = max(int(dur / dt), 1)
        pos_seg, quat_seg = _segment(s_pos, e_pos, s_q, e_q, n_steps)
        all_pos.extend(pos_seg)
        all_quat.extend(quat_seg)
        for _ in range(n_steps):
            all_times.append(t)
            t += dt

    # Append the exact goal as the final frame (so success_fn matches).
    all_pos.append(w4_pos.copy())
    all_quat.append(q_thirds[3].copy())
    all_times.append(t)

    return np.array(all_times), np.array(all_pos), np.array(all_quat)


def record_keypoints(positions, quaternions):
    """Compute book-surface + shelf-landmark trajectories.

    Object/book (``KEYPOINT_NAMES``)          — book-surface FPS points in
                                                world (BCSDM tracking +
                                                success).
    Robot (``ROBOT_KEYPOINT_NAMES``)          — same book points under
                                                ``robot_*`` names (Point
                                                Policy robot channel).
    Shelf (``OBJECT_KEYPOINT_NAMES``)         — fixed world-frame anchors
                                                on the shelf (Point
                                                Policy object channel).
    """
    T = len(positions)
    kp_trajs = {name: np.zeros((T, 3)) for name in KEYPOINT_NAMES}
    rkp_trajs = {name: np.zeros((T, 3)) for name in ROBOT_KEYPOINT_NAMES}
    okp_trajs = {name: np.tile(pt, (T, 1)).astype(float)
                 for name, pt in SHELF_OBJECT_WORLD_KEYPOINTS.items()}
    for t in range(T):
        for name, pos in get_world_keypoints(positions[t], quaternions[t], BOOK_KEYPOINTS).items():
            kp_trajs[name][t] = pos
        for name, pos in get_world_keypoints(positions[t], quaternions[t], ROBOT_LOCAL_KEYPOINTS).items():
            rkp_trajs[name][t] = pos
    return kp_trajs, rkp_trajs, okp_trajs


def main():
    parser = argparse.ArgumentParser(description="Generate shelf-relocation demos")
    parser.add_argument("--viewer", action="store_true", help="Launch MuJoCo viewer")
    parser.add_argument("--n-demos", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dt", type=float, default=0.005)
    parser.add_argument("--pull-out-duration", type=float, default=1.0)
    parser.add_argument("--lift-duration", type=float, default=1.0)
    parser.add_argument("--over-top-duration", type=float, default=1.0)
    parser.add_argument("--place-duration", type=float, default=0.7)
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--load", type=str, default=None,
                        help="Skip generation; load demos from npz and "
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
    print("Generated %d initial poses" % args.n_demos)

    all_demos = []
    for i, (start_pos, start_quat) in enumerate(initial_poses):
        times, positions, quaternions = generate_trajectory(
            start_pos, start_quat, dt=args.dt,
            pull_out_duration=args.pull_out_duration,
            lift_duration=args.lift_duration,
            over_top_duration=args.over_top_duration,
            place_duration=args.place_duration,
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
    save_dict["goal_pos"] = GOAL_POS
    save_dict["goal_quat"] = GOAL_QUAT
    save_dict["pull_out_y"] = PULL_OUT_Y
    save_dict["lift_z"] = LIFT_Z
    save_dict["robot_keypoint_names"] = np.array(ROBOT_KEYPOINT_NAMES)
    save_dict["object_keypoint_names"] = np.array(OBJECT_KEYPOINT_NAMES)

    if args.output is not None:
        save_path = args.output
    else:
        save_path = "results/benchmark/shelf_relocation/demo_trajectories_%ddemo.npz" % args.n_demos
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    np.savez(save_path, **save_dict)
    print("\nSaved: %s" % save_path)

    if args.viewer:
        replay_in_viewer(all_demos, args.dt)

    save_plot(all_demos)


def replay_in_viewer(all_demos, dt):
    """Replay all demo trajectories sequentially in the MuJoCo viewer."""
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

    # Sketch the shelf top board front edge so the obstacle is visible
    # in the plot.
    xs = np.linspace(SHELF_LEFT_X, SHELF_RIGHT_X, 20)
    ax.plot(xs, np.full_like(xs, SHELF_FRONT_Y), np.full_like(xs, TOP_BOARD_TOP_Z),
            "k-", linewidth=2, label="top-board front edge")
    ax.plot(xs, np.full_like(xs, SHELF_FRONT_Y), np.full_like(xs, LOWER_SHELF_TOP_Z),
            "k--", linewidth=1, alpha=0.5, label="lower-shelf front edge")

    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    ax.set_title("Shelf-Relocation Demo Trajectories (o=start, *=end)")
    ax.legend()
    fig.tight_layout()
    fig.savefig("results/benchmark/shelf_relocation/demo_trajectories_plot.png", dpi=150)
    plt.close(fig)
    print("Saved: results/benchmark/shelf_relocation/demo_trajectories_plot.png")


if __name__ == "__main__":
    main()

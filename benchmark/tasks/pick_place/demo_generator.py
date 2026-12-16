"""Generate pick-place demo trajectories.

Mug starts somewhere on the floor, plate sits at +X. Each demo is a
3-segment trajectory:

    start (on floor)
      -> W1 LIFT       (same XY, z=LIFT_Z)
      -> W2 OVER_PLATE (plate XY,  z=LIFT_Z)
      -> W3 PLACE      (plate XY,  z=GOAL_Z)

Yaw at start is random (per demo); goal yaw == start yaw, i.e. the mug
translates without rotating. This is a pure pick-place sanity check.

Usage:
    conda run -n mvtrack2control python -m benchmark.tasks.pick_place.demo_generator [--viewer] [--n-demos 1] [--seed 42]
"""

import os
import argparse
import numpy as np

from poil.bcsdm.rigid_body import euler_to_quat, slerp

from benchmark.tasks.pick_place.keypoints import (
    CUBE_KEYPOINTS,
    KEYPOINT_NAMES,
    ROBOT_KEYPOINT_NAMES,
    ROBOT_LOCAL_KEYPOINTS,
    OBJECT_KEYPOINT_NAMES,
    PLATE_OBJECT_WORLD_KEYPOINTS,
    get_world_keypoints,
)
from benchmark.tasks.pick_place.geometry import (
    GOAL_QUAT,
    GOAL_XY,
    GOAL_Z,
    LIFT_Z,
    START_X_RANGE,
    START_Y_RANGE,
    START_Z,
    WIDE_X_RANGE,
    WIDE_Y_RANGE,
)


def lerp(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    return a + t * (b - a)


def generate_initial_poses(n: int, seed: int = 42):
    """Sample n start poses on the floor with random yaw.

    Pose 0 is the canonical reference at the center of the sampling box,
    yaw = 0. Poses 1..N-1 are RNG-sampled.
    """
    rng = np.random.default_rng(seed)
    canonical_x = 0.5 * (START_X_RANGE[0] + START_X_RANGE[1])
    canonical_y = 0.5 * (START_Y_RANGE[0] + START_Y_RANGE[1])
    poses = []
    for i in range(n):
        if i == 0:
            x, y, yaw = canonical_x, canonical_y, 0.0
        else:
            x = rng.uniform(*START_X_RANGE)
            y = rng.uniform(*START_Y_RANGE)
            yaw = rng.uniform(-np.pi, np.pi)
        pos = np.array([x, y, START_Z])
        quat = euler_to_quat(0, 0, yaw)
        poses.append((pos, quat))
    return poses


def generate_wide_eval_poses(n: int, seed: int = 123):
    """OOD eval starts: rejection-sampled outside the training box.

    Mirrors ``shelf_relocation.demo_generator.generate_wide_eval_poses``
    — sample from the wider box, reject anything inside the train box,
    so every returned pose is genuinely out-of-distribution."""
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
            START_X_RANGE[0] <= x <= START_X_RANGE[1]
            and START_Y_RANGE[0] <= y <= START_Y_RANGE[1]
        )
        if in_train:
            continue
        yaw = rng.uniform(-np.pi, np.pi)
        pos = np.array([x, y, START_Z])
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


def generate_trajectory(start_pos, start_quat, dt=0.005,
                        lift_duration=1.0,
                        translate_duration=1.0,
                        place_duration=1.0):
    """3-segment trajectory: lift -> translate -> place.

    Yaw is slerped continuously from ``start_quat`` to the fixed
    ``GOAL_QUAT`` across all three segments (one third per segment), so
    every demo ends in the SAME goal pose regardless of start yaw."""
    w0_pos = np.asarray(start_pos, dtype=float)
    w0_quat = np.asarray(start_quat, dtype=float)

    w1_pos = np.array([w0_pos[0], w0_pos[1], LIFT_Z])
    w2_pos = np.array([GOAL_XY[0], GOAL_XY[1], LIFT_Z])
    w3_pos = np.array([GOAL_XY[0], GOAL_XY[1], GOAL_Z])

    # Three quat checkpoints split the slerp evenly across segments.
    q_thirds = [slerp(w0_quat, GOAL_QUAT, i / 3.0) for i in range(4)]

    seg_specs = [
        (w0_pos, w1_pos, q_thirds[0], q_thirds[1], lift_duration),
        (w1_pos, w2_pos, q_thirds[1], q_thirds[2], translate_duration),
        (w2_pos, w3_pos, q_thirds[2], q_thirds[3], place_duration),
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

    # Append the exact goal as the final frame.
    all_pos.append(w3_pos.copy())
    all_quat.append(GOAL_QUAT.copy())
    all_times.append(t)

    return np.array(all_times), np.array(all_pos), np.array(all_quat)


def record_keypoints(positions, quaternions):
    """Record all three keypoint channels per frame:
       - handle_kpNN  (BCSDM tracking, success_fn)
       - robot_handle_kpNN  (Point Policy ``robot_points``)
       - object_plate_*    (Point Policy ``object_points``, fixed in world)
    """
    T = len(positions)
    all_names = (KEYPOINT_NAMES + ROBOT_KEYPOINT_NAMES + OBJECT_KEYPOINT_NAMES)
    kp_trajs = {name: np.zeros((T, 3)) for name in all_names}
    # Static (world-frame) object-side landmarks — repeat per frame.
    for name, pt in PLATE_OBJECT_WORLD_KEYPOINTS.items():
        kp_trajs[name][:] = pt
    for t in range(T):
        for name, pos in get_world_keypoints(positions[t], quaternions[t], CUBE_KEYPOINTS).items():
            kp_trajs[name][t] = pos
        for name, pos in get_world_keypoints(positions[t], quaternions[t], ROBOT_LOCAL_KEYPOINTS).items():
            kp_trajs[name][t] = pos
    return kp_trajs


def main():
    parser = argparse.ArgumentParser(description="Generate pick-place demos")
    parser.add_argument("--viewer", action="store_true")
    parser.add_argument("--n-demos", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dt", type=float, default=0.005)
    parser.add_argument("--lift-duration", type=float, default=1.0)
    parser.add_argument("--translate-duration", type=float, default=1.0)
    parser.add_argument("--place-duration", type=float, default=1.0)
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
            lift_duration=args.lift_duration,
            translate_duration=args.translate_duration,
            place_duration=args.place_duration,
        )
        kp_trajs = record_keypoints(positions, quaternions)

        demo = {
            "times": times,
            "object_positions": positions,
            "object_quaternions": quaternions,
        }
        for name in KEYPOINT_NAMES + ROBOT_KEYPOINT_NAMES + OBJECT_KEYPOINT_NAMES:
            demo[name] = kp_trajs[name]

        all_demos.append(demo)
        yaw_deg = np.degrees(np.arctan2(2*(start_quat[0]*start_quat[3] + start_quat[1]*start_quat[2]),
                                        1 - 2*(start_quat[2]**2 + start_quat[3]**2)))
        print("  Demo %d: start=(%.2f, %.2f, %.2f) yaw=%.1f deg, %d frames, %.2fs" % (
            i, start_pos[0], start_pos[1], start_pos[2], yaw_deg, len(times), times[-1]))

    save_dict = {"n_demos": args.n_demos}
    for i, demo in enumerate(all_demos):
        for key, val in demo.items():
            save_dict["demo_%d_%s" % (i, key)] = val
    save_dict["plate_xy"] = np.array([GOAL_XY[0], GOAL_XY[1]])
    save_dict["goal_z"] = GOAL_Z
    save_dict["lift_z"] = LIFT_Z
    # Channel-name arrays for ``generate_point_policy_data.py``.
    save_dict["robot_keypoint_names"] = np.array(ROBOT_KEYPOINT_NAMES, dtype=object)
    save_dict["object_keypoint_names"] = np.array(OBJECT_KEYPOINT_NAMES, dtype=object)

    save_path = args.output or ("results/benchmark/pick_place/demo_trajectories_%ddemo.npz" % args.n_demos)
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    np.savez(save_path, **save_dict)
    print("\nSaved: %s" % save_path)

    if args.viewer:
        replay_in_viewer(all_demos, args.dt)


def replay_in_viewer(all_demos, dt):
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
                continue
            mujoco.mj_forward(model, data)
            viewer.sync()
            time.sleep(dt)


if __name__ == "__main__":
    main()

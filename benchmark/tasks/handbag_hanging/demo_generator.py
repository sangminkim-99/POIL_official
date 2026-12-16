"""
Generate handbag-hanging demo trajectories.

Demo generation runs physics in the loop because the handle's shape during
the carry / drape depends on the strap-arch dynamics + bag drag. We drive the
grasped ``keystone`` apex through the threading waypoints with a soft mocap
weld, and record the strap bodies' world positions + bag pose at every step.

Trajectory waypoints (with a fixed goal across demos):

    W0 START -> W1 CARRY -> W2 DESCEND -> W3 DRAPE -> W4 HOLD

  W0 START : bag dangles from the grasped apex (random grasp x/y/yaw).
  W1 CARRY : carry the apex up and over the hook bar's y; quat -> identity.
  W2 DESCEND: lower toward the bar.
  W3 DRAPE : lower so the bar threads through the handle loop (arch loop
             opening faces +-y; bar runs along y).
  W4 HOLD  : settle at the drape pose, bar inside the loop.

A naive end-pose-only policy that drives straight to the goal x/y/z without
the carry-over-then-descend will NOT thread the bar through the loop.

Usage:
    conda run -n mvtrack2control python -m benchmark.tasks.handbag_hanging.demo_generator [--viewer] [--n-demos 5]
"""

import os
import argparse
import numpy as np
import mujoco

from poil.bcsdm.rigid_body import slerp, euler_to_quat

from benchmark.tasks.handbag_hanging.keypoints import (
    KEYPOINT_NAMES,
    HANDLE_KEYPOINT_NAMES,
    BAG_KEYPOINT_NAMES,
    ROBOT_KEYPOINT_NAMES,
    OBJECT_KEYPOINT_NAMES,
    keypoint_fn,
    robot_keypoint_fn,
    object_keypoint_fn,
)
from benchmark.tasks.handbag_hanging.geometry import (
    Q_GRASP_DEFAULT,
    GOAL_POS, GOAL_QUAT,
    HANG_Y, CARRY_Z, DESCEND_Z, DRAPE_Z,
    TRAIN_X_RANGE, TRAIN_Y_RANGE, TRAIN_Z,
    WIDE_X_RANGE, WIDE_Y_RANGE,
    TRAIN_YAW_RANGE, WIDE_YAW_RANGE,
    SETTLE_STEPS,
    ROD_HEIGHT, ROD_TIP_Y, ROD_BASE_Y,
    CONTROL_BODY_NAME, MOCAP_BODY_NAME, WELD_NAME,
    place_bag_for_start, keystone_pose_for_bag,
)


SCENE_PATH = os.path.join(os.path.dirname(__file__), "assets", "benchmark_scene.xml")


def lerp(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    return a + t * (b - a)


def _drive_mocap(data, mocap_idx, pos, quat):
    """Move the mocap target. The grasp_weld pulls handle_grasp toward
    this pose via solver-enforced force, so handle-rod and bag-floor
    contacts can win the priority fight (a stiff weld would tunnel)."""
    data.mocap_pos[mocap_idx] = pos
    data.mocap_quat[mocap_idx] = quat


def generate_initial_poses(n: int, seed: int = 42, yaw_range=None):
    """Sample n briefcase-style start poses for the keystone.

    The bag dangles upright from the grasp at the compile pose, yawed about
    world +z. There's no bucket-flop pre-positioning -- the bag is just
    hanging below the grasp from t=0 (briefcase-style two-point suspension).

    The first pose (index 0) is the canonical reference at the center of the
    sampling box, yaw = 0 (deterministic anchor for distance-from-demo
    metrics). Poses 1..N-1 are RNG-sampled uniformly from TRAIN_*_RANGE +
    TRAIN_YAW_RANGE (default the latter to the geometry module's range).
    """
    if yaw_range is None:
        yaw_range = TRAIN_YAW_RANGE
    rng = np.random.default_rng(seed)
    canonical_x = 0.5 * (TRAIN_X_RANGE[0] + TRAIN_X_RANGE[1])
    canonical_y = 0.5 * (TRAIN_Y_RANGE[0] + TRAIN_Y_RANGE[1])
    poses = []
    for i in range(n):
        if i == 0:
            bag_x, bag_y, yaw = canonical_x, canonical_y, 0.0
        else:
            bag_x = rng.uniform(*TRAIN_X_RANGE)
            bag_y = rng.uniform(*TRAIN_Y_RANGE)
            yaw = rng.uniform(*yaw_range)
        pos, quat = keystone_pose_for_bag(bag_x, bag_y, yaw)
        poses.append((pos, quat))
    return poses


def generate_wide_eval_poses(n: int, seed: int = 123,
                             yaw_range=WIDE_YAW_RANGE):
    """OOD eval poses: rejection-sampled outside the training (x, y)
    box. Yaw is full circle for both narrow and wide."""
    rng = np.random.default_rng(seed)
    poses = []
    attempts = 0
    max_attempts = max(n * 200, 10000)
    while len(poses) < n:
        if attempts >= max_attempts:
            raise RuntimeError(
                "generate_wide_eval_poses: rejection sampling exhausted "
                "after %d attempts" % attempts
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

        yaw = rng.uniform(*yaw_range)
        pos = np.array([x, y, TRAIN_Z])
        poses.append((pos, euler_to_quat(0.0, 0.0, yaw)))
    return poses


def _build_waypoints(start_pos, start_quat):
    """4-segment threading trajectory (briefcase-style start).

    The bag dangles from the grasp at t=0 (no bucket flop). The trajectory:

      W0 START   : grasp at start pose (bag dangles below, possibly yawed).
      W1 CARRY   : (0, HANG_Y - 0.1, CARRY_Z) -- carry over the bar;
                   quat slerps from start_quat to identity (de-yaw).
      W2 DESCEND : (0, HANG_Y, DESCEND_Z).
      W3 DRAPE   : (0, HANG_Y, DRAPE_Z) -- bar threads the handle loop.
      W4 HOLD    : settle at the drape pose.
    """
    w0 = np.asarray(start_pos, dtype=float)
    w1 = np.array([0.0, HANG_Y - 0.1, CARRY_Z])
    w2 = np.array([0.0, HANG_Y, DESCEND_Z])
    w3 = np.array([0.0, HANG_Y, DRAPE_Z])

    return [
        (w0, w1, start_quat,      Q_GRASP_DEFAULT, 2.0),    # carry up & de-yaw
        (w1, w2, Q_GRASP_DEFAULT, Q_GRASP_DEFAULT, 1.0),    # descend toward bar
        (w2, w3, Q_GRASP_DEFAULT, Q_GRASP_DEFAULT, 1.2),    # drape (thread bar)
    ]


def _record_step(rec, kps, names):
    for name in names:
        rec[name].append(kps[name].copy())


def generate_one_demo(dt: float, settle_steps: int,
                      start_pos: np.ndarray, start_quat: np.ndarray,
                      model=None, data=None, viewer=None):
    """Drive handle_grasp through the trajectory; record handle + bag
    keypoints + handle_grasp pose at every step.

    Pass ``model`` + ``data`` to share a simulation with a passive
    viewer in --live mode.
    """
    import time as _time
    if model is None:
        model = mujoco.MjModel.from_xml_path(SCENE_PATH)
        data = mujoco.MjData(model)

    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, CONTROL_BODY_NAME)
    jnt_id = int(model.body_jntadr[body_id])
    qpos_adr = int(model.jnt_qposadr[jnt_id])

    mocap_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, MOCAP_BODY_NAME)
    mocap_idx = int(model.body_mocapid[mocap_body_id])
    weld_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, WELD_NAME)

    def _viewer_tick():
        if viewer is not None:
            viewer.sync()
            _time.sleep(dt)

    mujoco.mj_resetData(model, data)
    # Seed handle_grasp's qpos so the chain starts in the XML rest
    # pose; the weld (activated below) keeps it there once mocap drives.
    data.qpos[qpos_adr:qpos_adr + 3] = start_pos
    data.qpos[qpos_adr + 3:qpos_adr + 7] = start_quat
    # Carry the bag with the same start transform so the strap->bag connect
    # equalities start satisfied (else settle yanks the apex off the grip).
    place_bag_for_start(model, data, start_pos, start_quat)
    _drive_mocap(data, mocap_idx, start_pos, start_quat)
    data.eq_active[weld_id] = 1
    mujoco.mj_forward(model, data)
    _viewer_tick()

    # Settle: hold start pose, let bag fall to floor, handle slump on
    # top. Chain ball joints damp out transients from the perfect-D-
    # shape XML configuration.
    for _ in range(settle_steps):
        _drive_mocap(data, mocap_idx, start_pos, start_quat)
        mujoco.mj_step(model, data)
        _viewer_tick()

    segments = _build_waypoints(start_pos, start_quat)

    times, positions, quaternions = [], [], []
    # Full qpos per frame so `--load` replay can reconstruct the strap's
    # deformed shape (chain joints + bag_flop), not just the keystone pose.
    qpos_traj = []
    rec_kps = {name: [] for name in KEYPOINT_NAMES}
    rec_rkps = {name: [] for name in ROBOT_KEYPOINT_NAMES}
    rec_okps = {name: [] for name in OBJECT_KEYPOINT_NAMES}

    times.append(0.0)
    positions.append(data.qpos[qpos_adr:qpos_adr + 3].copy())
    quaternions.append(data.qpos[qpos_adr + 3:qpos_adr + 7].copy())
    qpos_traj.append(data.qpos.copy())
    _record_step(rec_kps, keypoint_fn(model, data), KEYPOINT_NAMES)
    _record_step(rec_rkps, robot_keypoint_fn(model, data), ROBOT_KEYPOINT_NAMES)
    _record_step(rec_okps, object_keypoint_fn(model, data), OBJECT_KEYPOINT_NAMES)

    t = 0.0
    for s_pos, e_pos, s_q, e_q, dur in segments:
        n_steps = max(int(dur / dt), 1)
        for i in range(n_steps):
            alpha = (i + 1) / n_steps
            target_pos = lerp(s_pos, e_pos, alpha)
            target_quat = slerp(s_q, e_q, alpha)

            _drive_mocap(data, mocap_idx, target_pos, target_quat)
            mujoco.mj_step(model, data)
            _viewer_tick()

            t += dt
            times.append(t)
            positions.append(data.qpos[qpos_adr:qpos_adr + 3].copy())
            quaternions.append(data.qpos[qpos_adr + 3:qpos_adr + 7].copy())
            qpos_traj.append(data.qpos.copy())
            _record_step(rec_kps, keypoint_fn(model, data), KEYPOINT_NAMES)
            _record_step(rec_rkps, robot_keypoint_fn(model, data), ROBOT_KEYPOINT_NAMES)
            _record_step(rec_okps, object_keypoint_fn(model, data), OBJECT_KEYPOINT_NAMES)

    times = np.asarray(times)
    positions = np.asarray(positions)
    quaternions = np.asarray(quaternions)
    qpos_traj = np.asarray(qpos_traj)
    rec_kps = {k: np.asarray(v) for k, v in rec_kps.items()}
    rec_rkps = {k: np.asarray(v) for k, v in rec_rkps.items()}
    rec_okps = {k: np.asarray(v) for k, v in rec_okps.items()}

    return {
        "times": times,
        "object_positions": positions,
        "object_quaternions": quaternions,
        "qpos": qpos_traj,
        **rec_kps,
        **rec_rkps,
        **rec_okps,
    }


def main():
    parser = argparse.ArgumentParser(description="Generate handbag-hanging demos")
    parser.add_argument("--viewer", action="store_true",
                        help="Replay generated demos kinematically after "
                             "writing the npz. Per-frame qpos is restored, "
                             "so the strap shows its true deformed shape.")
    parser.add_argument("--live", action="store_true",
                        help="Run demo generation inside a passive viewer "
                             "so you can watch the handle physics in real "
                             "time. Same simulation as the saved npz.")
    parser.add_argument("--n-demos", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dt", type=float, default=0.002)   # match scene timestep
    parser.add_argument("--settle-steps", type=int, default=SETTLE_STEPS)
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
            # Full qpos (added 2026-06; older npzs may not have it).
            qpos_key = f"demo_{i}_qpos"
            if qpos_key in npz.files:
                demo["qpos"] = npz[qpos_key]
            for name in KEYPOINT_NAMES:
                key = f"demo_{i}_{name}"
                if key in npz.files:
                    demo[name] = npz[key]
            all_demos.append(demo)
        print("Loaded %d demos from %s" % (n_demos, args.load))
        if "qpos" not in all_demos[0]:
            print("  NOTE: this npz lacks per-frame qpos; replay will show the "
                  "strap at compile-time rest shape (the apex moves, the chain "
                  "doesn't). Regenerate to get faithful chain deformation.")
        replay_in_viewer(all_demos, args.dt)
        return

    os.makedirs("results/benchmark", exist_ok=True)

    initial_poses = generate_initial_poses(args.n_demos, seed=args.seed)
    print("Generated %d initial poses" % args.n_demos)

    live_model = live_data = live_viewer = None
    if args.live:
        import mujoco.viewer
        live_model = mujoco.MjModel.from_xml_path(SCENE_PATH)
        live_data = mujoco.MjData(live_model)
        live_viewer = mujoco.viewer.launch_passive(live_model, live_data)
        print("Live viewer running -- close the window to abort.")

    all_demos = []
    try:
        for i, (start_pos, start_quat) in enumerate(initial_poses):
            if live_viewer is not None and not live_viewer.is_running():
                print("Viewer closed; stopping at demo %d." % i)
                break
            demo = generate_one_demo(
                dt=args.dt,
                settle_steps=args.settle_steps,
                start_pos=start_pos, start_quat=start_quat,
                model=live_model, data=live_data, viewer=live_viewer,
            )
            all_demos.append(demo)
            end_pos = demo["object_positions"][-1]
            bag_kp = demo[BAG_KEYPOINT_NAMES[0]][-1]
            handle_apex_z = max(
                demo[name][-1][2] for name in HANDLE_KEYPOINT_NAMES
            )
            print("  Demo %d: start=(%.2f, %.2f, %.2f) "
                  "end_grasp=(%.2f, %.2f, %.2f) "
                  "end_apex_z=%.3f end_bag_kp=(%.2f, %.2f, %.2f) "
                  "frames=%d, %.2fs" % (
                i, start_pos[0], start_pos[1], start_pos[2],
                end_pos[0], end_pos[1], end_pos[2],
                handle_apex_z,
                bag_kp[0], bag_kp[1], bag_kp[2],
                len(demo["times"]), demo["times"][-1],
            ))
    finally:
        if live_viewer is not None:
            live_viewer.close()

    save_dict = {"n_demos": args.n_demos}
    for i, demo in enumerate(all_demos):
        for key, val in demo.items():
            save_dict["demo_%d_%s" % (i, key)] = val
    save_dict["goal_pos"] = GOAL_POS
    save_dict["goal_quat"] = GOAL_QUAT
    save_dict["robot_keypoint_names"] = np.array(ROBOT_KEYPOINT_NAMES)
    save_dict["object_keypoint_names"] = np.array(OBJECT_KEYPOINT_NAMES)

    save_path = (args.output if args.output is not None else
                 "results/benchmark/handbag_hanging/demo_trajectories_%ddemo.npz"
                 % args.n_demos)
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    np.savez(save_path, **save_dict)
    print("\nSaved: %s" % save_path)

    if args.viewer:
        replay_in_viewer(all_demos, args.dt)

    save_plot(all_demos)


def replay_in_viewer(all_demos, dt):
    """Kinematic replay of a recorded demo in the passive viewer.

    If the demo includes per-frame ``qpos`` (added recently), the full
    state -- keystone + strap chain joints + bag_flop hinge -- is written
    each frame, so the strap shows its true deformed shape. Older demos
    without ``qpos`` fall back to writing only the keystone's free-joint
    qpos; the chain will sit at its compile-time rest shape (apex moves,
    chain doesn't deform)."""
    import time
    import mujoco
    import mujoco.viewer

    model = mujoco.MjModel.from_xml_path(SCENE_PATH)
    data = mujoco.MjData(model)

    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, CONTROL_BODY_NAME)
    jnt_id = int(model.body_jntadr[body_id])
    qpos_adr = int(model.jnt_qposadr[jnt_id])

    demo_idx = 0
    frame_idx = 0

    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            demo = all_demos[demo_idx]
            qpos_traj = demo.get("qpos")
            positions = demo["object_positions"]
            quaternions = demo["object_quaternions"]
            n_frames = len(qpos_traj) if qpos_traj is not None else len(positions)

            if frame_idx < n_frames:
                if qpos_traj is not None:
                    data.qpos[:] = qpos_traj[frame_idx]
                else:
                    data.qpos[qpos_adr:qpos_adr + 3] = positions[frame_idx]
                    data.qpos[qpos_adr + 3:qpos_adr + 7] = quaternions[frame_idx]
                data.qvel[:] = 0.0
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
    """3D plot: grasp trajectory + final handle shape + bag final."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")

    colors = plt.cm.tab10(np.linspace(0, 1, min(len(all_demos), 10)))
    for i, demo in enumerate(all_demos):
        pos = demo["object_positions"]
        c = colors[i % len(colors)]
        ax.plot(pos[:, 0], pos[:, 1], pos[:, 2], color=c, alpha=0.5,
                linewidth=1, label="grasp" if i == 0 else None)
        ax.scatter(*pos[0], color=c, marker="o", s=30)
        ax.scatter(*pos[-1], color=c, marker="*", s=50)

        # Final handle shape (chain).
        final_handle = np.stack(
            [demo[name][-1] for name in HANDLE_KEYPOINT_NAMES], axis=0
        )
        ax.plot(final_handle[:, 0], final_handle[:, 1], final_handle[:, 2],
                color=c, alpha=0.9, linewidth=2.0, linestyle=":")

        # Final bag corner cluster.
        final_bag = np.stack(
            [demo[name][-1] for name in BAG_KEYPOINT_NAMES], axis=0
        )
        ax.scatter(final_bag[:, 0], final_bag[:, 1], final_bag[:, 2],
                   color=c, marker="s", s=20, alpha=0.7)

    rod_ys = np.linspace(ROD_TIP_Y, ROD_BASE_Y, 20)
    ax.plot(np.zeros_like(rod_ys), rod_ys, np.full_like(rod_ys, ROD_HEIGHT),
            "k-", linewidth=4, label="rod")

    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    ax.set_title("Handbag-Hanging Demo Trajectories\n"
                 "solid: grasp  dotted: final handle  squares: bag corners")
    ax.legend()
    fig.tight_layout()
    fig.savefig("results/benchmark/handbag_hanging/demo_trajectories_plot.png", dpi=150)
    plt.close(fig)
    print("Saved: results/benchmark/handbag_hanging/demo_trajectories_plot.png")


if __name__ == "__main__":
    main()

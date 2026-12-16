"""Author the object-centric mug→rack demo by driving the PANDA ARM through
task-space waypoints (NOT by kinematically moving the object).

Unlike ``perturbation/teapot_waypoint_demo.py`` (which writes the object's free
joint directly), here the robot physically grasps the mug and carries it: each
waypoint is an **end-effector (TCP) pose + gripper command**, solved with
damped-least-squares IK and run under full physics, so contacts/grasp are real.
The mug moves only because the gripper holds it — exactly what we need to show
the controller is *object-centric* (same demo, then transferred to a lying mug).

Edit ``WAYPOINTS`` below by trial-and-error. Each ``wp(...)`` is a TCP target:
position (m), a top-down gripper ``yaw`` (deg, rotates the finger-closing
direction), a gripper command (``OPEN`` / ``CLOSE``), how long to spend on the
segment, and whether the mug is being carried (``carry=True`` once grasped).

Examples
--------
    # live viewer to tune waypoints (real-time physics)
    python mug_rack_waypoint_demo.py --view

    # side-by-side (cam_left | cam_right | cam_front) mp4 to eyeball the result
    MUJOCO_GL=egl python mug_rack_waypoint_demo.py --out demo.mp4

    # dump the pipeline demo format (frames/ + cameras.json + object_poses.npz)
    MUJOCO_GL=egl python mug_rack_waypoint_demo.py --record-demo data/sim_mug_rack_grasp_demo
"""

import argparse
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SCENE = HERE / "scene.xml"
sys.path.insert(0, str(ROOT))

# Demo is recorded at this rate to match the offline tracker's hardcoded
# fps_est (see perturbation/README.md); keep the *carry* segment short enough
# that per-frame mug motion stays large for MVTracker.
OFFLINE_FPS = 10

# Gripper actuator commands (actuator8, ctrlrange 0..255): 255 = open, 0 = closed.
OPEN, CLOSE = 255.0, 0.0

# Panda hand frame → fingertip (TCP) offset along hand +z (sim/robots/panda.py).
TCP_OFFSET = 0.1524

# Task-space (resolved-rate) control gains: damped-least-squares Jacobian with an
# integrated joint reference, à la demo/control_robot.py but faster so scripted
# waypoints actually arrive.
POS_GAIN, ORI_GAIN, DAMPING, MAX_DQ = 3.0, 0.2, 0.5, 0.04
CONTROL_DT = 0.02  # 50 Hz controller

# Pre-grasp waypoints (carry=False) are driven by IK until the TCP converges to
# the target (so the approach pose is hit accurately); carry waypoints just track
# the task-space Cartesian path over their segment time (no static settle — the
# object must keep moving every frame or MVTracker drifts; see README).
# Loosened + capped from (0.004, 0.05, 120): the pre-grasp settle happens with
# the mug stationary, so long convergence pads the recording (hence the BCSDM
# demo trajectory, whose length = n_frames / OFFLINE_FPS) with a dead, motionless
# prefix. 8 mm / 30 ticks (=0.6 s cap per waypoint) keeps the demo near ~5 s.
POS_TOL, ORI_TOL, MAX_SETTLE_TICKS = 0.008, 0.05, 30


# --------------------------------------------------------------------------- #
# Pose helpers
# --------------------------------------------------------------------------- #
def quat_to_mat(q):
    w, x, y, z = q
    return np.array([
        [1 - 2*y*y - 2*z*z, 2*x*y - 2*z*w, 2*x*z + 2*y*w],
        [2*x*y + 2*z*w, 1 - 2*x*x - 2*z*z, 2*y*z - 2*x*w],
        [2*x*z - 2*y*w, 2*y*z + 2*x*w, 1 - 2*x*x - 2*y*y],
    ])


def mat_to_quat(R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, R.flatten())
    return q


def grasp_down(yaw_deg):
    """Hand quaternion for a straight-down (top-down) grasp.

    Hand +z points to the floor; ``yaw`` rotates about world Z, i.e. spins the
    finger-closing direction so you can line the pads up across the mug body or
    handle. Returns (w, x, y, z).
    """
    y = np.radians(yaw_deg)
    c, s = np.cos(y), np.sin(y)
    x_axis = np.array([c, s, 0.0])     # hand x in the horizontal plane
    z_axis = np.array([0.0, 0.0, -1.0])  # hand z down
    y_axis = np.cross(z_axis, x_axis)    # = (s, -c, 0)
    R = np.column_stack([x_axis, y_axis, z_axis])
    return mat_to_quat(R)


def orientation_error(cur_quat, tgt_quat):
    Rc, Rt = quat_to_mat(cur_quat), quat_to_mat(tgt_quat)
    Re = Rt @ Rc.T
    return 0.5 * np.array([Re[2, 1] - Re[1, 2],
                           Re[0, 2] - Re[2, 0],
                           Re[1, 0] - Re[0, 1]])


def slerp(q0, q1, t):
    q0 = q0 / np.linalg.norm(q0)
    q1 = q1 / np.linalg.norm(q1)
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1, dot = -q1, -dot
    if dot > 0.9995:
        q = q0 + t * (q1 - q0)
        return q / np.linalg.norm(q)
    th0 = np.arccos(dot)
    s0 = np.sin(th0)
    return (np.sin((1 - t) * th0) / s0) * q0 + (np.sin(t * th0) / s0) * q1


def wp(x, y, z, yaw=0.0, grip=CLOSE, seconds=1.5, carry=False, converge=None):
    """One task-space waypoint: TCP target pose + gripper + timing + phase.

    Parameters
    ----------
    x, y, z   : TCP (fingertip) target position in world meters.
    yaw       : top-down grasp yaw in degrees (finger-closing direction).
    grip      : OPEN (255) or CLOSE (0) — held while moving to this waypoint.
    seconds   : time to spend interpolating from the previous waypoint to here.
    carry     : True once the mug is grasped (marks the BCSDM carry phase; the
                first carry frame becomes ``grasp_frame``).
    converge  : if True, after the segment hold the target until the TCP error is
                small (accurate approach); if False, just track the path and move
                on (keeps the object moving — no static frames). Default = not
                carry: pre-grasp converges, carry tracks.
    """
    return {"tcp": np.array([x, y, z], float), "quat": grasp_down(yaw),
            "grip": float(grip), "seconds": float(seconds), "carry": bool(carry),
            "converge": (not carry) if converge is None else bool(converge)}


# --------------------------------------------------------------------------- #
# Waypoints  (EDIT ME — this is the part you tune by trial and error)
#
# These are TCP (fingertip) targets, NOT joint angles. The harness drives the EE
# here with task-space control; pre-grasp poses converge, carry poses just track.
#
# Scene landmarks for the scaled (0.8x) upright mug at world (0.45, 0.18, 0.15)
# — the workspace now sits on the 0.15 m table, so every z below is +0.15 vs the
# old floor setup (x/y unchanged):
#   • cup rim center  ≈ (0.441, 0.179),  outer radius ≈ 0.039, rim top z ≈ 0.234
#   • HANDLE          ≈ (0.497, 0.189),  top bar z ≈ 0.215  (sticks out toward +x)
#   • rack branches   near (0.60, -0.16), hanging z ≈ 0.35–0.49
# `yaw` spins the finger-closing direction (0 = close along y, 90 = close along x).
#
# Starting guess below pinches the HANDLE from above. Expect to tune the grasp
# x/y/z/yaw and the close height until it lifts the mug in `--view`.
# --------------------------------------------------------------------------- #
# Rod lowered to world z~0.30 (see mug_rack.xml) -> carry/hang waypoints dropped
# ~0.07 from the old branch height. Rod runs along +y at world (0.6, -0.11, 0.30).
# The three GRASP waypoints moved -100 mm in x with the mug (0.45 -> 0.35 in the
# scene keyframe); the carry/hang ones did not, because they are where the ROD
# is and the rack has not moved.  These are TCP targets, so they are unchanged
# in z by the longer fingertips — that is the point of authoring in TCP space —
# provided --tcp-offset matches the scene's gripper.
WAYPOINTS = [
    wp(0.355, 0.149, 0.34, yaw=0, grip=OPEN,  seconds=1.0),               # hover above cup
    wp(0.355, 0.149, 0.2, yaw=0, grip=OPEN,  seconds=1.0),               # descend onto cup body
    wp(0.355, 0.149, 0.2, yaw=0, grip=CLOSE, seconds=1.0),               # close — grasp cup
    wp(0.461, 0.149, 0.32, yaw=0, grip=CLOSE, seconds=1.5, carry=True),  # lift off the table
    wp(0.461,  0.05, 0.32, yaw=0, grip=CLOSE, seconds=2.0, carry=True),  # carry toward the rack
    wp(0.461, -0.075, 0.32, yaw=0, grip=CLOSE, seconds=1.8, carry=True), # handle onto the rod
    wp(0.461, -0.075, 0.32, yaw=0, grip=CLOSE, seconds=0.7, carry=True), # hold so stride-6 window captures full depth
    # wp(0.461, -0.04, 0.32, yaw=0, grip=OPEN,  seconds=0.6, carry=False), # release
]


# --------------------------------------------------------------------------- #
# Sim setup / IK
# --------------------------------------------------------------------------- #
class Robot:
    def __init__(self):
        self.model = mujoco.MjModel.from_xml_path(str(SCENE))
        self.data = mujoco.MjData(self.model)
        m = self.model
        kid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_KEY, "home")
        mujoco.mj_resetDataKeyframe(m, self.data, kid)

        self.joint_ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"joint{i}")
                          for i in range(1, 8)]
        self.qadr = [int(m.jnt_qposadr[j]) for j in self.joint_ids]
        self.act_ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, f"actuator{i}")
                        for i in range(1, 8)]
        self.grip_act = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, "actuator8")
        self.hand_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "hand")
        self.mug_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "mug")
        self.finger_qadr = [int(m.jnt_qposadr[mujoco.mj_name2id(
            m, mujoco.mjtObj.mjOBJ_JOINT, f"finger_joint{i}")]) for i in (1, 2)]
        self.lo = m.jnt_range[self.joint_ids, 0]
        self.hi = m.jnt_range[self.joint_ids, 1]

        # Gravity-compensate the arm so it holds pose against gravity (the
        # position actuators alone droop under load — same trick as control_robot).
        for name in [f"link{i}" for i in range(8)] + ["hand", "left_finger", "right_finger"]:
            bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name)
            if bid >= 0:
                m.body_gravcomp[bid] = 1.0
        mujoco.mj_forward(m, self.data)

    def tcp_pose(self):
        """Current TCP world position + hand quat (wxyz)."""
        R = self.data.xmat[self.hand_id].reshape(3, 3)
        pos = self.data.xpos[self.hand_id] + R[:, 2] * TCP_OFFSET
        return pos, self.data.xquat[self.hand_id].copy()

    def ik_to(self, tcp_target, hand_quat, grip):
        """One control tick: DLS IK toward a TCP target + hold the gripper cmd."""
        m, d = self.model, self.data
        # Hand-origin target = TCP target pulled back along hand +z.
        R_t = quat_to_mat(hand_quat)
        hand_target = tcp_target - R_t[:, 2] * TCP_OFFSET

        pos_err = hand_target - d.xpos[self.hand_id]
        ori_err = orientation_error(d.xquat[self.hand_id], hand_quat)
        n = np.linalg.norm(ori_err)
        if n > 0.3:
            ori_err *= 0.3 / n
        dx = np.concatenate([pos_err * POS_GAIN, ori_err * ORI_GAIN])

        jacp = np.zeros((3, m.nv))
        jacr = np.zeros((3, m.nv))
        mujoco.mj_jacBody(m, d, jacp, jacr, self.hand_id)
        dof = [m.jnt_dofadr[j] for j in self.joint_ids]
        J = np.vstack([jacp[:, dof], jacr[:, dof]])
        dq = J.T @ np.linalg.solve(J @ J.T + DAMPING * np.eye(6), dx)
        dq = np.clip(dq, -MAX_DQ, MAX_DQ)

        q_tgt = np.clip(d.qpos[self.qadr] + dq, self.lo, self.hi)
        for a, q in zip(self.act_ids, q_tgt):
            d.ctrl[a] = q
        d.ctrl[self.grip_act] = grip


# --------------------------------------------------------------------------- #
# Trajectory execution (shared by view / video / record-demo)
# --------------------------------------------------------------------------- #
def run(robot, waypoints, capture_every, on_capture=None, viewer=None,
        realtime=False):
    """Step physics through the waypoints; call ``on_capture(carry)`` every
    ``capture_every`` control ticks. Returns the total tick count.

    Each segment interpolates the TCP pose (lerp + slerp) from where the EE
    actually is to the next waypoint over ``seconds`` (task-space Cartesian
    trajectory). Pre-grasp waypoints additionally converge to the target; carry
    waypoints do not (no static frames). The next segment starts from the EE's
    real pose, so tracking lag never compounds.
    """
    m, d = robot.model, robot.data
    sub = max(1, round(CONTROL_DT / m.opt.timestep))
    prev_pos, prev_quat = robot.tcp_pose()
    tick = 0

    def tick_to(tcp, quat, grip, carry):
        nonlocal tick
        robot.ik_to(tcp, quat, grip)
        for _ in range(sub):
            mujoco.mj_step(m, d)
        tick += 1
        if on_capture is not None and tick % capture_every == 0:
            on_capture(carry)
        if viewer is not None:
            viewer.sync()
            if realtime:
                time.sleep(CONTROL_DT)
        return viewer is None or viewer.is_running()

    for w in waypoints:
        n_ticks = max(1, round(w["seconds"] / CONTROL_DT))
        for k in range(1, n_ticks + 1):
            t = k / n_ticks
            tcp = (1 - t) * prev_pos + t * w["tcp"]
            quat = slerp(prev_quat, w["quat"], t)
            if not tick_to(tcp, quat, w["grip"], w["carry"]):
                return tick
        # Pre-grasp: hold the final target until the EE actually arrives.
        if w["converge"]:
            for _ in range(MAX_SETTLE_TICKS):
                p, q = robot.tcp_pose()
                if (np.linalg.norm(p - w["tcp"]) < POS_TOL
                        and np.linalg.norm(orientation_error(q, w["quat"])) < ORI_TOL):
                    break
                if not tick_to(w["tcp"], w["quat"], w["grip"], w["carry"]):
                    return tick
        prev_pos, prev_quat = robot.tcp_pose()
    return tick


# --------------------------------------------------------------------------- #
# Outputs
# --------------------------------------------------------------------------- #
def _intrinsic_from_cam(model, cam_id, width, height):
    fovy = float(model.cam_fovy[cam_id])
    fy = 0.5 * height / np.tan(np.deg2rad(fovy) / 2.0)
    cx, cy = width / 2.0, height / 2.0
    return np.array([[fy, 0, cx], [0, fy, cy], [0, 0, 1]], float)


def render_video(robot, out, fps, cams, width, height):
    import cv2

    renderer = mujoco.Renderer(robot.model, height, width)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out), fourcc, fps, (width * len(cams), height))
    cap_every = max(1, round((1.0 / fps) / CONTROL_DT))

    def on_capture(_carry):
        frames = []
        for cam in cams:
            renderer.update_scene(robot.data, camera=cam)
            frames.append(renderer.render())
        writer.write(cv2.cvtColor(np.concatenate(frames, axis=1), cv2.COLOR_RGB2BGR))

    try:
        run(robot, WAYPOINTS, cap_every, on_capture=on_capture)
    finally:
        writer.release()
        renderer.close()
    print(f"wrote {out}  (~{fps} fps, cams={cams})")


def record_demo(robot, out_dir, cams, width, height, depth_max, demo_fps):
    """Dump the sim-pipeline demo format (same layout as the run_sim_bcsdm_npz
    DemoRecorder) so configs/pipeline/*.yaml Phase 0 can consume it directly."""
    import json

    import cv2

    from poil.sim.camera_utils import compute_extrinsics

    m, d = robot.model, robot.data
    out_dir = Path(out_dir)
    frames_root = out_dir / "frames"
    frames_root.mkdir(parents=True, exist_ok=True)
    renderer = mujoco.Renderer(m, height, width)

    cam_ids = []
    for n in cams:
        cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, n)
        if cid < 0:
            raise RuntimeError(f"Camera '{n}' not found in {SCENE.name}")
        cam_ids.append(cid)

    views = []
    for n, cid in zip(cams, cam_ids):
        K = _intrinsic_from_cam(m, cid, width, height)
        E = compute_extrinsics(m, d, n)  # world->cam (OpenCV)
        views.append({"intrinsic": K.tolist(), "extrinsic": E.tolist()})
    with open(out_dir / "cameras.json", "w") as f:
        json.dump({"views": views}, f, indent=2)

    state = {"idx": 0, "grasp_frame": None}
    positions, quats, ee_pos, ee_quat, grips, phases = [], [], [], [], [], []
    arm_q, finger_q = [], []   # actual recorded robot path (for the strobe figure)
    cap_every = max(1, round((1.0 / demo_fps) / CONTROL_DT))

    def on_capture(carry):
        i = state["idx"]
        frame_dir = frames_root / f"{i:06d}"
        frame_dir.mkdir(parents=True, exist_ok=True)
        for ci, cam in enumerate(cams):
            renderer.update_scene(d, camera=cam)
            rgb = renderer.render()
            renderer.enable_depth_rendering()
            depth = np.array(renderer.render(), dtype=np.float32)
            renderer.disable_depth_rendering()
            depth[(depth > depth_max) | (depth < 0) | ~np.isfinite(depth)] = 0.0
            cv2.imwrite(str(frame_dir / f"rgb_{ci}.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            np.save(str(frame_dir / f"depth_{ci}.npy"), depth)
        positions.append(d.xpos[robot.mug_id].copy())
        quats.append(d.xquat[robot.mug_id].copy())
        tcp_p, tcp_q = robot.tcp_pose()
        ee_pos.append(tcp_p)
        ee_quat.append(tcp_q)
        # gripper width = sum of the two finger slide joints.
        grips.append(float(d.qpos[robot.finger_qadr[0]] + d.qpos[robot.finger_qadr[1]]))
        arm_q.append(d.qpos[robot.qadr].copy())
        finger_q.append(d.qpos[robot.finger_qadr].copy())
        ph = 1 if carry else 0
        if ph == 1 and state["grasp_frame"] is None:
            state["grasp_frame"] = i
        phases.append(ph)
        state["idx"] += 1

    try:
        run(robot, WAYPOINTS, cap_every, on_capture=on_capture)
    finally:
        renderer.close()

    n = state["idx"]
    gf = state["grasp_frame"] if state["grasp_frame"] is not None else 0
    np.savez(
        out_dir / "object_poses.npz",
        positions=np.asarray(positions, np.float64),
        quats=np.asarray(quats, np.float64),
        ee_positions=np.asarray(ee_pos, np.float64),
        ee_quats=np.asarray(ee_quat, np.float64),
        grip_widths=np.asarray(grips, np.float64),
        phases=np.asarray(phases, np.int64),
        grasp_frame=np.array(gf, np.int64),
        carry_frame=np.array(gf, np.int64),   # alias for the strobe renderer
        arm_qpos=np.asarray(arm_q, np.float64),
        finger_qpos=np.asarray(finger_q, np.float64),
        body_name=np.array("mug"),
    )
    with open(out_dir / "phases.json", "w") as f:
        json.dump({
            "n_frames": n,
            "grasp_frame": gf,
            "note": "arm grasps the mug and hangs it; phase 0 = pre-carry "
                    "(hover->descend->close), 1 = carry (after grasp).",
            "segments": {
                "whole_for_robot_centric": [0, n],   # Instant/Point Policy
                "carry_for_bcsdm": [gf, n],          # BCSDM (ours)
            },
        }, f, indent=2)
    print(f"[demo] {n} frames x {len(cams)} cams ({width}x{height}) @ {demo_fps} fps "
          f"-> {frames_root}  (grasp_frame={gf}, carry={n - gf})")
    print(f"[demo] cameras.json + object_poses.npz + phases.json -> {out_dir}")


def run_viewer(robot):
    import mujoco.viewer

    with mujoco.viewer.launch_passive(robot.model, robot.data) as viewer:
        while viewer.is_running():
            run(robot, WAYPOINTS, capture_every=10 ** 9, viewer=viewer, realtime=True)
            # reset to home and loop so you can keep tweaking and re-watching.
            kid = mujoco.mj_name2id(robot.model, mujoco.mjtObj.mjOBJ_KEY, "home")
            mujoco.mj_resetDataKeyframe(robot.model, robot.data, kid)
            mujoco.mj_forward(robot.model, robot.data)


# --------------------------------------------------------------------------- #
def main():
    # SCENE / TCP_OFFSET are read inside Robot and record_demo, so they are set
    # here before the robot is built rather than threaded through every call.
    global SCENE, TCP_OFFSET

    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene", type=Path, default=SCENE, help="MuJoCo scene XML")
    ap.add_argument("--carry-dz", type=float, default=0.0, help="Vertical offset for carry waypoints (m)")
    ap.add_argument("--tcp-offset", type=float, default=None, help="Hand-to-fingertip TCP offset (m)")
    ap.add_argument("--out", type=Path, default=None, help="output mp4 path")
    ap.add_argument("--view", action="store_true", help="live viewer (real-time)")
    ap.add_argument("--record-demo", type=Path, default=None,
                    help="dump demo-format frames/ + cameras.json to this dir")
    ap.add_argument("--fps", type=int, default=30, help="mp4 fps")
    ap.add_argument("--demo-fps", type=int, default=OFFLINE_FPS,
                    help="capture rate for --record-demo (match the tracker)")
    ap.add_argument("--cams", nargs="+", default=["cam_left", "cam_right", "cam_front"])
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--depth-max", type=float, default=2.5)
    args = ap.parse_args()

    SCENE = args.scene if args.scene.is_absolute() else (HERE / args.scene)
    if args.tcp_offset is not None:
        TCP_OFFSET = float(args.tcp_offset)
    print(f"[demo] scene={SCENE.name}  tcp_offset={TCP_OFFSET:.4f} m")
    if args.carry_dz:
        for w in WAYPOINTS:
            if w["carry"]:
                w["tcp"][2] += args.carry_dz
        print(f"[demo] carry waypoints raised {args.carry_dz:+.3f} m -> z = "
              + ", ".join(f"{w['tcp'][2]:.3f}" for w in WAYPOINTS if w["carry"]))

    robot = Robot()
    if args.record_demo:
        record_demo(robot, args.record_demo, args.cams, args.width, args.height,
                    args.depth_max, args.demo_fps)
    elif args.view:
        run_viewer(robot)
    else:
        out = args.out or (HERE / "mug_rack_demo.mp4")
        render_video(robot, out, args.fps, args.cams, args.width, args.height)


if __name__ == "__main__":
    main()

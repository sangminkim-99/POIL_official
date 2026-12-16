"""Author the goal-transfer demos by driving the PANDA ARM through task-space
waypoints (NOT by kinematically moving the object).

Ported from ``grasp_invariance/mug_rack_waypoint_demo.py`` but generalized over
the four goal-transfer scenes via ``--scene``: each scene has its own WAYPOINTS
preset in ``PRESETS`` below. The robot physically grasps the object and carries
it under full physics; each waypoint is an **end-effector (TCP) pose + gripper
command**, solved with damped-least-squares IK. The object moves only because
the gripper holds it — exactly the object-centric setup goal transfer needs
(same demo, then deployed against a CHANGED goal geometry).

Edit the per-scene ``WAYPOINTS`` in ``PRESETS`` by trial-and-error in ``--view``.
Each ``wp(...)`` is a TCP target: position (m), a top-down gripper ``yaw`` (deg,
rotates the finger-closing direction), a gripper command (``OPEN`` / ``CLOSE``),
segment time, and whether the object is being carried (``carry=True`` once
grasped).

Scenes (``--scene <id>``):
  mug_rack_straight   0.7x mug -> straight-rod rack   (demo goal)   [preset ready]
  mug_rack_L          0.7x mug -> L-hook rod rack     (deploy goal) [TODO]
  cube_box            5 cm cube -> tall-walled box                  [TODO]
  plate_rack          on-edge plate -> tilted dish-rack slot        [TODO]

Examples
--------
    # live viewer to tune waypoints (real-time physics)
    python waypoint_demo.py --scene mug_rack_straight --view

    # side-by-side (cam_left | cam_right | cam_front) mp4 to eyeball the result
    MUJOCO_GL=egl python waypoint_demo.py --scene mug_rack_straight --out demo.mp4

    # dump the pipeline demo format (frames/ + cameras.json + object_poses.npz)
    MUJOCO_GL=egl python waypoint_demo.py --scene mug_rack_straight \
        --record-demo data/sim_goal_transfer_mug_straight_demo
"""

import argparse
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

# Demo is recorded at this rate to match the offline tracker's hardcoded
# fps_est (see perturbation/README.md); keep the *carry* segment short enough
# that per-frame object motion stays large for MVTracker.
OFFLINE_FPS = 10

# Gripper actuator commands (actuator8, ctrlrange 0..255): 255 = open, 0 = closed.
OPEN, CLOSE = 255.0, 0.0

# Panda hand frame → fingertip (TCP) offset along hand +z (sim/robots/panda.py).
TCP_OFFSET = 0.1064

# Task-space (resolved-rate) control gains: damped-least-squares Jacobian with an
# integrated joint reference, à la demo/control_robot.py but faster so scripted
# waypoints actually arrive.
POS_GAIN, ORI_GAIN, DAMPING, MAX_DQ = 3.0, 0.2, 0.5, 0.04
CONTROL_DT = 0.02  # 50 Hz controller

# Pre-grasp waypoints (carry=False) are driven by IK until the TCP converges to
# the target (accurate approach); carry waypoints just track the task-space
# Cartesian path over their segment time (no static settle — the object must keep
# moving every frame or MVTracker drifts; see perturbation/README).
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
    finger-closing direction so you can line the pads up across the object body
    or handle. Returns (w, x, y, z). yaw=0 closes along y, yaw=90 closes along x.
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

    x, y, z   : TCP (fingertip) target position in world meters.
    yaw       : top-down grasp yaw in degrees (finger-closing direction).
    grip      : OPEN (255) or CLOSE (0) — held while moving to this waypoint.
    seconds   : time to spend interpolating from the previous waypoint to here.
    carry     : True once the object is grasped (marks the BCSDM carry phase; the
                first carry frame becomes ``grasp_frame``).
    converge  : if True, after the segment hold the target until the TCP error is
                small (accurate approach); if False, just track (keeps the object
                moving). Default = not carry: pre-grasp converges, carry tracks.
    """
    return {"tcp": np.array([x, y, z], float), "quat": grasp_down(yaw),
            "grip": float(grip), "seconds": float(seconds), "carry": bool(carry),
            "converge": (not carry) if converge is None else bool(converge)}


# --------------------------------------------------------------------------- #
# Scenes + per-scene WAYPOINTS presets  (EDIT ME — tune by trial and error)
# --------------------------------------------------------------------------- #
SCENES = {
    "mug_rack_straight":     "scene_mug_rack_straight.xml",
    "mug_rack_L":            "scene_mug_rack_L.xml",
    "cube_box_short":        "scene_cube_box_short.xml",
    "cube_box_tall":         "scene_cube_box_tall.xml",
    "plate_rack_vertical":   "scene_plate_rack_vertical.xml",
    "plate_rack_tilted":     "scene_plate_rack_tilted.xml",
}

# --- mug_rack_straight -------------------------------------------------------
# Landmarks for the UPRIGHT 0.7x Threshold mug at world (0.45, 0.18, 0.15) on the
# 0.15 m table (measured from the mesh at the home keyframe):
#   • cup body center ≈ (0.44, 0.18),  rim top z ≈ 0.213
#   • HANDLE          sticks out toward +x, top bar ≈ (0.49, 0.18, 0.205)
#   • straight rod    runs along +y at world (0.60, -0.11, 0.37)  (rack @ 0.6,-0.16)
# Strategy: grasp the CUP BODY top-down (yaw=0 → close along y, clear of the +x
# handle), lift, carry so the handle (sticking out +x) lands over the rod, lower
# to hook, release. `yaw`/grasp height/hook xy are the knobs to tune in --view.
PRESET_MUG_RACK_STRAIGHT = [
    wp(0.46, 0.148, 0.34, yaw=0, grip=OPEN,  seconds=1.0),               # hover above cup
    wp(0.46, 0.148, 0.21, yaw=0, grip=OPEN,  seconds=1.0),               # descend onto cup body
    wp(0.46, 0.148, 0.21, yaw=0, grip=CLOSE, seconds=0.5),              # close — grasp cup
    wp(0.47, 0.148, 0.335, yaw=0, grip=CLOSE, seconds=0.8, carry=True),   # lift off the table
    wp(0.47,  0.05, 0.335, yaw=0, grip=CLOSE, seconds=1.3, carry=True),   # carry toward the rack
    wp(0.46, -0.035, 0.335, yaw=0, grip=CLOSE, seconds=1.0, carry=True),  # handle over the rod
    wp(0.46, -0.035, 0.335, yaw=0, grip=OPEN,  seconds=0.6, carry=False), # release
]

# --- plate_rack_vertical (DEMO goal) -----------------------------------------
# Landmarks for the on-edge plate (disk r=0.06, thick 0.008) seated in the
# fixture at world (0.45, 0.18, 0.22), disk normal = +x (a vertical disk in the
# y-z plane) on the 0.15 m table:
#   • plate center  (0.45, 0.18, 0.22),  TOP rim apex ≈ (0.45, 0.18, 0.28)
#   • vertical slot  rails at rack (0.6, -0.16, 0.15), gap in x, rail top z ≈ 0.25
# Strategy: grasp the TOP rim top-down with yaw=90 (close along x, across the
# 8 mm plate thickness), lift out of the fixture, carry keeping the disk normal
# +x, lower straight down into the vertical slot (plate faces slide between the
# x-gap rails), release. Deploy (tilted slot) is driven by run_pipeline + the
# OAReg warp, not this preset.
PRESET_PLATE_RACK_VERTICAL = [
    wp(0.45, 0.18, 0.37, yaw=0, grip=OPEN,  seconds=1.0),               # hover above plate top rim
    wp(0.45, 0.18, 0.27, yaw=0, grip=OPEN,  seconds=1.0),               # descend onto the top rim
    wp(0.45, 0.18, 0.27, yaw=0, grip=CLOSE, seconds=0.5),              # close across the 8mm plate
    wp(0.45, 0.18, 0.44, yaw=0, grip=CLOSE, seconds=0.8, carry=True),   # lift out of the fixture
    wp(0.5,  0.02, 0.44, yaw=0, grip=CLOSE, seconds=1.3, carry=True),  # carry toward the rack
    wp(0.5, -0.1, 0.44, yaw=0, grip=CLOSE, seconds=0.8, carry=True),  # above the vertical slot
    wp(0.5, -0.1, 0.3, yaw=0, grip=CLOSE, seconds=0.6, carry=True),  # lower plate into the slot
    wp(0.5, -0.1, 0.3, yaw=0, grip=CLOSE, seconds=0.6, carry=True),  # lower plate into the slot
    wp(0.5, -0.1, 0.3, yaw=0, grip=OPEN,  seconds=0.6, carry=False), # release
]

# --- cube_box_short (DEMO goal) ----------------------------------------------
# Landmarks for the 5 cm cube resting on the table at world (0.45, 0.18, 0.175)
# (half-cube 0.025 above the 0.15 m table top):
#   • cube center (0.45, 0.18, 0.175),  top face z ≈ 0.20
#   • SHORT box   at (0.6, -0.16, 0.15), inner floor z ≈ 0.16, wall lip z ≈ 0.19
# Strategy: grasp the cube top-down (yaw=0), lift, carry over the low wall, lower
# the cube onto the box floor, release. Deploy (TALL box, lip z≈0.31) is driven
# by run_pipeline + the OAReg warp, which raises the release trajectory.
PRESET_CUBE_BOX_SHORT = [
    wp(0.46, 0.18, 0.32, yaw=0, grip=OPEN,  seconds=1.0),               # hover above cube
    wp(0.46, 0.18, 0.17, yaw=0, grip=OPEN,  seconds=1.0),              # descend onto cube
    wp(0.46, 0.18, 0.17, yaw=0, grip=CLOSE, seconds=0.5),             # close — grasp cube
    wp(0.46, 0.18, 0.30, yaw=0, grip=CLOSE, seconds=0.8, carry=True),   # lift off the table
    wp(0.5,  0.02, 0.30, yaw=0, grip=CLOSE, seconds=1.3, carry=True),  # carry toward the box
    wp(0.5, -0.1, 0.3, yaw=0, grip=CLOSE, seconds=0.8, carry=True),  # above the box (clear the wall)
    wp(0.5, -0.1, 0.23, yaw=0, grip=CLOSE, seconds=0.6, carry=True),  # lower cube onto the box floor
    wp(0.5, -0.1, 0.23, yaw=0, grip=OPEN,  seconds=0.6, carry=False), # release
]

PRESETS = {
    "mug_rack_straight": PRESET_MUG_RACK_STRAIGHT,
    "plate_rack_vertical": PRESET_PLATE_RACK_VERTICAL,
    "cube_box_short": PRESET_CUBE_BOX_SHORT,
    # TODO(tune in --view): mug_rack_L reuses the same upright grasp. The *_tall /
    # *_tilted / mug_rack_L scenes are DEPLOY goals (pipeline+warp driven, no hand
    # preset needed).
    "mug_rack_L":          None,
    "cube_box_tall":       None,
    "plate_rack_tilted":   None,
}


# --------------------------------------------------------------------------- #
# Sim setup / IK
# --------------------------------------------------------------------------- #
class Robot:
    def __init__(self, scene_path):
        self.scene = Path(scene_path)
        self.model = mujoco.MjModel.from_xml_path(str(self.scene))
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
        # Seed the filtered-actuator internal state to the home ctrl so the arm
        # holds home from t=0 instead of ramping up from 0 (the panda actuators
        # use dyntype="filter"; act starts at 0 after reset — see panda.xml note).
        for a in self.act_ids:
            adr = m.actuator_actadr[a]
            if adr >= 0:
                self.data.act[adr] = self.data.ctrl[a]
        mujoco.mj_forward(m, self.data)

    def reset_home(self):
        m, d = self.model, self.data
        kid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_KEY, "home")
        mujoco.mj_resetDataKeyframe(m, d, kid)
        for a in self.act_ids:
            adr = m.actuator_actadr[a]
            if adr >= 0:
                d.act[adr] = d.ctrl[a]
        mujoco.mj_forward(m, d)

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
    actually is to the next waypoint over ``seconds``. Pre-grasp waypoints
    additionally converge; carry waypoints do not. The next segment starts from
    the EE's real pose, so tracking lag never compounds.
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


def render_video(robot, waypoints, out, fps, cams, width, height):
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
        run(robot, waypoints, cap_every, on_capture=on_capture)
    finally:
        writer.release()
        renderer.close()
    print(f"wrote {out}  (~{fps} fps, cams={cams})")


def record_demo(robot, waypoints, out_dir, cams, width, height, depth_max, demo_fps):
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
            raise RuntimeError(f"Camera '{n}' not found in {robot.scene.name}")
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
    arm_q, finger_q = [], []   # per-frame robot pose (for arm+object strobe figures)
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
        arm_q.append(d.qpos[robot.qadr].copy())            # 7 arm joints
        finger_q.append(d.qpos[robot.finger_qadr].copy())  # 2 finger slides
        ph = 1 if carry else 0
        if ph == 1 and state["grasp_frame"] is None:
            state["grasp_frame"] = i
        phases.append(ph)
        state["idx"] += 1

    try:
        run(robot, waypoints, cap_every, on_capture=on_capture)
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
        body_name=np.array("mug"),
        arm_qpos=np.asarray(arm_q, np.float64),        # (T, 7) arm joint trajectory
        finger_qpos=np.asarray(finger_q, np.float64),  # (T, 2) gripper slides
    )
    with open(out_dir / "phases.json", "w") as f:
        json.dump({
            "n_frames": n,
            "grasp_frame": gf,
            "note": "arm grasps the object and places it at the goal; phase 0 = "
                    "pre-carry (hover->descend->close), 1 = carry (after grasp).",
            "segments": {
                "whole_for_robot_centric": [0, n],   # Instant/Point Policy
                "carry_for_bcsdm": [gf, n],          # BCSDM (ours)
            },
        }, f, indent=2)
    print(f"[demo] {n} frames x {len(cams)} cams ({width}x{height}) @ {demo_fps} fps "
          f"-> {frames_root}  (grasp_frame={gf}, carry={n - gf})")
    print(f"[demo] cameras.json + object_poses.npz + phases.json -> {out_dir}")


def run_viewer(robot, waypoints):
    import mujoco.viewer

    with mujoco.viewer.launch_passive(robot.model, robot.data) as viewer:
        while viewer.is_running():
            run(robot, waypoints, capture_every=10 ** 9, viewer=viewer, realtime=True)
            robot.reset_home()  # loop so you can keep tweaking and re-watching


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene", default="mug_rack_straight", choices=list(SCENES),
                    help="which goal-transfer scene / preset to drive")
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

    scene_path = HERE / SCENES[args.scene]
    waypoints = PRESETS.get(args.scene)
    if waypoints is None:
        print(f"[warn] no WAYPOINTS preset for '{args.scene}' yet — opening the "
              f"scene with the arm holding home (edit PRESETS to author it).")
        waypoints = []

    robot = Robot(scene_path)
    if args.record_demo:
        record_demo(robot, waypoints, args.record_demo, args.cams, args.width,
                    args.height, args.depth_max, args.demo_fps)
    elif args.view:
        run_viewer(robot, waypoints)
    else:
        out = args.out or (HERE / f"{args.scene}_demo.mp4")
        render_video(robot, waypoints, out, args.fps, args.cams, args.width, args.height)


if __name__ == "__main__":
    main()

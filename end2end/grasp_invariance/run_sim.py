#!/usr/bin/env python3
"""Sim driver for the grasp-invariance scene (MuJoCo physics + Panda controller + ZMQ RGB-D)."""

import argparse
import os
import sys
import threading
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from poil.transport.transport import ZMQTransport
from poil.sim.robots import create_controller
from poil.sim.mujoco_sender import MuJoCoSender
from poil.sim.camera_utils import compute_extrinsics

SCENE = HERE / "scene.xml"
SIM_CFG = HERE / "sim_config.yaml"
SIM_PORT, PIPELINE_PORT, GRASP_PORT = 5555, 5556, 5557
SIM_CONFIG = ROOT / "end2end" / "configs" / "sim_config.yaml"
B2W_PATH = ROOT / "end2end" / "configs" / "robot_base_to_world.npy"


def camera_names(model):
    return [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_CAMERA, i)
            for i in range(model.ncam)]


def write_sim_config(model, data, cams, width, height, fps):
    """Write sim_config.yaml (ZMQ endpoints + per-camera extrinsics)."""
    cameras = []
    for i, name in enumerate(cams):
        ext = compute_extrinsics(model, data, name)  # world->cam (OpenCV)
        cameras.append({
            "serial_number": f"sim_cam_{i}", "name": f"cam_{i}",
            "channel": f"CAMERA_{i}_RGBD", "width": width, "height": height,
            "extrinsic": ext.tolist(),
        })
    cfg = {
        "transport": "zmq",
        "zmq_desktop": f"tcp://localhost:{PIPELINE_PORT}",
        "zmq_sensor_pc": f"tcp://localhost:{SIM_PORT}",
        "zmq_grasp_server": f"tcp://localhost:{GRASP_PORT}",
        "width": width, "height": height, "capture_fps": fps, "send_fps": fps,
        "depth_min_m": 0.01, "depth_max_m": 2.0, "scale_factor": 6.0,
        "window_len": 12, "stride": 6, "inference_interval": 1.0,
        "jpeg_quality": 90, "cameras": cameras,
    }
    SIM_CONFIG.parent.mkdir(parents=True, exist_ok=True)
    with open(SIM_CONFIG, "w") as f:
        yaml.dump(cfg, f, default_flow_style=False, sort_keys=False)
    np.save(B2W_PATH, np.eye(4))  # panda at world origin
    print(f"  sim_config:          {SIM_CONFIG}  ({len(cameras)} cams)")
    print(f"  robot_base_to_world: {B2W_PATH}  (identity)")


def tilt_about_point(data, qadr, dadr, pivot, axis, deg):
    """Rigidly rotate the mug free joint by ``deg`` about a world ``pivot``.

    Pivoting at the grasp point (finger midpoint) keeps the grasped region near
    the fingers, so a moderate tilt perturbs the pose without flinging the
    object out of the gripper. Velocity is zeroed so the controller takes over.
    """
    p = data.qpos[qadr:qadr + 3].copy()
    q = data.qpos[qadr + 3:qadr + 7].copy()
    rq = np.zeros(4)
    mujoco.mju_axisAngle2Quat(rq, np.asarray(axis, dtype=float), np.deg2rad(deg))
    rel_rot = np.zeros(3)
    mujoco.mju_rotVecQuat(rel_rot, p - pivot, rq)
    q_new = np.zeros(4)
    mujoco.mju_mulQuat(q_new, rq, q)
    data.qpos[qadr:qadr + 3] = pivot + rel_rot
    data.qpos[qadr + 3:qadr + 7] = q_new
    data.qvel[dadr:dadr + 6] = 0.0


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene", type=Path, default=SCENE,
                    help="MuJoCo scene XML to load (default: scene.xml)")
    ap.add_argument("--object-name", default="mug",
                    help="manipulated free-body name (default: mug)")
    ap.add_argument("--object-joint", default="mug_jnt",
                    help="manipulated freejoint name (default: mug_jnt)")
    ap.add_argument("--headless", action="store_true", help="no viewer window")
    ap.add_argument("--fps", type=int, default=15, help="render/publish rate")
    ap.add_argument("--record", type=Path, default=None,
                    help="parent dir to dump per-camera PNG frames "
                         "(<dir>/<tag>/<cam>/NNNNNN.png); <tag> is per-run so "
                         "several poses accumulate side by side)")
    ap.add_argument("--record-format", choices=["png", "jpg"], default="png",
                    help="recorded frame format. These frames are for HUMANS — "
                         "perception gets its own JPEG-90 stream over ZMQ, not "
                         "these files — so jpg costs nothing that matters and "
                         "is ~3.5x smaller (121 -> 34 kB/frame at q90).")
    ap.add_argument("--record-quality", type=int, default=90,
                    help="JPEG quality for --record-format jpg")
    ap.add_argument("--record-tag", type=str, default=None,
                    help="subfolder name under --record (default: derived from "
                         "the mug start pose, e.g. lying_yaw90_x0.45)")
    ap.add_argument("--record-poses", type=Path, default=None,
                    help="save the arm+object trajectory (arm_qpos, finger_qpos, "
                         "object pos/quat, carry_frame) to this .npz on teardown, "
                         "for the arm+object motion-strobe figure")
    # ── Mug start-pose override (experiment with eval poses w/o editing scene) ──
    ap.add_argument("--lying", action="store_true",
                    help="start the mug on its side (90deg about world x) "
                         "instead of the scene keyframe's pose")
    ap.add_argument("--mug-x", type=float, default=None,
                    help="override mug start x (m); default = scene keyframe")
    ap.add_argument("--mug-y", type=float, default=None,
                    help="override mug start y (m); default = scene keyframe")
    ap.add_argument("--mug-yaw", type=float, default=None,
                    help="mug yaw about world z (deg); default = scene keyframe. "
                         "Any of --lying/--mug-x/--mug-y/--mug-yaw triggers the "
                         "override (mug is dropped and settled onto the table).")
    # ── Arm position-servo gains (soften to smooth jerky velocity-control) ──
    # Controller/execution params default to run_sim.yaml; CLI (non-None) overrides.
    ap.add_argument("--sim-config", type=Path, default=SIM_CFG,
                    help="controller/execution YAML (default: run_sim.yaml here)")
    ap.add_argument("--kp", type=float, default=None,
                    help="override arm actuator position gain (else run_sim.yaml / "
                         "panda.xml default 4500/3500/2000). Try ~2000.")
    ap.add_argument("--kd", type=float, default=None,
                    help="override arm actuator damping (else yaml / kp/10). Try ~200.")
    ap.add_argument("--nullspace-gain", type=float, default=None,
                    help="override elbow-toward-home strength (else run_sim.yaml, "
                         "which defaults to 1.5; base controller default is 0.5). "
                         "Higher = smoother/preview-like elbow. Try 1.0-2.0.")
    # ── Disturbance: tilt the mug about the grasp point once carrying ──
    ap.add_argument("--disturb-delay", type=float, default=-1.0,
                    help="seconds after carry is detected before injecting the tilt "
                         "(<0 disables the disturbance)")
    ap.add_argument("--disturb-deg", type=float, default=30.0,
                    help="tilt angle (deg) about the grasp point")
    ap.add_argument("--disturb-axis", type=float, nargs=3, default=[0.0, 1.0, 0.0],
                    help="world tilt axis (default world-Y; flip sign for the other way)")
    ap.add_argument("--carry-thresh", type=float, default=0.08,
                    help="mug displacement (m) from start that counts as 'carrying'")
    args = ap.parse_args()

    # Resolve controller/execution params: CLI (if given) overrides run_sim.yaml,
    # which overrides the built-in fallback.
    sim_cfg_raw = {}
    if args.sim_config and Path(args.sim_config).exists():
        with open(args.sim_config) as f:
            sim_cfg_raw = yaml.safe_load(f) or {}
        print(f"[controller] loaded {args.sim_config}")
    ctrl_cfg = sim_cfg_raw.get("controller", {}) or {}
    scene_cfg = sim_cfg_raw.get("scene", {}) or {}
    mug_mass = scene_cfg.get("mug_mass")     # total mug mass (kg); None = keep XML
    kp = args.kp if args.kp is not None else ctrl_cfg.get("kp")
    kd = args.kd if args.kd is not None else ctrl_cfg.get("kd")
    nullspace_gain = (args.nullspace_gain if args.nullspace_gain is not None
                      else ctrl_cfg.get("nullspace_gain", 0.5))
    grip_force = ctrl_cfg.get("grip_force")   # gripper squeeze cap (N)
    grip_kp = ctrl_cfg.get("grip_kp")         # gripper servo P gain
    # Hardware overrides applied AFTER the controller is built, because
    # MuJoCoPandaController._setup_gripper() unconditionally stamps
    # [2.0, 0.1, 0.01] onto every finger-body geom at construction — an XML
    # friction would be silently overwritten. tcp_offset likewise lives on the
    # shared RobotConfig (sim/robots/panda.py), which other experiments use, so
    # it is overridden per-run here instead of edited there.
    gripper_friction = ctrl_cfg.get("gripper_friction")  # [slide, tors, roll] | None
    tcp_offset = ctrl_cfg.get("tcp_offset")   # hand origin -> fingertip (m) | None
    hold_after_converge = bool(ctrl_cfg.get("hold_after_converge", False))
    grip_close_seconds = float(ctrl_cfg.get("grip_close_seconds", 0.0) or 0.0)

    width, height = 640, 480
    control_dt = 0.02  # 50 Hz controller

    scene_path = args.scene
    if not scene_path.is_absolute():
        scene_path = HERE / scene_path
    model = mujoco.MjModel.from_xml_path(str(scene_path))
    data = mujoco.MjData(model)
    kid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "home")
    if kid >= 0:
        mujoco.mj_resetDataKeyframe(model, data, kid)

    # ── Optional arm position-servo gain override (softer = smoother tracking) ──
    # Affine position actuators: force = gainprm[0]*ctrl + biasprm[1]*q + biasprm[2]*qvel,
    # so kp = gainprm[0] = -biasprm[1], kd = -biasprm[2]. Arm = actuator1..7
    # (leave the gripper, actuator8, alone). gravcomp holds pose, so lowering kp
    # only softens trajectory tracking — it low-passes the jerky velocity-IK
    # command instead of transmitting the jerk to the grasped mug.
    if kp is not None or kd is not None:
        kd_eff = kd if kd is not None else (kp / 10.0 if kp else None)
        for i in range(1, 8):
            aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"actuator{i}")
            if aid < 0:
                continue
            if kp is not None:
                model.actuator_gainprm[aid, 0] = kp
                model.actuator_biasprm[aid, 1] = -kp
            if kd_eff is not None:
                model.actuator_biasprm[aid, 2] = -kd_eff
        print(f"[gains] arm actuators kp={kp} kd={kd_eff}")

    # ── Gripper (actuator8): squeeze-force cap + optional servo P gain ──
    a8 = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "actuator8")
    if a8 >= 0 and grip_force is not None:
        model.actuator_forcerange[a8] = [-grip_force, grip_force]
    if a8 >= 0 and grip_kp is not None:
        model.actuator_biasprm[a8, 1] = -grip_kp
        # keep the ctrl(0..255) -> width(0..0.04) mapping: width = gainprm0*ctrl/kp
        model.actuator_gainprm[a8, 0] = 0.04 * grip_kp / 255.0
    if a8 >= 0 and (grip_force is not None or grip_kp is not None):
        print(f"[gripper] force={grip_force} kp={grip_kp}")

    # Seed filtered position-servo activations (arm actuators with dyntype=filter)
    # to the current joint angles, so the low-passed reference starts AT the home
    # pose instead of 0 (which would collapse the arm during the settle loop).
    for aid in range(model.nu):
        adr = int(model.actuator_actadr[aid])
        if adr < 0:
            continue  # no activation state (dyntype=none, e.g. the gripper)
        jid = int(model.actuator_trnid[aid, 0])
        qadr = int(model.jnt_qposadr[jid])
        data.act[adr] = data.qpos[qadr]

    mujoco.mj_forward(model, data)

    cams = camera_names(model)
    print(f"\n{'='*60}\nRUN_SIM: {scene_path.name}  cams={cams}\n{'='*60}")

    # Manipulated object free joint + grasp-point bodies for the disturbance.
    tj = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, args.object_joint)
    if tj < 0:
        raise RuntimeError(f"freejoint not found: {args.object_joint}")
    mug_qadr = int(model.jnt_qposadr[tj])
    mug_dadr = int(model.jnt_dofadr[tj])
    mug_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, args.object_name)
    if mug_bid < 0:
        raise RuntimeError(f"object body not found: {args.object_name}")
    lf = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_finger")
    rf = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_finger")

    # Optional mug mass override: scale body mass + inertia proportionally
    # (same shape, different density). Set before the settle so physics is right.
    if mug_mass is not None and model.body_mass[mug_bid] > 0:
        ratio = float(mug_mass) / float(model.body_mass[mug_bid])
        model.body_mass[mug_bid] *= ratio
        model.body_inertia[mug_bid] *= ratio
        print(f"[{args.object_name}] mass -> {mug_mass:.4f} kg (x{ratio:.3f})")

    # ── Optional mug start-pose override (drop + settle onto the table) ──
    if args.lying or args.mug_x is not None or args.mug_y is not None \
            or args.mug_yaw is not None:
        x = args.mug_x if args.mug_x is not None else float(data.qpos[mug_qadr])
        y = args.mug_y if args.mug_y is not None else float(data.qpos[mug_qadr + 1])
        yaw = args.mug_yaw if args.mug_yaw is not None else 0.0
        # base = upright (identity) or lying (90deg about world x); then yaw about z.
        q_base = np.array([1.0, 0.0, 0.0, 0.0])
        if args.lying:
            mujoco.mju_axisAngle2Quat(q_base, np.array([1.0, 0.0, 0.0]), np.pi / 2)
        q_yaw = np.zeros(4)
        mujoco.mju_axisAngle2Quat(q_yaw, np.array([0.0, 0.0, 1.0]), np.radians(yaw))
        q = np.zeros(4)
        mujoco.mju_mulQuat(q, q_yaw, q_base)  # yaw ∘ base
        # Drop from above the 0.15 m table; the settle loop rests it on the surface.
        data.qpos[mug_qadr:mug_qadr + 7] = [x, y, 0.30, *q]
        data.qvel[mug_dadr:mug_dadr + 6] = 0.0
        mujoco.mj_forward(model, data)
        for _ in range(800):  # ~1.6 s of physics to settle (arm holds home ctrl)
            mujoco.mj_step(model, data)
        print(f"[{args.object_name}] start override: x={x:.3f} y={y:.3f} yaw={yaw:.0f}deg "
              f"lying={args.lying} -> settled "
              f"xyz={np.asarray(data.qpos[mug_qadr:mug_qadr + 3]).round(3).tolist()}")

    mug_start = data.xpos[mug_bid].copy()
    carry_t = None        # wall time carry was first detected
    disturbed = args.disturb_delay < 0  # True = skip disturbance

    transport = ZMQTransport(
        pub_endpoint=f"tcp://*:{SIM_PORT}",
        sub_endpoints=[f"tcp://localhost:{PIPELINE_PORT}"],
    )
    stop = threading.Event()
    threading.Thread(
        target=lambda: [transport.handle_timeout(100) for _ in iter(int, 1)
                        if not stop.is_set()],
        daemon=True,
    ).start()

    sender = MuJoCoSender(model, data, transport, cams, width=width, height=height)
    controller = create_controller("panda", model, data, transport,
                                   nullspace_gain=nullspace_gain)
    controller.hold_after_converge = hold_after_converge
    controller.grip_close_seconds = grip_close_seconds
    if grip_close_seconds > 0.0:
        print(f"[gripper] closing is RAMPED over {grip_close_seconds:.2f}s "
              f"(a step close hits the object instead of gripping it)")
    if hold_after_converge:
        print("[controller] hold_after_converge: on convergence the arm STAYS "
              "at the goal holding the object (no release, no retract)")
    if tcp_offset is not None:
        controller.robot_config.tcp_offset = float(tcp_offset)
        print(f"[gripper] tcp_offset -> {float(tcp_offset):.4f} m "
              f"(hand origin to fingertip)")
    if gripper_friction is not None:
        fr = [float(v) for v in gripper_friction]
        for jid in controller._gripper_joint_ids:
            bid = model.jnt_bodyid[jid]
            for gid in range(model.ngeom):
                if model.geom_bodyid[gid] == bid:
                    model.geom_friction[gid] = fr
        print(f"[gripper] finger friction -> {fr} (slide/torsional/rolling)")
    write_sim_config(model, data, cams, width, height, args.fps)
    sender.publish_camera_info()

    viewer = mujoco.viewer.launch_passive(model, data) if not args.headless else None

    rec_renderer = None
    rec_idx = 0
    record_root = None
    mug_poses = []   # GT mug world pose (xyz+quat) per render frame, for A/B eval
    # ── Optional arm+object pose recording (for the motion-strobe figure) ──
    rec_poses = args.record_poses is not None
    rp_pos, rp_quat, rp_armq, rp_fingq, rp_carry = [], [], [], [], [None]
    if rec_poses:
        arm_qadr = [int(model.jnt_qposadr[mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_JOINT, f"joint{i}")]) for i in range(1, 8)]
        fing_qadr = [int(model.jnt_qposadr[mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_JOINT, f"finger_joint{i}")]) for i in (1, 2)]
    if args.record is not None:
        import cv2
        if args.record_tag:
            tag = args.record_tag
        else:
            tag = "lying" if args.lying else "upright"
            if args.mug_yaw is not None:
                tag += f"_yaw{int(args.mug_yaw)}"
            if args.mug_x is not None:
                tag += f"_x{args.mug_x:.2f}"
            if args.mug_y is not None:
                tag += f"_y{args.mug_y:.2f}"
        record_root = args.record / tag
        rec_ext = args.record_format
        rec_params = ([int(cv2.IMWRITE_JPEG_QUALITY), int(args.record_quality)]
                      if rec_ext == "jpg" else [])
        rec_renderer = mujoco.Renderer(model, height=height, width=width)
        for c in cams:
            (record_root / c).mkdir(parents=True, exist_ok=True)
        print(f"  recording per-camera frames -> "
              f"{record_root}/<cam>/NNNNNN.{rec_ext}"
              + (f" (q{args.record_quality})" if rec_ext == "jpg" else ""))

    physics_dt = model.opt.timestep
    render_period = 1.0 / args.fps
    viewer_sync_period = 1.0 / 60.0  # 60 Hz is plenty for the eye
    t_ctrl = t_render = t_viewer = t_log = time.monotonic()
    steps = 0
    sim_t0 = data.time
    # Adaptive real-time throttle anchors: sleep only when sim is AHEAD of wall
    # time, otherwise charge into the next step to catch up after a slow render.
    wall_anchor = time.monotonic()
    sim_anchor = data.time
    print(f"  physics {1/physics_dt:.0f} Hz | render {args.fps} Hz | "
          f"{'headless' if args.headless else 'viewer'}\n")

    # Some imported lib (ZMQ/EGL) swallows the default SIGINT, so an external
    # SIGINT/SIGTERM would never reach the loop and the teardown `finally`
    # (mug_poses.npz + --record-poses save) would be lost to kill -9. Re-assert
    # handlers that raise KeyboardInterrupt so teardown is reliable.
    import signal as _signal

    def _raise_kbd(*_):
        raise KeyboardInterrupt

    _signal.signal(_signal.SIGINT, _raise_kbd)
    _signal.signal(_signal.SIGTERM, _raise_kbd)

    try:
        while viewer is None or viewer.is_running():
            now = time.monotonic()
            if now - t_ctrl >= control_dt:
                controller.step(control_dt)
                t_ctrl = now
            mujoco.mj_step(model, data)
            steps += 1

            # ── Disturbance: detect carry, then tilt about the grasp point ──
            if not disturbed:
                lifted = np.linalg.norm(data.xpos[mug_bid] - mug_start)
                if carry_t is None and lifted > args.carry_thresh:
                    carry_t = now
                    print(f"[disturb] carry detected (moved {lifted:.3f} m); "
                          f"tilting in {args.disturb_delay:.1f}s")
                if carry_t is not None and now - carry_t >= args.disturb_delay:
                    pivot = 0.5 * (data.xpos[lf] + data.xpos[rf])
                    tilt_about_point(data, mug_qadr, mug_dadr, pivot,
                                     args.disturb_axis, args.disturb_deg)
                    disturbed = True
                    print(f"[disturb] injected {args.disturb_deg:.0f} deg tilt about "
                          f"grasp point (frame {rec_idx})")

            if now - t_render >= render_period:
                sender.render_and_publish()
                sender.publish_camera_info()
                controller.publish_joint_state()
                if rec_renderer is not None:
                    import cv2
                    for c in cams:
                        rec_renderer.update_scene(data, camera=c)
                        bgr = cv2.cvtColor(rec_renderer.render(), cv2.COLOR_RGB2BGR)
                        cv2.imwrite(str(record_root / c / f"{rec_idx:06d}.{rec_ext}"),
                                    bgr, rec_params)
                    rec_idx += 1
                if record_root is not None:
                    mug_poses.append(np.concatenate(
                        [data.xpos[mug_bid].copy(), data.xquat[mug_bid].copy()]))
                if rec_poses:
                    rp_armq.append(data.qpos[arm_qadr].copy())
                    rp_fingq.append(data.qpos[fing_qadr].copy())
                    rp_pos.append(data.xpos[mug_bid].copy())
                    rp_quat.append(data.xquat[mug_bid].copy())
                    if rp_carry[0] is None and carry_t is not None:
                        rp_carry[0] = len(rp_armq) - 1
                t_render = time.monotonic()
            if viewer is not None and now - t_viewer >= viewer_sync_period:
                viewer.sync()
                t_viewer = now
            # Sleep only if sim has run ahead of wall time; never block catch-up.
            slack = (wall_anchor + (data.time - sim_anchor)) - time.monotonic()
            if slack > 0:
                time.sleep(slack)
            if now - t_log >= 1.0:
                rtf = (data.time - sim_t0) / (now - t_log)
                print(f"[sim] {steps/(now-t_log):.0f} Hz  RTF={rtf:.2f}x")
                steps, t_log, sim_t0 = 0, now, data.time
    except KeyboardInterrupt:
        print("\n[sim] stopped.")
    finally:
        stop.set()
        if rec_renderer is not None:
            rec_renderer.close()
            print(f"[sim] saved {rec_idx} frames/cam -> {args.record}")
        if record_root is not None and mug_poses:
            rod_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "rack_rod")
            rod_pos = (data.geom_xpos[rod_id].copy() if rod_id >= 0
                       else np.zeros(3))
            np.savez(record_root / "mug_poses.npz",
                     poses=np.asarray(mug_poses, dtype=np.float64),  # (T, 7)
                     rod_pos=rod_pos, mug_start=mug_start)
            print(f"[sim] saved {len(mug_poses)} object GT poses + rod_pos -> "
                  f"{record_root}/mug_poses.npz")
        if rec_poses and rp_armq:
            cf = rp_carry[0] if rp_carry[0] is not None else 0
            args.record_poses.parent.mkdir(parents=True, exist_ok=True)
            np.savez(args.record_poses,
                     positions=np.asarray(rp_pos, np.float64),
                     quats=np.asarray(rp_quat, np.float64),
                     arm_qpos=np.asarray(rp_armq, np.float64),
                     finger_qpos=np.asarray(rp_fingq, np.float64),
                     carry_frame=np.array(cf, np.int64),
                     body_name=np.array(args.object_name))
            print(f"[sim] saved {len(rp_armq)} arm+object poses "
                  f"(carry_frame={cf}) -> {args.record_poses}")
        if viewer is not None:
            viewer.close()
        transport.close()


if __name__ == "__main__":
    main()

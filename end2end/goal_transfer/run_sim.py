#!/usr/bin/env python3
"""Minimal sim driver for the goal-transfer scenes (physics + controller + publish).

Loads one of the ``scene_*.xml`` files directly (NO scene_builder), resets to the
``home`` keyframe, and runs MuJoCo physics + the panda controller + multi-view
RGBD/JOINT_STATE publishing — all in ONE process. Only perception (run_pipeline)
needs its own process to keep physics real-time, so there is no separate
controller process. Mirrors end2end_exps/perturbation/run_sim.py minus the
disturbance injection (goal transfer is about the CHANGED goal geometry, not a
mid-carry slip).

Panda sits at the world origin, so robot_base_to_world is identity.

Pick the task with ``--scene`` (default cube_box):
  scene_cube_box.xml            cube  -> tall-walled box
  scene_plate_rack.xml          plate -> tilted dish-rack slot
  scene_mug_rack_straight.xml   mug   -> straight-rod rack (demo goal)
  scene_mug_rack_L.xml          mug   -> L-hook rack        (deploy goal)

Run order (each in its own terminal):
  1. grasp server (anygrasp env):
       python realworld/scripts/pipeline/run_grasp_server.py
  2. this:
       python end2end_exps/goal_transfer/run_sim.py --scene scene_cube_box.xml
  3. pipeline:
       python realworld/scripts/pipeline/run_pipeline.py \
         --config configs/pipeline/<goal_transfer_cfg>.yaml --auto-start \
         --output results/goal_transfer
"""

import argparse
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


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene", default="scene_cube_box_tall.xml",
                    help="scene XML in this folder (scene_cube_box_tall.xml / "
                         "scene_plate_rack_tilted.xml / scene_mug_rack_L.xml)")
    ap.add_argument("--headless", action="store_true", help="no viewer window")
    ap.add_argument("--fps", type=int, default=15, help="render/publish rate")
    ap.add_argument("--record", type=Path, default=None,
                    help="dir to dump per-camera PNG frames (<dir>/<cam>/NNNNNN.png)")
    ap.add_argument("--record-poses", type=Path, default=None,
                    help="npz to save per-render-frame robot+object pose "
                         "(arm_qpos, finger_qpos, object pos/quat, carry_frame) "
                         "for the arm+object strobe figure")
    args = ap.parse_args()

    scene = (HERE / args.scene) if not Path(args.scene).is_absolute() else Path(args.scene)
    if not scene.exists():
        ap.error(f"scene not found: {scene}")

    width, height = 640, 480
    control_dt = 0.02  # 50 Hz controller

    model = mujoco.MjModel.from_xml_path(str(scene))
    data = mujoco.MjData(model)
    kid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "home")
    if kid >= 0:
        mujoco.mj_resetDataKeyframe(model, data, kid)
    mujoco.mj_forward(model, data)

    cams = camera_names(model)
    print(f"\n{'='*60}\nRUN_SIM: {scene.name}  cams={cams}\n{'='*60}")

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
    controller = create_controller("panda", model, data, transport)
    controller.hold_after_converge = True
    write_sim_config(model, data, cams, width, height, args.fps)
    sender.publish_camera_info()

    viewer = mujoco.viewer.launch_passive(model, data) if not args.headless else None

    rec_renderer = None
    rec_idx = 0
    if args.record is not None:
        rec_renderer = mujoco.Renderer(model, height=height, width=width)
        for c in cams:
            (args.record / c).mkdir(parents=True, exist_ok=True)
        print(f"  recording per-camera PNG frames -> {args.record}/<cam>/NNNNNN.png")

    # ── Optional robot+object pose recording (for the arm+object strobe figure) ──
    rec_poses = args.record_poses is not None
    rp_pos, rp_quat, rp_armq, rp_fingq = [], [], [], []
    rp_carry = {"frame": None}
    if rec_poses:
        mug_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "mug")
        arm_qadr = [int(model.jnt_qposadr[mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_JOINT, f"joint{i}")]) for i in range(1, 8)]
        fing_qadr = [int(model.jnt_qposadr[mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_JOINT, f"finger_joint{i}")]) for i in (1, 2)]
        mug_start = data.xpos[mug_bid].copy()

    # Some imported lib (ZMQ/EGL) swallows the default SIGINT, so an external
    # SIGINT/SIGTERM would never reach the loop and the pose-save `finally` would
    # be lost to kill -9. Re-assert handlers that raise KeyboardInterrupt so
    # teardown (and --record-poses saving) is reliable.
    import signal as _signal

    def _raise_kbd(*_):
        raise KeyboardInterrupt

    _signal.signal(_signal.SIGINT, _raise_kbd)
    _signal.signal(_signal.SIGTERM, _raise_kbd)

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

    try:
        while viewer is None or viewer.is_running():
            now = time.monotonic()
            if now - t_ctrl >= control_dt:
                controller.step(control_dt)
                t_ctrl = now
            mujoco.mj_step(model, data)
            steps += 1

            if now - t_render >= render_period:
                sender.render_and_publish()
                sender.publish_camera_info()
                controller.publish_joint_state()
                if rec_renderer is not None:
                    import cv2
                    for c in cams:
                        rec_renderer.update_scene(data, camera=c)
                        bgr = cv2.cvtColor(rec_renderer.render(), cv2.COLOR_RGB2BGR)
                        cv2.imwrite(str(args.record / c / f"{rec_idx:06d}.png"), bgr)
                    rec_idx += 1
                if rec_poses:
                    rp_pos.append(data.xpos[mug_bid].copy())
                    rp_quat.append(data.xquat[mug_bid].copy())
                    rp_armq.append(data.qpos[arm_qadr].copy())
                    rp_fingq.append(data.qpos[fing_qadr].copy())
                    if rp_carry["frame"] is None and \
                            np.linalg.norm(data.xpos[mug_bid] - mug_start) > 0.08:
                        rp_carry["frame"] = len(rp_pos) - 1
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
        if rec_poses and rp_pos:
            args.record_poses.parent.mkdir(parents=True, exist_ok=True)
            cf = rp_carry["frame"] if rp_carry["frame"] is not None else 0
            np.savez(
                args.record_poses,
                positions=np.asarray(rp_pos, np.float64),
                quats=np.asarray(rp_quat, np.float64),
                arm_qpos=np.asarray(rp_armq, np.float64),
                finger_qpos=np.asarray(rp_fingq, np.float64),
                carry_frame=np.array(cf, np.int64),
                body_name=np.array("mug"),
            )
            print(f"[sim] saved {len(rp_pos)} robot+object poses "
                  f"(carry_frame={cf}) -> {args.record_poses}")
        if viewer is not None:
            viewer.close()
        transport.close()


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Full real-world pipeline: RGBD receive → semantic transfer → track → BCSDM control.

Phases:
  A. Startup (parse args, load config, start receiver)
  B. Capture RGBD snapshot from live cameras
  C. Online 3D semantic transfer (with user approval loop)
  D. Prepare BCSDM controller + MVTracker query points
  E. Main tracking + control loop (publish GRIPPER_COMMAND over LCM)
  F. Cleanup
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "third_party"))

from poil.bcsdm import PointSetBCSDMController as BCSDMController
from poil.transport.config import load_config
from poil.transport.messages import gripper_command_t, joint_state_t
from poil.transport.receiver import RealWorldReceiver
from poil.perception.tracker import TrackerInterface


# ──────────────────────────────────────────────────────────────────────────────
# Phase B: Capture RGBD snapshot
# ──────────────────────────────────────────────────────────────────────────────


def capture_snapshot(receiver: RealWorldReceiver, output_dir: str) -> str:
    """Grab the latest frame from each camera and save in load_multiview_data format.

    Returns the snapshot directory path.
    """
    os.makedirs(output_dir, exist_ok=True)

    data = receiver.get_tracking_data()
    rgbs = data["rgbs"]    # (V, K, H, W, 3) float32 [0-255]
    depths = data["depths"]  # (V, K, H, W, 1) float32, scaled
    V = rgbs.shape[0]
    scale_factor = receiver.config.scale_factor

    views_json = []
    for i in range(V):
        # Take the latest frame (last in window)
        rgb = rgbs[i, -1].astype(np.uint8)  # (H, W, 3) RGB
        depth = depths[i, -1, :, :, 0] / scale_factor  # unscale → meters

        # Save RGB as PNG (convert RGB→BGR for cv2)
        rgb_path = os.path.join(output_dir, f"rgb_{i}.png")
        cv2.imwrite(rgb_path, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

        # Save depth as NPY
        depth_path = os.path.join(output_dir, f"depth_{i}.npy")
        np.save(depth_path, depth.astype(np.float32))

        # Build camera view entry (intrinsics from config, extrinsics from config)
        cam = receiver.config.cameras[i]
        intr = receiver.intrinsics[i]
        if intr is None:
            # Fallback: identity (shouldn't happen if camera_info received)
            intr = np.eye(3)
        extr = receiver.extrinsics[i]  # (4,4) world-to-camera, unscaled

        views_json.append({
            "camera_name": cam.name,
            "intrinsic": intr.tolist(),
            "extrinsic": extr.tolist(),
        })

    cameras_path = os.path.join(output_dir, "cameras.json")
    with open(cameras_path, "w") as f:
        json.dump({"views": views_json}, f, indent=2)

    print(f"[Snapshot] Saved {V} views to {output_dir}")
    return output_dir


# ──────────────────────────────────────────────────────────────────────────────
# Phase C: Online semantic transfer
# ──────────────────────────────────────────────────────────────────────────────


def run_semantic_transfer(
    demo_data_dir: str,
    target_data_dir: str,
    grounding_config_path: str,
    output_dir: str,
    device: str = "cuda",
) -> dict:
    """Run 3D semantic transfer pipeline and return result dict."""
    from poil.perception.grounding import GroundingConfig
    from poil.perception.semantic_transfer import SemanticTransferPipeline3D

    pipeline = SemanticTransferPipeline3D(device=device)
    config = GroundingConfig.from_json(grounding_config_path)

    result = pipeline.run(
        demo_data_dir=demo_data_dir,
        target_data_dir=target_data_dir,
        config=config,
        output_dir=output_dir,
    )
    return result


def show_visualization(image_path: str) -> None:
    """Try to open an image for the user to inspect."""
    if not os.path.exists(image_path):
        print(f"  (visualization not found: {image_path})")
        return

    # Try xdg-open / open / display
    for cmd in ["xdg-open", "open", "display", "eog"]:
        try:
            subprocess.Popen(
                [cmd, image_path],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            print(f"  Opened: {image_path}")
            return
        except FileNotFoundError:
            continue
    print(f"  (could not open viewer, see: {image_path})")


def user_approval_loop(
    receiver: RealWorldReceiver,
    demo_data_dir: str,
    grounding_config_path: str,
    base_output_dir: str,
    device: str,
) -> tuple:
    """Interactive capture → transfer → approve loop.

    Returns (correspondences_list, output_dir) on accept, or None on quit.
    """
    attempt = 0
    while True:
        attempt += 1
        print(f"\n{'=' * 60}")
        print(f"CAPTURE ATTEMPT {attempt}")
        print(f"{'=' * 60}")

        # Capture snapshot
        snapshot_dir = os.path.join(base_output_dir, f"snapshot_{attempt:03d}")
        capture_snapshot(receiver, snapshot_dir)

        # Run semantic transfer
        transfer_output = os.path.join(base_output_dir, f"transfer_{attempt:03d}")
        print("\n[SemanticTransfer] Running 3D pipeline...")
        result = run_semantic_transfer(
            demo_data_dir=demo_data_dir,
            target_data_dir=snapshot_dir,
            grounding_config_path=grounding_config_path,
            output_dir=transfer_output,
            device=device,
        )

        # Load correspondences from saved JSON
        affine_json = os.path.join(transfer_output, "4_matching", "affine_matrix.json")
        if not os.path.exists(affine_json):
            print("[ERROR] Semantic transfer did not produce correspondences.")
            print("  Check output in:", transfer_output)
        else:
            with open(affine_json) as f:
                affine_data = json.load(f)
            correspondences = affine_data["correspondences"]
            n_corr = len(correspondences)
            avg_sim = affine_data.get("avg_similarity", 0.0)
            print(f"\n[Result] {n_corr} correspondences, avg similarity: {avg_sim:.4f}")

        # Show visualization
        viz_path = os.path.join(transfer_output, "4_matching", "affine_overlay.png")
        show_visualization(viz_path)

        # Prompt user
        print("\n  [a]ccept — proceed to tracking + control")
        print("  [r]e-capture — take a new snapshot and re-run transfer")
        print("  [q]uit — exit pipeline")
        while True:
            choice = input("  > ").strip().lower()
            if choice in ("a", "accept"):
                return correspondences, transfer_output
            elif choice in ("r", "re-capture", "recapture"):
                break  # go back to capture loop
            elif choice in ("q", "quit"):
                return None
            else:
                print("  Please enter 'a', 'r', or 'q'.")


# ──────────────────────────────────────────────────────────────────────────────
# Phase D: Prepare BCSDM + Tracker
# ──────────────────────────────────────────────────────────────────────────────


def prepare_bcsdm_and_tracker(
    correspondences: list,
    demo_data_dir: str,
    demo_recording_path: str,
    n_keypoints: int,
    tracker: TrackerInterface,
    config,
    eta: float,
    v_max: float,
    omega_max: float,
    convergence_threshold: float,
) -> tuple:
    """Set up BCSDMController and tracker query points from correspondences.

    Returns (bcsdm_controller, n_control_keypoints).
    """
    from BCSDM.mujoco_demo.semantic_keypoints import (
        correspondences_to_local_keypoints,
        generate_demo_trajectories,
        select_keypoints_fps,
    )

    # Select N well-distributed keypoints
    selected = select_keypoints_fps(correspondences, n_keypoints)
    n_control = len(selected)

    # Get demo initial pose from recording
    demo_data = np.load(demo_recording_path)
    demo_pos = demo_data["mug_positions"][0]
    demo_quat = demo_data["mug_quaternions"][0]
    print(f"[BCSDM] Demo initial pose: pos={demo_pos}, quat={demo_quat}")

    # Convert correspondences to object-local keypoints (demo frame)
    demo_local_kps = correspondences_to_local_keypoints(
        selected, demo_pos, demo_quat, key="demo_xyz"
    )

    # Generate demo trajectories
    demo_trajectories, _ = generate_demo_trajectories(
        demo_recording_path, demo_local_kps
    )

    # Build tracker query points from target_xyz (world frame, meters)
    query_points_world = np.array(
        [c["target_xyz"] for c in selected], dtype=np.float32
    )
    tracker.set_query_points(query_points_world)
    print(f"[Tracker] Set {query_points_world.shape[0]} query points (control)")

    # Create BCSDM controller
    bcsdm = BCSDMController(
        demo_trajectories=demo_trajectories,
        eta=eta,
        v_max=v_max,
        omega_max=omega_max,
        convergence_threshold=convergence_threshold,
    )

    return bcsdm, n_control


# ──────────────────────────────────────────────────────────────────────────────
# Phase E: Main tracking + control loop
# ──────────────────────────────────────────────────────────────────────────────


def _compute_gripper_pose_world(joint_angles, robot_base_to_world,
                                robot_type="piper", tcp_offset=0.0):
    """Compute gripper (TCP) 4x4 pose in world frame from joint angles.

    tcp_offset is applied along the hand frame's local +z axis.
    """
    if robot_type == "panda":
        from poil.grasp.panda_kinematics import PandaKinematics
        T_ee_base = PandaKinematics().ee_pose(joint_angles[:7])  # 4x4, hand in base
        T_tcp_local = np.eye(4)
        T_tcp_local[2, 3] = tcp_offset
        T_tcp_base = T_ee_base @ T_tcp_local
    else:
        from scipy.spatial.transform import Rotation as R
        from realworld.piper_sdk.piper_sdk.kinematics.piper_fk import (
            C_PiperForwardKinematics,
        )
        link_poses = C_PiperForwardKinematics().CalFK(joint_angles[:6])
        x, y, z, r, p, yaw = link_poses[-1]  # mm, deg (ZYX intrinsic)
        T_hand_base = np.eye(4)
        T_hand_base[:3, 3] = np.array([x, y, z]) * 1e-3
        T_hand_base[:3, :3] = R.from_euler(
            "ZYX", [yaw, p, r], degrees=True
        ).as_matrix()
        T_tcp_local = np.eye(4)
        T_tcp_local[2, 3] = tcp_offset
        T_tcp_base = T_hand_base @ T_tcp_local

    return robot_base_to_world @ T_tcp_base


def _compute_gripper_pos_world(joint_angles, robot_base_to_world, robot_type="piper",
                               tcp_offset=0.0):
    """Compute gripper (TCP) position in world frame from joint angles."""
    return _compute_gripper_pose_world(
        joint_angles, robot_base_to_world, robot_type=robot_type,
        tcp_offset=tcp_offset,
    )[:3, 3]


class JointStateSubscriber:
    """Latest joint angles, plus enough history to answer "where was the arm then".

    The history exists because MVTracker's result describes the object at the
    END of its window, not at the moment the result comes back — inference takes
    real time and the arm keeps moving through it.  Pairing those stale
    keypoints with the arm's pose NOW bakes that gap into the anchor and every
    FK-propagated point after it inherits the error.  So the caller asks for the
    pose at the window's timestamp instead, and this has to be able to answer.
    """

    HISTORY_SECONDS = 10.0

    def __init__(self, transport):
        self._transport = transport
        self._lock = __import__("threading").Lock()
        self._joint_angles = None
        self._history = __import__("collections").deque()  # (t, list(q))
        self._transport.subscribe("JOINT_STATE", self._on_joint_state)

    def _on_joint_state(self, channel: str, data: bytes) -> None:
        msg = joint_state_t.decode(data)
        q = list(msg.joint_angles)
        now = time.time()
        with self._lock:
            self._joint_angles = q
            self._history.append((now, q))
            cutoff = now - self.HISTORY_SECONDS
            while self._history and self._history[0][0] < cutoff:
                self._history.popleft()

    @property
    def joint_angles(self):
        with self._lock:
            return self._joint_angles

    def angles_at(self, t):
        """Joint angles as of wall time ``t``, linearly interpolated.

        Falls back to the nearest end of the history when ``t`` is outside it —
        which is the honest answer, and better than refusing: a caller with no
        history yet still wants the best estimate available, and the error it
        introduces is bounded by how far outside it asked.
        """
        with self._lock:
            hist = list(self._history)
        if not hist:
            return self._joint_angles
        if t <= hist[0][0]:
            return hist[0][1]
        if t >= hist[-1][0]:
            return hist[-1][1]
        lo = 0
        hi = len(hist) - 1
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if hist[mid][0] <= t:
                lo = mid
            else:
                hi = mid
        (t0, q0), (t1, q1) = hist[lo], hist[hi]
        if t1 - t0 < 1e-9:
            return q1
        a = (t - t0) / (t1 - t0)
        return [(1 - a) * x0 + a * x1 for x0, x1 in zip(q0, q1)]


KP_COLORS = [
    [0.12, 0.47, 0.71], [1.0, 0.50, 0.05], [0.17, 0.63, 0.17],
    [0.84, 0.15, 0.16], [0.58, 0.40, 0.74], [0.55, 0.34, 0.29],
    [0.89, 0.47, 0.76], [0.50, 0.50, 0.50], [0.74, 0.74, 0.13],
    [0.09, 0.75, 0.81],
]


def _backproject_latest_frame(receiver, downsample=4, depth_max=2.0):
    """Backproject the latest RGBD frame from all cameras into world-frame points.

    Returns (points, colors) with points (M, 3) float32 meters and
    colors (M, 3) uint8.  Fast CPU-only with downsampling.
    """
    V = receiver.num_cameras
    all_pts = []
    all_cols = []

    for cam_idx in range(V):
        with receiver._lock:
            lat_rgb = getattr(receiver, "latest_rgb", None)
            lat_dep = getattr(receiver, "latest_depth", None)
            if lat_rgb is not None and lat_rgb[cam_idx] is not None and lat_dep is not None and lat_dep[cam_idx] is not None:
                rgb = lat_rgb[cam_idx].copy()
                depth = lat_dep[cam_idx].copy()
            elif len(receiver.rgb_images[cam_idx]) > 0:
                rgb = receiver.rgb_images[cam_idx][-1].copy()
                depth = receiver.depth_images[cam_idx][-1].copy()
            else:
                continue
            intr = receiver.intrinsics[cam_idx]
            extr = receiver.extrinsics[cam_idx]

        if intr is None:
            continue

        # Unscale depth back to meters
        depth_m = depth / receiver.config.scale_factor
        depth_m[depth_m > depth_max] = 0.0

        H, W = depth_m.shape
        rgb_ds = rgb[::downsample, ::downsample]        # (h, w, 3)
        depth_ds = depth_m[::downsample, ::downsample]  # (h, w)

        valid = depth_ds > 0
        vs, us = np.where(valid)
        if len(vs) == 0:
            continue

        z = depth_ds[vs, us].astype(np.float64)
        u_full = us.astype(np.float64) * downsample
        v_full = vs.astype(np.float64) * downsample

        # Undistort pixel coordinates if camera has lens distortion
        dc = receiver.config.cameras[cam_idx].dist_coeffs
        if dc is not None and np.any(dc != 0):
            pts_2d = np.stack([u_full, v_full], axis=-1).reshape(-1, 1, 2)
            pts_undist = cv2.undistortPoints(pts_2d, intr, dc, P=intr)
            u_full = pts_undist[:, 0, 0]
            v_full = pts_undist[:, 0, 1]

        fx, fy = intr[0, 0], intr[1, 1]
        cx, cy = intr[0, 2], intr[1, 2]
        x_cam = (u_full - cx) * z / fx
        y_cam = (v_full - cy) * z / fy
        pts_cam = np.stack([x_cam, y_cam, z], axis=-1)

        E_inv = np.linalg.inv(extr)
        pts_world = (E_inv[:3, :3] @ pts_cam.T).T + E_inv[:3, 3]

        colors = rgb_ds[vs, us].astype(np.uint8)  # RGB [0-255]

        all_pts.append(pts_world.astype(np.float32))
        all_cols.append(colors)

    if not all_pts:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.uint8)

    return np.concatenate(all_pts), np.concatenate(all_cols)


def _setup_tracking_viser(bcsdm, n_control, receiver=None, port=8080,
                          viser_server=None):
    """Create (or reuse) a viser server for live tracking visualization.

    Shows demo trajectory curves, goal positions, live RGBD point cloud,
    "Start Tracking" and "Stop Control" buttons.

    Args:
        viser_server: If provided, reuse this server instead of creating one.

    Returns dict with server and handles, or None if viser unavailable.
    """
    try:
        import viser
    except ImportError:
        print("  [Viser] viser not installed, skipping visualization")
        return None

    import threading

    owns_server = viser_server is None
    if owns_server:
        server = viser.ViserServer(host="0.0.0.0", port=port)
        print(f"  [Viser] Tracking visualization at http://localhost:{port}")
    else:
        server = viser_server

    server.scene.add_frame("/world", show_axes=True, axes_length=0.1, axes_radius=0.003)

    # Demo trajectory curves (static)
    for i, name in enumerate(bcsdm.keypoint_names[:n_control]):
        traj = bcsdm.demo_trajectories[name]
        pts = traj.positions.astype(np.float32)
        if len(pts) < 2:
            continue
        segments = np.stack([pts[:-1], pts[1:]], axis=1)  # (T-1, 2, 3)
        color = np.array(KP_COLORS[i % len(KP_COLORS)], dtype=np.float32)
        colors = np.tile(color, (segments.shape[0], 2, 1))
        server.scene.add_line_segments(
            f"/demo_traj/kp_{i}",
            points=segments,
            colors=colors,
            line_width=2.0,
        )

    # Goal positions (end of demo)
    for i, name in enumerate(bcsdm.keypoint_names[:n_control]):
        goal = bcsdm.demo_trajectories[name].position_at(bcsdm.total_time)
        server.scene.add_icosphere(
            f"/goals/kp_{i}",
            radius=0.006,
            color=(1.0, 0.3, 0.3),
            position=tuple(goal.astype(float)),
        )

    # Initial RGBD point cloud so user can verify the scene
    pcd_handle = None
    if receiver is not None:
        pts, cols = _backproject_latest_frame(receiver, downsample=4)
        if len(pts) > 0:
            pcd_handle = server.scene.add_point_cloud(
                "/scene_pcd",
                points=pts,
                colors=cols,
                point_size=0.003,
            )

    # Live tracked keypoints (updated each step)
    kp_handles = []
    for i in range(n_control):
        color = KP_COLORS[i % len(KP_COLORS)]
        h = server.scene.add_icosphere(
            f"/tracked/kp_{i}",
            radius=0.005,
            color=color,
        )
        kp_handles.append(h)

    # Support keypoints (gray, smaller)
    support_handles = []
    n_total = len(bcsdm.keypoint_names) if hasattr(bcsdm, 'keypoint_names') else n_control
    # Support keypoints may come from tracker, not bcsdm
    # We'll create handles dynamically in update if needed

    # Center / gripper position
    center_handle = server.scene.add_icosphere(
        "/center",
        radius=0.008,
        color=(1.0, 1.0, 1.0),
    )

    # Trail storage
    trail_points = {i: [] for i in range(n_control)}

    # "Start Tracking" button — blocks until clicked
    start_event = threading.Event()
    start_btn = server.gui.add_button("Start Tracking")

    @start_btn.on_click
    def _on_start(_):
        start_event.set()

    # "Stop Control" button — checked in the control loop
    stop_event = threading.Event()
    stop_btn = server.gui.add_button("Stop Control")
    stop_btn.visible = False  # shown after tracking starts

    @stop_btn.on_click
    def _on_stop(_):
        stop_event.set()

    # ── View toggles (declutter) — isolate what you want to see ──
    with server.gui.add_folder("Tracking view"):
        toggles = {
            "overlay": server.gui.add_checkbox("2D overlay panel", True),
            "pcd": server.gui.add_checkbox("Scene point cloud", True),
            "trails": server.gui.add_checkbox("Keypoint trails", True),
            "velocity": server.gui.add_checkbox("Per-kp velocity", False),
            "twist": server.gui.add_checkbox("Gripper twist", True),
            "support": server.gui.add_checkbox("Support keypoints", True),
        }

    return {
        "server": server,
        "owns_server": owns_server,
        "kp_handles": kp_handles,
        "center_handle": center_handle,
        "trail_points": trail_points,
        "pcd_handle": pcd_handle,
        "start_event": start_event,
        "start_btn": start_btn,
        "stop_event": stop_event,
        "stop_btn": stop_btn,
        "toggles": toggles,
        "overlay_img": None,   # GuiImageHandle, created lazily on first update
    }


def _update_tracking_viser(
    viser_state, tracks_m, center_pos, n_control,
    ctrl=None, receiver=None, pcd_interval=5, overlay_interval=5, step_count=0,
    vis=None, fresh_track=False,
):
    """Update live tracking visualization in viser.

    Args:
        viser_state: Dict from _setup_tracking_viser, or None.
        tracks_m: (N, 3) tracked positions in meters (control + support).
        center_pos: (3,) center/gripper position.
        n_control: Number of control keypoints.
        ctrl: Optional dict from BCSDMController.step() with kp_velocities,
              v_linear, omega for velocity visualization.
        receiver: Optional RealWorldReceiver for RGBD point cloud + 2D overlay.
        pcd_interval: Update the scene point cloud every N steps (0 = never).
        step_count: Current step number.
        vis: Optional (N,) tracker visibility in [0, 1]; control keypoints are
             colored green (>0.3, confidently tracked) or red (occluded).
        fresh_track: True on the tick a new tracker result arrived (vs a predict
             step). The 2D overlay redraws only then, so points and image stay in
             sync (predicted keypoints would otherwise lead the frozen frame).
    """
    if viser_state is None:
        return

    server = viser_state["server"]
    kp_handles = viser_state["kp_handles"]
    center_handle = viser_state["center_handle"]
    trail_points = viser_state["trail_points"]
    toggles = viser_state.get("toggles", {})

    def _on(key, default=True):
        t = toggles.get(key)
        return bool(t.value) if t is not None else default

    def _clear(*names):
        for nm in names:
            try:
                server.scene.remove_by_name(nm)
            except Exception:
                pass

    VEL_SCALE = 0.3  # scale velocity vectors for visibility
    show_trails = _on("trails")

    # ── Tracked control keypoints, colored by visibility ──
    # green = confidently tracked, red (bigger) = occluded / low-confidence.
    # Icosphere handles have no runtime color setter, so re-add by name each
    # step (the same pattern the trails / velocity lines already use).
    for i in range(n_control):
        pos = tracks_m[i]
        if vis is not None:
            confident = float(vis[i]) > 0.3
            col = (0.1, 0.9, 0.2) if confident else (0.95, 0.15, 0.15)
            r = 0.005 if confident else 0.008
        else:
            col = KP_COLORS[i % len(KP_COLORS)]
            r = 0.005
        kp_handles[i] = server.scene.add_icosphere(
            f"/tracked/kp_{i}", radius=r, color=col,
            position=tuple(pos.astype(float)),
        )

        # Accumulate + draw trail (identity color, dimmed)
        trail_points[i].append(pos.copy())
        if show_trails and len(trail_points[i]) >= 2:
            pts_arr = np.array(trail_points[i][-200:], dtype=np.float32)
            segments = np.stack([pts_arr[:-1], pts_arr[1:]], axis=1)
            color = np.array(KP_COLORS[i % len(KP_COLORS)], dtype=np.float32)
            colors = np.tile(color * 0.6, (segments.shape[0], 2, 1))
            server.scene.add_line_segments(
                f"/trails/kp_{i}", points=segments, colors=colors, line_width=1.5,
            )
        elif not show_trails:
            _clear(f"/trails/kp_{i}")

    center_handle.position = tuple(center_pos.astype(float))

    # ── Support keypoints (gray, smaller, no trails) ──
    n_total = len(tracks_m)
    if n_total > n_control:
        support_handles = viser_state.get("support_handles", [])
        # Create handles on first call
        if len(support_handles) < n_total - n_control:
            for h in support_handles:
                h.remove()
            support_handles = []
            for j in range(n_control, n_total):
                h = server.scene.add_icosphere(
                    f"/tracked/support_{j}",
                    radius=0.003,
                    color=(0.6, 0.6, 0.6),
                )
                support_handles.append(h)
            viser_state["support_handles"] = support_handles

        show_support = _on("support")
        for j in range(n_control, n_total):
            idx = j - n_control
            if idx < len(support_handles):
                support_handles[idx].position = tuple(tracks_m[j].astype(float))
                support_handles[idx].visible = show_support

    # ── Live RGBD scene point cloud ──
    if viser_state["pcd_handle"] is not None:
        viser_state["pcd_handle"].visible = _on("pcd")
    if _on("pcd") and receiver is not None and pcd_interval > 0 and step_count % pcd_interval == 0:
        pts, cols = _backproject_latest_frame(receiver, downsample=4)
        if len(pts) > 0:
            if viser_state["pcd_handle"] is None:
                viser_state["pcd_handle"] = server.scene.add_point_cloud(
                    "/scene_pcd",
                    points=pts,
                    colors=cols,
                    point_size=0.003,
                )
            else:
                viser_state["pcd_handle"].points = pts
                viser_state["pcd_handle"].colors = cols

    # ── Per-keypoint velocity arrows ──
    if ctrl is not None and "kp_velocities" in ctrl and _on("velocity"):
        kp_vels = ctrl["kp_velocities"]  # (N, 3)
        kp_pos = ctrl["kp_positions"]    # (N, 3)
        for i in range(n_control):
            p = kp_pos[i].astype(np.float32)
            tip = (kp_pos[i] + kp_vels[i] * VEL_SCALE).astype(np.float32)
            seg = np.array([[p, tip]], dtype=np.float32)  # (1, 2, 3)
            color = np.array(KP_COLORS[i % len(KP_COLORS)], dtype=np.float32)
            colors = np.tile(color, (1, 2, 1))
            server.scene.add_line_segments(
                f"/velocities/kp_{i}", points=seg, colors=colors, line_width=3.0,
            )
    else:
        for i in range(n_control):
            _clear(f"/velocities/kp_{i}")

    # ── Gripper twist at the gripper center ──
    # v_linear arrow (cyan) — 0.3 m per 1 m/s
    # omega arrow    (magenta) — 0.3 m per 1 rad/s (axis-angle: dir = axis, len = rate)
    if ctrl is not None and "v_linear" in ctrl and _on("twist"):
        V_LIN_SCALE = 0.3
        W_SCALE = 0.3
        c = center_pos.astype(np.float32)

        v_lin = np.asarray(ctrl["v_linear"], dtype=np.float32)
        v_tip = c + v_lin * V_LIN_SCALE
        server.scene.add_line_segments(
            "/wrench/v_linear",
            points=np.array([[c, v_tip]], dtype=np.float32),
            colors=np.array([[[0.0, 1.0, 1.0], [0.0, 1.0, 1.0]]], dtype=np.float32),
            line_width=6.0,
        )
        if "v_linear_tip" not in viser_state:
            viser_state["v_linear_tip"] = server.scene.add_icosphere(
                "/wrench/v_linear_tip", radius=0.006, color=(0.0, 1.0, 1.0),
            )
        viser_state["v_linear_tip"].position = tuple(v_tip.astype(float))
        viser_state["v_linear_tip"].visible = True

        omega = np.asarray(ctrl["omega"], dtype=np.float32)
        w_tip = c + omega * W_SCALE
        server.scene.add_line_segments(
            "/wrench/omega",
            points=np.array([[c, w_tip]], dtype=np.float32),
            colors=np.array([[[1.0, 0.0, 1.0], [1.0, 0.0, 1.0]]], dtype=np.float32),
            line_width=6.0,
        )
        if "omega_tip" not in viser_state:
            viser_state["omega_tip"] = server.scene.add_icosphere(
                "/wrench/omega_tip", radius=0.006, color=(1.0, 0.0, 1.0),
            )
        viser_state["omega_tip"].position = tuple(w_tip.astype(float))
        viser_state["omega_tip"].visible = True
    else:
        _clear("/wrench/v_linear", "/wrench/omega")
        if "v_linear_tip" in viser_state:
            viser_state["v_linear_tip"].visible = False
        if "omega_tip" in viser_state:
            viser_state["omega_tip"].visible = False

    # ── 2D reprojection overlay panel (keypoints drawn on the camera images) ──
    # The most direct "where is it tracking" view: green = visible, red = occluded.
    # Only redraw on a FRESH tracker result: then tracks_m is the raw estimate for
    # buf[-1] — the exact frame MVTracker saw — so points and image align. On
    # predict steps tracks_m is advanced ahead of the (frozen) window frame, which
    # would draw points leading the object; we keep the last aligned overlay
    # instead. (The 3D keypoint spheres still update every step.)
    if _on("overlay") and receiver is not None and (
        fresh_track or (overlay_interval > 0 and step_count % overlay_interval == 0)
    ):
        img = _draw_tracked_overlay(receiver, tracks_m, vis, n_control)
        if img is not None:
            if viser_state.get("overlay_img") is None:
                viser_state["overlay_img"] = server.gui.add_image(
                    img, label="Tracking (green=visible, red=occluded)",
                )
            else:
                viser_state["overlay_img"].image = img


def run_debug_control_loop(
    tracker: TrackerInterface,
    bcsdm: BCSDMController,
    n_control: int,
    config,
    log_interval: int = 50,
    viser_port: int = 8080,
    viser_server=None,
    auto_start: bool = False,
) -> None:
    """Debug-only tracking + BCSDM loop — no robot, no LCM commands.

    A human manually moves the object while MVTracker tracks it.
    Uses the mean keypoint position as the gripper/center position.
    Visualizes per-keypoint GVF velocities, rigid body motion, and live
    RGBD scene point cloud in viser.  Does not publish GRIPPER_COMMAND.

    Tracking does not start until the user clicks "Start Tracking" in viser.
    """
    scale_factor = config.scale_factor
    step_count = 0

    # Start viser visualization (shows scene point cloud + demo trajectories)
    viser_state = _setup_tracking_viser(
        bcsdm, n_control, receiver=tracker.receiver, port=viser_port,
        viser_server=viser_server,
    )

    print(f"\n{'=' * 60}")
    print("DEBUG TRACKING + CONTROL LOOP")
    print(f"{'=' * 60}")
    print("  No robot connected — using mean keypoint as center.")
    print("  Live RGBD point cloud overlay enabled.")
    print(f"  Open http://localhost:{viser_port} and click 'Start Tracking' to begin.")
    print("  Press Ctrl+C to stop.\n")

    # Wait for user to click "Start Tracking" in viser (or auto-start)
    if viser_state is not None:
        if auto_start:
            viser_state["start_event"].set()
            print("  [Auto] Starting tracking immediately.\n")
        else:
            viser_state["start_event"].wait()
            print("  [Viser] Start Tracking clicked — beginning tracking loop.\n")
        viser_state["start_btn"].visible = False
        viser_state["stop_btn"].visible = True

    # Predict-correct state
    current_kps = None   # (N, 3) keypoint positions in meters
    current_vis = None   # (N,) visibility
    last_ctrl = None     # last BCSDM output (v_linear, omega, already velocity_scaled)
    last_time = time.time()

    CONTROL_DT = 1.0 / 50.0  # 50 Hz control loop

    try:
        while True:
            loop_start = time.time()
            dt_elapsed = loop_start - last_time
            last_time = loop_start

            result = tracker.track_step()

            if result is not None:
                # ── CORRECT: overwrite with tracker output ──
                tracks = result["pred_tracks"][-1]  # (N, 3) scaled
                current_vis = result["pred_vis"][-1]  # (N,)
                current_kps = tracks / scale_factor

            elif current_kps is not None and last_ctrl is not None:
                # ── PREDICT: propagate keypoints with desired rigid body velocity ──
                # v_linear and omega are already scaled by velocity_scale
                v_lin = last_ctrl["v_linear"]
                omega = last_ctrl["omega"]
                center = current_kps[:n_control].mean(axis=0)
                for i in range(n_control):
                    r = current_kps[i] - center
                    v_kp = v_lin + np.cross(omega, r)
                    current_kps[i] += v_kp * dt_elapsed

            else:
                # No data yet
                time.sleep(CONTROL_DT)
                continue

            # Use mean keypoint position as center (no robot FK)
            center_pos = current_kps[:n_control].mean(axis=0)

            # BCSDM step
            ctrl = bcsdm.step(
                tracked_kps_world=current_kps[:n_control],
                gripper_pos=center_pos,
                visibility=current_vis[:n_control],
            )
            last_ctrl = ctrl

            step_count += 1

            # Update viser with velocity visualization + RGBD overlay
            _update_tracking_viser(
                viser_state, current_kps, center_pos, n_control,
                ctrl=ctrl,
                receiver=tracker.receiver,
                pcd_interval=5,
                overlay_interval=5,
                step_count=step_count,
                vis=current_vis,
                fresh_track=(result is not None),
            )

            if step_count % log_interval == 0:
                src = "T" if result is not None else "P"
                dists = ctrl["dists"]
                mask = ctrl["inlier_mask"]
                n_in = int(mask.sum()) if mask is not None else len(dists)
                dists_cm = (dists * 100).round(1)
                in_str = "".join("o" if m else "x" for m in mask) if mask is not None else "-"
                print(
                    f"  [{src} step {step_count}] "
                    f"|v|={ctrl['v_norm']:.4f} "
                    f"|w|={ctrl['omega_norm']:.4f} "
                    f"max_dist={ctrl['max_dist']:.4f} "
                    f"tau={ctrl['phase_tau']:.2f} "
                    f"inliers={n_in}/{len(dists)} [{in_str}] "
                    f"dists_cm={dists_cm.tolist()}"
                )

            # Sleep to maintain 50 Hz
            elapsed = time.time() - loop_start
            if elapsed < CONTROL_DT:
                time.sleep(CONTROL_DT - elapsed)

            # Check stop button
            if viser_state is not None and viser_state["stop_event"].is_set():
                print(f"\n[Debug] Stop requested via viser GUI at step {step_count}.")
                break

    except KeyboardInterrupt:
        print(f"\n[Debug] Stopped by user at step {step_count}.")
    finally:
        if viser_state is not None and viser_state["owns_server"]:
            viser_state["server"].stop()

    print(f"[Debug] Total steps: {step_count}")


def _draw_tracked_overlay(receiver, kps_world, vis, n_control):
    """Project tracked world keypoints into every camera and draw them.

    Returns a single uint8 RGB image with all camera views tiled
    horizontally, or ``None`` if no frames are available yet. Control
    keypoints are drawn as filled circles (green = visible, red = low-vis);
    support keypoints (index >= n_control) are drawn as small hollow cyan
    markers. This is the per-run diagnostic for tracking failures.
    """
    if not getattr(receiver, "rgb_images", None):
        return None
    n_cam = len(receiver.intrinsics)
    panels = []
    for cam in range(n_cam):
        lat_rgb = getattr(receiver, "latest_rgb", None)
        if lat_rgb is not None and lat_rgb[cam] is not None:
            raw = lat_rgb[cam]
        else:
            buf = receiver.rgb_images[cam]
            if buf is None or len(buf) == 0:
                return None
            raw = buf[-1]
        img = np.ascontiguousarray(raw, dtype=np.uint8).copy()  # (H, W, 3) RGB
        intr = np.asarray(receiver.intrinsics[cam], dtype=np.float64)  # (3, 3)
        extr = np.asarray(receiver.extrinsics[cam], dtype=np.float64)  # (4, 4) world->cam
        H, W = img.shape[:2]
        for i, X in enumerate(kps_world):
            Xc = extr @ np.array([X[0], X[1], X[2], 1.0])
            if Xc[2] <= 1e-6:  # behind the camera
                continue
            u = intr[0, 0] * Xc[0] / Xc[2] + intr[0, 2]
            v = intr[1, 1] * Xc[1] / Xc[2] + intr[1, 2]
            if not (0 <= u < W and 0 <= v < H):
                continue
            pt = (int(round(u)), int(round(v)))
            if i < n_control:
                color = (60, 245, 40) if (vis is None or vis[i] > 0.3) else (230, 30, 30)
                cv2.circle(img, pt, 5, color, -1, lineType=cv2.LINE_AA)
                cv2.circle(img, pt, 5, (0, 0, 0), 1, lineType=cv2.LINE_AA)
            else:
                cv2.circle(img, pt, 3, (40, 220, 230), 1, lineType=cv2.LINE_AA)
        panels.append(img)
    return np.hstack(panels) if panels else None


def run_control_loop(
    tracker: TrackerInterface,
    bcsdm: BCSDMController,
    n_control: int,
    config,
    robot_base_to_world: np.ndarray,
    log_interval: int = 50,
    viser_port: int = 8080,
    viser_server=None,
    enable_predict: bool = True,
    auto_start: bool = False,
    robot_type: str = "piper",
    tcp_offset: float = 0.0,
    overlay_video_path: str = None,
    execution_log_path: str = None,
) -> None:
    """Run tracking + BCSDM control, publishing GRIPPER_COMMAND over LCM.

    Also launches a viser server for live visualization of tracked keypoints,
    demo trajectories, goal positions, and gripper position.

    If ``overlay_video_path`` is given, writes an mp4 of the live camera views
    with the tracked keypoints projected onto them — the per-run diagnostic
    for tracking failures.
    """
    # Reuse the receiver's transport — it already has PUB bound and SUB
    # connected, with a handler thread pumping messages.  Creating a second
    # transport with role="desktop" would crash ("address already in use").
    transport = tracker.receiver._transport
    scale_factor = config.scale_factor
    step_count = 0

    # Subscribe to joint states for gripper position
    js_sub = JointStateSubscriber(transport)

    # Start viser visualization (shows scene point cloud + demo trajectories)
    viser_state = _setup_tracking_viser(
        bcsdm, n_control, receiver=tracker.receiver, port=viser_port,
        viser_server=viser_server,
    )

    print(f"\n{'=' * 60}")
    print("TRACKING + CONTROL LOOP")
    print(f"{'=' * 60}")
    print(f"  Open http://localhost:{viser_port} and click 'Start Tracking' to begin.")
    print("  Waiting for JOINT_STATE messages...")

    # Wait for first joint state
    while js_sub.joint_angles is None:
        time.sleep(0.01)
    print("  JOINT_STATE received.")

    # Wait for user to click "Start Tracking" in viser (or auto-start)
    if viser_state is not None:
        if auto_start:
            viser_state["start_event"].set()
            print("  [Auto] Starting tracking immediately.")
        else:
            print("  Waiting for 'Start Tracking' button in viser...")
            viser_state["start_event"].wait()
        viser_state["start_btn"].visible = False
        viser_state["stop_btn"].visible = True
        print("  [Viser] Start Tracking clicked — beginning control loop.\n")
    else:
        print("  Starting control.\n")
    print("  Press Ctrl+C to stop.\n")

    # Predict-correct state
    current_kps = None   # (N, 3) keypoint positions in meters (current estimate)
    current_vis = None   # (N,) visibility
    last_ctrl = None     # last BCSDM output (v_linear, omega)
    last_time = time.time()
    exec_log = [] if execution_log_path is not None else None

    # Snapshot taken at every fresh tracker result — used to propagate keypoints
    # via actual gripper pose delta between tracker calls (mug is rigidly held).
    kps_at_snapshot = None           # (N, 3) tracker output at last fresh frame
    gripper_pose_at_snapshot = None  # (4, 4) gripper pose when snapshot was taken

    CONTROL_DT = 1.0 / 50.0  # 50 Hz control loop

    # Optional tracked-keypoint overlay video writer (lazy-initialised once we
    # know the tiled frame dimensions).
    overlay_writer = None
    if overlay_video_path is not None:
        import imageio.v2 as imageio
        os.makedirs(os.path.dirname(os.path.abspath(overlay_video_path)), exist_ok=True)

    try:
        while True:
            loop_start = time.time()
            dt_elapsed = loop_start - last_time
            last_time = loop_start

            result = tracker.track_step()
            source_kind = "none"
            # NaN, not 0: "no tracker result this step" and "the result was
            # already current" are different facts, and averaging them would
            # hide however long inference actually took.
            tracker_latency = float("nan")
            tracker_catchup = float("nan")
            raw_tracker_kps = None
            raw_tracker_vis = None

            if result is not None:
                # ── CORRECT: overwrite with tracker output ──
                tracks = result["pred_tracks"][-1]  # (N, 3) scaled
                current_vis = result["pred_vis"][-1]  # (N,)
                current_kps = tracks / scale_factor
                raw_tracker_kps = current_kps.copy()
                raw_tracker_vis = current_vis.copy()
                source_kind = "tracker"

                # These keypoints describe the object at the END OF THE WINDOW,
                # not now: inference took real time and the arm kept moving
                # through it.  So anchor them at that timestamp — the gripper
                # pose THEN, not the pose now — and roll them forward by the
                # motion since.  Anchoring on the current pose instead (which is
                # what this did) silently offsets the anchor by one inference
                # latency, and every propagated point afterwards inherits it.
                t_win = result.get("t_window_end", loop_start)
                if enable_predict and js_sub.joint_angles is not None:
                    q_at_win = js_sub.angles_at(t_win)
                    kps_at_snapshot = current_kps.copy()
                    gripper_pose_at_snapshot = _compute_gripper_pose_world(
                        q_at_win, robot_base_to_world,
                        robot_type=robot_type, tcp_offset=tcp_offset,
                    )
                    T_now = _compute_gripper_pose_world(
                        js_sub.joint_angles, robot_base_to_world,
                        robot_type=robot_type, tcp_offset=tcp_offset,
                    )
                    T_delta = T_now @ np.linalg.inv(gripper_pose_at_snapshot)
                    current_kps = (kps_at_snapshot @ T_delta[:3, :3].T
                                   + T_delta[:3, 3])
                    # time.time(), not loop_start: loop_start is stamped at the
                    # TOP of the iteration, before track_step() is even called,
                    # so measuring against it reports minus the inference time.
                    tracker_latency = float(time.time() - t_win)
                    tracker_catchup = float(np.linalg.norm(T_delta[:3, 3]))
                    source_kind = "tracker+catchup"

            elif (
                current_kps is not None and enable_predict
                and kps_at_snapshot is not None
                and gripper_pose_at_snapshot is not None
                and js_sub.joint_angles is not None
            ):
                # ── PREDICT: apply cumulative gripper pose delta since snapshot ──
                # Mug is rigidly held, so the mug's world transform is the same
                # as the gripper's. Compute delta = T_now @ inv(T_snapshot) and
                # apply to the keypoints as they were at the snapshot time —
                # cumulative (not incremental) to avoid compounded drift.
                T_now = _compute_gripper_pose_world(
                    js_sub.joint_angles, robot_base_to_world,
                    robot_type=robot_type, tcp_offset=tcp_offset,
                )
                T_delta = T_now @ np.linalg.inv(gripper_pose_at_snapshot)
                R_d = T_delta[:3, :3]
                t_d = T_delta[:3, 3]
                current_kps = kps_at_snapshot @ R_d.T + t_d
                source_kind = "fk_predict"

            elif current_kps is not None:
                # Predict disabled or no ctrl yet — hold last command
                source_kind = "hold"
                if not enable_predict:
                    # Skip bcsdm recompute; just re-publish last_ctrl if available
                    if last_ctrl is not None:
                        msg = gripper_command_t()
                        msg.timestamp_us = int(time.time() * 1e6)
                        msg.velocity_linear = last_ctrl["v_linear"].tolist()
                        msg.velocity_angular = last_ctrl["omega"].tolist()
                        msg.converged = last_ctrl["converged"]
                        transport.publish("GRIPPER_COMMAND", msg.encode())
                    elapsed = time.time() - loop_start
                    if elapsed < CONTROL_DT:
                        time.sleep(CONTROL_DT - elapsed)
                    continue

            else:
                time.sleep(CONTROL_DT)
                continue

            # Flange (tcp_offset=0), not TCP: BCSDM's recovered v must be
            # expressed at the same point as the downstream flange Jacobian.
            joint_angles = js_sub.joint_angles
            gripper_pos = _compute_gripper_pos_world(
                joint_angles, robot_base_to_world, robot_type=robot_type,
                tcp_offset=0.0,
            )

            # BCSDM step (only control keypoints)
            ctrl = bcsdm.step(
                tracked_kps_world=current_kps[:n_control],
                gripper_pos=gripper_pos,
                visibility=current_vis[:n_control],
            )
            last_ctrl = ctrl

            if exec_log is not None:
                exec_log.append({
                    "step": int(step_count + 1),
                    "timestamp": float(loop_start),
                    "dt_elapsed": float(dt_elapsed),
                    "source": source_kind,
                    "tracker_latency": float(tracker_latency),
                    "tracker_catchup": float(tracker_catchup),
                    "raw_tracker_kps": (
                        raw_tracker_kps[:n_control].copy()
                        if raw_tracker_kps is not None else
                        np.full((n_control, 3), np.nan, dtype=np.float64)
                    ),
                    "raw_tracker_vis": (
                        raw_tracker_vis[:n_control].copy()
                        if raw_tracker_vis is not None else
                        np.full((n_control,), np.nan, dtype=np.float64)
                    ),
                    # This is the actual object keypoint state fed to BCSDM:
                    # raw MVTracker on tracker ticks, FK-propagated/interpolated
                    # estimate on predict ticks, or held state when prediction is
                    # disabled.
                    "input_kps": np.asarray(current_kps[:n_control], dtype=np.float64).copy(),
                    "input_vis": np.asarray(current_vis[:n_control], dtype=np.float64).copy(),
                    "gripper_pos": np.asarray(gripper_pos, dtype=np.float64).copy(),
                    "nearest_points": np.asarray(ctrl["nearest_points"], dtype=np.float64).copy(),
                    "nearest_taus": np.asarray(ctrl["nearest_taus"], dtype=np.float64).copy(),
                    "kp_mvf": np.asarray(ctrl["kp_mvf"], dtype=np.float64).copy(),
                    "kp_cvf": np.asarray(ctrl["kp_cvf"], dtype=np.float64).copy(),
                    "kp_velocities": np.asarray(ctrl["kp_velocities"], dtype=np.float64).copy(),
                    "v_linear": np.asarray(ctrl["v_linear"], dtype=np.float64).copy(),
                    "omega": np.asarray(ctrl["omega"], dtype=np.float64).copy(),
                    "phase_tau": float(ctrl["phase_tau"]),
                    "dists": np.asarray(ctrl["dists"], dtype=np.float64).copy(),
                    "inlier_mask": np.asarray(ctrl["inlier_mask"], dtype=bool).copy(),
                    "median_dist": float(ctrl["median_dist"]),
                    "max_dist": float(ctrl["max_dist"]),
                    "converged": bool(ctrl["converged"]),
                })

            # Publish over LCM
            msg = gripper_command_t()
            msg.timestamp_us = int(time.time() * 1e6)
            msg.velocity_linear = ctrl["v_linear"].tolist()
            msg.velocity_angular = ctrl["omega"].tolist()
            msg.converged = ctrl["converged"]
            transport.publish("GRIPPER_COMMAND", msg.encode())

            step_count += 1

            # Update viser visualization (every 5 steps = 10 Hz)
            _update_tracking_viser(
                viser_state, current_kps, gripper_pos, n_control,
                ctrl=ctrl,
                receiver=tracker.receiver,
                pcd_interval=5,
                overlay_interval=5,
                step_count=step_count,
                vis=current_vis,
                fresh_track=(result is not None),
            )

            # Append tracked-keypoint overlay frame
            if overlay_video_path is not None and current_kps is not None:
                frame = _draw_tracked_overlay(
                    tracker.receiver, current_kps, current_vis, n_control,
                )
                if frame is not None:
                    if overlay_writer is None:
                        overlay_writer = imageio.get_writer(
                            overlay_video_path, fps=20, codec="libx264",
                            quality=8, macro_block_size=None,
                        )
                        print(f"[Overlay] Writing tracked-keypoint video -> "
                              f"{overlay_video_path}")
                    overlay_writer.append_data(frame)
            if step_count % log_interval == 0:
                src = "T" if result is not None else "P"
                dists = ctrl["dists"]
                mask = ctrl["inlier_mask"]
                n_in = int(mask.sum()) if mask is not None else len(dists)
                dists_cm = (dists * 100).round(1)
                in_str = "".join("o" if m else "x" for m in mask) if mask is not None else "-"
                print(
                    f"  [{src} step {step_count}] "
                    f"|v|={ctrl['v_norm']:.4f} "
                    f"|w|={ctrl['omega_norm']:.4f} "
                    f"max_dist={ctrl['max_dist']:.4f} "
                    f"tau={ctrl['phase_tau']:.2f} "
                    f"inliers={n_in}/{len(dists)} [{in_str}] "
                    f"dists_cm={dists_cm.tolist()}"
                )

            # Sleep to maintain 50 Hz
            elapsed = time.time() - loop_start
            if elapsed < CONTROL_DT:
                time.sleep(CONTROL_DT - elapsed)

            if ctrl["converged"]:
                print(f"\n[BCSDM] Converged at step {step_count}, "
                      f"max_dist={ctrl['max_dist']:.4f}")
                break

            # Check stop button
            if viser_state is not None and viser_state["stop_event"].is_set():
                print(f"\n[Control] Stop requested via viser GUI at step {step_count}.")
                break

    except KeyboardInterrupt:
        print(f"\n[Control] Stopped by user at step {step_count}.")
    finally:
        if overlay_writer is not None:
            overlay_writer.close()
            print(f"[Overlay] Saved tracked-keypoint video to {overlay_video_path}")
        if exec_log is not None:
            os.makedirs(os.path.dirname(os.path.abspath(execution_log_path)), exist_ok=True)
            sources = np.asarray([e["source"] for e in exec_log])
            np.savez_compressed(
                execution_log_path,
                step=np.asarray([e["step"] for e in exec_log], dtype=np.int64),
                timestamp=np.asarray([e["timestamp"] for e in exec_log], dtype=np.float64),
                dt_elapsed=np.asarray([e["dt_elapsed"] for e in exec_log], dtype=np.float64),
                source=sources,
                raw_tracker_kps=np.stack([e["raw_tracker_kps"] for e in exec_log], axis=0),
                raw_tracker_vis=np.stack([e["raw_tracker_vis"] for e in exec_log], axis=0),
                input_kps=np.stack([e["input_kps"] for e in exec_log], axis=0),
                input_vis=np.stack([e["input_vis"] for e in exec_log], axis=0),
                gripper_pos=np.stack([e["gripper_pos"] for e in exec_log], axis=0),
                nearest_points=np.stack([e["nearest_points"] for e in exec_log], axis=0),
                nearest_taus=np.stack([e["nearest_taus"] for e in exec_log], axis=0),
                kp_mvf=np.stack([e["kp_mvf"] for e in exec_log], axis=0),
                kp_cvf=np.stack([e["kp_cvf"] for e in exec_log], axis=0),
                kp_velocities=np.stack([e["kp_velocities"] for e in exec_log], axis=0),
                v_linear=np.stack([e["v_linear"] for e in exec_log], axis=0),
                omega=np.stack([e["omega"] for e in exec_log], axis=0),
                phase_tau=np.asarray([e["phase_tau"] for e in exec_log], dtype=np.float64),
                dists=np.stack([e["dists"] for e in exec_log], axis=0),
                inlier_mask=np.stack([e["inlier_mask"] for e in exec_log], axis=0),
                median_dist=np.asarray([e["median_dist"] for e in exec_log], dtype=np.float64),
                tracker_latency=np.asarray(
                    [e.get("tracker_latency", np.nan) for e in exec_log],
                    dtype=np.float64),
                tracker_catchup=np.asarray(
                    [e.get("tracker_catchup", np.nan) for e in exec_log],
                    dtype=np.float64),
                max_dist=np.asarray([e["max_dist"] for e in exec_log], dtype=np.float64),
                converged=np.asarray([e["converged"] for e in exec_log], dtype=bool),
            )
            print(f"[ExecutionLog] Saved {len(exec_log)} steps -> {execution_log_path}")
        if viser_state is not None and viser_state["owns_server"]:
            viser_state["server"].stop()

    print(f"[Control] Total steps: {step_count}")


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(
        description="Real-world pipeline: RGBD → semantic transfer → track → BCSDM control"
    )

    # Required paths
    parser.add_argument(
        "--config", type=str, default="realworld/configs/camera_config.yaml",
        help="Path to camera_config.yaml",
    )
    parser.add_argument(
        "--checkpoint", type=str, required=True,
        help="Path to MVTracker checkpoint (.pth)",
    )
    parser.add_argument(
        "--demo-data", type=str, required=True,
        help="Path to demo RGBD directory (e.g., data/semantic_transfer_3d/small_mug)",
    )
    parser.add_argument(
        "--demo-recording", type=str, required=True,
        help="Path to demo recording NPZ (e.g., data/demo_recordings/mug_hang.npz)",
    )
    parser.add_argument(
        "--grounding-config", type=str, required=True,
        help="Path to grounding config JSON",
    )

    # Output
    parser.add_argument(
        "--output", type=str, default=None,
        help="Output directory (default: auto-generated in results/)",
    )

    # BCSDM parameters
    parser.add_argument("--eta", type=float, default=15.0, help="CVF gain")
    parser.add_argument("--v-max", type=float, default=0.5, help="Max linear velocity (m/s)")
    parser.add_argument("--omega-max", type=float, default=5.0, help="Max angular velocity (rad/s)")
    parser.add_argument("--n-keypoints", type=int, default=6, help="Number of control keypoints")
    parser.add_argument(
        "--convergence-threshold", type=float, default=0.01,
        help="Convergence threshold (meters)",
    )

    # Robot
    parser.add_argument(
        "--robot-base-to-world", type=str, default=None,
        help="Path to 4x4 robot base-to-world transform .npy file (default: identity)",
    )

    # Other
    parser.add_argument("--device", type=str, default="cuda", help="Torch device")
    parser.add_argument("--log-interval", type=int, default=50, help="Steps between log prints")

    # Legacy: tracking-only mode (no semantic transfer / BCSDM)
    parser.add_argument(
        "--query-points", type=str, default=None,
        help="Path to query points .npy (N,3) — tracking-only mode, skips transfer + BCSDM",
    )

    args = parser.parse_args()

    # ── Phase A: Startup ──────────────────────────────────────────────────
    print("=" * 60)
    print("PHASE A: Startup")
    print("=" * 60)

    config = load_config(args.config)
    receiver = RealWorldReceiver(config)
    receiver.start()

    tracker = TrackerInterface(
        receiver=receiver,
        checkpoint_path=args.checkpoint,
        device=args.device,
    )

    # ── Legacy tracking-only mode ─────────────────────────────────────────
    if args.query_points is not None:
        qp = np.load(args.query_points).astype(np.float32)
        tracker.set_query_points(qp)
        print(f"[Tracking-only] Loaded {qp.shape[0]} query points")
        print("[Tracking-only] Waiting for full window...")
        try:
            while True:
                result = tracker.track_step()
                if result is not None:
                    tracks = result["pred_tracks"]
                    vis = result["pred_vis"]
                    latest_pos = tracks[-1]
                    latest_vis = vis[-1]
                    print(
                        f"[Tracker] pos={latest_pos[0].tolist()}, "
                        f"vis={latest_vis[0]:.2f}"
                    )
                else:
                    time.sleep(0.01)
        except KeyboardInterrupt:
            print("[Tracking-only] Stopped.")
        finally:
            receiver.stop()
        return

    # ── Output directory ──────────────────────────────────────────────────
    if args.output is None:
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        output_dir = os.path.join("results", f"realworld_{timestamp}")
    else:
        output_dir = args.output
    os.makedirs(output_dir, exist_ok=True)
    print(f"[Output] {output_dir}")

    # ── Phase B+C: Wait for frames, capture snapshot, semantic transfer ──
    print(f"\n{'=' * 60}")
    print("PHASE B: Waiting for full camera window...")
    print(f"{'=' * 60}")

    while not receiver.has_full_window():
        time.sleep(0.1)
    print("[Receiver] Full window available.")

    approval = user_approval_loop(
        receiver=receiver,
        demo_data_dir=args.demo_data,
        grounding_config_path=args.grounding_config,
        base_output_dir=output_dir,
        device=args.device,
    )

    if approval is None:
        print("[Pipeline] User quit. Exiting.")
        receiver.stop()
        return

    correspondences, transfer_output = approval

    # ── Phase D: Prepare BCSDM + Tracker ──────────────────────────────────
    print(f"\n{'=' * 60}")
    print("PHASE D: Preparing BCSDM controller + tracker")
    print(f"{'=' * 60}")

    bcsdm, n_control = prepare_bcsdm_and_tracker(
        correspondences=correspondences,
        demo_data_dir=args.demo_data,
        demo_recording_path=args.demo_recording,
        n_keypoints=args.n_keypoints,
        tracker=tracker,
        config=config,
        eta=args.eta,
        v_max=args.v_max,
        omega_max=args.omega_max,
        convergence_threshold=args.convergence_threshold,
    )

    # ── Load robot base-to-world transform ───────────────────────────────
    if args.robot_base_to_world is not None:
        robot_base_to_world = np.load(args.robot_base_to_world).astype(np.float64)
        print(f"[Robot] Loaded base-to-world from {args.robot_base_to_world}")
    else:
        robot_base_to_world = np.eye(4)
        print("[Robot] Using identity base-to-world transform")

    # ── Phase E: Main control loop ────────────────────────────────────────
    try:
        run_control_loop(
            tracker=tracker,
            bcsdm=bcsdm,
            n_control=n_control,
            config=config,
            robot_base_to_world=robot_base_to_world,
            log_interval=args.log_interval,
        )
    finally:
        # ── Phase F: Cleanup ──────────────────────────────────────────────
        print(f"\n{'=' * 60}")
        print("PHASE F: Cleanup")
        print(f"{'=' * 60}")
        receiver.stop()
        print(f"[Done] Results saved to {output_dir}")


if __name__ == "__main__":
    main()

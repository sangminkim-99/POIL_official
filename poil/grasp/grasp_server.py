#!/usr/bin/env python3
"""Open-source 6-DOF grasp-detection server for POIL (license-free).

Replaces proprietary AnyGrasp with two license-free backends behind the same
ZMQ ``GRASP_REQUEST`` -> ``GRASP_RESULT`` protocol:

  1. ``--backend graspnet`` (default):
     Uses ``graspnet-baseline`` (https://github.com/graspnet/graspnet-baseline)
     with its open-source ``checkpoint-rs.tar`` weights and ``graspnetAPI.GraspGroup``.
     Produces the exact same GraspNet coordinate convention (+X approach, Y closing,
     Z binormal) expected by POIL's grasp selection pipeline.

  2. ``--backend geometric``:
     Zero-compile, pure-NumPy/SciPy antipodal point-cloud grasp sampler.
     Generates diverse top-down and tilted antipodal grasp candidates directly
     from the multi-view unprojected point cloud — useful for running the
     simulation demos immediately without compiling CUDA PointNet++ extensions.

Usage:
    # With graspnet-baseline (recommended, open-source)
    python -m poil.grasp.grasp_server \\
        --backend graspnet \\
        --graspnet-root third_party/graspnet-baseline \\
        --checkpoint checkpoints/graspnet/checkpoint-rs.tar \\
        --config end2end/configs/sim_config.yaml

    # With zero-compile geometric fallback (no extra weights / CUDA build needed)
    python -m poil.grasp.grasp_server \\
        --backend geometric \\
        --config end2end/configs/sim_config.yaml
"""

import argparse
from dataclasses import dataclass
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from poil.transport.messages.grasp_request_t import grasp_request_t
from poil.transport.messages.grasp_result_t import grasp_result_t
from poil.transport.transport import create_transport


# ---------------------------------------------------------------------------
# Lightweight GraspGroup container (matches graspnetAPI.GraspGroup attributes)
# ---------------------------------------------------------------------------

@dataclass
class SimpleGraspGroup:
    """Minimal GraspGroup-compatible container (world frame)."""
    translations: np.ndarray       # (N, 3)
    rotation_matrices: np.ndarray  # (N, 3, 3)  cols = [approach(+X), closing(Y), binormal(Z)]
    widths: np.ndarray             # (N,)
    scores: np.ndarray             # (N,)
    depths: np.ndarray             # (N,)

    def __len__(self) -> int:
        return len(self.translations)

    @classmethod
    def empty(cls) -> "SimpleGraspGroup":
        return cls(
            translations=np.zeros((0, 3), dtype=np.float64),
            rotation_matrices=np.zeros((0, 3, 3), dtype=np.float64),
            widths=np.zeros((0,), dtype=np.float64),
            scores=np.zeros((0,), dtype=np.float64),
            depths=np.zeros((0,), dtype=np.float64),
        )


# ---------------------------------------------------------------------------
# Point cloud helpers
# ---------------------------------------------------------------------------

def unproject_depth(depth, mask, intrinsic, extrinsic, rgb=None, dist_coeffs=None):
    valid = mask.astype(bool) & (depth > 0)
    vs, us = np.where(valid)
    if len(vs) == 0:
        return np.zeros((0, 3), dtype=np.float64), None

    z = depth[vs, us].astype(np.float64)
    u_pts = us.astype(np.float64)
    v_pts = vs.astype(np.float64)

    if dist_coeffs is not None and np.any(dist_coeffs != 0):
        pts_2d = np.stack([u_pts, v_pts], axis=-1).reshape(-1, 1, 2)
        pts_undist = cv2.undistortPoints(pts_2d, intrinsic, dist_coeffs, P=intrinsic)
        u_pts = pts_undist[:, 0, 0]
        v_pts = pts_undist[:, 0, 1]

    fx, fy = intrinsic[0, 0], intrinsic[1, 1]
    cx, cy = intrinsic[0, 2], intrinsic[1, 2]
    pts_cam = np.stack([(u_pts - cx) * z / fx, (v_pts - cy) * z / fy, z], axis=-1)

    E_inv = np.linalg.inv(extrinsic)
    points_world = (E_inv[:3, :3] @ pts_cam.T).T + E_inv[:3, 3]
    colors = rgb[vs, us].astype(np.uint8) if rgb is not None else None
    return points_world, colors


def erode_mask(mask, erosion_px=2):
    if erosion_px <= 0:
        return mask.astype(bool)
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * erosion_px + 1, 2 * erosion_px + 1)
    )
    return cv2.erode(mask.astype(np.uint8), kernel, iterations=1).astype(bool)


def statistical_outlier_removal(points, colors=None, k=20, std_ratio=2.0):
    if len(points) <= k:
        return points, colors
    from scipy.spatial import KDTree
    tree = KDTree(points)
    dists, _ = tree.query(points, k=k + 1)
    mean_dists = dists[:, 1:].mean(axis=1)
    keep = mean_dists < (mean_dists.mean() + std_ratio * mean_dists.std())
    return points[keep], (colors[keep] if colors is not None else None)


# ---------------------------------------------------------------------------
# Backend 1: GraspNet-baseline (open-source, https://github.com/graspnet/graspnet-baseline)
# ---------------------------------------------------------------------------

class GraspNetBaselineBackend:
    """Wrapper around open-source ``graspnet-baseline``."""

    def __init__(
        self,
        graspnet_root: str,
        checkpoint_path: str,
        num_point: int = 20000,
        collision_thresh: float = 0.01,
        voxel_size: float = 0.01,
        device: str = "cuda",
    ):
        self.graspnet_root = Path(graspnet_root).resolve()
        self.checkpoint_path = str(checkpoint_path)
        self.num_point = int(num_point)
        self.collision_thresh = float(collision_thresh)
        self.voxel_size = float(voxel_size)
        self.device = device
        self.net = None

    def _ensure_loaded(self):
        if self.net is not None:
            return
        for sub in ("models", "dataset", "utils"):
            p = str(self.graspnet_root / sub)
            if p not in sys.path:
                sys.path.insert(0, p)
        if str(self.graspnet_root) not in sys.path:
            sys.path.insert(0, str(self.graspnet_root))

        import torch
        from models.graspnet import GraspNet, pred_decode

        self._torch = torch
        self._pred_decode = pred_decode

        net = GraspNet(
            input_feature_dim=0,
            num_view=300,
            num_angle=12,
            num_depth=4,
            cylinder_radius=0.05,
            hmin=-0.02,
            hmax_list=[0.01, 0.02, 0.03, 0.04],
            is_training=False,
        )
        net.to(torch.device(self.device))
        ckpt = torch.load(self.checkpoint_path, map_location=self.device)
        net.load_state_dict(ckpt["model_state_dict"])
        net.eval()
        self.net = net
        print(f"[GraspNet-baseline] Loaded checkpoint: {self.checkpoint_path}")

    def predict(self, points_world: np.ndarray, colors: np.ndarray, config: dict):
        self._ensure_loaded()
        from graspnetAPI import GraspGroup

        # Transform world (z-up) -> camera-like (z-forward, positive depth)
        # Same convention as GraspNet/AnyGrasp camera coordinates.
        Z_OFFSET = 0.8
        T_world_to_cam = np.array([
            [1.0,  0.0,  0.0, 0.0],
            [0.0, -1.0,  0.0, 0.0],
            [0.0,  0.0, -1.0, Z_OFFSET],
            [0.0,  0.0,  0.0, 1.0],
        ], dtype=np.float64)
        # Center XY around the object/scene cloud so depth & FOV match training
        pts_h = np.hstack([points_world, np.ones((len(points_world), 1))])
        pts_cam = (T_world_to_cam @ pts_h.T).T[:, :3]
        c_xy = 0.5 * (pts_cam[:, :2].min(axis=0) + pts_cam[:, :2].max(axis=0))
        T_shift = np.eye(4, dtype=np.float64)
        T_shift[0, 3] = -float(c_xy[0])
        T_shift[1, 3] = -float(c_xy[1])
        T_world_to_cam = T_shift @ T_world_to_cam
        T_cam_to_world = np.linalg.inv(T_world_to_cam)
        pts_cam = (T_world_to_cam @ pts_h.T).T[:, :3].astype(np.float32)

        # Sample fixed num_point cloud
        n = len(pts_cam)
        if n >= self.num_point:
            idxs = np.random.choice(n, self.num_point, replace=False)
        else:
            idxs1 = np.arange(n)
            idxs2 = np.random.choice(n, self.num_point - n, replace=True)
            idxs = np.concatenate([idxs1, idxs2], axis=0)
        cloud_sampled = pts_cam[idxs]

        torch = self._torch
        end_points = {
            "point_clouds": torch.from_numpy(cloud_sampled[None]).to(self.device),
            "cloud_colors": torch.from_numpy(
                (colors[idxs].astype(np.float32) / 255.0)[None]
            ).to(self.device),
        }
        with torch.no_grad():
            end_points = self.net(end_points)
            grasp_preds = self._pred_decode(end_points)

        gg_array = grasp_preds[0].detach().cpu().numpy()
        gg = GraspGroup(gg_array)

        if self.collision_thresh > 0 and len(gg) > 0:
            try:
                from utils.collision_detector import ModelFreeCollisionDetector
                mfcdetector = ModelFreeCollisionDetector(pts_cam, voxel_size=self.voxel_size)
                approach_dist = 0.05
                collision_mask = mfcdetector.detect(
                    gg, approach_dist=approach_dist, collision_thresh=self.collision_thresh
                )
                gg = gg[~collision_mask]
            except Exception as e:
                print(f"  [GraspNet-baseline] Collision filter skipped: {e}")

        max_w = float(config.get("max_gripper_width", 0.08))
        if len(gg) > 0:
            keep = gg.widths <= max_w + 0.005
            gg = gg[keep]
        if len(gg) > 0:
            gg = gg.nms(translation_thresh=0.01, rotation_thresh=30.0 / 180.0 * np.pi)
            gg = gg.sort_by_score()
            gg.transform(T_cam_to_world)

        return gg


# ---------------------------------------------------------------------------
# Backend 2: Pure-NumPy/SciPy geometric antipodal grasp sampler (zero compile)
# ---------------------------------------------------------------------------

class GeometricGraspBackend:
    """License-free, zero-compile antipodal point-cloud grasp proposal sampler.

    Generates top-down and tilted 6-DOF parallel-jaw grasp candidates in the
    GraspNet coordinate convention (+X approach, Y closing, Z binormal) by:
      1. Estimating local surface normals via PCA over k-NN neighborhoods.
      2. Sampling diverse approach directions (primarily top-down when
         ``top_down_grasp=True``, plus modest tilts) and jaw yaw angles.
      3. Measuring slice thickness along the closing axis to estimate grasp
         width, centering between opposing surfaces, and scoring by antipodal
         normal alignment + interior support.
    """

    def __init__(self, n_centers: int = 80, n_yaws: int = 12, seed: int = 0):
        self.n_centers = int(n_centers)
        self.n_yaws = int(n_yaws)
        self.seed = int(seed)

    def predict(self, points_world: np.ndarray, colors: np.ndarray, config: dict) -> SimpleGraspGroup:
        from scipy.spatial import KDTree

        if len(points_world) < 20:
            return SimpleGraspGroup.empty()

        max_w = float(config.get("max_gripper_width", 0.08))
        top_down = bool(config.get("top_down_grasp", True))
        rng = np.random.default_rng(self.seed)

        # Subsample cloud for fast normal & slice queries
        if len(points_world) > 6000:
            idx = rng.choice(len(points_world), 6000, replace=False)
            pts = points_world[idx].astype(np.float64)
        else:
            pts = points_world.astype(np.float64)

        tree = KDTree(pts)

        # Estimate local surface normals via PCA
        normals = np.zeros_like(pts)
        k_nn = min(20, len(pts))
        _, nn_idx = tree.query(pts, k=k_nn)
        for i in range(len(pts)):
            nb = pts[nn_idx[i]]
            cov = np.cov((nb - nb.mean(axis=0)).T)
            eigvals, eigvecs = np.linalg.eigh(cov)
            normals[i] = eigvecs[:, 0]

        # Focus candidate centers on upper / graspable region (above table)
        z_min, z_max = float(pts[:, 2].min()), float(pts[:, 2].max())
        z_thresh = z_min + 0.20 * max(z_max - z_min, 0.01)
        cand_mask = pts[:, 2] >= z_thresh
        cand_pts = pts[cand_mask] if cand_mask.sum() >= 10 else pts

        n_c = min(self.n_centers, len(cand_pts))
        center_idx = rng.choice(len(cand_pts), n_c, replace=False)
        centers = cand_pts[center_idx]

        # Approach axes (+X in GraspNet convention points into the object)
        approaches = [np.array([0.0, 0.0, -1.0])]
        if not top_down:
            for tilt_deg in (20.0, 40.0):
                t = np.deg2rad(tilt_deg)
                for az_deg in (0.0, 90.0, 180.0, 270.0):
                    a = np.deg2rad(az_deg)
                    approaches.append(np.array([np.sin(t) * np.cos(a), np.sin(t) * np.sin(a), -np.cos(t)]))
        else:
            for tilt_deg in (15.0,):
                t = np.deg2rad(tilt_deg)
                for az_deg in (0.0, 90.0, 180.0, 270.0):
                    a = np.deg2rad(az_deg)
                    approaches.append(np.array([np.sin(t) * np.cos(a), np.sin(t) * np.sin(a), -np.cos(t)]))

        yaws = np.linspace(0.0, np.pi, self.n_yaws, endpoint=False)

        translations = []
        rotations = []
        widths = []
        scores = []
        depths = []

        half_finger_depth = 0.025
        half_finger_thick = 0.012

        for c in centers:
            nb_idx = tree.query_ball_point(c, r=max_w * 0.85)
            if len(nb_idx) < 8:
                continue
            nb = pts[nb_idx]
            nb_n = normals[nb_idx]

            for app in approaches:
                app = app / np.linalg.norm(app)
                ref = np.array([1.0, 0.0, 0.0]) if abs(app[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
                u0 = np.cross(app, ref)
                u0 /= np.linalg.norm(u0)
                v0 = np.cross(app, u0)

                for yaw in yaws:
                    closing = np.cos(yaw) * u0 + np.sin(yaw) * v0
                    binormal = np.cross(app, closing)

                    rel = nb - c
                    px = rel @ app
                    py = rel @ closing
                    pz = rel @ binormal

                    in_jaw = (
                        (np.abs(px) <= half_finger_depth)
                        & (np.abs(pz) <= half_finger_thick)
                        & (np.abs(py) <= max_w * 0.52)
                    )
                    if in_jaw.sum() < 6:
                        continue

                    py_in = py[in_jaw]
                    y_lo, y_hi = float(np.percentile(py_in, 5)), float(np.percentile(py_in, 95))
                    width = y_hi - y_lo
                    if width < 0.008 or width > max_w - 0.004:
                        continue

                    # Check finger-tip clearance just outside [y_lo, y_hi]
                    y_mid = 0.5 * (y_lo + y_hi)
                    c_centered = c + y_mid * closing
                    left_contact = np.abs(py_in - y_lo) < 0.010
                    right_contact = np.abs(py_in - y_hi) < 0.010
                    if left_contact.sum() < 2 or right_contact.sum() < 2:
                        continue

                    n_in = nb_n[in_jaw]
                    a_left = float(np.mean(np.abs(n_in[left_contact] @ closing)))
                    a_right = float(np.mean(np.abs(n_in[right_contact] @ closing)))
                    antipodal = min(a_left, a_right)

                    # Prefer centered grasps with good antipodal alignment & top-down alignment
                    top_bonus = max(0.0, float(-app[2]))
                    score = 0.65 * antipodal + 0.25 * top_bonus + 0.10 * min(in_jaw.sum() / 40.0, 1.0)

                    R = np.column_stack([app, closing, binormal])
                    if np.linalg.det(R) < 0:
                        R[:, 2] *= -1.0

                    translations.append(c_centered)
                    rotations.append(R)
                    widths.append(min(width + 0.015, max_w))
                    scores.append(score)
                    depths.append(0.02)

        if not translations:
            return SimpleGraspGroup.empty()

        translations = np.asarray(translations, dtype=np.float64)
        rotations = np.asarray(rotations, dtype=np.float64)
        widths = np.asarray(widths, dtype=np.float64)
        scores = np.asarray(scores, dtype=np.float64)
        depths = np.asarray(depths, dtype=np.float64)

        # Simple spatial NMS + sort by score
        order = np.argsort(-scores)
        kept = []
        for idx in order:
            t = translations[idx]
            R = rotations[idx]
            dup = False
            for k in kept:
                if np.linalg.norm(t - translations[k]) < 0.012:
                    cos_a = np.clip(0.5 * (np.trace(R.T @ rotations[k]) - 1.0), -1.0, 1.0)
                    if np.arccos(cos_a) < np.deg2rad(25.0):
                        dup = True
                        break
            if not dup:
                kept.append(idx)
            if len(kept) >= 200:
                break

        kept = np.asarray(kept, dtype=int)
        return SimpleGraspGroup(
            translations=translations[kept],
            rotation_matrices=rotations[kept],
            widths=widths[kept],
            scores=scores[kept],
            depths=depths[kept],
        )


# ---------------------------------------------------------------------------
# Server wrapper
# ---------------------------------------------------------------------------

class GraspServer:
    """Processes incoming multi-view RGB-D grasp requests using the chosen backend."""

    def __init__(self, backend_impl):
        self.backend = backend_impl

    def process_request(self, views, config):
        all_points = []
        all_colors = []
        for i, v in enumerate(views):
            mask_eroded = erode_mask(v["mask"], erosion_px=2)
            pts, cols = unproject_depth(
                depth=v["depth"],
                mask=mask_eroded,
                intrinsic=v["intrinsic"],
                extrinsic=v["extrinsic"],
                rgb=v["rgb"],
                dist_coeffs=v.get("dist_coeffs"),
            )
            if len(pts) > 0:
                all_points.append(pts)
                all_colors.append(cols)
                print(f"    View {i}: {len(pts)} points")

        if not all_points:
            print("  WARNING: No valid points from any view.")
            return SimpleGraspGroup.empty()

        points_world = np.concatenate(all_points, axis=0).astype(np.float32)
        colors = np.concatenate(all_colors, axis=0)
        points_world, colors = statistical_outlier_removal(points_world, colors)
        print(f"  Merged cloud: {len(points_world)} points")

        gg = self.backend.predict(points_world, colors, config)
        print(f"  Predicted {len(gg)} grasps")
        return gg


def main():
    parser = argparse.ArgumentParser(
        description="Open-source 6-DOF grasp server for POIL (GraspNet-baseline or geometric)"
    )
    parser.add_argument(
        "--backend", choices=["graspnet", "geometric"], default="graspnet",
        help="Grasp proposal backend: 'graspnet' (graspnet-baseline) or 'geometric' (zero-compile fallback)",
    )
    parser.add_argument(
        "--graspnet-root", type=str, default="third_party/graspnet-baseline",
        help="Path to cloned https://github.com/graspnet/graspnet-baseline repo",
    )
    parser.add_argument(
        "--checkpoint", type=str, default="checkpoints/graspnet/checkpoint-rs.tar",
        help="Path to graspnet-baseline checkpoint (checkpoint-rs.tar)",
    )
    parser.add_argument("--num-point", type=int, default=20000)
    parser.add_argument("--collision-thresh", type=float, default=0.01)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument(
        "--config", type=str, default="end2end/configs/sim_config.yaml",
        help="Camera/ZMQ config YAML (auto-generated by run_sim.py)",
    )
    parser.add_argument("--transport", type=str, default="zmq", choices=["zmq", "lcm"])
    parser.add_argument("--zmq-pub-endpoint", type=str, default="tcp://*:5557")
    parser.add_argument("--zmq-sub-endpoints", type=str, nargs="*",
                        default=["tcp://localhost:5555", "tcp://localhost:5556"])
    args = parser.parse_args()

    if args.backend == "graspnet":
        backend_impl = GraspNetBaselineBackend(
            graspnet_root=args.graspnet_root,
            checkpoint_path=args.checkpoint,
            num_point=args.num_point,
            collision_thresh=args.collision_thresh,
            device=args.device,
        )
        backend_impl._ensure_loaded()
    else:
        backend_impl = GeometricGraspBackend()

    server = GraspServer(backend_impl)

    if args.config and Path(args.config).exists():
        from poil.transport.config import load_config
        cfg = load_config(args.config)
        transport = create_transport(cfg, role="grasp_server")
    else:
        transport = create_transport(
            transport=args.transport,
            zmq_pub_endpoint=args.zmq_pub_endpoint,
            zmq_sub_endpoints=args.zmq_sub_endpoints,
        )

    def on_grasp_request(channel, data):
        print(f"\n{'─' * 50}")
        print(f"[{time.strftime('%H:%M:%S')}] Received GRASP_REQUEST ({args.backend})")
        t0 = time.time()
        try:
            msg = grasp_request_t.decode(data)
            views, config = msg.unpack()
            gg = server.process_request(views, config)
            result = grasp_result_t.from_grasps(gg)
            transport.publish("GRASP_RESULT", result.encode())
            print(f"  Published GRASP_RESULT: {len(gg)} grasps ({time.time() - t0:.2f}s)")
        except Exception as e:
            print(f"  ERROR processing request: {e}")
            import traceback
            traceback.print_exc()
            transport.publish("GRASP_RESULT", grasp_result_t.from_grasps(SimpleGraspGroup.empty()).encode())

    transport.subscribe("GRASP_REQUEST", on_grasp_request)
    print(f"\n{'=' * 60}")
    print(f"POIL Open-Source Grasp Server Ready (backend={args.backend})")
    print(f"{'=' * 60}")
    print("  Subscribing to: GRASP_REQUEST")
    print("  Publishing to:  GRASP_RESULT")
    print("  Press Ctrl+C to stop.\n")

    try:
        while True:
            transport.handle_timeout(500)
    except KeyboardInterrupt:
        print("\n[GraspServer] Stopped.")


if __name__ == "__main__":
    main()

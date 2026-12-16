"""Feed RealWorldReceiver data into MVTrackerOnline.

Replaces the ROS-based tracking loop in point_tracking_rospy_online_single.py
with LCM-based data ingestion.
"""

import sys
from pathlib import Path
import time
from typing import Optional

import numpy as np
import torch

_THIRD_PARTY = str(Path(__file__).resolve().parents[2] / "third_party")
if _THIRD_PARTY not in sys.path:
    sys.path.insert(0, _THIRD_PARTY)

from mvtracker.models.core.mvtracker.mvtracker_online import MVTrackerOnline

from poil.transport.receiver import RealWorldReceiver


def _mask_depth_below_z(depths, intrs, extrs, z_min):
    """Zero out depth pixels whose unprojected WORLD z is below ``z_min``.

    ``depths`` is (V, K, H, W, 1) metric depth, ``intrs`` (V, K, 3, 3) pinhole
    intrinsics, ``extrs`` (V, K, 4, 4) world->camera (OpenCV convention: cam x
    right, y down, z forward) — the SAME arrays fed to MVTracker, so the world
    frame here matches MVTracker's exactly. Operates in place on a copy and
    returns it. Invalid pixels (depth <= 0) are left untouched.
    """
    out = depths.copy()
    V, K = out.shape[0], out.shape[1]
    for v in range(V):
        for k in range(K):
            d = out[v, k, :, :, 0]
            valid = d > 0.0
            if not valid.any():
                continue
            fx, fy = intrs[v, k, 0, 0], intrs[v, k, 1, 1]
            cx, cy = intrs[v, k, 0, 2], intrs[v, k, 1, 2]
            H, W = d.shape
            uu, vv = np.meshgrid(np.arange(W), np.arange(H))
            X = (uu - cx) / fx * d
            Y = (vv - cy) / fy * d
            Z = d
            # cam -> world: world = R_c2w @ p_cam + t_c2w, with c2w = inv(world->cam)
            c2w = np.linalg.inv(extrs[v, k])
            R, t = c2w[:3, :3], c2w[:3, 3]
            world_z = R[2, 0] * X + R[2, 1] * Y + R[2, 2] * Z + t[2]
            d[valid & (world_z < z_min)] = 0.0
    return out


class TrackerInterface:
    """Bridges RealWorldReceiver → MVTrackerOnline.

    Usage:
        receiver = RealWorldReceiver(config)
        tracker = TrackerInterface(receiver, checkpoint_path="path/to/ckpt.pth")
        tracker.set_query_points(points_world)  # (N, 3) in meters

        while True:
            result = tracker.track_step()
            if result is not None:
                # result["pred_tracks"]: (K, N, 3) scaled world coords
                # result["pred_vis"]:    (K, N)    visibility scores
                ...
    """

    def __init__(
        self,
        receiver: RealWorldReceiver,
        checkpoint_path: str = None,
        device: str = "cuda",
        hidden_size: int = 256,
        fmaps_dim: int = 128,
        inference_interval: float = None,
        mvtracker: MVTrackerOnline = None,
        depth_z_min: float = None,
        center_scene: bool = False,
        scene_offset: list = None,
        rotation_bank_deg: list = None,
    ):
        self.receiver = receiver
        self.device = device
        self._inference_interval = inference_interval if inference_interval is not None else receiver.config.inference_interval
        # Drop depth pixels whose unprojected WORLD z is below this height (m)
        # before feeding MVTracker — e.g. the table/floor, which is never a
        # tracking target and only adds multi-view matching clutter. None = off.
        self._depth_z_min = depth_z_min
        # Rigidly recenter the scene on the tracked object before each inference
        # (query points + extrinsics shifted together, tracks shifted back). Keeps
        # absolute coords near the origin so a lifted object stays in the tracker's
        # trained coordinate range (MVTracker uses absolute 3D coords; Kubric has a
        # bounded range, so a high-z held object is out-of-distribution). off = raw.
        self._center_scene = center_scene
        # Per-call centering follows the object, but MVTracker online carries
        # ``online_coords_predicted`` (last window's coords) in the SHIFTED frame,
        # so when the offset changes we must re-express that carried state by the
        # same delta — otherwise tracks jump by (c_new - c_prev) each inference.
        self._last_center = None  # object centroid (ORIGINAL frame) from last output
        self._applied_c = None    # the offset actually applied last inference
        # Constant scene offset (meters, world) added before the tracker to move the
        # scene into a friendlier coordinate range — e.g. shift z down if high-z
        # lifted objects trigger network outliers. Constant => online-safe (no frame
        # delta), applied as center = -offset*scale (tracker world' = world - center).
        self._scene_offset = None
        if scene_offset is not None:
            scale = self.receiver.config.scale_factor
            self._scene_offset = -np.asarray(scene_offset, dtype=np.float32) * scale  # (3,) scaled

        if mvtracker is not None:
            # Reuse pre-loaded model — just reset online state
            self.mvtracker = mvtracker
            self.mvtracker.init_video_online_processing()
            print("[TrackerInterface] Reusing pre-loaded MVTracker (reset state)")
        else:
            # Load MVTrackerOnline from checkpoint
            if checkpoint_path is None:
                raise ValueError("checkpoint_path required when mvtracker is not provided")
            self.mvtracker = MVTrackerOnline(
                hidden_size=hidden_size, fmaps_dim=fmaps_dim
            )
            state_dict = torch.load(checkpoint_path, map_location=device)
            self.mvtracker.load_state_dict(state_dict)
            self.mvtracker.to(device).eval()
            self.mvtracker.init_video_online_processing()
            print("[TrackerInterface] Loaded MVTracker from checkpoint")

        # Rotation-template bank (in-plane rotation robustness). None/[] = off.
        if rotation_bank_deg:
            self.mvtracker.rotation_bank_angles = [
                float(np.radians(a)) for a in rotation_bank_deg]
            print(f"[TrackerInterface] rotation-template bank ON at {rotation_bank_deg} deg")

        self.query_points: Optional[torch.Tensor] = None
        self._first_call = True
        self._last_inference_time: Optional[float] = None

        # Tracker timing stats (reported every _stats_log_every calls)
        self._infer_count = 0
        self._infer_lat_ema = 0.0       # inference latency EMA (sec)
        self._period_ema = 0.0          # wall-clock period between calls EMA (sec)
        self._prev_call_time: Optional[float] = None
        self._stats_ema_alpha = 0.3
        self._stats_log_every = 10

    def set_query_points(self, points_world: np.ndarray) -> None:
        """Set 3D query points in world coordinates (unscaled, meters).

        Args:
            points_world: (N, 3) float array of 3D positions in world frame.

        Internally prepends time=0 column and scales by SCALE_FACTOR.
        """
        scale = self.receiver.config.scale_factor
        qp_scaled = points_world.astype(np.float32) * scale
        zeros = np.zeros((qp_scaled.shape[0], 1), dtype=np.float32)
        qp = np.hstack((zeros, qp_scaled))  # (N, 4): [time, x, y, z]
        self.query_points = torch.from_numpy(qp).to(self.device)

    def track_step(self) -> Optional[dict]:
        """Run one tracking step if enough time has elapsed.

        Frames are accumulated in the receiver's staging buffer.  When
        ``inference_interval`` seconds have passed since the last call,
        the staged frames are flushed (uniformly subsampled to ``stride``
        frames) and MVTracker is invoked on the current sliding window.

        Returns:
            dict with:
                pred_tracks: (K, N, 3) numpy, scaled world coordinates
                pred_vis:    (K, N) numpy, visibility scores [0, 1]
            Or None if not enough data yet or interval hasn't elapsed.
        """
        if self.query_points is None:
            raise ValueError("Call set_query_points() before track_step()")

        now = time.time()

        if self._first_call:
            # First call: prime on the pre-motion warm-up frame if one was
            # marked (robot still static, query points sit exactly on it), by
            # filling the whole window with copies of it — no live flush, so the
            # t=0 anchor is the clean undisturbed view rather than a post-grasp,
            # possibly-occluded live window. Fall back to a live flush otherwise.
            if not self.receiver.seed_warmup_window():
                self.receiver.flush_staged_frames()
                if not self.receiver.has_full_window():
                    return None
            self._last_inference_time = now
        else:
            # Wait for inference_interval
            if now - self._last_inference_time < self._inference_interval:
                return None
            # Flush staged frames → subsample to stride and append
            n_flushed = self.receiver.flush_staged_frames()
            if n_flushed == 0:
                return None
            self._last_inference_time = now
        # When the window this result describes ENDED.  Inference takes real
        # time, and the object keeps moving through it, so a caller that treats
        # the returned tracks as "now" is off by however long the network took.
        # Stamped here, after the flush and before the forward pass, so the
        # caller can measure that gap rather than assume it away.  Camera ->
        # buffer latency is NOT included; the network is the dominant term.
        t_window_end = time.time()

        data = self.receiver.get_tracking_data()

        # Optional: drop table/floor depth (world z < z_min) before tracking.
        if self._depth_z_min is not None:
            data["depths"] = _mask_depth_below_z(
                data["depths"], data["intrs"], data["extrs"], self._depth_z_min)

        # Reshape: (V, K, H, W, C) → (V, K, C, H, W) for MVTracker
        rgbs = data["rgbs"].transpose(0, 1, 4, 2, 3)   # (V, K, 3, H, W)
        depths = data["depths"].transpose(0, 1, 4, 2, 3)  # (V, K, 1, H, W)

        # To torch, add batch dim
        rgb_t = torch.from_numpy(rgbs).to(self.device)[None]      # (1, V, K, 3, H, W)
        depth_t = torch.from_numpy(depths).to(self.device)[None]   # (1, V, K, 1, H, W)
        intr_t = torch.from_numpy(data["intrs"]).to(self.device)[None]  # (1, V, K, 3, 3)
        extr_t = torch.from_numpy(data["extrs"]).to(self.device)[None]  # (1, V, K, 4, 4)

        # MVTracker expects (B, V, K, 3, 4) extrinsics — slice off last row
        extr_3x4 = extr_t[:, :, :, :3, :]  # (1, V, K, 3, 4)

        # Optional scene recentering: rigidly translate the whole network world by
        # -c (c = object centroid, scaled) so query points AND the depth-unprojected
        # cloud sit near the origin. A pure translation preserves all relative
        # geometry; only the absolute offset (large z once lifted) is removed. c
        # comes from the previous inference's tracked centroid (object's current
        # position), or the query centroid on the first call.
        query_in = self.query_points
        center = None  # (3,) scaled offset; tracker world' = world - center
        if self._center_scene:
            center = (self._last_center if self._last_center is not None
                      else self.query_points[:, 1:].mean(0))  # (3,) scaled, orig frame
            # Following-object center: re-express the carried online state into THIS
            # call's frame (produced in orig - c_prev; now orig - c_new) by adding
            # (c_prev - c_new), so online continuity holds while following the object.
            if self._applied_c is not None:
                ocp = getattr(self.mvtracker, "online_coords_predicted", None)
                if ocp is not None:
                    self.mvtracker.online_coords_predicted = ocp + (self._applied_c - center)
            self._applied_c = center
        elif self._scene_offset is not None:
            # Constant offset — frame never changes across calls, so online state is
            # already consistent (no carried-state delta needed).
            center = torch.as_tensor(self._scene_offset, device=self.query_points.device,
                                     dtype=self.query_points.dtype)

        if center is not None:
            query_in = self.query_points.clone()
            query_in[:, 1:] = query_in[:, 1:] - center
            # world' = world - c  =>  extr.t' = t + R @ c (so the cloud shifts by -c too)
            extr_3x4 = extr_3x4.clone()
            R = extr_3x4[..., :3, :3]                         # (1, V, K, 3, 3)
            Rc = (R @ center.view(3, 1)).squeeze(-1)          # (1, V, K, 3)
            extr_3x4[..., :3, 3] = extr_3x4[..., :3, 3] + Rc

        num_new = (
            self.receiver.window_len if self._first_call else data["num_new_img"]
        )

        t_infer_start = time.time()
        with torch.no_grad():
            results = self.mvtracker(
                rgbs=rgb_t,
                depths=depth_t,
                intrs=intr_t,
                extrs=extr_3x4,
                query_points=query_in[None],  # (1, N, 4)
                num_new_img=num_new,
                iters=3,
            )
        if self.device == "cuda" or (isinstance(self.device, torch.device) and self.device.type == "cuda"):
            torch.cuda.synchronize()
        infer_lat = time.time() - t_infer_start

        # Update EMAs and log
        a = self._stats_ema_alpha
        self._infer_lat_ema = (
            infer_lat if self._infer_count == 0
            else a * infer_lat + (1 - a) * self._infer_lat_ema
        )
        if self._prev_call_time is not None:
            period = t_infer_start - self._prev_call_time
            self._period_ema = (
                period if self._infer_count == 1
                else a * period + (1 - a) * self._period_ema
            )
        self._prev_call_time = t_infer_start
        self._infer_count += 1

        if self._infer_count % self._stats_log_every == 0:
            hz = 1.0 / self._period_ema if self._period_ema > 0 else 0.0
            print(
                f"[Tracker] call {self._infer_count}: "
                f"infer={self._infer_lat_ema*1000:.1f} ms "
                f"period={self._period_ema*1000:.1f} ms "
                f"({hz:.2f} Hz, window={self.receiver.window_len}, "
                f"num_new={num_new})"
            )

        self._first_call = False

        traj = results["traj_e"][0]  # (K, N, 3) scaled world (shifted frame)
        if center is not None:
            traj = traj + center                      # back to the original frame
            if self._center_scene:
                self._last_center = traj[-1].mean(0).detach()  # object centroid this call

        # Outlier watch: a network outlier shows as a discrete, huge per-frame jump
        # within the window (vs gradual drift). Report the worst so it's easy to tell
        # "network outlier" from "slow drift".
        scale = self.receiver.config.scale_factor
        if traj.shape[0] > 1:
            step_jump_m = (traj[1:] - traj[:-1]).norm(dim=-1).max().item() / scale
            if step_jump_m > 0.15:
                print(f"[Tracker] ⚠ large intra-window jump {step_jump_m*100:.0f} cm "
                      f"(discrete = network outlier; gradual = drift)")

        return {
            "pred_tracks": traj.cpu().numpy(),                  # (K, N, 3)
            "pred_vis": results["vis_e"][0].cpu().numpy(),      # (K, N)
            "t_window_end": t_window_end,
        }

    def reset(self) -> None:
        """Reset tracker state for a new tracking session."""
        self.mvtracker.init_video_online_processing()
        self._first_call = True
        self._last_inference_time = None
        self._last_center = None
        self._applied_c = None


class GTTrackerInterface:
    """Ground-truth tracker for sim debugging — bypasses MVTracker.

    Exposes the same ``set_query_points`` / ``track_step`` / ``reset`` surface
    as :class:`TrackerInterface`, but derives 3D tracks directly from a
    supplied ground-truth object pose callable instead of running a neural
    tracker on RGBD frames.

    At ``set_query_points(points_world)`` time, the current pose ``T_wo`` is
    queried and each world-frame point is cached in the object's local frame
    as ``p_obj = T_ow @ p_world``. At each ``track_step()``, the current pose
    is queried again and tracks are returned as ``p_world = T_wo @ p_obj``.

    Useful for validating downstream BCSDM control / visualization without
    depending on MVTracker accuracy. Assumes *all* query points (including
    support keypoints) belong to the object body — correct for
    ``object_mask`` support, but incorrect for ``scene_grid`` support.
    """

    def __init__(
        self,
        receiver: RealWorldReceiver,
        get_object_pose_fn,
        inference_interval: float = None,
    ):
        self.receiver = receiver
        self._get_pose = get_object_pose_fn
        self._inference_interval = (
            inference_interval if inference_interval is not None
            else receiver.config.inference_interval
        )

        self._qp_obj: Optional[np.ndarray] = None  # (N, 3) in object frame
        self._first_call = True
        self._last_inference_time: Optional[float] = None
        print("[GTTrackerInterface] Using ground-truth object pose "
              "(MVTracker bypassed)")

    def set_query_points(self, points_world: np.ndarray) -> None:
        """Cache query points in the object's local frame using GT pose."""
        T_wo = np.asarray(self._get_pose(), dtype=np.float64)
        T_ow = np.linalg.inv(T_wo)
        pts = np.asarray(points_world, dtype=np.float64)
        N = pts.shape[0]
        hom = np.hstack([pts, np.ones((N, 1), dtype=np.float64)])  # (N, 4)
        self._qp_obj = (hom @ T_ow.T)[:, :3].astype(np.float32)  # (N, 3)
        print(f"[GTTrackerInterface] Cached {N} query points in object frame")

    def track_step(self) -> Optional[dict]:
        """Return current tracks computed from GT pose.

        Respects ``inference_interval`` pacing to mirror the live tracker's
        cadence, so the control loop's predict/correct phases match timing
        behavior of the real MVTracker path. Also drains the receiver's
        staging buffer to prevent unbounded growth.
        """
        if self._qp_obj is None:
            raise ValueError("Call set_query_points() before track_step()")

        now = time.time()

        if self._first_call:
            self.receiver.flush_staged_frames()
            if not self.receiver.has_full_window():
                return None
            self._last_inference_time = now
            self._first_call = False
        else:
            if now - self._last_inference_time < self._inference_interval:
                return None
            n_flushed = self.receiver.flush_staged_frames()
            if n_flushed == 0:
                return None
            self._last_inference_time = now

        T_wo = np.asarray(self._get_pose(), dtype=np.float64)
        N = self._qp_obj.shape[0]
        hom = np.hstack([self._qp_obj.astype(np.float64),
                         np.ones((N, 1), dtype=np.float64)])
        tracks_world = (hom @ T_wo.T)[:, :3].astype(np.float32)  # (N, 3)

        scale = self.receiver.config.scale_factor
        tracks_scaled = (tracks_world * scale)[None]  # (K=1, N, 3)
        vis = np.ones((1, N), dtype=np.float32)

        # Ground truth is instantaneous, so the window ends now; reported all
        # the same so both interfaces answer the same question.
        return {"pred_tracks": tracks_scaled, "pred_vis": vis,
                "t_window_end": time.time()}

    def reset(self) -> None:
        self._first_call = True
        self._last_inference_time = None

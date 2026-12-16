"""Point Policy adapter: keypoint history → GPT transformer → future keypoints → rigid body velocity.

Generic across tasks: takes ``keypoint_names`` at construction time and reads
``observation['keypoints']`` (shape ``(K, 3)``).

Requires training on demo data before use.
"""

import sys
import os
from typing import List, Tuple
import numpy as np

import torch

from benchmark.core.policy_interface import PolicyInterface
from poil.bcsdm.rigid_body import recover_rigid_body_velocity, apply_rigid_body_velocity

POINT_POLICY_ROOT = os.path.join(
    os.path.dirname(__file__), "..", "..", "..", "third_party", "point_policy"
)


class PointPolicyAdapter(PolicyInterface):
    """Wraps Point Policy BCAgent for the benchmark.

    Input:  past keypoint tracks (history_len x K x point_dim)
    Output: predicted future keypoint positions (K x point_dim)
    """

    def __init__(
        self,
        keypoint_names: List[str],
        robot_keypoint_names: List[str] = None,
        checkpoint_path: str = None,
        device: str = "cuda",
        history_len: int = 10,
        num_queries: int = 10,
        control_dt: float = 0.1,
        point_dim: int = 3,
        v_max: float = 0.3,
        omega_max: float = 3.0,
    ):
        self.keypoint_names = list(keypoint_names)         # object keypoints
        self.robot_keypoint_names = list(robot_keypoint_names or [])
        self.num_object_points = len(self.keypoint_names)
        self.num_robot_points = len(self.robot_keypoint_names)
        self.num_track_points = self.num_robot_points + self.num_object_points
        self.device = device
        self.history_len = history_len
        self.num_queries = num_queries
        self.control_dt = control_dt
        self.point_dim = point_dim
        self.v_max = v_max
        self.omega_max = omega_max

        self.agent = None
        self.norm_stats = None
        self.pos = None
        self.quat = None
        self.policy_step = 0

        if checkpoint_path is not None:
            self._load_model(checkpoint_path)

    def _load_model(self, checkpoint_path: str):
        sys.path.insert(0, POINT_POLICY_ROOT)
        from agent.point_policy import BCAgent

        stats_path = checkpoint_path.replace(".pt", "_norm_stats.npz")
        stats = None
        if os.path.exists(stats_path):
            stats = np.load(stats_path)
            if "num_queries" in stats.files:
                self.num_queries = int(stats["num_queries"])
            if "history_len" in stats.files:
                self.history_len = int(stats["history_len"])
            if "control_dt" in stats.files:
                self.control_dt = float(stats["control_dt"])
            # Trust the checkpoint's R/O over what the caller passed —
            # they must match the trained model's geometry.
            if "num_robot_points" in stats.files:
                self.num_robot_points = int(stats["num_robot_points"])
            if "num_object_points" in stats.files:
                self.num_object_points = int(stats["num_object_points"])
            self.num_track_points = self.num_robot_points + self.num_object_points

        obs_shape = {"pixels1": (self.num_track_points, self.point_dim)}
        action_shape = (self.num_track_points, self.point_dim)

        self.agent = BCAgent(
            obs_shape=obs_shape,
            action_shape=action_shape,
            device=self.device,
            lr=1e-4,
            hidden_dim=512,
            stddev_schedule="linear(1.0,0.1,500000)",
            use_tb=False,
            policy_head="deterministic",
            pixel_keys=["pixels1"],
            history=True,
            history_len=self.history_len,
            eval_history_len=self.history_len,
            temporal_agg=True,
            max_episode_len=3000,
            num_queries=self.num_queries,
            use_robot_points=self.num_robot_points > 0,
            num_robot_points=self.num_robot_points,
            use_object_points=self.num_object_points > 0,
            num_object_points=self.num_object_points,
            point_dim=self.point_dim,
            pred_gripper=False,
        )

        payload = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        self.agent.load_snapshot(payload, eval=True)

        if stats is not None:
            self.norm_stats = {
                "past_tracks": {
                    "min": stats["track_min"],
                    "max": stats["track_max"],
                },
                "gripper_states": {
                    "min": np.array([0.0]),
                    "max": np.array([1.0]),
                },
            }

    def load_demo(self, demo_data: dict):
        """Compute normalization stats from demo data.

        No-op when stats were already loaded from the checkpoint's
        ``_norm_stats.npz`` — training-time stats must be used at inference.
        """
        if self.norm_stats is not None:
            return
        # Build combined (robot+object) stats. Names that exist in demo_data
        # are picked up; missing ones are skipped silently.
        pieces = []
        for name in self.robot_keypoint_names + self.keypoint_names:
            if name in demo_data:
                pieces.append(np.asarray(demo_data[name]).reshape(-1, 3))
        all_kps = np.concatenate(pieces, axis=0) if pieces else np.zeros((1, 3))
        self.norm_stats = {
            "past_tracks": {
                "min": all_kps.min(axis=0),
                "max": all_kps.max(axis=0),
            },
            "gripper_states": {
                "min": np.array([0.0]),
                "max": np.array([1.0]),
            },
        }

    def reset(self, initial_pos: np.ndarray, initial_quat: np.ndarray):
        self.pos = initial_pos.copy()
        self.quat = initial_quat.copy()
        self.policy_step = 0
        if self.agent is not None:
            self.agent.buffer_reset()

    def get_action(self, observation: dict) -> Tuple[np.ndarray, np.ndarray]:
        # Robot input: ``observation['robot_keypoints']`` if present, else
        # fall back to ``observation['keypoints']`` (single-body tasks).
        rob_kps = observation.get("robot_keypoints", observation["keypoints"])
        # Object input: ``observation['object_keypoints']`` if present, else
        # fall back to ``observation['keypoints']`` (legacy faucet path
        # where ``keypoints`` IS the object/lever body).
        obj_kps = observation.get("object_keypoints", observation["keypoints"])

        if self.agent is None:
            raise RuntimeError("Point Policy model not loaded. Provide checkpoint_path.")

        # Order matches the BCAgent convention (robot first, object second);
        # at inference the agent's ``act`` slices ``future_tracks[:, :R]``
        # to return the robot prediction.
        if self.num_robot_points > 0 and self.num_object_points > 0:
            tracks_in = np.concatenate([rob_kps, obj_kps], axis=0)
        elif self.num_object_points > 0:
            tracks_in = obj_kps
        else:
            tracks_in = rob_kps

        obs = {
            "point_tracks_pixels1": tracks_in,
            "features": np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]),
        }

        with torch.no_grad():
            result = self.agent.act(
                obs, self.norm_stats,
                self.policy_step, self.policy_step,
                eval_mode=True,
            )
        self.policy_step += 1

        future_robot = result["future_tracks_pixels1"]  # (R, 3)

        # Procrustes recovery uses the *robot* keypoints, since that's what
        # the policy predicted. p_center is the gripper origin (== self.pos).
        ref_kps = rob_kps if self.num_robot_points > 0 else obj_kps
        kp_velocities = (future_robot - ref_kps) / self.control_dt

        v_linear, omega = recover_rigid_body_velocity(
            ref_kps, kp_velocities, p_center=self.pos
        )

        v_norm = np.linalg.norm(v_linear)
        if v_norm > self.v_max:
            v_linear = v_linear * self.v_max / v_norm
        omega_norm = np.linalg.norm(omega)
        if omega_norm > self.omega_max:
            omega = omega * self.omega_max / omega_norm

        self.pos, self.quat = apply_rigid_body_velocity(
            self.pos, self.quat, v_linear, omega, self.control_dt
        )

        return self.pos.copy(), self.quat.copy()

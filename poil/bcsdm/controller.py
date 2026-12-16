"""Unified Point-set BCSDM controller (Sec. III-B, Eqs. 1-3 of POIL).

Shared by:
  1. Benchmark control evaluation (`benchmark/core/adapters/bcsdm.py`)
  2. End-to-end closed-loop execution with MVTracker (`poil/pipeline/...`)

Given reference trajectories {x*_i(tau)} and current 3D keypoint positions {x_i}:
  1. Find closest trajectory configuration tau* = argmin_tau sum_i ||x_i - x*_i(tau)||^2
  2. Compute per-point GVF velocities: v_i = x_dot*_i(tau*) + eta * (x*_i(tau*) - x_i)
  3. Project {v_i} onto a single rigid-body twist (v, omega) via least-squares (+ optional RANSAC)
  4. Apply velocity bounds and optional EMA smoothing.
"""

from typing import Dict, Optional, Sequence
import numpy as np

from poil.bcsdm.rigid_body import recover_rigid_body_velocity
from poil.bcsdm.trajectory import DemoTrajectory, RigidDemoTrajectory


class PointSetBCSDMController:
    """Shared point-based BCSDM closed-loop controller."""

    def __init__(
        self,
        demo_trajectories: Optional[Dict[str, DemoTrajectory]] = None,
        rigid_trajectory: Optional[RigidDemoTrajectory] = None,
        eta: float = 3.0,
        velocity_scale: float = 1.0,
        v_max: float = 0.3,
        omega_max: float = 3.0,
        convergence_threshold: float = 0.01,
        phase_mode: str = "rigid",
        tau_percentile: float = 50.0,
        dt: float = 0.02,
        use_ransac: bool = False,
        ransac_threshold: float = 0.02,
        ransac_iters: int = 50,
        tau_ema_alpha: float = 0.3,
        tau_weight_sigma: float = 0.0,
        rigid_body_damping: float = 0.01,
        cvf_saturation_dist: float = 0.0,
        velocity_ema_alpha: float = 1.0,
        coordinated_clip: bool = True,
        keypoint_names: Optional[Sequence[str]] = None,
    ):
        if rigid_trajectory is None and not demo_trajectories:
            raise ValueError("Provide either rigid_trajectory or demo_trajectories.")

        self.rigid_trajectory = rigid_trajectory
        self.demo_trajectories = demo_trajectories or {}
        if keypoint_names is not None:
            self.keypoint_names = list(keypoint_names)
        elif self.demo_trajectories:
            self.keypoint_names = sorted(self.demo_trajectories.keys())
        else:
            self.keypoint_names = [f"kp_{i}" for i in range(self.rigid_trajectory.num_keypoints)]

        self.eta = float(eta)
        self.velocity_scale = float(velocity_scale)
        self.v_max = float(v_max)
        self.omega_max = float(omega_max)
        self.convergence_threshold = float(convergence_threshold)
        self.phase_mode = phase_mode
        self.tau_percentile = float(tau_percentile)
        self.tau_ema_alpha = float(tau_ema_alpha)
        self.tau_weight_sigma = float(tau_weight_sigma)
        self.rigid_body_damping = float(rigid_body_damping)
        self.cvf_saturation_dist = float(cvf_saturation_dist)
        self.dt = float(dt)
        self.use_ransac = bool(use_ransac)
        self.ransac_threshold = float(ransac_threshold)
        self.ransac_iters = int(ransac_iters)
        self.velocity_ema_alpha = float(velocity_ema_alpha)
        self.coordinated_clip = bool(coordinated_clip)

        if self.rigid_trajectory is not None:
            self.total_time = float(self.rigid_trajectory.total_time)
        else:
            self.total_time = float(self.demo_trajectories[self.keypoint_names[0]].total_time)

        self.phase_tau = 0.0
        self._step_count = 0
        self._v_prev: Optional[np.ndarray] = None
        self._omega_prev: Optional[np.ndarray] = None

    @classmethod
    def from_array(
        cls,
        positions: np.ndarray,
        times: Optional[np.ndarray] = None,
        use_rigid: bool = True,
        keypoint_names: Optional[Sequence[str]] = None,
        **kwargs,
    ) -> "PointSetBCSDMController":
        """Construct directly from a (T, K, 3) reference keypoint array."""
        positions = np.asarray(positions, dtype=np.float64)
        K = positions.shape[1]
        names = list(keypoint_names) if keypoint_names is not None else [f"kp_{i}" for i in range(K)]
        demo_trajs = {names[k]: DemoTrajectory(positions[:, k, :], times=times) for k in range(K)}
        rigid_traj = RigidDemoTrajectory(positions, times=times) if use_rigid else None
        return cls(
            demo_trajectories=demo_trajs,
            rigid_trajectory=rigid_traj,
            keypoint_names=names,
            **kwargs,
        )

    def reset(self) -> None:
        self.phase_tau = 0.0
        self._step_count = 0
        self._v_prev = None
        self._omega_prev = None

    def step(
        self,
        tracked_kps_world: np.ndarray,
        gripper_pos: Optional[np.ndarray] = None,
        visibility: Optional[np.ndarray] = None,
        vis_threshold: float = 0.3,
        weights: Optional[np.ndarray] = None,
        static_velocity_threshold: float = 0.0,
    ) -> dict:
        """Compute one Point-set BCSDM control step.

        Parameters
        ----------
        tracked_kps_world : ndarray (K, 3)
            Current 3D positions of the functional-part keypoints.
        gripper_pos : ndarray (3,), optional
            Reference point for the recovered twist (e.g. gripper wrist or body center).
            Defaults to the keypoint centroid.
        visibility : ndarray (K,), optional
            Per-keypoint visibility scores (used in adaptive/hybrid modes).
        weights : ndarray (K,), optional
            Optional external per-keypoint weights for least-squares recovery.
        """
        kp_positions = np.asarray(tracked_kps_world, dtype=np.float64)
        N = len(kp_positions)
        if gripper_pos is None:
            p_center = kp_positions.mean(axis=0)
        else:
            p_center = np.asarray(gripper_pos, dtype=np.float64)

        kp_weights = weights.copy() if weights is not None else None

        if self.rigid_trajectory is not None:
            result = self.rigid_trajectory.nearest_point(kp_positions)
            self.phase_tau = float(result.tau_star)
            kp_mvf = result.velocities
            if self.phase_tau >= self.total_time - 1e-12:
                kp_mvf = np.zeros_like(kp_mvf)
            kp_cvf = self.eta * (result.points - kp_positions)
            nearest_points = result.points.copy()
            nearest_taus = np.full(N, self.phase_tau, dtype=np.float64)

        elif self.phase_mode == "independent":
            nearest_results = [
                self.demo_trajectories[name].nearest_point(kp_positions[i])
                for i, name in enumerate(self.keypoint_names)
            ]
            nearest_points = np.array([r.point.copy() for r in nearest_results])
            nearest_taus = np.array([r.tau_star for r in nearest_results], dtype=np.float64)
            kp_mvf = np.array([r.velocity.copy() for r in nearest_results])
            kp_cvf = self.eta * (nearest_points - kp_positions)
            self.phase_tau = float(np.median(nearest_taus))

            if self.tau_weight_sigma > 0 and N > 1:
                tau_ref = np.median(nearest_taus)
                tau_w = np.exp(-0.5 * ((nearest_taus - tau_ref) / self.tau_weight_sigma) ** 2)
                kp_weights = tau_w if kp_weights is None else (kp_weights * tau_w)
        else:
            if self.phase_mode in ("adaptive", "hybrid"):
                taus = []
                for i, name in enumerate(self.keypoint_names):
                    if visibility is None or visibility[i] >= vis_threshold:
                        nr = self.demo_trajectories[name].nearest_point(kp_positions[i])
                        taus.append(nr.tau_star)
                if taus:
                    raw_tau = float(np.percentile(taus, self.tau_percentile))
                    if self._step_count == 0:
                        self.phase_tau = raw_tau
                    else:
                        a = self.tau_ema_alpha
                        self.phase_tau = a * raw_tau + (1.0 - a) * self.phase_tau
            elif self.phase_mode == "fixed_dt":
                self.phase_tau = min(self.phase_tau + self.dt, self.total_time)

            if self.phase_mode == "hybrid":
                nearest_results = [
                    self.demo_trajectories[name].nearest_point(kp_positions[i])
                    for i, name in enumerate(self.keypoint_names)
                ]
                nearest_points = np.array([r.point.copy() for r in nearest_results])
                nearest_taus = np.array([r.tau_star for r in nearest_results], dtype=np.float64)
                kp_mvf = np.array([
                    self.demo_trajectories[name].velocity_at(self.phase_tau)
                    for name in self.keypoint_names
                ])
                kp_cvf = self.eta * (nearest_points - kp_positions)
                if self.tau_weight_sigma > 0 and N > 1:
                    tau_ref = np.median(nearest_taus)
                    tau_w = np.exp(-0.5 * ((nearest_taus - tau_ref) / self.tau_weight_sigma) ** 2)
                    kp_weights = tau_w if kp_weights is None else (kp_weights * tau_w)
            else:
                nearest_points = np.array([
                    self.demo_trajectories[name].position_at(self.phase_tau)
                    for name in self.keypoint_names
                ])
                nearest_taus = np.full(N, float(self.phase_tau), dtype=np.float64)
                kp_mvf = np.array([
                    self.demo_trajectories[name].velocity_at(self.phase_tau)
                    for name in self.keypoint_names
                ])
                kp_cvf = self.eta * (nearest_points - kp_positions)

        if self.cvf_saturation_dist > 0:
            d_ref = self.cvf_saturation_dist
            norms = np.maximum(np.linalg.norm(kp_cvf, axis=1, keepdims=True), 1e-10)
            directions = kp_cvf / norms
            saturated_norms = np.tanh(norms / (self.eta * d_ref)) * (self.eta * d_ref)
            kp_cvf = directions * saturated_norms

        kp_velocities = (kp_mvf + kp_cvf) * self.velocity_scale

        fit_pos = kp_positions
        fit_vel = kp_velocities
        fit_w = kp_weights
        if static_velocity_threshold > 0:
            speeds = np.linalg.norm(fit_vel, axis=1)
            cutoff = static_velocity_threshold * max(float(speeds.max()), 1e-9)
            active = speeds >= cutoff
            if active.sum() >= 3:
                fit_pos = fit_pos[active]
                fit_vel = fit_vel[active]
                if fit_w is not None:
                    fit_w = fit_w[active]

        v_linear, omega, inlier_mask = recover_rigid_body_velocity(
            fit_pos,
            fit_vel,
            p_center=p_center,
            weights=fit_w,
            damping=self.rigid_body_damping,
            use_ransac=self.use_ransac,
            ransac_threshold=self.ransac_threshold,
            ransac_iters=self.ransac_iters,
            return_inliers=True,
        )

        v_norm = float(np.linalg.norm(v_linear))
        omega_norm = float(np.linalg.norm(omega))
        if self.coordinated_clip:
            scale = 1.0
            if v_norm > self.v_max:
                scale = min(scale, self.v_max / v_norm)
            if omega_norm > self.omega_max:
                scale = min(scale, self.omega_max / omega_norm)
            if scale < 1.0:
                v_linear = v_linear * scale
                omega = omega * scale
                v_norm = float(np.linalg.norm(v_linear))
                omega_norm = float(np.linalg.norm(omega))
        else:
            if v_norm > self.v_max:
                v_linear = v_linear * (self.v_max / v_norm)
                v_norm = self.v_max
            if omega_norm > self.omega_max:
                omega = omega * (self.omega_max / omega_norm)
                omega_norm = self.omega_max

        if self.velocity_ema_alpha < 1.0:
            a = self.velocity_ema_alpha
            if self._v_prev is None:
                self._v_prev = v_linear.copy()
                self._omega_prev = omega.copy()
            else:
                v_linear = a * v_linear + (1.0 - a) * self._v_prev
                omega = a * omega + (1.0 - a) * self._omega_prev
                self._v_prev = v_linear.copy()
                self._omega_prev = omega.copy()
            v_norm = float(np.linalg.norm(v_linear))
            omega_norm = float(np.linalg.norm(omega))

        if self.rigid_trajectory is not None:
            goal_kps = self.rigid_trajectory.terminal_points
        else:
            goal_kps = np.array([
                self.demo_trajectories[name].position_at(self.total_time)
                for name in self.keypoint_names
            ])
        dists = np.linalg.norm(kp_positions - goal_kps, axis=1)

        if inlier_mask is not None and len(inlier_mask) == N and inlier_mask.sum() >= 3:
            d_eval = dists[inlier_mask]
        else:
            d_eval = dists
        median_dist = float(np.median(d_eval))
        max_dist = float(d_eval.max())
        converged = median_dist < self.convergence_threshold

        self._step_count += 1
        early_stop = v_norm < 1e-4 and omega_norm < 1e-4 and self._step_count > 100

        return {
            "v_linear": v_linear,
            "omega": omega,
            "converged": converged or early_stop,
            "max_dist": max_dist,
            "median_dist": median_dist,
            "dists": dists,
            "inlier_mask": inlier_mask,
            "v_norm": v_norm,
            "omega_norm": omega_norm,
            "phase_tau": self.phase_tau,
            "step": self._step_count,
            "kp_positions": kp_positions,
            "nearest_points": nearest_points,
            "nearest_taus": nearest_taus,
            "kp_mvf": kp_mvf,
            "kp_cvf": kp_cvf,
            "kp_velocities": kp_velocities,
        }

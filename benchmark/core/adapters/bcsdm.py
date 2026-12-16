"""Point-set BCSDM policy adapter for the 4-task benchmark.

Delegates control directly to the shared ``poil.bcsdm.PointSetBCSDMController``,
integrating the recovered rigid-body twist into the next desired object pose.
"""

from typing import List, Optional, Tuple
import numpy as np

from benchmark.core.policy_interface import PolicyInterface
from poil.bcsdm import (
    DemoTrajectory,
    PointSetBCSDMController,
    RigidDemoTrajectory,
    apply_rigid_body_velocity,
)


class BCSDMAdapter(PolicyInterface):
    """Wraps the shared PointSetBCSDMController for benchmark evaluation."""

    def __init__(
        self,
        keypoint_names: List[str],
        eta: float = 15.0,
        v_max: float = 0.3,
        omega_max: float = 3.0,
        damping: float = 0.01,
        use_rigid: bool = True,
        use_ransac: bool = False,
        ransac_threshold: float = 0.02,
        ransac_iters: int = 50,
        weights: Optional[np.ndarray] = None,
        static_velocity_threshold: float = 0.0,
        debug: bool = False,
        debug_every: int = 50,
        debug_placement_tau: Optional[float] = None,
    ):
        self.keypoint_names = list(keypoint_names)
        self.eta = eta
        self.v_max = v_max
        self.omega_max = omega_max
        self.damping = damping
        self.use_rigid = use_rigid
        self.use_ransac = use_ransac
        self.ransac_threshold = ransac_threshold
        self.ransac_iters = ransac_iters
        self.weights = weights
        self.static_velocity_threshold = static_velocity_threshold
        self.debug = debug
        self.debug_every = debug_every
        self.debug_placement_tau = debug_placement_tau

        self.controller: Optional[PointSetBCSDMController] = None
        self.pos: Optional[np.ndarray] = None
        self.quat: Optional[np.ndarray] = None
        self._debug_step = 0

    def load_demo(self, demo_data: dict):
        times = demo_data["times"]
        positions = np.stack(
            [demo_data[name] for name in self.keypoint_names], axis=1
        )  # (T, K, 3)

        demo_trajs = {
            name: DemoTrajectory(positions=demo_data[name], times=times)
            for name in self.keypoint_names
        }
        rigid_traj = RigidDemoTrajectory(positions=positions, times=times) if self.use_rigid else None

        self.controller = PointSetBCSDMController(
            demo_trajectories=demo_trajs,
            rigid_trajectory=rigid_traj,
            keypoint_names=self.keypoint_names,
            eta=self.eta,
            v_max=self.v_max,
            omega_max=self.omega_max,
            phase_mode="rigid" if self.use_rigid else "independent",
            rigid_body_damping=self.damping,
            use_ransac=self.use_ransac,
            ransac_threshold=self.ransac_threshold,
            ransac_iters=self.ransac_iters,
            coordinated_clip=False,
        )

    def reset(self, initial_pos: np.ndarray, initial_quat: np.ndarray):
        self.pos = initial_pos.copy()
        self.quat = initial_quat.copy()
        self._debug_step = 0
        if self.controller is not None:
            self.controller.reset()

    def get_action(self, observation: dict) -> Tuple[np.ndarray, np.ndarray]:
        kps = observation["keypoints"]  # (K, 3)
        dt = getattr(self, "control_dt", None) or observation["dt"]

        out = self.controller.step(
            tracked_kps_world=kps,
            gripper_pos=self.pos,
            weights=self.weights,
            static_velocity_threshold=self.static_velocity_threshold,
        )
        v_linear = out["v_linear"]
        omega = out["omega"]

        if self.debug and (self._debug_step == 0 or self._debug_step % self.debug_every == 0):
            print(
                "[BCSDM] step=%4d tau=%.3fs d_med=%.4fm |v|=%.4f |w|=%.3f"
                % (self._debug_step, out["phase_tau"], out["median_dist"],
                   out["v_norm"], out["omega_norm"])
            )
        self._debug_step += 1

        self.pos, self.quat = apply_rigid_body_velocity(
            self.pos, self.quat, v_linear, omega, dt
        )
        return self.pos.copy(), self.quat.copy()

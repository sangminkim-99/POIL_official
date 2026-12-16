"""Panda-specific MuJoCo controller.

Implements gripper control for the Panda's tendon-driven parallel gripper.
A single actuator (actuator8) controls a tendon that splits force equally
between finger_joint1 and finger_joint2.
Control range: [0, 255], where 255 = fully open (0.08m total width).
"""

import mujoco
import numpy as np

from poil.sim.mujoco_base_controller import MuJoCoBaseController
from poil.sim.robots.base import RobotConfig


class MuJoCoPandaController(MuJoCoBaseController):
    """Drives the Panda 7-DOF robot with tendon-driven gripper."""

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        transport,
        robot_config: RobotConfig | None = None,
        **kwargs,
    ):
        if robot_config is None:
            from poil.sim.robots.panda import get_config
            robot_config = get_config()
        super().__init__(robot_config, model, data, transport, **kwargs)

    def _setup_gripper(self, model: mujoco.MjModel) -> None:
        """Increase friction on fingertip pad geoms for reliable grasping."""
        for jid in self._gripper_joint_ids:
            bid = model.jnt_bodyid[jid]
            for gid in range(model.ngeom):
                if model.geom_bodyid[gid] == bid:
                    model.geom_friction[gid] = [2.0, 0.1, 0.01]
                    model.geom_condim[gid] = 6
        print("[SimController] Panda gripper friction: 2.0, condim=6")

    def _open_gripper(self, target_width: float = 0.07) -> None:
        """Open gripper. Remaps width (meters, max 0.08) to ctrl range [0, 255]."""
        ctrl_val = np.clip(target_width / 0.08, 0.0, 1.0) * 255.0
        self.data.ctrl[self._gripper_actuator_ids[0]] = ctrl_val

    def _close_gripper(self) -> None:
        """Close gripper. ctrl=0 drives both finger joints to 0."""
        self.data.ctrl[self._gripper_actuator_ids[0]] = 0.0

    def _get_gripper_width(self) -> float:
        """Both finger joints are positive, range [0, 0.04] each."""
        q1 = self.data.qpos[self._gripper_qpos_addrs[0]]
        q2 = self.data.qpos[self._gripper_qpos_addrs[1]]
        return q1 + q2

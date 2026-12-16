"""Franka Emika Panda 7-DOF robot configuration."""

from pathlib import Path

import numpy as np

from .base import RobotConfig

_PANDA_XML = (
    Path(__file__).resolve().parent.parent.parent
    / "model"
    / "franka_emika_panda"
    / "panda.xml"
)


def get_config() -> RobotConfig:
    """Return RobotConfig for the Franka Emika Panda 7-DOF robot."""
    return RobotConfig(
        name="panda",
        mjcf_path=_PANDA_XML,
        n_arm_dofs=7,
        arm_joint_names=[f"joint{i}" for i in range(1, 8)],
        arm_actuator_names=[f"actuator{i}" for i in range(1, 8)],
        gripper_joint_names=["finger_joint1", "finger_joint2"],
        gripper_actuator_names=["actuator8"],
        ee_body_name="hand",
        base_body_name="panda_base",
        joint_limits_lower=np.array([
            -2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973,
        ]),
        joint_limits_upper=np.array([
            2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973,
        ]),
        initial_arm_q=np.array([
            0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785,
        ]),
        default_pos=(0.0, -0.35, 0.42),
        default_euler=(0.0, 0.0, 1.5708),
        contact_excludes=[
            ("link0", "link1"),
        ],
        joint_limits_override={},  # Panda MJCF already has correct limits
        max_joint_damping=5.0,
        remove_bodies=["basket"],
        tcp_offset=0.1064,  # hand frame → fingertip (0.0584 finger base + 0.048 finger length)
        max_gripper_width=0.08,
        # Panda actuators have uniform kv/kp = 0.1s (gainprm=4500,3500,2000 /
        # biasprm[2]=450,350,200). Lead target by 0.1s to track commanded dq.
        velocity_lookahead=0.1,
    )

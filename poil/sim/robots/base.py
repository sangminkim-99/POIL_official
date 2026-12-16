"""Robot configuration dataclass for MuJoCo sim."""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class RobotConfig:
    """Configuration for a robot in the MuJoCo simulation.

    Contains all robot-specific parameters needed by the controller
    and scene builder.  Each robot type provides a factory function
    that returns a populated RobotConfig.
    """

    name: str
    mjcf_path: Path

    n_arm_dofs: int

    # Joint / actuator names (looked up by MuJoCo name2id)
    arm_joint_names: list[str]
    arm_actuator_names: list[str]
    gripper_joint_names: list[str]
    gripper_actuator_names: list[str]

    # Body names
    ee_body_name: str
    base_body_name: str

    # Joint limits
    joint_limits_lower: np.ndarray
    joint_limits_upper: np.ndarray

    # Initial pose
    initial_arm_q: np.ndarray

    # Default placement in scene
    default_pos: tuple[float, float, float]
    default_euler: tuple[float, float, float]

    # Self-collision exclusion pairs (body1, body2)
    contact_excludes: list[tuple[str, str]]

    # Joint limit overrides applied to the MJCF (name -> (lower, upper))
    joint_limits_override: dict[str, tuple[float, float]] = field(default_factory=dict)

    # Cap joint damping values above this threshold
    max_joint_damping: float = 5.0

    # Bodies to remove from the MJCF before scene assembly
    remove_bodies: list[str] = field(default_factory=list)

    # Grasp parameters
    tcp_offset: float = 0.08  # EE frame origin → fingertip along approach axis (m)
    max_gripper_width: float = 0.08  # max finger opening (m)

    # Position-servo steady-state: qvel = (kp/kv) * (target - q). To make
    # commanded dq match actual qvel, lead the target by kv/kp seconds.
    # Set to the robot's actual kv/kp ratio (see its MJCF actuator gains).
    velocity_lookahead: float = 0.03

    # Optional URDF for viser visualization (teleop)
    urdf_path: Path | None = None

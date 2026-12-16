"""Abstract base class for control policies (task-agnostic)."""

from abc import ABC, abstractmethod
from typing import Tuple
import numpy as np


class PolicyInterface(ABC):
    """Common interface for rigid-body control policies in the benchmark.

    A policy reads a per-step observation and outputs the next desired pose
    (position + quaternion) of a controlled body. The body might be the
    manipulated object (e.g. mug-on-rod) or a kinematic gripper (e.g.
    faucet-handle). Either way the action surface is a 6-DOF SE(3) target.
    """

    @abstractmethod
    def load_demo(self, demo_data: dict):
        """Load demonstration data for the policy.

        Parameters
        ----------
        demo_data : dict
            Required keys: ``times``, ``object_positions``, ``object_quaternions``,
            plus per-keypoint trajectories under each name in the task's
            keypoint list (each shape ``(T, 3)``).
        """
        ...

    @abstractmethod
    def reset(self, initial_pos: np.ndarray, initial_quat: np.ndarray):
        """Reset policy state for a new episode."""
        ...

    @abstractmethod
    def get_action(self, observation: dict) -> Tuple[np.ndarray, np.ndarray]:
        """Compute next desired pose from observation.

        Parameters
        ----------
        observation : dict
            Required keys:
              - ``object_pos`` (3,): controlled body position
              - ``object_quat`` (4,): controlled body quaternion (w,x,y,z)
              - ``keypoints`` (K,3): tracked keypoints in world frame
              - ``step`` (int), ``dt`` (float)

        Returns
        -------
        new_pos : ndarray (3,)
        new_quat : ndarray (4,)
        """
        ...

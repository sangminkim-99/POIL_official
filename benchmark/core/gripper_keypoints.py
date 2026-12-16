"""Paper-faithful "robot tracks" keypoint layout for Point Policy.

The official Point Policy implementation
(``control_baselines/Point-Policy/point_policy/robot_utils/franka/gripper_points.py``)
defines 9 fixed points in the gripper's local frame that get transformed by
the gripper's world pose each frame. They are: the (Tshift-ed) gripper origin
plus 8 ``extrapoints`` arranged on a flat 2-D pattern in the y-z plane
(``x = 0`` everywhere) at three z-rows:

    z = +0.16 : two finger-tip points at y = +-0.04   ("gripper points")
    z = +0.08 : three points at y = {0, +0.05, -0.05} ("first horizontal line")
    z = +0.04 : three points at y = {0, +0.05, -0.05} ("second horizontal line")

In the paper the two top points (y = +-0.04 at z = 0.16) encode the
gripper open/close state by shrinking their y-spread to +-0.015 when the
gripper is open. In sim we have no separate finger open/close (the
mocap_weld holds the controlled body throughout), so we pin them at the
closed-state offsets.

Tshift in the paper translates the EEF frame down by 12.7 cm from the
Franka arm tip to the center of the gripper fingers. In our sim the
controlled body *is* the gripper-equivalent (held object: mug / cube /
book / keystone), so we leave Tshift = identity and apply the 9-point
pattern directly in the controlled body's frame.

All 4 benchmark tasks import ``GRIPPER_LOCAL_KEYPOINTS`` (dict name -> 3D
offset) and ``GRIPPER_KEYPOINT_NAMES`` (ordered list), so the robot
channel is bit-identical in name and offset across tasks.
"""

from typing import Dict, List
import numpy as np


# Paper offsets, expressed as (x, y, z) in the gripper's local frame.
# Names mirror the paper's comments: "first point" + "gripper points" +
# "First horizontal line" + "Second horizontal line".
GRIPPER_LOCAL_KEYPOINTS: Dict[str, np.ndarray] = {
    "robot_gripper_origin":   np.array([0.0,  0.00, 0.00]),
    "robot_finger_tip_R":     np.array([0.0,  0.04, 0.16]),
    "robot_finger_tip_L":     np.array([0.0, -0.04, 0.16]),
    "robot_row1_center":      np.array([0.0,  0.00, 0.08]),
    "robot_row1_R":           np.array([0.0,  0.05, 0.08]),
    "robot_row1_L":           np.array([0.0, -0.05, 0.08]),
    "robot_row2_center":      np.array([0.0,  0.00, 0.04]),
    "robot_row2_R":           np.array([0.0,  0.05, 0.04]),
    "robot_row2_L":           np.array([0.0, -0.05, 0.04]),
}

GRIPPER_KEYPOINT_NAMES: List[str] = list(GRIPPER_LOCAL_KEYPOINTS.keys())
N_GRIPPER_KEYPOINTS: int = len(GRIPPER_LOCAL_KEYPOINTS)


def compute_world_gripper_keypoints(pos: np.ndarray, R: np.ndarray) -> Dict[str, np.ndarray]:
    """Transform the 9 local gripper points into world coordinates.

    ``pos`` is the gripper body's world position (3,);
    ``R`` is its world rotation matrix (3, 3).
    """
    return {name: pos + R @ offset for name, offset in GRIPPER_LOCAL_KEYPOINTS.items()}

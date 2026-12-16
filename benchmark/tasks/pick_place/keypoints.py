"""Pick-place keypoints (FPS-sampled on the cube surface).

The pick_place asset is a 6 cm cube. We FPS-sample 10 points on the
cube's surface and use them as the canonical keypoint set:

* ``KEYPOINT_NAMES`` — cube surface points (BCSDM tracking + success).
* ``ROBOT_KEYPOINT_NAMES`` — same points re-exposed under ``robot_*``
  (Point Policy ``robot_points`` channel).
* ``OBJECT_KEYPOINT_NAMES`` — fixed world-frame landmarks on the plate
  (Point Policy ``object_points`` channel — the static target the
  policy must align the cube against).
"""

from typing import Dict
import numpy as np

from benchmark.core.mujoco_utils import get_world_keypoints
from benchmark.core.mujoco_utils import get_free_joint_pose
from benchmark.tasks.pick_place.geometry import (
    PLATE_CENTER_XY,
    PLATE_TOP_Z,
)


__all__ = [
    "OBJECT_BODY_NAME",
    "KEYPOINT_NAMES",
    "ROBOT_KEYPOINT_NAMES",
    "OBJECT_KEYPOINT_NAMES",
    "CUBE_KEYPOINTS",
    "ROBOT_LOCAL_KEYPOINTS",
    "PLATE_OBJECT_WORLD_KEYPOINTS",
    "pose_fn",
    "keypoint_fn",
    "robot_keypoint_fn",
    "object_keypoint_fn",
]


OBJECT_BODY_NAME = "mug"   # body name in small_mug.xml — kept "mug" for plumbing


# ---- Cube surface keypoints (FPS-sampled at import time) --------------- #
# Cube geometry: half-edge 0.030 m, centered at body origin (matches
# assets/small_mug.xml). Body-local frame.
_CUBE_HALF_EDGE = 0.030


def _sample_cube_surface(half_edge: float, n_points: int, rng) -> np.ndarray:
    """Uniform surface sampling on a cube. Each of the 6 faces gets
    ~n_points/6 random uniform samples."""
    n_per_face = n_points // 6
    leftover = n_points - n_per_face * 6
    pts = []
    for axis in range(3):
        for sign in (-1.0, +1.0):
            n = n_per_face + (1 if leftover > 0 else 0)
            leftover -= 1
            if n == 0:
                continue
            uv = rng.uniform(-half_edge, half_edge, size=(n, 2))
            face = np.zeros((n, 3))
            other = [0, 1, 2]
            other.remove(axis)
            face[:, other[0]] = uv[:, 0]
            face[:, other[1]] = uv[:, 1]
            face[:, axis] = sign * half_edge
            pts.append(face)
    return np.concatenate(pts, axis=0)


def _farthest_point_sample(points, n, seed):
    """Greedy FPS: random seed point, then iteratively pick the point
    maximizing min-distance to the already-selected set."""
    rng = np.random.default_rng(seed)
    idx0 = int(rng.integers(len(points)))
    selected = [idx0]
    distances = np.linalg.norm(points - points[idx0], axis=1)
    for _ in range(n - 1):
        nxt = int(np.argmax(distances))
        selected.append(nxt)
        new_d = np.linalg.norm(points - points[nxt], axis=1)
        distances = np.minimum(distances, new_d)
    return points[selected]


def _compute_cube_keypoints(n_keypoints=10, dense=2400, seed=42):
    rng = np.random.default_rng(seed)
    dense_pts = _sample_cube_surface(_CUBE_HALF_EDGE, dense, rng)
    return _farthest_point_sample(dense_pts, n_keypoints, seed=seed)


_CUBE_FPS = _compute_cube_keypoints()
CUBE_KEYPOINTS: Dict[str, np.ndarray] = {
    "cube_kp%02d" % i: _CUBE_FPS[i].copy() for i in range(len(_CUBE_FPS))
}
KEYPOINT_NAMES = list(CUBE_KEYPOINTS.keys())


# ---- Robot-side keypoints (Point Policy ``robot_points``) -------------- #
# Paper-faithful 9-point gripper-frame layout (see benchmark/core/gripper_keypoints.py).
# Same definition + names across all 4 benchmark tasks.
from benchmark.core.gripper_keypoints import (
    GRIPPER_LOCAL_KEYPOINTS as ROBOT_LOCAL_KEYPOINTS,
    GRIPPER_KEYPOINT_NAMES as ROBOT_KEYPOINT_NAMES,
)


# ---- Object-side keypoints (Point Policy ``object_points``) ------------ #
# Per the Point Policy paper, ``object_points`` are points on the
# manipulated object itself. We expose 3 dynamic cube-surface points
# (subsampled from the FPS set), plus the 5 static plate landmarks as
# goal-frame anchors.
OBJECT_DYNAMIC_LOCAL_KEYPOINTS: Dict[str, np.ndarray] = {
    "object_cube_kp00": CUBE_KEYPOINTS["cube_kp00"].copy(),
    "object_cube_kp01": CUBE_KEYPOINTS["cube_kp01"].copy(),
    "object_cube_kp02": CUBE_KEYPOINTS["cube_kp02"].copy(),
}
_PLATE_R = 0.06
PLATE_OBJECT_WORLD_KEYPOINTS: Dict[str, np.ndarray] = {
    "object_plate_center": np.array([PLATE_CENTER_XY[0], PLATE_CENTER_XY[1], PLATE_TOP_Z]),
    "object_plate_north":  np.array([PLATE_CENTER_XY[0], PLATE_CENTER_XY[1] + _PLATE_R, PLATE_TOP_Z]),
    "object_plate_south":  np.array([PLATE_CENTER_XY[0], PLATE_CENTER_XY[1] - _PLATE_R, PLATE_TOP_Z]),
    "object_plate_east":   np.array([PLATE_CENTER_XY[0] + _PLATE_R, PLATE_CENTER_XY[1], PLATE_TOP_Z]),
    "object_plate_west":   np.array([PLATE_CENTER_XY[0] - _PLATE_R, PLATE_CENTER_XY[1], PLATE_TOP_Z]),
}
OBJECT_KEYPOINT_NAMES = (
    list(OBJECT_DYNAMIC_LOCAL_KEYPOINTS.keys())
    + list(PLATE_OBJECT_WORLD_KEYPOINTS.keys())
)


def pose_fn(model, data):
    return get_free_joint_pose(data, model, OBJECT_BODY_NAME)


def keypoint_fn(model, data):
    pos, quat = get_free_joint_pose(data, model, OBJECT_BODY_NAME)
    return get_world_keypoints(pos, quat, CUBE_KEYPOINTS)


def robot_keypoint_fn(model, data):
    pos, quat = get_free_joint_pose(data, model, OBJECT_BODY_NAME)
    return get_world_keypoints(pos, quat, ROBOT_LOCAL_KEYPOINTS)


def object_keypoint_fn(model, data):
    pos, quat = get_free_joint_pose(data, model, OBJECT_BODY_NAME)
    dyn = get_world_keypoints(pos, quat, OBJECT_DYNAMIC_LOCAL_KEYPOINTS)
    return {**dyn, **{name: pt.copy() for name, pt in PLATE_OBJECT_WORLD_KEYPOINTS.items()}}

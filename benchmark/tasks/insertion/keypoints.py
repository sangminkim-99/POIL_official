"""Insertion task: keypoint definitions for the BCSDM/PointPolicy interface.

Handle keypoints are 10 FPS-sampled surface points across the three handle
capsules in ``assets/small_mug.xml``. The previous 3 centerline points
(top/bottom/grip) all sat in the y=0 plane of the mug-local frame, so the
rigid least-squares fit BCSDM does was poorly conditioned in pitch — surface
samples spread across the cylinder bodies + hemispherical caps give a 3D
non-coplanar set, mirroring the shelf-relocation task.

* ``keypoint_fn``        — handle FPS surface points (BCSDM + success).
* ``robot_keypoint_fn``  — same points re-exposed under ``robot_*`` names so
                           Point Policy treats them as the controlled body's
                           channel.
* ``object_keypoint_fn`` — three fixed world-frame points along the rod axis
                           (Point Policy's object input).
"""

from typing import Dict
import numpy as np

from benchmark.core.mujoco_utils import get_world_keypoints
from benchmark.core.mujoco_utils import get_free_joint_pose


__all__ = [
    "OBJECT_BODY_NAME",
    "KEYPOINT_NAMES",
    "ROBOT_KEYPOINT_NAMES",
    "OBJECT_KEYPOINT_NAMES",
    "SMALL_MUG_KEYPOINTS",
    "ROD_OBJECT_WORLD_KEYPOINTS",
    "pose_fn",
    "keypoint_fn",
    "robot_keypoint_fn",
    "object_keypoint_fn",
]


# ---------------------------------------------------------------------------
# Handle surface keypoints — FPS-sampled at import time.
# Capsule geometry mirrors ``assets/small_mug.xml`` (the smaller-handle mug):
#   handle_top:    pos=(0.054, 0,  0.015), axis=X (after the 90°-Y quat),
#                  r=0.0036, half_len=0.012
#   handle_bottom: pos=(0.054, 0, -0.015), axis=X, r=0.0036, half_len=0.012
#   handle_grip:   pos=(0.066, 0,  0.000), axis=Z (no rotation),
#                  r=0.0036, half_len=0.018
# Keep these in sync with the XML.
# ---------------------------------------------------------------------------
_HANDLE_CAPSULES = [
    # (center, axis, radius, half_length)
    (np.array([0.054, 0.0,  0.015]), np.array([1.0, 0.0, 0.0]), 0.0036, 0.012),
    (np.array([0.054, 0.0, -0.015]), np.array([1.0, 0.0, 0.0]), 0.0036, 0.012),
    (np.array([0.066, 0.0,  0.000]), np.array([0.0, 0.0, 1.0]), 0.0036, 0.018),
]


def _sample_capsule_surface(center, axis, radius, half_length, n_points, rng):
    """Sample ``n_points`` uniformly on a capsule's surface (cylinder body
    + 2 hemispherical caps), allocated by relative surface area."""
    cyl_area = 2 * np.pi * radius * (2 * half_length)
    sph_area = 4 * np.pi * radius * radius
    total = cyl_area + sph_area
    n_cyl = int(round(n_points * cyl_area / total))
    n_sph = n_points - n_cyl

    axis = axis / np.linalg.norm(axis)
    tmp = np.array([1.0, 0.0, 0.0]) if abs(axis[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(axis, tmp); e1 /= np.linalg.norm(e1)
    e2 = np.cross(axis, e1)

    theta_c = rng.uniform(0, 2 * np.pi, n_cyl)
    z_c = rng.uniform(-half_length, half_length, n_cyl)
    cyl_pts = (center
               + np.outer(z_c, axis)
               + radius * np.outer(np.cos(theta_c), e1)
               + radius * np.outer(np.sin(theta_c), e2))

    u = rng.normal(size=(n_sph, 3))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    ax_comp = u @ axis
    tip_offsets = np.where(ax_comp[:, None] >= 0, half_length, -half_length) * axis
    sph_pts = center + tip_offsets + radius * u

    return np.concatenate([cyl_pts, sph_pts], axis=0)


def _farthest_point_sample(points, n, seed):
    """Greedy FPS: random seed point, then iteratively pick the point
    maximising min-distance to the already-selected set."""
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


def _compute_handle_keypoints(n_keypoints=10, dense_per_capsule=600, seed=42):
    rng = np.random.default_rng(seed)
    parts = [_sample_capsule_surface(c, a, r, hl, dense_per_capsule, rng)
             for (c, a, r, hl) in _HANDLE_CAPSULES]
    return _farthest_point_sample(np.concatenate(parts, axis=0), n_keypoints, seed=seed)


_HANDLE_FPS = _compute_handle_keypoints()
SMALL_MUG_KEYPOINTS: Dict[str, np.ndarray] = {
    "handle_kp%02d" % i: _HANDLE_FPS[i].copy() for i in range(len(_HANDLE_FPS))
}
KEYPOINT_NAMES = list(SMALL_MUG_KEYPOINTS.keys())


# Body the PD wrench drives.
OBJECT_BODY_NAME = "mug"


# ---- Robot-side keypoints (Point Policy "robot_points") ----------------- #
# Paper-faithful 9-point gripper-frame layout (see benchmark/core/gripper_keypoints.py).
# Same definition + names across all 4 benchmark tasks.
from benchmark.core.gripper_keypoints import (
    GRIPPER_LOCAL_KEYPOINTS as ROBOT_LOCAL_KEYPOINTS,
    GRIPPER_KEYPOINT_NAMES as ROBOT_KEYPOINT_NAMES,
)


# ---- Object-side keypoints (Point Policy "object_points") --------------- #
# Per the Point Policy paper, ``object_points`` are points on the manipulated
# object itself. We expose 3 dynamic handle points (subsampled from the FPS
# set) so the policy can track the mug's instantaneous pose, plus the 3
# static rod-axis world points as goal-frame landmarks.
OBJECT_DYNAMIC_LOCAL_KEYPOINTS: Dict[str, np.ndarray] = {
    "object_handle_kp00": SMALL_MUG_KEYPOINTS["handle_kp00"].copy(),
    "object_handle_kp01": SMALL_MUG_KEYPOINTS["handle_kp01"].copy(),
    "object_handle_kp02": SMALL_MUG_KEYPOINTS["handle_kp02"].copy(),
}
ROD_OBJECT_WORLD_KEYPOINTS: Dict[str, np.ndarray] = {
    "object_rod_tip":  np.array([0.000, 0.300, 0.200]),
    "object_rod_mid":  np.array([0.005, 0.400, 0.200]),  # small X offset for non-coplanarity
    "object_rod_base": np.array([0.000, 0.500, 0.200]),
}
OBJECT_KEYPOINT_NAMES = (
    list(OBJECT_DYNAMIC_LOCAL_KEYPOINTS.keys())
    + list(ROD_OBJECT_WORLD_KEYPOINTS.keys())
)


def pose_fn(model, data):
    return get_free_joint_pose(data, model, OBJECT_BODY_NAME)


def keypoint_fn(model, data):
    pos, quat = get_free_joint_pose(data, model, OBJECT_BODY_NAME)
    return get_world_keypoints(pos, quat, SMALL_MUG_KEYPOINTS)


def robot_keypoint_fn(model, data):
    pos, quat = get_free_joint_pose(data, model, OBJECT_BODY_NAME)
    return get_world_keypoints(pos, quat, ROBOT_LOCAL_KEYPOINTS)


def object_keypoint_fn(model, data):
    pos, quat = get_free_joint_pose(data, model, OBJECT_BODY_NAME)
    dyn = get_world_keypoints(pos, quat, OBJECT_DYNAMIC_LOCAL_KEYPOINTS)
    return {**dyn, **{name: pt.copy() for name, pt in ROD_OBJECT_WORLD_KEYPOINTS.items()}}

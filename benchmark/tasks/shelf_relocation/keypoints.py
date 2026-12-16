"""Shelf-relocation task: keypoint definitions for BCSDM/PointPolicy.

* ``keypoint_fn``        — book surface points (BCSDM tracking + success).
* ``robot_keypoint_fn``  — same points re-exposed under ``robot_*`` names
                           so Point Policy treats them as the controlled
                           body's channel.
* ``object_keypoint_fn`` — fixed world-frame points on the shelf:
                           front edge of the top board (the wall the
                           policy must route around), the front-mid of
                           the lower shelf (the start surface), and the
                           front-center of the slot (the goal anchor).

Book keypoints are FPS-sampled surface points across the book's body
box (``book_body`` in ``assets/book.xml``). Sampling on the full 6-face
box gives a well-posed rigid Procrustes solve in all 3 axes.
"""

from typing import Dict
import numpy as np

from benchmark.core.mujoco_utils import get_world_keypoints
from benchmark.core.mujoco_utils import get_free_joint_pose
from benchmark.tasks.shelf_relocation.geometry import (
    SHELF_LEFT_X,
    SHELF_RIGHT_X,
    SHELF_FRONT_Y,
    TOP_BOARD_TOP_Z,
    LOWER_SHELF_TOP_Z,
    SLOT_CENTER_XY,
    SLOT_CENTER_Z,
    BOOK_HALF_THICKNESS,
    BOOK_HALF_WIDTH,
    BOOK_HALF_HEIGHT,
)


__all__ = [
    "OBJECT_BODY_NAME",
    "KEYPOINT_NAMES",
    "ROBOT_KEYPOINT_NAMES",
    "OBJECT_KEYPOINT_NAMES",
    "BOOK_KEYPOINTS",
    "SHELF_OBJECT_WORLD_KEYPOINTS",
    "pose_fn",
    "keypoint_fn",
    "robot_keypoint_fn",
    "object_keypoint_fn",
]


# ---------------------------------------------------------------------------
# Book surface keypoints — FPS-sampled at import time on the book box.
# Geometry mirrors ``assets/book.xml`` (book_body half-extents).
# ---------------------------------------------------------------------------
def _sample_box_surface(half_x, half_y, half_z, n_points, rng):
    """Uniform-area sample on a box's 6-face surface."""
    face_areas = np.array([
        4 * half_y * half_z,  # +X face
        4 * half_y * half_z,  # -X face
        4 * half_x * half_z,  # +Y face
        4 * half_x * half_z,  # -Y face
        4 * half_x * half_y,  # +Z face
        4 * half_x * half_y,  # -Z face
    ])
    counts = np.floor(n_points * face_areas / face_areas.sum()).astype(int)
    # Distribute the remainder so the totals match exactly.
    rem = n_points - int(counts.sum())
    for i in range(rem):
        counts[i % 6] += 1

    pts = []
    for face, n in enumerate(counts):
        if n == 0:
            continue
        u = rng.uniform(-1, 1, (n, 2))
        if face == 0:    # +X
            pts.append(np.column_stack([np.full(n,  half_x), u[:, 0] * half_y, u[:, 1] * half_z]))
        elif face == 1:  # -X
            pts.append(np.column_stack([np.full(n, -half_x), u[:, 0] * half_y, u[:, 1] * half_z]))
        elif face == 2:  # +Y
            pts.append(np.column_stack([u[:, 0] * half_x, np.full(n,  half_y), u[:, 1] * half_z]))
        elif face == 3:  # -Y
            pts.append(np.column_stack([u[:, 0] * half_x, np.full(n, -half_y), u[:, 1] * half_z]))
        elif face == 4:  # +Z
            pts.append(np.column_stack([u[:, 0] * half_x, u[:, 1] * half_y, np.full(n,  half_z)]))
        else:            # -Z
            pts.append(np.column_stack([u[:, 0] * half_x, u[:, 1] * half_y, np.full(n, -half_z)]))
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


def _compute_book_keypoints(n_keypoints=10, dense=3000, seed=42):
    rng = np.random.default_rng(seed)
    dense_pts = _sample_box_surface(
        BOOK_HALF_THICKNESS, BOOK_HALF_WIDTH, BOOK_HALF_HEIGHT,
        n_points=dense, rng=rng,
    )
    return _farthest_point_sample(dense_pts, n_keypoints, seed=seed)


_BOOK_FPS = _compute_book_keypoints()
BOOK_KEYPOINTS: Dict[str, np.ndarray] = {
    "book_kp%02d" % i: _BOOK_FPS[i].copy() for i in range(len(_BOOK_FPS))
}
KEYPOINT_NAMES = list(BOOK_KEYPOINTS.keys())

OBJECT_BODY_NAME = "mug"


# ---- Robot-side keypoints (Point Policy ``robot_points``) -------------- #
# Paper-faithful 9-point gripper-frame layout (see benchmark/core/gripper_keypoints.py).
# Same definition + names across all 4 benchmark tasks.
from benchmark.core.gripper_keypoints import (
    GRIPPER_LOCAL_KEYPOINTS as ROBOT_LOCAL_KEYPOINTS,
    GRIPPER_KEYPOINT_NAMES as ROBOT_KEYPOINT_NAMES,
)


# ---- Object-side keypoints (Point Policy ``object_points``) ------------ #
# Per the Point Policy paper, ``object_points`` are points on the
# manipulated object itself. We expose 3 dynamic book-surface points
# (subsampled from the FPS set), plus the 4 static shelf landmarks
# (top-board front edges as obstacles, lower-shelf front-mid as start
# surface, slot front-mid as goal anchor).
OBJECT_DYNAMIC_LOCAL_KEYPOINTS: Dict[str, np.ndarray] = {
    "object_book_kp00": BOOK_KEYPOINTS["book_kp00"].copy(),
    "object_book_kp01": BOOK_KEYPOINTS["book_kp01"].copy(),
    "object_book_kp02": BOOK_KEYPOINTS["book_kp02"].copy(),
}
SHELF_OBJECT_WORLD_KEYPOINTS: Dict[str, np.ndarray] = {
    "object_top_front_left":  np.array([SHELF_LEFT_X,  SHELF_FRONT_Y, TOP_BOARD_TOP_Z]),
    "object_top_front_right": np.array([SHELF_RIGHT_X, SHELF_FRONT_Y, TOP_BOARD_TOP_Z]),
    "object_lower_front_mid": np.array([0.0,           SHELF_FRONT_Y, LOWER_SHELF_TOP_Z]),
    "object_slot_front_mid":  np.array([SLOT_CENTER_XY[0],
                                        SLOT_CENTER_XY[1] - BOOK_HALF_WIDTH,
                                        SLOT_CENTER_Z]),
}
OBJECT_KEYPOINT_NAMES = (
    list(OBJECT_DYNAMIC_LOCAL_KEYPOINTS.keys())
    + list(SHELF_OBJECT_WORLD_KEYPOINTS.keys())
)


def pose_fn(model, data):
    return get_free_joint_pose(data, model, OBJECT_BODY_NAME)


def keypoint_fn(model, data):
    pos, quat = get_free_joint_pose(data, model, OBJECT_BODY_NAME)
    return get_world_keypoints(pos, quat, BOOK_KEYPOINTS)


def robot_keypoint_fn(model, data):
    pos, quat = get_free_joint_pose(data, model, OBJECT_BODY_NAME)
    return get_world_keypoints(pos, quat, ROBOT_LOCAL_KEYPOINTS)


def object_keypoint_fn(model, data):
    pos, quat = get_free_joint_pose(data, model, OBJECT_BODY_NAME)
    dyn = get_world_keypoints(pos, quat, OBJECT_DYNAMIC_LOCAL_KEYPOINTS)
    return {**dyn, **{name: pt.copy() for name, pt in SHELF_OBJECT_WORLD_KEYPOINTS.items()}}

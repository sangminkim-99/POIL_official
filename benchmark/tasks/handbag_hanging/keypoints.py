"""Handbag-hanging task: keypoint definitions for BCSDM/PointPolicy.

Three keypoint sets, mirroring ``wire_hanging``:

* ``KEYPOINT_NAMES`` (BCSDM input + success) -- 8 FPS surface keypoints
  distributed along the leather-handle arch (each lives in one strap body's
  local frame so handle deformation propagates) plus 4 bag-corner keypoints
  rigid in the bag's frame.

* ``ROBOT_KEYPOINT_NAMES`` -- 4 gripper-frame kps rigidly attached to the
  grasped ``keystone`` apex (origin + 2 cm xyz axes). Point Policy's robot
  channel.

* ``OBJECT_KEYPOINT_NAMES`` -- the 12 handle+bag kps reused plus 3 fixed
  world-frame kps along the hook bar, giving Point Policy's object channel
  both the manipulated object (handle+bag) and the static target (hook).

The handle bodies vary slightly in length and the apex is a small sphere
(keystone), so FPS sampling uses per-body capsule specs from
``strap_geometry`` rather than a single segment length.
"""

from typing import Dict, List, Tuple
import mujoco
import numpy as np

from benchmark.core.mujoco_utils import get_free_joint_pose
from benchmark.core.mujoco_utils import get_world_keypoints
from benchmark.tasks.handbag_hanging import strap_geometry as sg
from benchmark.tasks.handbag_hanging.geometry import (
    BAG_BODY_NAME,
    BAG_HALF_X, BAG_HALF_Y, BAG_HALF_Z,
    CONTROL_BODY_NAME,
    HANDLE_BODY_NAMES,
    ROD_TIP_Y, ROD_BASE_Y, ROD_MID_Y, ROD_HEIGHT,
)


__all__ = [
    "OBJECT_BODY_NAME",
    "KEYPOINT_NAMES",
    "ROBOT_KEYPOINT_NAMES",
    "OBJECT_KEYPOINT_NAMES",
    "HANDLE_FPS_KEYPOINTS",
    "BAG_LOCAL_KEYPOINTS",
    "GRIPPER_LOCAL_KEYPOINTS",
    "ROD_OBJECT_WORLD_KEYPOINTS",
    "pose_fn",
    "keypoint_fn",
    "robot_keypoint_fn",
    "object_keypoint_fn",
]


OBJECT_BODY_NAME = CONTROL_BODY_NAME             # body the run loop drives


# ---------------------------------------------------------------------------
# Gripper-frame "robot" keypoints: paper-faithful 9-point layout, identical
# across all 4 benchmark tasks (see benchmark/core/gripper_keypoints.py).
# Attached to the grasped keystone's local frame; the mocap weld couples the
# keystone to the policy's mocap target, so these track the gripper pose.
# ---------------------------------------------------------------------------
from benchmark.core.gripper_keypoints import (
    GRIPPER_LOCAL_KEYPOINTS,
    GRIPPER_KEYPOINT_NAMES as ROBOT_KEYPOINT_NAMES,
)


# ---------------------------------------------------------------------------
# Bag-frame keypoints: 4 corners on top of the bag (rigid in bag frame).
# ---------------------------------------------------------------------------
BAG_LOCAL_KEYPOINTS: Dict[str, np.ndarray] = {
    "bag_top_FR": np.array([+BAG_HALF_X, +BAG_HALF_Y, +BAG_HALF_Z]),
    "bag_top_FL": np.array([-BAG_HALF_X, +BAG_HALF_Y, +BAG_HALF_Z]),
    "bag_top_BR": np.array([+BAG_HALF_X, -BAG_HALF_Y, +BAG_HALF_Z]),
    "bag_top_BL": np.array([-BAG_HALF_X, -BAG_HALF_Y, +BAG_HALF_Z]),
}
BAG_KEYPOINT_NAMES: List[str] = list(BAG_LOCAL_KEYPOINTS.keys())


# ---------------------------------------------------------------------------
# Handle FPS surface keypoints. Dense-sample each strap body's capsule (or the
# keystone sphere) in its own local frame, lay them out in a straightened
# rest-pose strip so FPS distributes them along the handle, and return the
# selected points as ``(body_idx_in_HANDLE_BODY_NAMES, body_local_offset)``.
#
# HANDLE_BODY_NAMES order is left-tip -> keystone(apex) -> right-tip.
# ---------------------------------------------------------------------------
def _sample_capsule_surface(center, axis, radius, half_length, n_points, rng):
    """Uniformly sample ``n_points`` on a capsule's surface (cylinder body +
    2 hemispherical caps). ``half_length == 0`` degenerates to a sphere."""
    cyl_area = 2 * np.pi * radius * (2 * half_length)
    sph_area = 4 * np.pi * radius * radius
    total = cyl_area + sph_area
    n_cyl = int(round(n_points * cyl_area / total)) if total > 0 else 0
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


def _fps_indices(points, n, seed):
    rng = np.random.default_rng(seed)
    idx0 = int(rng.integers(len(points)))
    selected = [idx0]
    distances = np.linalg.norm(points - points[idx0], axis=1)
    for _ in range(n - 1):
        nxt = int(np.argmax(distances))
        selected.append(nxt)
        new_d = np.linalg.norm(points - points[nxt], axis=1)
        distances = np.minimum(distances, new_d)
    return selected


def _compute_handle_fps_keypoints(
    n_keypoints: int = 8, dense_per_body: int = 200, seed: int = 42
) -> List[Tuple[int, np.ndarray]]:
    """Per-body capsule surface dense-sampling + FPS, returning
    ``(body_idx, local_offset)`` tuples sorted in chain order (left tip ->
    right tip)."""
    rng = np.random.default_rng(seed)
    capsule_specs = sg.handle_body_capsule_specs()

    rest_pts = []
    body_idx_per_pt = []
    local_offset_per_pt = []
    chain_x = 0.0
    for i, (center_local, axis_local, radius, half_len) in enumerate(capsule_specs):
        local_pts = _sample_capsule_surface(
            center_local, axis_local, radius, half_len, dense_per_body, rng,
        )
        # FPS-layout only: shift each body's points along world +X into a
        # continuous strip. Sphere bodies (half_len 0) advance by a diameter.
        seg_full_len = 2 * half_len if half_len > 0 else 2 * radius
        layout_pts = local_pts + np.array([chain_x - center_local[0], 0.0, 0.0])
        chain_x += seg_full_len

        rest_pts.append(layout_pts)
        body_idx_per_pt.append(np.full(len(local_pts), i, dtype=np.int64))
        local_offset_per_pt.append(local_pts)

    rest_pts = np.concatenate(rest_pts, axis=0)
    body_idx_per_pt = np.concatenate(body_idx_per_pt)
    local_offset_per_pt = np.concatenate(local_offset_per_pt)

    selected = _fps_indices(rest_pts, n_keypoints, seed)
    sort_key = [
        (int(body_idx_per_pt[k]), float(local_offset_per_pt[k][0]), k)
        for k in selected
    ]
    sort_key.sort()
    return [
        (body_i, local_offset_per_pt[k].copy())
        for body_i, _, k in sort_key
    ]


HANDLE_FPS_KEYPOINTS: List[Tuple[int, np.ndarray]] = _compute_handle_fps_keypoints()
HANDLE_KEYPOINT_NAMES: List[str] = [
    "handle_kp_%02d" % i for i in range(len(HANDLE_FPS_KEYPOINTS))
]

# Combined: handle FPS kps (body-attached) + bag corners (rigid to bag).
KEYPOINT_NAMES: List[str] = HANDLE_KEYPOINT_NAMES + BAG_KEYPOINT_NAMES


# ---------------------------------------------------------------------------
# Static hook-bar keypoints (Point Policy object channel + plot overlays).
# ---------------------------------------------------------------------------
ROD_OBJECT_WORLD_KEYPOINTS: Dict[str, np.ndarray] = {
    "rod_tip":  np.array([0.000, ROD_TIP_Y,  ROD_HEIGHT]),
    "rod_mid":  np.array([0.000, ROD_MID_Y,  ROD_HEIGHT]),
    "rod_base": np.array([0.000, ROD_BASE_Y, ROD_HEIGHT]),
}

# Point Policy's object channel: handle FPS kps + static hook landmarks.
# Bag corner kps are deliberately *not* included here -- they're still kept in
# KEYPOINT_NAMES (BCSDM + success use them) but Point Policy doesn't see them,
# matching the paper convention of a small object-track set focused on the
# manipulated structure.
OBJECT_KEYPOINT_NAMES: List[str] = (
    HANDLE_KEYPOINT_NAMES + list(ROD_OBJECT_WORLD_KEYPOINTS.keys())
)


# ---------------------------------------------------------------------------
# Per-model body-id cache.
# ---------------------------------------------------------------------------
_BODY_ID_CACHE: Dict[int, np.ndarray] = {}


def _resolve_handle_body_ids(model):
    key = id(model)
    cached = _BODY_ID_CACHE.get(key)
    if cached is not None:
        return cached
    ids = np.array([
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        for name in HANDLE_BODY_NAMES
    ], dtype=np.int32)
    if (ids < 0).any():
        missing = [n for n, i in zip(HANDLE_BODY_NAMES, ids) if i < 0]
        raise ValueError("Missing handle bodies in model: %s" % missing)
    _BODY_ID_CACHE[key] = ids
    return ids


def _world_handle_kps(model, data, names):
    body_ids = _resolve_handle_body_ids(model)
    out = {}
    for name, (body_i, offset) in zip(names, HANDLE_FPS_KEYPOINTS):
        bid = int(body_ids[body_i])
        R = data.xmat[bid].reshape(3, 3)
        out[name] = data.xpos[bid] + R @ offset
    return out


def _world_bag_kps(model, data, names):
    # Bag is no longer a free joint (it's a hinge-jointed child of r_b7), so
    # read its world pose directly from xpos/xquat. The bag's body origin is
    # still at the bag center (BAG_LOCAL_KEYPOINTS stays valid).
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, BAG_BODY_NAME)
    bag_pos = data.xpos[bid].copy()
    bag_quat = data.xquat[bid].copy()
    world = get_world_keypoints(bag_pos, bag_quat, BAG_LOCAL_KEYPOINTS)
    return {name: world[name] for name in names}


def pose_fn(model, data):
    """Pose of the grasped keystone (handle apex)."""
    return get_free_joint_pose(data, model, CONTROL_BODY_NAME)


def keypoint_fn(model, data):
    """World positions of the handle FPS kps + bag corner kps. Handle kps
    follow strap deformation via per-body xpos/xmat; bag kps follow the bag's
    rigid free-joint pose."""
    out = _world_handle_kps(model, data, HANDLE_KEYPOINT_NAMES)
    out.update(_world_bag_kps(model, data, BAG_KEYPOINT_NAMES))
    return out


def robot_keypoint_fn(model, data):
    """Gripper-attached keypoints rigidly transformed by the keystone's pose.
    Point Policy's robot channel."""
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, CONTROL_BODY_NAME)
    R = data.xmat[bid].reshape(3, 3)
    pos = data.xpos[bid]
    return {
        name: pos + R @ offset
        for name, offset in GRIPPER_LOCAL_KEYPOINTS.items()
    }


def object_keypoint_fn(model, data):
    """Object channel for Point Policy: handle kps + bag kps + static hook
    kps."""
    out = keypoint_fn(model, data)
    for name, pt in ROD_OBJECT_WORLD_KEYPOINTS.items():
        out[name] = pt.copy()
    return out

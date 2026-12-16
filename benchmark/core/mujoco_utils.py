"""MuJoCo helpers used by the benchmark run loop."""

from typing import Dict
import numpy as np
import mujoco

from poil.bcsdm.rigid_body import quat_to_rotmat


def get_world_keypoints(
    body_pos: np.ndarray,
    body_quat: np.ndarray,
    keypoints: Dict[str, np.ndarray],
) -> Dict[str, np.ndarray]:
    """Transform local-frame keypoints to world frame."""
    R = quat_to_rotmat(body_quat)
    return {name: body_pos + R @ local_pt for name, local_pt in keypoints.items()}


def get_free_joint_addrs(model, body_name: str):
    """Return ``(qpos_adr, dof_adr)`` for the body's first joint."""
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    jnt_id = model.body_jntadr[body_id]
    return int(model.jnt_qposadr[jnt_id]), int(model.jnt_dofadr[jnt_id])


def get_free_joint_pose(data, model, body_name: str):
    """Read ``(pos, quat_wxyz)`` from a free-jointed body's qpos."""
    qpos_adr, _ = get_free_joint_addrs(model, body_name)
    pos = data.qpos[qpos_adr:qpos_adr + 3].copy()
    quat = data.qpos[qpos_adr + 3:qpos_adr + 7].copy()
    return pos, quat


def set_free_joint_pose(data, model, body_name: str,
                        pos: np.ndarray, quat: np.ndarray):
    """Write ``(pos, quat)`` and zero qvel for a free-jointed body."""
    qpos_adr, dof_adr = get_free_joint_addrs(model, body_name)
    data.qpos[qpos_adr:qpos_adr + 3] = pos
    data.qpos[qpos_adr + 3:qpos_adr + 7] = quat
    data.qvel[dof_adr:dof_adr + 6] = 0.0

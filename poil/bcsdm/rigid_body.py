"""
Rigid body velocity recovery from multiple point velocities (Eq. 3 in POIL)
and rigid-body orientation utilities (wxyz quaternion convention).

Given N keypoints with positions p_i and target velocities v_i, recovers the
single rigid-body twist (v_linear, omega) minimizing:
    sum_i || v_linear + omega x (p_i - p_center) - v_i ||^2
with optional Tikhonov damping, per-point weights, and RANSAC outlier rejection.
"""

from typing import Tuple
import numpy as np


def skew_symmetric(v: np.ndarray) -> np.ndarray:
    """3x3 skew-symmetric matrix [v]_x such that [v]_x @ w = v x w."""
    return np.array([
        [0.0, -v[2], v[1]],
        [v[2], 0.0, -v[0]],
        [-v[1], v[0], 0.0],
    ])


def _build_rigid_system(
    positions: np.ndarray,
    velocities: np.ndarray,
    p_center: np.ndarray,
    indices: np.ndarray = None,
    weights: np.ndarray = None,
) -> Tuple[np.ndarray, np.ndarray]:
    if indices is None:
        indices = np.arange(len(positions))
    M = len(indices)
    p_rel = positions[indices] - p_center

    A = np.zeros((3 * M, 6))
    b = velocities[indices].flatten()

    for j in range(M):
        A[3 * j:3 * j + 3, 0:3] = np.eye(3)
        A[3 * j:3 * j + 3, 3:6] = -skew_symmetric(p_rel[j])

    if weights is not None:
        w = weights[indices]
        w_sqrt = np.sqrt(np.maximum(w, 0.0))
        for j in range(M):
            A[3 * j:3 * j + 3] *= w_sqrt[j]
            b[3 * j:3 * j + 3] *= w_sqrt[j]

    return A, b


def _solve_rigid(A: np.ndarray, b: np.ndarray, damping: float = 0.0) -> np.ndarray:
    if damping > 0:
        ATA = A.T @ A + damping ** 2 * np.eye(A.shape[1])
        return np.linalg.solve(ATA, A.T @ b)
    x, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    return x


def _per_point_residuals(
    positions: np.ndarray,
    velocities: np.ndarray,
    p_center: np.ndarray,
    x: np.ndarray,
) -> np.ndarray:
    v_linear, omega = x[:3], x[3:]
    p_rel = positions - p_center
    predicted = v_linear + np.cross(omega, p_rel)
    return np.linalg.norm(velocities - predicted, axis=1)


def recover_rigid_body_velocity(
    positions: np.ndarray,
    velocities: np.ndarray,
    p_center: np.ndarray = None,
    weights: np.ndarray = None,
    damping: float = 0.0,
    use_ransac: bool = False,
    ransac_threshold: float = 0.01,
    ransac_iters: int = 50,
    ransac_min_samples: int = 3,
    return_inliers: bool = False,
):
    """Recover rigid-body twist (v_linear, omega) at p_center from point velocities."""
    N = len(positions)
    if p_center is None:
        p_center = np.mean(positions, axis=0)

    if not use_ransac or N <= ransac_min_samples:
        A, b = _build_rigid_system(positions, velocities, p_center, weights=weights)
        x = _solve_rigid(A, b, damping=damping)
        if return_inliers:
            return x[:3], x[3:], np.ones(N, dtype=bool)
        return x[:3], x[3:]

    best_inliers = None
    best_n_inliers = 0
    all_idx = np.arange(N)

    for _ in range(ransac_iters):
        sample = np.random.choice(N, size=ransac_min_samples, replace=False)
        A_s, b_s = _build_rigid_system(positions, velocities, p_center, sample)
        x_s = _solve_rigid(A_s, b_s)

        residuals = _per_point_residuals(positions, velocities, p_center, x_s)
        inliers = all_idx[residuals < ransac_threshold]

        if len(inliers) > best_n_inliers:
            best_n_inliers = len(inliers)
            best_inliers = inliers

        if best_n_inliers == N:
            break

    if best_inliers is not None and len(best_inliers) >= ransac_min_samples:
        A, b = _build_rigid_system(positions, velocities, p_center, best_inliers)
        inlier_mask = np.zeros(N, dtype=bool)
        inlier_mask[best_inliers] = True
    else:
        A, b = _build_rigid_system(positions, velocities, p_center)
        inlier_mask = np.ones(N, dtype=bool)

    x = _solve_rigid(A, b, damping=damping)
    if return_inliers:
        return x[:3], x[3:], inlier_mask
    return x[:3], x[3:]


def quat_multiply(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Multiply two quaternions in (w, x, y, z) convention."""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ])


def apply_rigid_body_velocity(
    pos: np.ndarray,
    quat: np.ndarray,
    v_linear: np.ndarray,
    omega: np.ndarray,
    dt: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Integrate rigid-body pose (pos, quat_wxyz) by one timestep dt."""
    new_pos = pos + v_linear * dt
    omega_quat = np.array([0.0, omega[0], omega[1], omega[2]])
    dq = 0.5 * quat_multiply(omega_quat, quat)
    new_quat = quat + dq * dt
    new_quat = new_quat / np.linalg.norm(new_quat)
    return new_pos, new_quat


def quat_to_rotmat(quat: np.ndarray) -> np.ndarray:
    """Convert quaternion (w, x, y, z) to 3x3 rotation matrix."""
    w, x, y, z = quat
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z),     2 * (x * z + w * y)],
        [2 * (x * y + w * z),     1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y),     2 * (y * z + w * x),     1 - 2 * (x * x + y * y)],
    ])


def euler_to_quat(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Convert Euler angles (roll, pitch, yaw) to quaternion (w, x, y, z)."""
    cr, sr = np.cos(roll / 2), np.sin(roll / 2)
    cp, sp = np.cos(pitch / 2), np.sin(pitch / 2)
    cy, sy = np.cos(yaw / 2), np.sin(yaw / 2)
    return np.array([
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    ])


def smooth_interp(t: float) -> float:
    """Cubic ease-in-out: 3t^2 - 2t^3."""
    t = np.clip(t, 0.0, 1.0)
    return float(3 * t ** 2 - 2 * t ** 3)


def slerp(q0: np.ndarray, q1: np.ndarray, t: float) -> np.ndarray:
    """Spherical linear interpolation between quaternions (w, x, y, z)."""
    dot = float(np.dot(q0, q1))
    if dot < 0:
        q1 = -q1
        dot = -dot
    dot = np.clip(dot, -1.0, 1.0)
    if dot > 0.9995:
        result = q0 + t * (q1 - q0)
        return result / np.linalg.norm(result)
    theta = np.arccos(dot)
    sin_theta = np.sin(theta)
    w0 = np.sin((1.0 - t) * theta) / sin_theta
    w1 = np.sin(t * theta) / sin_theta
    return w0 * q0 + w1 * q1

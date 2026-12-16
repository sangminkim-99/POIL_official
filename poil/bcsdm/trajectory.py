"""
Demonstration trajectory representation with nearest-point queries.

A demonstration trajectory x_d(tau) for tau in [0, T] is stored as a
sequence of 3D positions. The key operation is finding the nearest point
on the trajectory to an arbitrary query point, with sub-segment interpolation
for smooth vector field computation.
"""

from dataclasses import dataclass
from typing import Callable, List, Optional
import numpy as np


def rigid_procrustes(src: np.ndarray, dst: np.ndarray):
    """Least-squares SE(3) such that ``dst ≈ R @ src + t`` (reflection-safe Kabsch)."""
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    c_src = src.mean(axis=0)
    c_dst = dst.mean(axis=0)
    H = (src - c_src).T @ (dst - c_dst)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    if d == 0.0:
        d = 1.0
    D = np.diag([1.0, 1.0, d])
    R = Vt.T @ D @ U.T
    t = c_dst - R @ c_src
    return R, t


@dataclass
class NearestPointResult:
    """Result of a nearest-point query on the demonstration trajectory."""
    point: np.ndarray       # (D,) nearest point x* on trajectory
    velocity: np.ndarray    # (D,) velocity x_dot* at nearest point
    tau_star: float         # parameter value tau* in [0, T]
    distance: float         # ||x - x*||
    segment_index: int      # which segment [i, i+1] contains the nearest point


class DemoTrajectory:
    """Stores a demonstration trajectory x_d(tau) and provides nearest-point queries."""

    def __init__(self, positions: np.ndarray, times: Optional[np.ndarray] = None):
        self.positions = np.asarray(positions, dtype=np.float64)
        self.dim = self.positions.shape[1]
        n = len(self.positions)

        if times is None:
            self.times = np.linspace(0.0, 1.0, n)
        else:
            self.times = np.asarray(times, dtype=np.float64)

        self._seg_vecs = np.diff(self.positions, axis=0)
        self._seg_sq_lens = np.sum(self._seg_vecs ** 2, axis=1)
        self._seg_times = np.diff(self.times)

        self._velocities = np.zeros_like(self.positions)
        if n >= 2:
            self._velocities[:-1] = (
                (self.positions[1:] - self.positions[:-1])
                / (self.times[1:] - self.times[:-1])[:, None]
            )
        self._velocities[-1] = 0.0

        self._kdtree = None
        if n > 500:
            from scipy.spatial import KDTree
            self._kdtree = KDTree(self.positions)

    @property
    def num_points(self) -> int:
        return len(self.positions)

    @property
    def total_time(self) -> float:
        return self.times[-1] - self.times[0]

    @property
    def terminal_point(self) -> np.ndarray:
        return self.positions[-1].copy()

    def position_at(self, tau: float) -> np.ndarray:
        tau = np.clip(tau, self.times[0], self.times[-1])
        idx = np.searchsorted(self.times, tau, side="right") - 1
        idx = np.clip(idx, 0, len(self.times) - 2)
        t_local = (tau - self.times[idx]) / self._seg_times[idx]
        return self.positions[idx] + t_local * self._seg_vecs[idx]

    def velocity_at(self, tau: float) -> np.ndarray:
        tau = np.clip(tau, self.times[0], self.times[-1])
        if tau >= self.times[-1] - 1e-12:
            return np.zeros(self.dim, dtype=np.float64)
        idx = np.searchsorted(self.times, tau, side="right") - 1
        idx = np.clip(idx, 0, len(self.times) - 2)
        t_local = (tau - self.times[idx]) / self._seg_times[idx]
        return (1.0 - t_local) * self._velocities[idx] + t_local * self._velocities[idx + 1]

    def nearest_point(self, x: np.ndarray) -> NearestPointResult:
        x = np.asarray(x, dtype=np.float64)
        n_segs = len(self._seg_vecs)

        if self._kdtree is not None:
            _, nearest_idx = self._kdtree.query(x)
        else:
            dists_sq = np.sum((self.positions - x) ** 2, axis=1)
            nearest_idx = int(np.argmin(dists_sq))

        seg_start = max(0, nearest_idx - 1)
        seg_end = min(n_segs, nearest_idx + 1)

        best_dist_sq = np.inf
        best_point = None
        best_seg = -1
        best_t = 0.0

        for i in range(seg_start, seg_end):
            diff = x - self.positions[i]
            sq_len = self._seg_sq_lens[i]
            if sq_len < 1e-20:
                t = 0.0
            else:
                t = np.clip(np.dot(diff, self._seg_vecs[i]) / sq_len, 0.0, 1.0)
            proj = self.positions[i] + t * self._seg_vecs[i]
            dist_sq = np.sum((x - proj) ** 2)
            if dist_sq < best_dist_sq:
                best_dist_sq = dist_sq
                best_point = proj
                best_seg = i
                best_t = t

        tau_star = self.times[best_seg] + best_t * self._seg_times[best_seg]
        velocity = self.velocity_at(tau_star)

        return NearestPointResult(
            point=best_point,
            velocity=velocity,
            tau_star=tau_star,
            distance=np.sqrt(best_dist_sq),
            segment_index=best_seg,
        )

    def nearest_point_batch(self, xs: np.ndarray) -> List[NearestPointResult]:
        return [self.nearest_point(x) for x in np.asarray(xs, dtype=np.float64)]

    @classmethod
    def from_function(
        cls,
        fn: Callable[[float], np.ndarray],
        t_start: float = 0.0,
        t_end: float = 1.0,
        num_samples: int = 200,
    ) -> "DemoTrajectory":
        times = np.linspace(t_start, t_end, num_samples)
        positions = np.array([fn(t) for t in times])
        return cls(positions=positions, times=times)


@dataclass
class RigidNearestPointResult:
    """Result of a nearest-point query on a rigid (multi-keypoint) trajectory."""
    points: np.ndarray       # (K, 3) nearest points per keypoint
    velocities: np.ndarray   # (K, 3) velocities per keypoint
    tau_star: float          # shared parameter value tau* in [0, T]
    distance: float          # sqrt of sum of squared per-keypoint distances
    segment_index: int       # which segment [i, i+1] contains the nearest point


class RigidDemoTrajectory:
    """Multi-keypoint demonstration trajectory with shared time parametrization.

    Minimizes sum_k ||query_kps[k] - traj[k](tau)||^2 over tau (Eq. 1 in POIL).
    """

    def __init__(self, positions: np.ndarray, times: Optional[np.ndarray] = None):
        positions = np.asarray(positions, dtype=np.float64)
        assert positions.ndim == 3 and positions.shape[2] == 3, \
            f"Expected (T, K, 3), got {positions.shape}"
        self.num_keypoints = positions.shape[1]
        self._positions_3d = positions

        flat = positions.reshape(len(positions), -1)
        self._traj = DemoTrajectory(flat, times)
        self._flat_positions = self._traj.positions
        self._flat_seg_vecs = self._traj._seg_vecs
        self._flat_seg_sq_lens = self._traj._seg_sq_lens
        self._flat_seg_times = self._traj._seg_times
        self._flat_velocities = self._traj._velocities

    @property
    def num_points(self) -> int:
        return self._traj.num_points

    @property
    def total_time(self) -> float:
        return self._traj.total_time

    @property
    def times(self) -> np.ndarray:
        return self._traj.times

    @property
    def terminal_points(self) -> np.ndarray:
        return self._positions_3d[-1].copy()

    def positions_at(self, tau: float) -> np.ndarray:
        return self._traj.position_at(tau).reshape(self.num_keypoints, 3)

    def velocities_at(self, tau: float) -> np.ndarray:
        return self._traj.velocity_at(tau).reshape(self.num_keypoints, 3)

    def nearest_point(self, query_kps: np.ndarray) -> RigidNearestPointResult:
        query_flat = np.asarray(query_kps, dtype=np.float64).reshape(-1)
        starts = self._flat_positions[:-1]
        segs = self._flat_seg_vecs
        sq = self._flat_seg_sq_lens
        diff = query_flat[None, :] - starts
        denom = np.maximum(sq, 1e-20)
        ts = np.clip(np.einsum("sd,sd->s", diff, segs) / denom, 0.0, 1.0)
        proj = starts + ts[:, None] * segs
        d2 = np.einsum("sd,sd->s", query_flat[None, :] - proj,
                       query_flat[None, :] - proj)
        best_seg = int(np.argmin(d2))
        best_t = float(ts[best_seg])
        point = proj[best_seg]
        tau_star = (self._traj.times[best_seg] +
                    best_t * self._flat_seg_times[best_seg])
        if tau_star >= self._traj.times[-1] - 1e-12:
            velocity = np.zeros_like(point)
        else:
            velocity = ((1.0 - best_t) * self._flat_velocities[best_seg] +
                        best_t * self._flat_velocities[best_seg + 1])
        return RigidNearestPointResult(
            points=point.reshape(self.num_keypoints, 3),
            velocities=velocity.reshape(self.num_keypoints, 3),
            tau_star=tau_star,
            distance=float(np.sqrt(d2[best_seg])),
            segment_index=best_seg,
        )

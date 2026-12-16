"""Task-agnostic kinematic metrics for benchmark evaluation.

Per-task success criteria live next to each task (e.g.
``benchmark.tasks.insertion.success``); this module only computes the
trajectory-level metrics that are well-defined regardless of task.
"""

from typing import Callable
import numpy as np


def compute_metrics(
    recorded_positions: np.ndarray,
    recorded_keypoints: dict,
    goal_keypoints: np.ndarray,
    dt: float,
    success_fn: Callable[[np.ndarray, np.ndarray], bool],
) -> dict:
    """Compute evaluation metrics for a single episode.

    Parameters
    ----------
    recorded_positions : (T, 3)
    recorded_keypoints : dict[name -> (T, 3)]
        Iteration order defines the row order of ``goal_keypoints``.
    goal_keypoints : (K, 3)
    dt : float
    success_fn : callable
        ``success_fn(kps_t, goal_kps) -> bool``. Called per timestep.
    """
    T = len(recorded_positions)

    diffs = np.diff(recorded_positions, axis=0)
    path_length = np.sum(np.linalg.norm(diffs, axis=1))

    straight_dist = np.linalg.norm(recorded_positions[-1] - recorded_positions[0])
    path_ratio = path_length / max(straight_dist, 1e-6)

    if T > 2:
        velocities = diffs / dt
        accelerations = np.diff(velocities, axis=0) / dt
        smoothness = np.mean(np.sum(accelerations**2, axis=1))
    else:
        smoothness = 0.0

    kp_names = list(recorded_keypoints.keys())
    final_kp_dists = []
    for i, name in enumerate(kp_names):
        final_kp = recorded_keypoints[name][-1]
        dist = np.linalg.norm(final_kp - goal_keypoints[i])
        final_kp_dists.append(dist)

    first_success_step = None
    for t in range(T):
        kps_t = np.stack([recorded_keypoints[name][t] for name in kp_names], axis=0)
        if success_fn(kps_t, goal_keypoints):
            first_success_step = t
            break

    return {
        "success": first_success_step is not None,
        "convergence_steps": first_success_step if first_success_step else T,
        "convergence_time": (first_success_step if first_success_step else T) * dt,
        "path_length": path_length,
        "path_ratio": path_ratio,
        "smoothness": smoothness,
        "final_kp_distances": final_kp_dists,
        "final_mean_kp_dist": np.mean(final_kp_dists),
        "total_steps": T,
    }

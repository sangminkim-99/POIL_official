"""Insertion-task success criterion: mean keypoint distance below 1 cm."""

import numpy as np

SUCCESS_KP_THRESHOLD = 0.01


def is_insertion_successful(
    handle_keypoints: np.ndarray,
    goal_keypoints: np.ndarray,
    threshold: float = SUCCESS_KP_THRESHOLD,
) -> bool:
    """Success = average distance between current and demo goal points < 1 cm."""
    dists = np.linalg.norm(handle_keypoints - goal_keypoints, axis=1)
    return bool(float(np.mean(dists)) < threshold)

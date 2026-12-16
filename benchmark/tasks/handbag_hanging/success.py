"""Handbag-hanging success criterion: bag at goal and rod inside handle loop."""

import numpy as np

from benchmark.tasks.handbag_hanging.keypoints import (
    HANDLE_KEYPOINT_NAMES,
    BAG_KEYPOINT_NAMES,
    KEYPOINT_NAMES,
)
from benchmark.tasks.handbag_hanging.geometry import ROD_HEIGHT, ROD_RADIUS

N_HANDLE_KPS = len(HANDLE_KEYPOINT_NAMES)
N_BAG_KPS = len(BAG_KEYPOINT_NAMES)
assert N_HANDLE_KPS + N_BAG_KPS == len(KEYPOINT_NAMES)

BAG_THRESHOLD = 0.06
APEX_MARGIN = 0.0


def is_handbag_hanging_successful(
    keypoints: np.ndarray,
    goal_keypoints: np.ndarray,
    threshold: float = None,
) -> bool:
    """Success = bag corners near goal AND handle apex above rod AND bag below rod."""
    handle_kps = keypoints[:N_HANDLE_KPS]
    bag_kps = keypoints[N_HANDLE_KPS:]
    goal_bag_kps = goal_keypoints[N_HANDLE_KPS:]

    bag_at_goal = float(np.mean(np.linalg.norm(bag_kps - goal_bag_kps, axis=1))) < BAG_THRESHOLD
    apex_above_rod = float(handle_kps[:, 2].max()) > ROD_HEIGHT + ROD_RADIUS + APEX_MARGIN
    bag_below_rod = float(bag_kps[:, 2].mean()) < ROD_HEIGHT - APEX_MARGIN
    return bool(bag_at_goal and apex_above_rod and bag_below_rod)

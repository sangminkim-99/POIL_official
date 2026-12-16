"""Pick-place success criterion: object center within 1 cm of demo goal."""

import numpy as np

from poil.bcsdm.trajectory import rigid_procrustes
from benchmark.tasks.pick_place.geometry import GOAL_XY, GOAL_Z
from benchmark.tasks.pick_place.keypoints import CUBE_KEYPOINTS

SUCCESS_CENTER_THRESHOLD = 0.01

_LOCAL_KP_ARRAY = np.stack(list(CUBE_KEYPOINTS.values()), axis=0)
_GOAL_CENTER = np.array([GOAL_XY[0], GOAL_XY[1], GOAL_Z], dtype=np.float64)


def is_pick_place_successful(
    handle_keypoints: np.ndarray,
    goal_keypoints: np.ndarray,
    threshold: float = SUCCESS_CENTER_THRESHOLD,
) -> bool:
    """Success = Procrustes-recovered object center within 1 cm of demo goal."""
    _R, t = rigid_procrustes(_LOCAL_KP_ARRAY, handle_keypoints)
    return bool(np.linalg.norm(t - _GOAL_CENTER) < threshold)

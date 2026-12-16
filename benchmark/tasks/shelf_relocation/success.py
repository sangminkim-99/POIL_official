"""Shelf-relocation success criterion: object center within 1 cm of demo goal."""

import numpy as np

from poil.bcsdm.trajectory import rigid_procrustes
from benchmark.tasks.shelf_relocation.geometry import GOAL_POS
from benchmark.tasks.shelf_relocation.keypoints import BOOK_KEYPOINTS

SUCCESS_CENTER_THRESHOLD = 0.01

_LOCAL_KP_ARRAY = np.stack(list(BOOK_KEYPOINTS.values()), axis=0)


def is_shelf_relocation_successful(
    handle_keypoints: np.ndarray,
    goal_keypoints: np.ndarray,
    threshold: float = SUCCESS_CENTER_THRESHOLD,
) -> bool:
    """Success = Procrustes-recovered book center within 1 cm of demo goal."""
    _R, t = rigid_procrustes(_LOCAL_KP_ARRAY, handle_keypoints)
    return bool(np.linalg.norm(t - GOAL_POS) < threshold)

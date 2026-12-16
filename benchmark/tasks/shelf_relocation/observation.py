"""Shelf-relocation observation builder (thin wrapper over core)."""

from benchmark.core.observation import build_observation as _core_build
from benchmark.tasks.shelf_relocation.keypoints import (
    KEYPOINT_NAMES,
    pose_fn,
    keypoint_fn,
)


def build_observation(model, data, step, dt):
    return _core_build(
        model, data, step, dt,
        pose_fn=pose_fn,
        keypoint_names=KEYPOINT_NAMES,
        keypoint_fn=keypoint_fn,
    )

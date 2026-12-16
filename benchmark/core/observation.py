"""Build observation dicts from MuJoCo state (task-agnostic).

The observation has two task-supplied callables:

* ``pose_fn(model, data) -> (pos, quat)`` reports the controlled body's pose.
  Most tasks just return the body's free-joint pose; deformable tasks (cloth)
  return one cloth particle's world position with an identity quat.
* ``keypoint_fn(model, data) -> dict[name -> (3,)]`` returns world positions
  of the tracked keypoints. Rigid tasks compute these from the body pose;
  deformable tasks read positions of many flex-vertex bodies directly.
"""

from typing import Callable, Dict, List, Tuple
import numpy as np


PoseFn = Callable[[object, object], Tuple[np.ndarray, np.ndarray]]
KeypointFn = Callable[[object, object], Dict[str, np.ndarray]]


def build_observation(
    model, data, step: int, dt: float,
    *,
    pose_fn: PoseFn,
    keypoint_names: List[str],
    keypoint_fn: KeypointFn,
    robot_keypoint_names: List[str] = None,
    robot_keypoint_fn: KeypointFn = None,
    object_keypoint_names: List[str] = None,
    object_keypoint_fn: KeypointFn = None,
) -> dict:
    """Build observation dict from current MuJoCo state.

    The ``keypoints`` channel is what BCSDM tracks and what
    ``success_fn`` evaluates against the goal — typically the moving
    controlled body's relevant features.

    The optional ``robot_keypoints`` and ``object_keypoints`` channels
    are for Point Policy's ``(robot_kp_history + object_kp_history) ->
    future_robot_kp`` interface. They can point to different bodies than
    ``keypoints`` does (e.g. the gripper-vs-lever pair on the faucet, or
    the mug-vs-rod pair on the insertion task). When neither is supplied,
    Point Policy falls back to ``keypoints`` for both inputs.
    """
    pos, quat = pose_fn(model, data)
    kps = keypoint_fn(model, data)
    obs = {
        "object_pos": pos,
        "object_quat": quat,
        "keypoints": np.stack([kps[name] for name in keypoint_names], axis=0),
        "step": step,
        "dt": dt,
    }
    if robot_keypoint_fn is not None and robot_keypoint_names is not None:
        rkps = robot_keypoint_fn(model, data)
        obs["robot_keypoints"] = np.stack(
            [rkps[name] for name in robot_keypoint_names], axis=0
        )
    if object_keypoint_fn is not None and object_keypoint_names is not None:
        okps = object_keypoint_fn(model, data)
        obs["object_keypoints"] = np.stack(
            [okps[name] for name in object_keypoint_names], axis=0
        )
    return obs

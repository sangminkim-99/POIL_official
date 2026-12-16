"""
Generate training data for Point Policy in its expected pkl format.

Point Policy expects:
    pkl with {"observations": [episode_dict, ...]}
    each episode_dict has:
        "robot_tracks_3d_pixels1":  (T, R, 3)  — robot keypoints in 3D
        "object_tracks_3d_pixels1": (T, O, 3)  — object keypoints in 3D
        "gripper_states":           (T,)        — gripper state per step (constant)

Reads pre-generated demo trajectories from
``results/benchmark/<task>/demo_trajectories.npz``. Keypoint names whose
key starts with ``robot_`` are treated as robot keypoints; everything
else is treated as object keypoints.

Usage:
    conda run -n mvtrack2control python -m benchmark.generate_point_policy_data \
        --demo-npz results/benchmark/faucet/demo_trajectories.npz \
        --output    results/benchmark/faucet/point_policy_data.pkl
"""

import os
import argparse
import pickle
import numpy as np


_RESERVED = {"times", "object_positions", "object_quaternions"}


def _infer_keypoint_names(npz):
    """Return ``(object_names, robot_names)``.

    Prefers the explicit ``robot_keypoint_names`` / ``object_keypoint_names``
    arrays a task's demo_generator may have written into the npz. Falls back
    to a prefix rule (``robot_*`` → robot, everything else → object) if those
    aren't present — this preserves the older faucet pkl format.
    """
    if "robot_keypoint_names" in npz.files or "object_keypoint_names" in npz.files:
        rob = list(npz["robot_keypoint_names"]) if "robot_keypoint_names" in npz.files else []
        obj = list(npz["object_keypoint_names"]) if "object_keypoint_names" in npz.files else []
        rob = [str(n) for n in rob]
        obj = [str(n) for n in obj]
        return obj, rob

    obj_names, rob_names = [], []
    for k in npz.files:
        if not k.startswith("demo_0_"):
            continue
        suffix = k[len("demo_0_"):]
        if suffix in _RESERVED:
            continue
        if suffix.startswith("robot_"):
            rob_names.append(suffix)
        else:
            obj_names.append(suffix)
    if not rob_names and not obj_names:
        raise ValueError("No keypoint fields found in npz; expected demo_0_<name>")
    return obj_names, rob_names


def demo_to_episode(demo_data: dict, object_names, robot_names) -> dict:
    """Convert one benchmark demo to Point Policy episode format."""
    obj_tracks = np.stack([demo_data[n] for n in object_names], axis=1) if object_names else None
    rob_tracks = np.stack([demo_data[n] for n in robot_names], axis=1) if robot_names else None
    T = len(obj_tracks if obj_tracks is not None else rob_tracks)
    out = {"gripper_states": np.ones(T)}
    if rob_tracks is not None:
        out["robot_tracks_3d_pixels1"] = rob_tracks
    if obj_tracks is not None:
        out["object_tracks_3d_pixels1"] = obj_tracks
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo-npz", type=str,
                        default="results/benchmark/insertion/demo_trajectories.npz",
                        help="Path to demo npz from a task's demo_generator")
    parser.add_argument("--subsample", type=int, default=20,
                        help="Subsample factor on raw-demo frames (dt=0.005s). "
                             "Default 20 → 10 fps data (0.1s per pkl frame).")
    parser.add_argument("--n-demos", type=int, default=None,
                        help="Take only the first N demos (default: all).")
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    if args.output is None:
        base = os.path.splitext(os.path.basename(args.demo_npz))[0]
        suffix = base.replace("demo_trajectories", "")
        args.output = "results/benchmark/point_policy_data%s.pkl" % suffix

    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    if not os.path.exists(args.demo_npz):
        raise FileNotFoundError("Demo npz not found: %s" % args.demo_npz)
    npz = np.load(args.demo_npz, allow_pickle=True)
    n_demos = int(npz["n_demos"])
    if args.n_demos is not None:
        n_demos = min(n_demos, args.n_demos)
    object_names, robot_names = _infer_keypoint_names(npz)
    print("Loading %d demos from %s" % (n_demos, args.demo_npz))
    print("  robot keypoints: %s" % robot_names)
    print("  object keypoints: %s" % object_names)

    observations = []
    for i in range(n_demos):
        demo = {n: npz["demo_%d_%s" % (i, n)] for n in object_names + robot_names}
        episode = demo_to_episode(demo, object_names, robot_names)
        if args.subsample > 1:
            for key in episode:
                arr = episode[key]
                sub = arr[::args.subsample]
                # arr[::s] only hits index 0,s,2s,...; the true final frame
                # at index len(arr)-1 is dropped unless (len(arr)-1) % s == 0.
                # Always append it — the policy needs the goal frame in its
                # training set or it converges to whatever the last
                # sub-sampled frame happens to be.
                if (len(arr) - 1) % args.subsample != 0:
                    sub = np.concatenate([sub, arr[-1:]], axis=0)
                episode[key] = sub
        observations.append(episode)
        if (i + 1) % 10 == 0 or i == 0:
            ref = "robot_tracks_3d_pixels1" if "robot_tracks_3d_pixels1" in episode else "object_tracks_3d_pixels1"
            print("  Demo %d: %d frames" % (i, len(episode[ref])))

    # Norm stats are shared across robot+object since both live in the same world frame.
    pieces = []
    for obs in observations:
        for k in ("robot_tracks_3d_pixels1", "object_tracks_3d_pixels1"):
            if k in obs:
                pieces.append(obs[k].reshape(-1, 3))
    all_tracks = np.concatenate(pieces, axis=0)
    track_min = all_tracks.min(axis=0)
    track_max = all_tracks.max(axis=0)
    print("\nTrack stats (combined): min=%s, max=%s" % (track_min, track_max))

    data = {"observations": observations}
    with open(args.output, "wb") as f:
        pickle.dump(data, f)
    print("Saved: %s (%d episodes)" % (args.output, len(observations)))

    stats_path = args.output.replace(".pkl", "_stats.npz")
    np.savez(stats_path, track_min=track_min, track_max=track_max,
             num_robot_points=np.array(len(robot_names)),
             num_object_points=np.array(len(object_names)))
    print("Saved: %s" % stats_path)


if __name__ == "__main__":
    main()

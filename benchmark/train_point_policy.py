"""
Train Point Policy on benchmark insertion data.

Usage:
    python -m benchmark.train_point_policy \
        --data results/benchmark/point_policy_data.pkl \
        --total-steps 50000 --lr 1e-4 \
        --wandb-project benchmark-point-policy
"""

import os
import sys
import argparse
import pickle
import numpy as np
import torch
from torch.utils.data import IterableDataset, DataLoader

# Add Point Policy to path
POINT_POLICY_ROOT = os.path.join(
    os.path.dirname(__file__), "..", "third_party", "point_policy"
)
sys.path.insert(0, POINT_POLICY_ROOT)

import utils
from agent.point_policy import BCAgent


class BenchmarkDataset(IterableDataset):
    """Dataset for Point Policy training with action chunking (ACT-style).

    Each sample produces:
      past_tracks:   (history_len, N, D)        — last H frames up to time t
      future_tracks: (1, N, Q*D)                — next Q frames from t+1, flattened
                                                  (shape[0]=1 because BCAgent.update
                                                   indexes [:, 0] on the H dim)
    """

    def __init__(
        self,
        pkl_path: str,
        history_len: int = 10,
        num_queries: int = 10,
        point_dim: int = 3,
    ):
        with open(pkl_path, "rb") as f:
            data = pickle.load(f)

        self.episodes = data["observations"]
        self.history_len = history_len
        self.num_queries = num_queries
        self.point_dim = point_dim

        # Detect what each episode carries; sizes are taken from the first one.
        ep0 = self.episodes[0]
        self.has_robot = "robot_tracks_3d_pixels1" in ep0
        self.has_object = "object_tracks_3d_pixels1" in ep0
        self.num_robot_points = ep0["robot_tracks_3d_pixels1"].shape[1] if self.has_robot else 0
        self.num_object_points = ep0["object_tracks_3d_pixels1"].shape[1] if self.has_object else 0
        self.num_track_points = self.num_robot_points + self.num_object_points

        # Norm stats are shared across robot+object (both in the same world frame).
        pieces = []
        for ep in self.episodes:
            if self.has_robot:
                pieces.append(ep["robot_tracks_3d_pixels1"].reshape(-1, 3))
            if self.has_object:
                pieces.append(ep["object_tracks_3d_pixels1"].reshape(-1, 3))
        all_tracks = np.concatenate(pieces, axis=0)
        self.track_min = all_tracks.min(axis=0)
        self.track_max = all_tracks.max(axis=0)

        self.stats = {
            "past_tracks": {"min": self.track_min, "max": self.track_max},
            "gripper_states": {"min": -2.0, "max": 2.0},
        }

        print("Dataset: %d episodes, H=%d Q=%d, R=%d O=%d, track range: %s ~ %s" % (
            len(self.episodes), history_len, num_queries,
            self.num_robot_points, self.num_object_points,
            self.track_min, self.track_max))

    def _normalize(self, x):
        return (x - self.track_min) / (self.track_max - self.track_min + 1e-5)

    def _stack_tracks(self, ep):
        """Concatenate robot_tracks (first) and object_tracks (second) along
        the points axis. Convention matches the BCAgent inference path
        (``robot_points = future_tracks[:, :num_robot_points]``)."""
        pieces = []
        if self.has_robot:
            pieces.append(ep["robot_tracks_3d_pixels1"])
        if self.has_object:
            pieces.append(ep["object_tracks_3d_pixels1"])
        return np.concatenate(pieces, axis=1)  # (T, R+O, 3)

    def _sample(self):
        ep = self.episodes[np.random.randint(len(self.episodes))]
        tracks = self._stack_tracks(ep)               # (T, R+O, 3)
        grippers = ep["gripper_states"]               # (T,)
        T = len(tracks)

        idx = np.random.randint(0, T - 1)

        # --- Past tracks: H frames ending at idx, front-padded ---
        start = max(0, idx - self.history_len + 1)
        past = tracks[start:idx + 1]                  # (≤H, R+O, 3)
        if len(past) < self.history_len:
            pad = np.tile(past[:1], (self.history_len - len(past), 1, 1))
            past = np.concatenate([pad, past], axis=0)

        past_grippers = grippers[start:idx + 1]
        if len(past_grippers) < self.history_len:
            pad = np.tile(past_grippers[:1], (self.history_len - len(past_grippers),))
            past_grippers = np.concatenate([pad, past_grippers], axis=0)

        # --- Future chunk: Q frames after idx, tail-padded ---
        fut = tracks[idx + 1 : idx + 1 + self.num_queries]   # (≤Q, R+O, 3)
        if len(fut) < self.num_queries:
            pad = np.tile(fut[-1:], (self.num_queries - len(fut), 1, 1))
            fut = np.concatenate([fut, pad], axis=0)
        # (Q, N, D) → (N, Q, D) → (N, Q*D) → (1, N, Q*D)
        fut_chunk = fut.transpose(1, 0, 2).reshape(self.num_track_points, -1)
        future = fut_chunk[None, ...]

        fut_grip = grippers[idx + 1 : idx + 1 + self.num_queries]
        if len(fut_grip) < self.num_queries:
            pad = np.tile(fut_grip[-1:], (self.num_queries - len(fut_grip),))
            fut_grip = np.concatenate([fut_grip, pad], axis=0)

        # Loss mask: supervise robot rows (we *want* them right) and also
        # object rows (free signal — observable + the model already has to
        # predict R+O outputs to keep dimensions consistent).
        action_mask = np.ones(self.num_track_points)

        past_norm = self._normalize(past)
        future_norm = (future - np.tile(self.track_min, self.num_queries)) / (
            np.tile(self.track_max - self.track_min, self.num_queries) + 1e-5
        )
        grip_norm = (past_grippers - self.stats["gripper_states"]["min"]) / (
            self.stats["gripper_states"]["max"] - self.stats["gripper_states"]["min"] + 1e-5
        )
        future_grip_norm = (fut_grip - self.stats["gripper_states"]["min"]) / (
            self.stats["gripper_states"]["max"] - self.stats["gripper_states"]["min"] + 1e-5
        )

        return {
            "past_tracks": past_norm.astype(np.float32),
            "future_tracks": future_norm.astype(np.float32),
            "past_gripper_states": grip_norm.astype(np.float32),
            "future_gripper_states": future_grip_norm.astype(np.float32),
            "action_mask": action_mask.astype(np.float32),
        }

    def __iter__(self):
        while True:
            yield self._sample()


def train(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device: %s" % device)

    # Wandb
    use_wandb = args.wandb_project is not None
    if use_wandb:
        import wandb
        wandb.init(
            project=args.wandb_project,
            name=args.wandb_name,
            config=vars(args),
        )

    # Dataset
    dataset = BenchmarkDataset(
        args.data,
        history_len=args.history_len,
        num_queries=args.num_queries,
        point_dim=3,
    )
    loader = DataLoader(
        dataset, batch_size=args.batch_size, num_workers=2,
        pin_memory=(device == "cuda"),
    )
    loader_iter = iter(loader)

    # Agent. ``num_track_points`` = robot + object; the actor predicts a
    # tensor of shape (R+O, num_queries * point_dim). At inference, the
    # adapter slices the first R rows as future-robot keypoints.
    R, O = dataset.num_robot_points, dataset.num_object_points
    obs_shape = {"pixels1": (R + O, 3)}
    agent = BCAgent(
        obs_shape=obs_shape,
        action_shape=(R + O, 3),
        device=device,
        lr=args.lr,
        hidden_dim=512,
        stddev_schedule="linear(1.0,0.1,%d)" % args.total_steps,
        use_tb=True,
        policy_head="deterministic",
        pixel_keys=["pixels1"],
        history=True,
        history_len=args.history_len,
        eval_history_len=args.history_len,
        temporal_agg=True,
        max_episode_len=3000,
        num_queries=args.num_queries,
        use_robot_points=R > 0,
        num_robot_points=R,
        use_object_points=O > 0,
        num_object_points=O,
        point_dim=3,
        pred_gripper=False,
    )
    agent.train(True)

    print("Training for up to %d steps (early stop: patience=%d, min_delta=%g, window=%d)..." %
          (args.total_steps, args.patience, args.min_delta, args.smoothing_window))

    loss_window = []
    best_smoothed = float("inf")
    steps_since_improve = 0
    last_step = 0

    def save_checkpoint(step, tag=None):
        save_dir = os.path.join(args.output_dir, "checkpoints")
        os.makedirs(save_dir, exist_ok=True)
        name = "point_policy_%s.pt" % tag if tag else "point_policy_%d.pt" % step
        save_path = os.path.join(save_dir, name)
        torch.save(agent.save_snapshot(), save_path)
        np.savez(
            save_path.replace(".pt", "_norm_stats.npz"),
            track_min=dataset.track_min,
            track_max=dataset.track_max,
            num_queries=np.array(args.num_queries),
            history_len=np.array(args.history_len),
            control_dt=np.array(0.1),  # 10fps training data → 0.1s per pkl frame
            num_robot_points=np.array(dataset.num_robot_points),
            num_object_points=np.array(dataset.num_object_points),
        )
        print("  Saved: %s" % save_path)
        return save_path

    for step in range(1, args.total_steps + 1):
        metrics = agent.update(loader_iter, step)
        loss = metrics.get("actor_loss", 0.0)
        last_step = step

        loss_window.append(loss)
        if len(loss_window) > args.smoothing_window:
            loss_window.pop(0)
        smoothed = sum(loss_window) / len(loss_window)

        if use_wandb:
            wandb.log(
                {"train/actor_loss": loss, "train/smoothed_loss": smoothed, "train/step": step},
                step=step,
            )

        if step % args.log_interval == 0:
            print("  step %d / %d  loss=%.8f  smoothed=%.8f  no_improve=%d" %
                  (step, args.total_steps, loss, smoothed, steps_since_improve))

        if step % args.save_interval == 0:
            save_checkpoint(step)

        # Early stopping: only after window is full
        if len(loss_window) == args.smoothing_window:
            if smoothed < best_smoothed - args.min_delta:
                best_smoothed = smoothed
                steps_since_improve = 0
            else:
                steps_since_improve += 1
            if steps_since_improve >= args.patience:
                print("  early stop at step %d (best smoothed=%.8f)" % (step, best_smoothed))
                break

    save_checkpoint(last_step, tag="final")

    if use_wandb:
        wandb.finish()
    print("Training complete!")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="results/benchmark/point_policy_data.pkl")
    parser.add_argument("--output-dir", type=str, default="results/benchmark/point_policy")
    parser.add_argument("--total-steps", type=int, default=10000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--history-len", type=int, default=10)
    parser.add_argument("--num-queries", type=int, default=10,
                        help="Action chunk size (num future steps predicted). "
                             "At 10fps data, Q=10 means 1s lookahead.")
    parser.add_argument("--log-interval", type=int, default=100)
    parser.add_argument("--save-interval", type=int, default=2500)
    # Early stopping
    parser.add_argument("--patience", type=int, default=1500,
                        help="Stop if smoothed loss hasn't improved for this many steps")
    parser.add_argument("--min-delta", type=float, default=1e-6,
                        help="Minimum smoothed-loss improvement to count as progress")
    parser.add_argument("--smoothing-window", type=int, default=200,
                        help="Window length for moving-average loss smoothing")
    # Wandb
    parser.add_argument("--wandb-project", type=str, default=None,
                        help="Wandb project name. None to disable.")
    parser.add_argument("--wandb-name", type=str, default=None,
                        help="Wandb run name.")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    train(args)


if __name__ == "__main__":
    main()

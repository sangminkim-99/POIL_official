"""
Run policy benchmark on the shelf-relocation task.

The mug starts on a lower shelf board inside an open-front cubby and
must end on top of the cubby. Goal pose is fixed across demos; only
the start pose varies. End-pose-only policies should fail on this
task because a direct interpolant from start -> goal cuts through
the top board's front edge.

Usage:
    # BCSDM (no checkpoint needed)
    conda run -n mvtrack2control python -m benchmark.tasks.shelf_relocation.run --method bcsdm

    # Point Policy (requires trained checkpoint)
    conda run -n mvtrack2control python -m benchmark.tasks.shelf_relocation.run --method point_policy --checkpoint path/to/model.pt

    # Instant Policy (zero-shot)
    conda run -n mvtrack2control python -m benchmark.tasks.shelf_relocation.run --method instant_policy --checkpoint path/to/model.pt

    # With viewer
    conda run -n mvtrack2control python -m benchmark.tasks.shelf_relocation.run --method bcsdm --viewer
"""

import os
import argparse
import numpy as np
import mujoco

from benchmark.core.run_loop import (
    run_episode,
    run_episode_async,
    run_episode_with_viewer,
)
from benchmark.tasks.shelf_relocation.keypoints import (
    OBJECT_BODY_NAME,
    KEYPOINT_NAMES,
    ROBOT_KEYPOINT_NAMES,
    OBJECT_KEYPOINT_NAMES,
    keypoint_fn,
    robot_keypoint_fn,
    object_keypoint_fn,
    pose_fn,
)
from benchmark.tasks.shelf_relocation.success import is_shelf_relocation_successful
from benchmark.tasks.shelf_relocation.demo_generator import (
    generate_initial_poses,
    generate_wide_eval_poses,
)


SCENE_PATH = os.path.join(os.path.dirname(__file__), "assets", "benchmark_scene.xml")


def load_demo(demo_idx: int = 0,
              demo_npz: str = "data/benchmark/shelf_relocation/demo_trajectories_1demo.npz"):
    """Load a demo trajectory from saved npz."""
    data = np.load(demo_npz)
    n_demos = int(data["n_demos"])
    if demo_idx >= n_demos:
        raise IndexError("demo_idx %d out of range for %s (n_demos=%d)" %
                         (demo_idx, demo_npz, n_demos))
    prefix = "demo_%d_" % demo_idx
    demo = {}
    base_keys = ["times", "object_positions", "object_quaternions"]
    for key in base_keys + KEYPOINT_NAMES + ROBOT_KEYPOINT_NAMES + OBJECT_KEYPOINT_NAMES:
        full = prefix + key
        if full in data.files:
            demo[key] = data[full]
    return demo


def create_policy(method: str, checkpoint: str = None, **kwargs):
    """Factory: create a policy adapter, configured for shelf relocation."""
    if method == "bcsdm":
        from benchmark.core.adapters.bcsdm import BCSDMAdapter
        return BCSDMAdapter(
            keypoint_names=KEYPOINT_NAMES,
            eta=kwargs.get("eta", 15.0),
            v_max=kwargs.get("v_max", 0.3),
            omega_max=kwargs.get("omega_max", 3.0),
            debug=kwargs.get("debug", False),
            debug_every=kwargs.get("debug_every", 50),
            # Placement is the final 0.5 s of a 3.5 s demo (W3→W4 segment).
            debug_placement_tau=kwargs.get("debug_placement_tau", 3.0),
        )
    elif method == "point_policy":
        from benchmark.core.adapters.point_policy import PointPolicyAdapter
        return PointPolicyAdapter(
            keypoint_names=OBJECT_KEYPOINT_NAMES,
            robot_keypoint_names=ROBOT_KEYPOINT_NAMES,
            checkpoint_path=checkpoint,
        )
    elif method == "instant_policy":
        from benchmark.core.adapters.instant_policy import (
            InstantPolicyAdapter, make_gripper_down_T,
        )
        return InstantPolicyAdapter(
            object_body_name=OBJECT_BODY_NAME,
            object_geom_names=["book_body", "book_spine"],
            num_points_per_geom_object=600,
            static_pcd_specs=[
                # The two static books bounding the slot serve the same
                # role the placement plate did previously: a minimal
                # static landmark that anchors the goal location in the
                # world. We include both inner books so the slot itself
                # (the gap between them) is implicitly represented in
                # the static pcd.
                {"body_name": "shelf",
                 "geom_names": ["static_book_left", "static_book_right"],
                 "n_points_per_geom": 600},
            ],
            # FAIRNESS NOTE: Instant Policy operates in the EE-local
            # frame, so its observation is yaw-invariant about the
            # gripper Z axis. With the book's start yaw randomized in
            # [-π, π], the policy genuinely cannot tell which world
            # direction is "out of the shelf opening" from its inputs
            # alone. We deliberately keep the static_pcd minimal
            # (slot-flanking books only) — adding the rest of the
            # shelf walls would hand the policy a global-frame landmark
            # that the method, by design, doesn't get. Empirically that
            # also hurt success (the pretrained checkpoint treats wall
            # pcds as OOD distractors), but the principled reason to
            # not do it is fairness.
            # Same train-distribution alignment as pick_place: virtual
            # gripper hovering 10 cm above the book (Z down), 3 approach
            # waypoints with a 1→0 grip transition, 7 trajectory wps.
            t_obj_e=make_gripper_down_T(z_offset=0.10),
            execution_horizon=8,
            # RLBench-density input: 12 approach + 18 trajectory + 12
            # release frames = 42 total with two grip transitions
            # (1→0 grasp at idx 12, 0→1 release at idx 30). This
            # mirrors how RLBench pick-and-place demos are structured;
            # without the release transition the keyframe heuristic
            # produces a "pick-and-hold" cond_demo that the model
            # interprets as carrying-not-placing. See
            # ``InstantPolicyAdapter`` docstring for the full recipe.
            pre_grasp_n_wp=12,
            pre_grasp_z_offset=0.15,
            post_grasp_n_wp=18,
            post_place_n_wp=12,
            post_place_z_offset=0.15,
            # Each predicted action gets 20 ms of run-loop interpolation
            # (4 sim substeps at dt=0.005). Empirical sweep (0.005 to
            # 0.20) showed 0.020 tracks the demo cleanly; smaller values
            # overshoot, larger ones stop short. ``num_diffusion_steps``
            # bumped from default 4 to 8 — halves the per-step kp
            # variance on this curved (out-up-in) trajectory at the
            # cost of ~2× inference compute.
            control_dt=0.020,
            num_diffusion_steps=8,
            num_demos=kwargs.get("num_demos", 1),
            checkpoint_path=checkpoint,
        )
    else:
        raise ValueError("Unknown method: %s" % method)


def main():
    parser = argparse.ArgumentParser(description="Run shelf-relocation benchmark")
    parser.add_argument("--method", required=True, choices=["bcsdm", "point_policy", "instant_policy"])
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--demo-npz", type=str,
                        default="data/benchmark/shelf_relocation/demo_trajectories_1demo.npz",
                        help="Demo npz used for goal/conditioning. Should match the policy's training demos.")
    parser.add_argument("--demo-idx", type=int, default=0)
    parser.add_argument("--n-eval", type=int, default=10)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--eta", type=float, default=15.0)
    parser.add_argument("--max-steps", type=int, default=3000)
    parser.add_argument("--dt", type=float, default=0.005)
    parser.add_argument("--viewer", action="store_true")
    parser.add_argument("--wide-eval", action="store_true",
                        help="Use the OOD 'wide eval' pose distribution.")
    parser.add_argument("--start-from-demo", action="store_true",
                        help="Sanity check: use the demo's first frame as the single eval start pose.")
    parser.add_argument("--async-control", action="store_true")
    parser.add_argument("--save-suffix", type=str, default="")
    parser.add_argument("--debug", action="store_true",
                        help="(BCSDM only) print MVF/CVF/GVF magnitudes per step.")
    parser.add_argument("--debug-every", type=int, default=50,
                        help="(BCSDM debug) print every N control steps.")
    parser.add_argument("--debug-placement-tau", type=float, default=3.0,
                        help="(BCSDM debug) flag steps once nearest-demo tau>=this (s).")
    parser.add_argument("--num-demos", type=int, default=1,
                        help="Number of demos to condition Instant Policy on. "
                             "Demos are loaded from indices 0..num_demos-1 of "
                             "--demo-npz. Pass a multi-demo npz when N>1.")
    parser.add_argument("--velocity-control", action="store_true",
                        help="Direct qvel write each sim step instead of "
                             "PD wrench. Pair with --max-lin-vel / "
                             "--max-ang-vel to prevent contact tunneling.")
    parser.add_argument("--max-lin-vel", type=float, default=None,
                        help="Velocity-control: clamp commanded |v| (m/s).")
    parser.add_argument("--max-ang-vel", type=float, default=None,
                        help="Velocity-control: clamp commanded |omega| (rad/s).")
    args = parser.parse_args()

    if args.num_demos == 1:
        print("Loading demo %d from %s..." % (args.demo_idx, args.demo_npz))
        demo = load_demo(args.demo_idx, demo_npz=args.demo_npz)
        demos_for_policy = demo
    else:
        print("Loading %d demos (idx 0..%d) from %s..." % (
            args.num_demos, args.num_demos - 1, args.demo_npz))
        demos_for_policy = [
            load_demo(i, demo_npz=args.demo_npz)
            for i in range(args.num_demos)
        ]
        demo = demos_for_policy[args.demo_idx] if args.demo_idx < args.num_demos \
                else load_demo(args.demo_idx, demo_npz=args.demo_npz)

    goal_keypoints = np.stack(
        [demo[name][-1] for name in KEYPOINT_NAMES], axis=0
    )
    print("Goal keypoints (fixed across demos):")
    for i, name in enumerate(KEYPOINT_NAMES):
        print("  %s: %s" % (name, goal_keypoints[i]))

    mj_model = mujoco.MjModel.from_xml_path(SCENE_PATH)
    mj_data = mujoco.MjData(mj_model)

    print("Creating %s policy (num_demos=%d)..." % (args.method, args.num_demos))
    policy = create_policy(
        args.method,
        checkpoint=args.checkpoint,
        eta=args.eta,
        debug=args.debug,
        debug_every=args.debug_every,
        debug_placement_tau=args.debug_placement_tau,
        num_demos=args.num_demos,
    )
    if hasattr(policy, "set_physics"):
        policy.set_physics(mj_model, mj_data)
    policy.load_demo(demos_for_policy)

    if args.start_from_demo:
        print("Using DEMO's first frame as the single eval start pose (n_eval=1).")
        demo_start_pos = np.asarray(demo["object_positions"][0]).copy()
        demo_start_quat = np.asarray(demo["object_quaternions"][0]).copy()
        eval_poses = [(demo_start_pos, demo_start_quat)]
        args.n_eval = 1
    elif args.wide_eval:
        print("Using WIDE (OOD) eval pose distribution.")
        eval_poses = generate_wide_eval_poses(args.n_eval, seed=args.seed)
    else:
        eval_poses = generate_initial_poses(args.n_eval, seed=args.seed)

    common_kwargs = dict(
        body_name=OBJECT_BODY_NAME,
        dof_mode="free",
        pose_fn=pose_fn,
        keypoint_names=KEYPOINT_NAMES,
        keypoint_fn=keypoint_fn,
        robot_keypoint_names=ROBOT_KEYPOINT_NAMES,
        robot_keypoint_fn=robot_keypoint_fn,
        object_keypoint_names=OBJECT_KEYPOINT_NAMES,
        object_keypoint_fn=object_keypoint_fn,
        success_fn=is_shelf_relocation_successful,
        dt=args.dt,
        max_steps=args.max_steps,
        velocity_control=args.velocity_control,
        max_lin_vel=args.max_lin_vel,
        max_ang_vel=args.max_ang_vel,
    )

    if args.viewer:
        print("Running with viewer (cycling all eval poses)...")
        run_episode_with_viewer(
            policy, mj_model, mj_data, eval_poses, goal_keypoints,
            demo=demo,
            **common_kwargs,
        )
        return

    print("\nRunning %d evaluation episodes (%s control)..." % (
        args.n_eval, "async" if args.async_control else "sync"))
    all_metrics = []
    run_fn = run_episode_async if args.async_control else run_episode
    for i, (start_pos, start_quat) in enumerate(eval_poses):
        policy.load_demo(demos_for_policy)
        metrics = run_fn(
            policy, mj_model, mj_data, start_pos, start_quat, goal_keypoints,
            **common_kwargs,
        )
        all_metrics.append(metrics)
        status = "OK" if metrics["success"] else "FAIL"
        print("  Episode %d: %s  steps=%d  kp_dist=%.4f" % (
            i, status, metrics["convergence_steps"], metrics["final_mean_kp_dist"]
        ))

    n_success = sum(m["success"] for m in all_metrics)
    avg_steps = np.mean([m["convergence_steps"] for m in all_metrics])
    avg_time = np.mean([m["convergence_time"] for m in all_metrics])
    avg_path = np.mean([m["path_length"] for m in all_metrics])
    avg_kp_dist = np.mean([m["final_mean_kp_dist"] for m in all_metrics])
    avg_smoothness = np.mean([m["smoothness"] for m in all_metrics])

    print("\n" + "=" * 50)
    print("Results: %s" % args.method)
    print("=" * 50)
    print("Success rate: %d / %d (%.1f%%)" % (n_success, args.n_eval, 100 * n_success / args.n_eval))
    print("Avg convergence steps: %.0f" % avg_steps)
    print("Avg convergence time:  %.2fs" % avg_time)
    print("Avg path length:       %.4f m" % avg_path)
    print("Avg final kp distance: %.4f m" % avg_kp_dist)
    print("Avg smoothness (acc²): %.4f" % avg_smoothness)

    os.makedirs("results/benchmark", exist_ok=True)
    save_path = "results/benchmark/eval_shelf_%s%s.npz" % (args.method, args.save_suffix)
    trajectories_pos = [m.pop("trajectory_pos") for m in all_metrics]
    trajectories_quat = [m.pop("trajectory_quat") for m in all_metrics]
    np.savez(
        save_path,
        method=args.method,
        n_eval=args.n_eval,
        success_rate=n_success / args.n_eval,
        metrics=[m for m in all_metrics],
        trajectories_pos=np.array(trajectories_pos, dtype=object),
        trajectories_quat=np.array(trajectories_quat, dtype=object),
    )
    print("\nSaved: %s" % save_path)


if __name__ == "__main__":
    main()

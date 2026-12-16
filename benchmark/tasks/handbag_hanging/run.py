"""
Run policy benchmark on the handbag-hanging task.

The policy drives the handle's middle segment (``handle_grasp``) via a
soft mocap weld; the side chains follow via the closed-loop ball-joint
chain physics, and the bag dangles from the chain via the two
``connect`` equality constraints.

Usage:
    # BCSDM
    conda run -n mvtrack2control python -m benchmark.tasks.handbag_hanging.run --method bcsdm

    # Point Policy (requires trained checkpoint)
    conda run -n mvtrack2control python -m benchmark.tasks.handbag_hanging.run --method point_policy --checkpoint path/to/model.pt

    # Instant Policy (zero-shot)
    conda run -n mvtrack2control python -m benchmark.tasks.handbag_hanging.run --method instant_policy --checkpoint path/to/model.pt

    # With viewer
    conda run -n mvtrack2control python -m benchmark.tasks.handbag_hanging.run --method bcsdm --viewer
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
from benchmark.tasks.handbag_hanging.keypoints import (
    OBJECT_BODY_NAME,
    KEYPOINT_NAMES,
    HANDLE_KEYPOINT_NAMES,
    BAG_KEYPOINT_NAMES,
    ROBOT_KEYPOINT_NAMES,
    OBJECT_KEYPOINT_NAMES,
    keypoint_fn,
    robot_keypoint_fn,
    object_keypoint_fn,
    pose_fn,
)
from benchmark.tasks.handbag_hanging.success import is_handbag_hanging_successful
from benchmark.tasks.handbag_hanging.demo_generator import (
    generate_initial_poses,
    generate_wide_eval_poses,
)
from benchmark.tasks.handbag_hanging.geometry import (
    SETTLE_STEPS, MOCAP_BODY_NAME, WELD_NAME, place_bag_for_start,
)


SCENE_PATH = os.path.join(os.path.dirname(__file__), "assets", "benchmark_scene.xml")


def load_demo(demo_idx: int = 0,
              demo_npz: str = "data/benchmark/handbag_hanging/demo_trajectories_1demo.npz"):
    """Load a demo trajectory from saved npz."""
    data = np.load(demo_npz)
    n_demos = int(data["n_demos"])
    if demo_idx >= n_demos:
        raise IndexError("demo_idx %d out of range for %s (n_demos=%d)" %
                         (demo_idx, demo_npz, n_demos))
    prefix = "demo_%d_" % demo_idx
    demo = {}
    base_keys = ["times", "object_positions", "object_quaternions"]
    all_kp_names = list(KEYPOINT_NAMES) + list(ROBOT_KEYPOINT_NAMES) + list(OBJECT_KEYPOINT_NAMES)
    for key in base_keys + all_kp_names:
        full = prefix + key
        if full in data.files:
            demo[key] = data[full]
    return demo


def create_policy(method: str, checkpoint: str = None, **kwargs):
    """Factory: create a policy adapter for handbag hanging."""
    if method == "bcsdm":
        from benchmark.core.adapters.bcsdm import BCSDMAdapter
        return BCSDMAdapter(
            keypoint_names=KEYPOINT_NAMES,
            eta=kwargs.get("eta", 15.0),
            v_max=kwargs.get("v_max", 0.3),
            omega_max=kwargs.get("omega_max", 3.0),
            use_ransac=kwargs.get("use_ransac", False),
            ransac_threshold=kwargs.get("ransac_threshold", 0.02),
            ransac_iters=kwargs.get("ransac_iters", 50),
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
            static_pcd_specs=[
                {"body_name": "wall", "geom_names": ["hook_bar"], "n_points_per_geom": 300},
            ],
            t_obj_e=make_gripper_down_T(z_offset=0.10),
            execution_horizon=8,
            pre_grasp_n_wp=12,
            pre_grasp_z_offset=0.15,
            post_grasp_n_wp=18,
            control_dt=0.020,
            num_diffusion_steps=8,
            checkpoint_path=checkpoint,
        )
    else:
        raise ValueError("Unknown method: %s" % method)


def main():
    parser = argparse.ArgumentParser(description="Run handbag-hanging benchmark")
    parser.add_argument("--method", required=True,
                        choices=["bcsdm", "point_policy", "instant_policy"])
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--demo-npz", type=str,
                        default="data/benchmark/handbag_hanging/demo_trajectories_1demo.npz")
    parser.add_argument("--demo-idx", type=int, default=0)
    parser.add_argument("--n-eval", type=int, default=10)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--eta", type=float, default=15.0)
    parser.add_argument("--v-max", type=float, default=0.3)
    parser.add_argument("--omega-max", type=float, default=3.0)
    parser.add_argument("--kp-lin", type=float, default=10.0)
    parser.add_argument("--kd-lin", type=float, default=20.0)
    parser.add_argument("--kp-rot", type=float, default=0.1)
    parser.add_argument("--kd-rot", type=float, default=0.03)
    parser.add_argument("--use-ransac", action="store_true")
    parser.add_argument("--ransac-threshold", type=float, default=0.02)
    parser.add_argument("--ransac-iters", type=int, default=50)
    parser.add_argument("--use-demo-weights", action="store_true")
    parser.add_argument("--demo-weights-sigma", type=float, default=0.03)
    parser.add_argument("--demo-weights-threshold", type=float, default=0.02)
    parser.add_argument("--handle-anchor", choices=["fixed", "closest"],
                        default="fixed")
    # dt must match the scene's 0.002 timestep; max-steps scaled up to keep
    # the same ~6 s episode budget the old 0.005/3000 setup had.
    parser.add_argument("--max-steps", type=int, default=7500)
    parser.add_argument("--dt", type=float, default=0.002)
    parser.add_argument("--viewer", action="store_true")
    parser.add_argument("--wide-eval", action="store_true")
    parser.add_argument("--start-from-demo", action="store_true")
    parser.add_argument("--async-control", action="store_true")
    parser.add_argument("--save-suffix", type=str, default="")
    args = parser.parse_args()

    print("Loading demo %d from %s..." % (args.demo_idx, args.demo_npz))
    demo = load_demo(args.demo_idx, demo_npz=args.demo_npz)

    goal_keypoints = np.stack(
        [demo[name][-1] for name in KEYPOINT_NAMES], axis=0
    )
    print("Goal keypoints (final demo frame):")
    for i, name in enumerate(KEYPOINT_NAMES):
        print("  %s: %s" % (name, goal_keypoints[i]))

    mj_model = mujoco.MjModel.from_xml_path(SCENE_PATH)
    mj_data = mujoco.MjData(mj_model)

    print("Creating %s policy..." % args.method)
    policy = create_policy(
        args.method, checkpoint=args.checkpoint,
        eta=args.eta,
        v_max=args.v_max,
        omega_max=args.omega_max,
        use_ransac=args.use_ransac,
        ransac_threshold=args.ransac_threshold,
        ransac_iters=args.ransac_iters,
        use_demo_weights=args.use_demo_weights,
        demo_weights_sigma=args.demo_weights_sigma,
        demo_weights_threshold=args.demo_weights_threshold,
        handle_anchor_mode=args.handle_anchor,
    )
    if hasattr(policy, "set_physics"):
        policy.set_physics(mj_model, mj_data)
    policy.load_demo(demo)

    if args.start_from_demo:
        demo_start_pos = np.asarray(demo["object_positions"][0]).copy()
        demo_start_quat = np.asarray(demo["object_quaternions"][0]).copy()
        eval_poses = [(demo_start_pos, demo_start_quat)]
        args.n_eval = 1
    elif args.wide_eval:
        eval_poses = generate_wide_eval_poses(args.n_eval, seed=args.seed)
    else:
        eval_poses = generate_initial_poses(args.n_eval, seed=args.seed)

    common_kwargs = dict(
        body_name=OBJECT_BODY_NAME,
        # Same coupling as wire_hanging: closed-loop ball-joint chain +
        # bag contact would diverge under direct qfrc_applied. The soft
        # mocap weld lets contact win the priority fight.
        dof_mode="mocap_weld",
        mocap_body_name=MOCAP_BODY_NAME,
        weld_name=WELD_NAME,
        # Carry the bag with the keystone's start transform so the strap->bag
        # connect equalities start satisfied (else settle yanks the apex).
        prepare_state_fn=place_bag_for_start,
        pd_gains=dict(
            kp_lin=args.kp_lin, kd_lin=args.kd_lin,
            kp_rot=args.kp_rot, kd_rot=args.kd_rot,
        ),
        pose_fn=pose_fn,
        keypoint_names=KEYPOINT_NAMES,
        keypoint_fn=keypoint_fn,
        robot_keypoint_names=ROBOT_KEYPOINT_NAMES,
        robot_keypoint_fn=robot_keypoint_fn,
        object_keypoint_names=OBJECT_KEYPOINT_NAMES,
        object_keypoint_fn=object_keypoint_fn,
        success_fn=is_handbag_hanging_successful,
        dt=args.dt,
        max_steps=args.max_steps,
        settle_steps=SETTLE_STEPS,
    )

    if args.viewer:
        run_episode_with_viewer(
            policy, mj_model, mj_data, eval_poses, goal_keypoints,
            demo=demo,
            **common_kwargs,
        )
        return

    print("\nRunning %d evaluation episodes..." % args.n_eval)
    all_metrics = []
    run_fn = run_episode_async if args.async_control else run_episode
    for i, (start_pos, start_quat) in enumerate(eval_poses):
        policy.load_demo(demo)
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
    print("Success rate: %d / %d (%.1f%%)"
          % (n_success, args.n_eval, 100 * n_success / args.n_eval))
    print("Avg convergence steps: %.0f" % avg_steps)
    print("Avg convergence time:  %.2fs" % avg_time)
    print("Avg path length:       %.4f m" % avg_path)
    print("Avg final kp distance: %.4f m" % avg_kp_dist)
    print("Avg smoothness (acc²): %.4f" % avg_smoothness)

    os.makedirs("results/benchmark", exist_ok=True)
    save_path = "results/benchmark/eval_handbag_%s%s.npz" % (
        args.method, args.save_suffix
    )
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

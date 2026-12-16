"""Instant Policy adapter: point clouds + SE(3) → graph diffusion → relative SE(3).

Generic across tasks: takes ``object_body_name`` (the controlled body) and
``static_pcd_specs`` (a list of {body_name, geom_names, n_points_per_geom}
dicts describing static-scene point-cloud sources). The total budget is
``num_object_points + num_static_points`` (default 1536 + 512 = 2048,
matching the pretrained model).
"""

import sys
import os
from typing import List, Optional, Tuple, Dict
import numpy as np

import mujoco

from benchmark.core.policy_interface import PolicyInterface
from benchmark.core.geom_pcd import sample_body_pcd
from benchmark.core.mujoco_utils import get_free_joint_addrs
from poil.bcsdm.rigid_body import quat_to_rotmat

INSTANT_POLICY_ROOT = os.path.join(
    os.path.dirname(__file__), "..", "..", "..", "third_party", "instant_policy"
)


def _pos_quat_to_T(pos, quat):
    T = np.eye(4)
    T[:3, :3] = quat_to_rotmat(quat)
    T[:3, 3] = pos
    return T


def _T_to_pos_quat(T):
    from scipy.spatial.transform import Rotation as Rot
    pos = T[:3, 3].copy()
    quat_xyzw = Rot.from_matrix(T[:3, :3]).as_quat()
    quat_wxyz = np.array([quat_xyzw[3], quat_xyzw[0], quat_xyzw[1], quat_xyzw[2]])
    return pos, quat_wxyz


def make_gripper_down_T(z_offset: float = 0.10) -> np.ndarray:
    """Standard gripper-down virtual EE: hovering ``z_offset`` above the
    object's local origin, gripper Z axis pointing down (= -object Z),
    gripper X aligned with object X. Rotation = 180° about X (right-handed).

    Used to bridge the gap between Instant Policy's training distribution
    (where ``T_w_e`` is the gripper pose, with the manipulation object
    sitting some distance away in the EE-local frame) and tasks where we
    directly control a free body — in those tasks we'd otherwise pass the
    object pose itself as ``T_w_e``, which is geometry the model never saw.
    """
    T = np.eye(4)
    T[:3, :3] = np.array([
        [1.0,  0.0,  0.0],
        [0.0, -1.0,  0.0],
        [0.0,  0.0, -1.0],
    ])
    T[:3, 3] = np.array([0.0, 0.0, z_offset])
    return T


class InstantPolicyAdapter(PolicyInterface):
    """Wraps Instant Policy GraphDiffusion for zero-shot control.

    Input:  segmented point cloud (object + static scene parts) + current SE(3)
    Output: relative SE(3) transform → ``T_new = T_current @ delta_T``
    """

    def __init__(
        self,
        object_body_name: str,
        static_pcd_specs: List[Dict],
        checkpoint_path: Optional[str] = None,
        device: str = "cuda",
        num_demos: int = 1,
        num_traj_wp: int = 10,
        num_diffusion_steps: int = 4,
        num_object_points: int = 1536,
        num_static_points: int = 512,
        num_points_per_geom_object: int = 100,
        object_geom_names: Optional[List[str]] = None,
        t_obj_e: Optional[np.ndarray] = None,
        execution_horizon: int = 8,
        pre_grasp_n_wp: int = 0,
        pre_grasp_z_offset: float = 0.15,
        post_grasp_n_wp: Optional[int] = None,
        post_place_n_wp: int = 0,
        post_place_z_offset: float = 0.15,
        control_dt: Optional[float] = None,
    ):
        """``static_pcd_specs`` items: ``{"body_name": str, "geom_names": Optional[List[str]],
        "n_points_per_geom": int}``. ``object_geom_names`` restricts the
        object-side sampling to a subset of the body's geoms (e.g. handle
        capsules only); ``None`` samples all geoms of the body.

        ``t_obj_e`` (4×4) is the transform from the controlled object's
        frame to the virtual EE frame the policy reasons in. The model
        was trained where ``T_w_e`` is a gripper pose offset from the
        manipulation object; on free-body tasks we forward
        ``T_w_e = T_w_obj @ t_obj_e`` (use ``make_gripper_down_T`` for
        a sensible default). ``None`` keeps ``T_w_e = T_w_obj`` (legacy).

        ``execution_horizon`` is the number of predicted actions executed
        before the policy re-plans; the upstream rollout loop uses 8
        ([instant_policy/sim_utils.py:143](instant_policy/sim_utils.py#L143)).
        Per-step re-planning (``=1``) makes diffusion noise show up as
        action jitter.

        ``pre_grasp_n_wp`` and ``post_grasp_n_wp`` are *input* frame
        counts handed to ``sample_to_cond_demo``, not output counts.
        Empirically the upstream binary's keyframe heuristic was tuned
        for RLBench-style demos with ~30 frames and a single 1→0 grip
        transition; fed only ~10 frames it duplicates, fed ~30 with the
        transition it produces a clean 3 PRE / 7 POST split. So the
        recipe is: pre-grasp = ~12 synthesized approach frames (object
        frozen, virtual EE descending from ``+pre_grasp_z_offset``,
        grip=1.0); post-grasp = ~18 evenly-sampled trajectory frames
        (grip=0.0). Total ~30 input frames → 10 output waypoints with
        canonical 3/7 split.

        ``post_grasp_n_wp=None`` means use every frame of the demo
        (no subsampling); pass an int to force evenly-spaced sampling.
        Set ``pre_grasp_n_wp=0`` to disable the approach phase
        entirely.

        ``post_place_n_wp`` synthesizes a release/retreat phase
        appended after the trajectory: object frozen at the demo's last
        pose, virtual EE ascending from the goal to ``+post_place_z_offset``
        above it, ``grip=1.0``. This adds the second 0→1 grip transition
        that RLBench pick-and-place demos have at the placement keyframe;
        without it the cond_demo has only the 1→0 grasp transition and
        the model is conditioned on a "pick-and-hold" rather than
        "pick-and-place" pattern. Set to 0 to skip (matches legacy
        behavior).

        ``control_dt`` (seconds) sets how long the run loop interpolates
        between consecutive predicted actions. The run loop reads it as
        ``policy.control_dt`` ([benchmark/core/run_loop.py:352](
        benchmark/core/run_loop.py#L352)) and converts it to
        ``steps_per_policy = round(control_dt / dt)``. With ``None``
        each action is consumed in one sim step (5 ms), which is far
        faster than the model expects — RLBench's ``task.step`` runs IK
        to a target pose taking ~50-300 ms of physical time per action,
        so the model's deltas are sized for that timescale. For dense
        synthetic demos a value around ``0.05–0.10`` empirically tracks
        the demo's pace without saturating PD."""
        self.object_body_name = object_body_name
        self.object_geom_names = object_geom_names
        self.static_pcd_specs = static_pcd_specs
        self.device = device
        self.num_demos = num_demos
        self.num_traj_wp = num_traj_wp
        self.num_diffusion_steps = num_diffusion_steps
        self.num_object_points = num_object_points
        self.num_static_points = num_static_points
        self.num_total_points = num_object_points + num_static_points
        self.num_points_per_geom_object = num_points_per_geom_object

        self._T_obj_e = (np.eye(4) if t_obj_e is None
                         else np.asarray(t_obj_e, dtype=np.float64))
        self._T_e_obj = np.linalg.inv(self._T_obj_e)
        self.execution_horizon = max(1, int(execution_horizon))
        if pre_grasp_n_wp < 0:
            raise ValueError("pre_grasp_n_wp=%d must be >= 0" % pre_grasp_n_wp)
        if post_grasp_n_wp is not None and post_grasp_n_wp < 1:
            raise ValueError(
                "post_grasp_n_wp=%s must be >= 1 (or None for all frames)" %
                post_grasp_n_wp
            )
        self.pre_grasp_n_wp = int(pre_grasp_n_wp)
        self.pre_grasp_z_offset = float(pre_grasp_z_offset)
        self.post_grasp_n_wp = (None if post_grasp_n_wp is None
                                else int(post_grasp_n_wp))
        if post_place_n_wp < 0:
            raise ValueError("post_place_n_wp=%d must be >= 0" % post_place_n_wp)
        self.post_place_n_wp = int(post_place_n_wp)
        self.post_place_z_offset = float(post_place_z_offset)
        if control_dt is not None:
            # The run loop reads ``policy.control_dt`` via getattr, so
            # set it as an instance attribute when the user provided one.
            self.control_dt = float(control_dt)

        self.model = None
        self.full_sample = None
        self.pos = None
        self.quat = None
        self.mj_model = None
        self.mj_data = None

        self._action_buffer: List[np.ndarray] = []
        self._grip_buffer: List[float] = []
        self._T_w_e_planning: Optional[np.ndarray] = None

        if checkpoint_path is not None:
            self._load_model(checkpoint_path)

    def set_physics(self, mj_model, mj_data):
        self.mj_model = mj_model
        self.mj_data = mj_data

    def _load_model(self, checkpoint_path: str):
        sys.path.insert(0, INSTANT_POLICY_ROOT)
        from instant_policy import GraphDiffusion

        self.model = GraphDiffusion.load_from_checkpoint(
            checkpoint_path,
            device=self.device,
            strict=True,
            map_location=self.device,
        )
        self.model.set_num_demos(self.num_demos)
        self.model.set_num_diffusion_steps(self.num_diffusion_steps)
        self.model.eval()

    def _sample_pcd(self, T_w_e: np.ndarray = None) -> np.ndarray:
        """Sample object + static-scene surface points from the current MjData.

        ``T_w_e=None`` returns the world-frame pcd (used for cond demos —
        ``sample_to_cond_demo`` subsamples internally). Otherwise the pcd is
        subsampled and transformed into the EE-local frame for live deploy.
        """
        sys.path.insert(0, INSTANT_POLICY_ROOT)
        from utils import subsample_pcd, transform_pcd

        if self.mj_model is None or self.mj_data is None:
            raise RuntimeError(
                "InstantPolicyAdapter needs MjModel/MjData — call set_physics() first."
            )

        obj_pts = sample_body_pcd(
            self.mj_model, self.mj_data, self.object_body_name,
            n_points_per_geom=self.num_points_per_geom_object,
            geom_names=self.object_geom_names,
        )
        static_pts_all = [obj_pts]
        for spec in self.static_pcd_specs:
            pts = sample_body_pcd(
                self.mj_model, self.mj_data, spec["body_name"],
                n_points_per_geom=spec.get("n_points_per_geom", 50),
                geom_names=spec.get("geom_names"),
            )
            static_pts_all.append(pts)
        pcd_world = np.vstack(static_pts_all)

        if T_w_e is None:
            return pcd_world

        return transform_pcd(subsample_pcd(pcd_world), np.linalg.inv(T_w_e))

    def load_demo(self, demo_data):
        """Build cond_demos from demo(s) and store in ``full_sample``.

        ``demo_data`` may be a single demo dict (legacy) or a list of
        demo dicts. The list length must match ``self.num_demos`` (set
        in the constructor and propagated to the model via
        ``set_num_demos`` at load time)."""
        if isinstance(demo_data, list):
            demo_list = demo_data
        else:
            demo_list = [demo_data]
        if len(demo_list) != self.num_demos:
            raise ValueError(
                "load_demo: got %d demos but adapter was created with "
                "num_demos=%d. Pass a list of %d demos, or recreate the "
                "adapter with matching num_demos." % (
                    len(demo_list), self.num_demos, self.num_demos
                )
            )
        cond_demos = [self._build_cond_demo(d) for d in demo_list]
        self.full_sample = {
            "demos": cond_demos,
            "live": dict(),
        }

    def _build_cond_demo(self, demo_data: dict):
        sys.path.insert(0, INSTANT_POLICY_ROOT)
        from instant_policy import sample_to_cond_demo

        if self.mj_model is None or self.mj_data is None:
            raise RuntimeError(
                "InstantPolicyAdapter needs MjModel/MjData — call set_physics() first."
            )

        positions = demo_data["object_positions"]
        quaternions = demo_data["object_quaternions"]
        T = len(positions)

        n_pre = self.pre_grasp_n_wp
        # Post-grasp INPUT count: explicit, or default to ``num_traj_wp``
        # (matches the legacy "exactly N inputs to force identity output"
        # behavior when pre-grasp is disabled). For the rich-input mode
        # callers should pass an explicit value (~18 alongside pre=12).
        n_post_input = (self.post_grasp_n_wp
                        if self.post_grasp_n_wp is not None
                        else self.num_traj_wp)
        n_post_input = max(1, min(n_post_input, T))

        # Trajectory frames evenly sampled from the dense demo. Together
        # with the synthesized approach frames, this becomes the input
        # to ``sample_to_cond_demo``. The binary's keyframe heuristic
        # then picks ``num_traj_wp`` output waypoints from this richer
        # input — empirically ~30 input frames with one 1→0 grip
        # transition produces the canonical 3 PRE / 7 POST output split
        # the model was trained on.
        wp_idx = np.linspace(0, T - 1, n_post_input).round().astype(int)

        qpos_adr, dof_adr = get_free_joint_addrs(self.mj_model, self.object_body_name)

        demo_sample = {"pcds": [], "T_w_es": [], "grips": []}

        # ----- Pre-grasp (approach) phase -----
        if n_pre > 0:
            # Mug frozen at the demo's first pose. Sample world pcd once
            # and reuse it for every approach waypoint — only the EE pose
            # (and therefore the EE-frame view of the same scene) changes.
            self.mj_data.qpos[qpos_adr:qpos_adr + 3] = positions[wp_idx[0]]
            self.mj_data.qpos[qpos_adr + 3:qpos_adr + 7] = quaternions[wp_idx[0]]
            self.mj_data.qvel[dof_adr:dof_adr + 6] = 0.0
            mujoco.mj_forward(self.mj_model, self.mj_data)
            pre_pcd_world = self._sample_pcd(T_w_e=None)

            T_w_e_grasp = self._T_w_e_from_object(
                positions[wp_idx[0]], quaternions[wp_idx[0]]
            )
            T_w_e_above = T_w_e_grasp.copy()
            T_w_e_above[2, 3] += self.pre_grasp_z_offset

            # alpha = i / n_pre (so the last approach pose stops just
            # before the grasp pose; the first post-grasp pose IS the
            # grasp pose, no overlap).
            for i in range(n_pre):
                alpha = i / n_pre
                T_w_e_i = T_w_e_grasp.copy()
                T_w_e_i[:3, 3] = (
                    (1 - alpha) * T_w_e_above[:3, 3]
                    + alpha * T_w_e_grasp[:3, 3]
                )
                demo_sample["T_w_es"].append(T_w_e_i)
                demo_sample["grips"].append(1.0)  # gripper open during approach
                demo_sample["pcds"].append(pre_pcd_world)

        # ----- Post-grasp (trajectory) phase -----
        for t in wp_idx:
            self.mj_data.qpos[qpos_adr:qpos_adr + 3] = positions[t]
            self.mj_data.qpos[qpos_adr + 3:qpos_adr + 7] = quaternions[t]
            self.mj_data.qvel[dof_adr:dof_adr + 6] = 0.0
            mujoco.mj_forward(self.mj_model, self.mj_data)

            T_w_e = self._T_w_e_from_object(positions[t], quaternions[t])
            demo_sample["T_w_es"].append(T_w_e)
            # Gripper closed: 0.0. Pre-grasp → post-grasp gives the
            # 1.0 → 0.0 transition the model expects at the grasp moment.
            demo_sample["grips"].append(0.0 if n_pre > 0 else 1.0)
            demo_sample["pcds"].append(self._sample_pcd(T_w_e=None))

        # ----- Post-place (release) phase -----
        # Object frozen at the demo's last (goal) pose, virtual EE
        # *stationary* at the goal pose, ``grip=1.0``. Adds the 0→1 grip
        # transition that RLBench pick-and-place demos have at the
        # placement keyframe. Stationary (rather than retreating) because
        # RLBench releases happen in place — the EE is at the goal when
        # the gripper opens; any retreat is a separate post-release
        # phase. ``post_place_z_offset`` is retained for the (optional)
        # final retreat slot only — set to 0 to disable retreat entirely.
        n_post_place = self.post_place_n_wp
        if n_post_place > 0:
            self.mj_data.qpos[qpos_adr:qpos_adr + 3] = positions[wp_idx[-1]]
            self.mj_data.qpos[qpos_adr + 3:qpos_adr + 7] = quaternions[wp_idx[-1]]
            self.mj_data.qvel[dof_adr:dof_adr + 6] = 0.0
            mujoco.mj_forward(self.mj_model, self.mj_data)
            place_pcd_world = self._sample_pcd(T_w_e=None)

            T_w_e_goal = self._T_w_e_from_object(
                positions[wp_idx[-1]], quaternions[wp_idx[-1]]
            )

            # All release frames stationary at goal with grip=1.0,
            # except optionally the very last frame which retreats by
            # ``post_place_z_offset`` so the heuristic has a way to
            # distinguish "released and waiting" from "fully done".
            for i in range(n_post_place):
                T_w_e_i = T_w_e_goal.copy()
                if (i == n_post_place - 1) and self.post_place_z_offset > 0:
                    T_w_e_i[2, 3] += self.post_place_z_offset
                demo_sample["T_w_es"].append(T_w_e_i)
                demo_sample["grips"].append(1.0)  # gripper open after release
                demo_sample["pcds"].append(place_pcd_world)

        cond_demo = sample_to_cond_demo(
            demo_sample, self.num_traj_wp, num_points=self.num_total_points
        )

        # Retain the pre-remap input so callers (e.g. the visualizer) can
        # diff what we sent against what ``sample_to_cond_demo`` returned.
        # The binary's keyframe heuristic does not respect identity even
        # when ``len(demo_sample) == num_traj_wp``.
        self._last_demo_sample = demo_sample

        return cond_demo

    def reset(self, initial_pos: np.ndarray, initial_quat: np.ndarray):
        self.pos = initial_pos.copy()
        self.quat = initial_quat.copy()
        self._action_buffer = []
        self._grip_buffer = []
        self._T_w_e_planning = None

    def _T_w_e_from_object(self, object_pos: np.ndarray, object_quat: np.ndarray) -> np.ndarray:
        return _pos_quat_to_T(object_pos, object_quat) @ self._T_obj_e

    def get_action(self, observation: dict) -> Tuple[np.ndarray, np.ndarray]:
        if self.model is None:
            raise RuntimeError("Instant Policy model not loaded.")
        if self.full_sample is None:
            raise RuntimeError("Demo not loaded. Call load_demo() first.")

        if len(self._action_buffer) == 0:
            T_w_e = self._T_w_e_from_object(
                observation["object_pos"], observation["object_quat"]
            )
            self._T_w_e_planning = T_w_e

            pcd_local = self._sample_pcd(T_w_e=T_w_e)
            self.full_sample["live"]["obs"] = [pcd_local]
            # At inference the virtual EE is already rigidly bound to the
            # object — that's the "post-grasp" state. Report grip=0
            # (closed) so the model interprets the live frame as
            # post-grasp; with no pre-grasp, the demo never had a grip
            # transition so we keep the legacy ``1.0``.
            self.full_sample["live"]["grips"] = [
                0.0 if self.pre_grasp_n_wp > 0 else 1.0
            ]
            self.full_sample["live"]["T_w_es"] = [T_w_e]

            actions, grips = self.model.predict_actions(self.full_sample)

            n = min(self.execution_horizon, len(actions), len(grips))
            self._action_buffer = [np.asarray(actions[i]) for i in range(n)]
            self._grip_buffer = [float(grips[i]) for i in range(n)]

        delta_T = self._action_buffer.pop(0)
        _grip = self._grip_buffer.pop(0)

        # Actions are relative to ``T_w_e_planning`` (the EE pose at the
        # last re-plan), not to the current pose. Apply to the stored one.
        T_w_e_target = self._T_w_e_planning @ delta_T
        T_w_obj_target = T_w_e_target @ self._T_e_obj

        self.pos, self.quat = _T_to_pos_quat(T_w_obj_target)
        return self.pos.copy(), self.quat.copy()

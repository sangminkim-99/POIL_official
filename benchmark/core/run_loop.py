"""Task-agnostic episode runners and force-PD controller.

Two control modes are supported via ``dof_mode``:

* ``"free"`` — controlled body has a free joint (6-DOF). Standard force-PD
  on translation + torque-PD on rotation. Used by the rigid-body tasks
  (insertion, faucet).
* ``"translation"`` — controlled body has 3 slide joints (cloth particle).
  Force-PD on translation only; rotation DOFs do not exist so the orientation
  half of the policy output is ignored.
"""

from typing import Callable, Dict, List, Optional, Tuple
import numpy as np
import mujoco

from benchmark.core.observation import build_observation
from benchmark.core.metrics import compute_metrics
from poil.bcsdm.rigid_body import quat_multiply, quat_to_rotmat, slerp


# ---- Force-based PD controller ------------------------------------------- #

DEFAULT_KP_LIN = 10.0     # N/m
DEFAULT_KD_LIN = 20.0
DEFAULT_KP_ROT = 0.1      # N·m/rad
DEFAULT_KD_ROT = 0.03
MAX_FORCE = 40.0
MAX_TORQUE = 1.5


# Soft-low gain set used by default for Instant Policy. The default
# DEFAULT_KD_* values above are heavily overdamped for low-inertia free
# bodies (e.g. tape mass=0.06 kg → critical Kd ≈ 1.5 vs default 20 = 13×
# critical), which makes the body lag a moving setpoint by ~v/Kp and
# perturbs the policy's closed loop enough to drive it into runaway
# rotation commands. The values below are near-critical damping for
# typical free-body inertias and let the slerp + velocity FF in
# run_episode do the trajectory tracking with the PD just nudging
# residual error. Validated on tape_insertion (chamfer reaches teleport
# parity) — see benchmark/scripts/simple_pd_instant_policy.py.
INSTANT_POLICY_PD_GAINS = dict(
    kp_lin=50.0, kd_lin=3.0,
    kp_rot=0.1, kd_rot=0.005,
    max_force=50.0, max_torque=1.0,
)


def pd_gains_for_policy(policy) -> dict:
    """Pick the default PD gains based on policy type. Used as the
    fallback when a task calls run_episode without an explicit
    ``pd_gains`` dict. Class-name check (instead of isinstance) avoids
    a circular import with the adapter module."""
    if type(policy).__name__ == "InstantPolicyAdapter":
        return dict(INSTANT_POLICY_PD_GAINS)
    return {}


def _quat_error_axis_angle(des_quat: np.ndarray, cur_quat: np.ndarray) -> np.ndarray:
    cur_inv = cur_quat.copy()
    cur_inv[1:] *= -1
    q_err = quat_multiply(des_quat, cur_inv)
    if q_err[0] < 0:
        q_err = -q_err
    w = max(min(q_err[0], 1.0), -1.0)
    angle = 2.0 * np.arccos(w)
    sin_half = np.sqrt(max(1.0 - w * w, 0.0))
    if sin_half < 1e-8:
        return np.zeros(3)
    axis = q_err[1:] / sin_half
    return axis * angle


def compute_pd_wrench(
    cur_pos, cur_quat, cur_vel, cur_omega_local,
    des_pos, des_quat,
    des_vel=None, des_omega_world=None,
    *,
    kp_lin=DEFAULT_KP_LIN, kd_lin=DEFAULT_KD_LIN,
    kp_rot=DEFAULT_KP_ROT, kd_rot=DEFAULT_KD_ROT,
    max_force=MAX_FORCE, max_torque=MAX_TORQUE,
):
    """PD + velocity feedforward wrench. Returns (force_world, torque_local)."""
    if des_vel is None:
        des_vel = np.zeros(3)
    if des_omega_world is None:
        des_omega_world = np.zeros(3)

    pos_err = des_pos - cur_pos
    force_world = kp_lin * pos_err + kd_lin * (des_vel - cur_vel)

    rot_err_world = _quat_error_axis_angle(des_quat, cur_quat)
    R_body_to_world = quat_to_rotmat(cur_quat)
    rot_err_local = R_body_to_world.T @ rot_err_world
    des_omega_local = R_body_to_world.T @ des_omega_world
    torque_local = kp_rot * rot_err_local + kd_rot * (des_omega_local - cur_omega_local)

    f_norm = np.linalg.norm(force_world)
    if f_norm > max_force:
        force_world = force_world * (max_force / f_norm)
    t_norm = np.linalg.norm(torque_local)
    if t_norm > max_torque:
        torque_local = torque_local * (max_torque / t_norm)
    return force_world, torque_local


# ---- DOF-mode adapters --------------------------------------------------- #
# Each mode bundles the addr lookups, state read/write, and force application.
# This keeps the episode loops free of joint-type branching.

class _DofModeBase:
    # PD-driven modes (free, translation): the body's actual pose tracks
    # the commanded target tightly via PD wrench, so resyncing the
    # policy's integrated state to actual_pos each step keeps it grounded
    # in reality. mocap_weld overrides to False because the welded body
    # is intentionally allowed to lag the mocap target -- if we resync
    # the policy's self.pos to the lagging actual_pos, the mocap target
    # only ever sits ~v*dt ahead of the body and the soft weld can't
    # build enough force to overcome gravity / contact drag. CVF in the
    # policy still closes the loop on actual state via the keypoint
    # observation.
    resync_policy_state_to_actual: bool = True

    def __init__(self, model, body_name: str):
        self.body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)

    def set_mocap_target(self, data, pos, quat):
        """No-op for PD-driven modes; mocap_weld overrides to write the
        mocap target each step. Called by run loops alongside ``apply_pd``
        so a single loop body works for both control flavours."""
        pass


class _FreeJointMode(_DofModeBase):
    """6-DOF free joint: standard mug/faucet pattern."""
    def __init__(self, model, body_name):
        super().__init__(model, body_name)
        jnt_id = model.body_jntadr[self.body_id]
        if model.jnt_type[jnt_id] != mujoco.mjtJoint.mjJNT_FREE:
            raise ValueError("body %r expected free joint, got type %d"
                             % (body_name, int(model.jnt_type[jnt_id])))
        self.qpos_adr = int(model.jnt_qposadr[jnt_id])
        self.dof_adr = int(model.jnt_dofadr[jnt_id])

    def set_pose(self, model, data, pos, quat):
        data.qpos[self.qpos_adr:self.qpos_adr + 3] = pos
        data.qpos[self.qpos_adr + 3:self.qpos_adr + 7] = quat
        data.qvel[self.dof_adr:self.dof_adr + 6] = 0.0

    def read_pose_and_velocity(self, model, data):
        pos = data.qpos[self.qpos_adr:self.qpos_adr + 3].copy()
        quat = data.qpos[self.qpos_adr + 3:self.qpos_adr + 7].copy()
        v = data.qvel[self.dof_adr:self.dof_adr + 3].copy()
        omega = data.qvel[self.dof_adr + 3:self.dof_adr + 6].copy()
        return pos, quat, v, omega

    def apply_pd(self, data, force, torque):
        data.qfrc_applied[self.dof_adr:self.dof_adr + 3] = force
        data.qfrc_applied[self.dof_adr + 3:self.dof_adr + 6] = torque


class _TranslationMode(_DofModeBase):
    """3-DOF translation (3 consecutive slide joints), e.g. flexcomp cloth vertex.

    The body has no rotational DOFs; ``set_pose`` only writes position. World
    pose is read via ``data.xpos/xquat`` (so ``quat`` reports identity)."""
    def __init__(self, model, body_name):
        super().__init__(model, body_name)
        jnt_id = int(model.body_jntadr[self.body_id])
        # Expect 3 consecutive slide joints.
        for k in range(3):
            if model.jnt_type[jnt_id + k] != mujoco.mjtJoint.mjJNT_SLIDE:
                raise ValueError(
                    "body %r expected 3 slide joints for translation mode"
                    % body_name
                )
        self.qpos_adr = int(model.jnt_qposadr[jnt_id])
        self.dof_adr = int(model.jnt_dofadr[jnt_id])
        # Slide qpos is offset from rest. Cache rest pose so we can write
        # absolute world positions.
        # Slide qpos is offset from rest. At qpos=0 the body sits at its rest
        # world pos, which we cache from a fresh tmp_data.
        tmp_data = mujoco.MjData(model)
        mujoco.mj_forward(model, tmp_data)
        self.rest_pos = tmp_data.xpos[self.body_id].copy()

    def set_pose(self, model, data, pos, quat):
        data.qpos[self.qpos_adr:self.qpos_adr + 3] = pos - self.rest_pos
        data.qvel[self.dof_adr:self.dof_adr + 3] = 0.0

    def read_pose_and_velocity(self, model, data):
        pos = data.xpos[self.body_id].copy()
        quat = data.xquat[self.body_id].copy()
        v = data.qvel[self.dof_adr:self.dof_adr + 3].copy()
        omega = np.zeros(3)
        return pos, quat, v, omega

    def apply_pd(self, data, force, torque):
        data.qfrc_applied[self.dof_adr:self.dof_adr + 3] = force


class _MocapWeldMode(_DofModeBase):
    """6-DOF free-jointed body driven through a soft mocap weld.

    The free body (``body_name``) is welded to a mocap body
    (``mocap_body_name``); writing ``data.mocap_pos`` / ``mocap_quat``
    each step pulls the welded body toward the target via a soft weld
    (``weld_name``). Inactive in the XML so the interactive viewer
    leaves the body free for mouse drag; we activate it on
    ``set_pose``.

    Use this mode when direct ``qfrc_applied`` would shock a chain
    of soft constraints attached to the body (e.g. a 20-segment cable
    rooted at the controlled body): the soft weld lets contact
    reactions on downstream bodies win the solver priority fight
    instead of plowing through. Demo generation must drive the body
    via the same mocap+weld so eval and demo see matching coupling
    dynamics.
    """

    resync_policy_state_to_actual = False

    def __init__(self, model, body_name, mocap_body_name, weld_name):
        super().__init__(model, body_name)
        jnt_id = int(model.body_jntadr[self.body_id])
        if model.jnt_type[jnt_id] != mujoco.mjtJoint.mjJNT_FREE:
            raise ValueError(
                "body %r expected free joint for mocap_weld, got type %d"
                % (body_name, int(model.jnt_type[jnt_id]))
            )
        self.qpos_adr = int(model.jnt_qposadr[jnt_id])
        self.dof_adr = int(model.jnt_dofadr[jnt_id])

        mocap_body_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_BODY, mocap_body_name
        )
        if mocap_body_id < 0:
            raise ValueError("mocap body %r not found" % mocap_body_name)
        self.mocap_idx = int(model.body_mocapid[mocap_body_id])
        if self.mocap_idx < 0:
            raise ValueError("body %r is not a mocap body" % mocap_body_name)

        self.weld_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_EQUALITY, weld_name
        )
        if self.weld_id < 0:
            raise ValueError("equality %r not found" % weld_name)

    def set_pose(self, model, data, pos, quat):
        # Seed both the mocap target and the welded body's qpos, then
        # activate the weld so it pulls the body toward the mocap
        # from frame 1.
        data.mocap_pos[self.mocap_idx] = pos
        data.mocap_quat[self.mocap_idx] = quat
        data.qpos[self.qpos_adr:self.qpos_adr + 3] = pos
        data.qpos[self.qpos_adr + 3:self.qpos_adr + 7] = quat
        data.qvel[self.dof_adr:self.dof_adr + 6] = 0.0
        data.eq_active[self.weld_id] = 1

    def read_pose_and_velocity(self, model, data):
        pos = data.qpos[self.qpos_adr:self.qpos_adr + 3].copy()
        quat = data.qpos[self.qpos_adr + 3:self.qpos_adr + 7].copy()
        v = data.qvel[self.dof_adr:self.dof_adr + 3].copy()
        omega = data.qvel[self.dof_adr + 3:self.dof_adr + 6].copy()
        return pos, quat, v, omega

    def apply_pd(self, data, force, torque):
        # Position control happens at the mocap target via the soft
        # weld constraint -- writing qfrc_applied here would shock the
        # cable's ball-joint chain and reproduce the original
        # FactorizeHessian rank-deficient divergence.
        pass

    def set_mocap_target(self, data, pos, quat):
        data.mocap_pos[self.mocap_idx] = pos
        data.mocap_quat[self.mocap_idx] = quat


def _make_dof_mode(model, body_name: str, dof_mode: str,
                   *, mocap_body_name=None, weld_name=None):
    if dof_mode == "free":
        return _FreeJointMode(model, body_name)
    if dof_mode == "translation":
        return _TranslationMode(model, body_name)
    if dof_mode == "mocap_weld":
        if mocap_body_name is None or weld_name is None:
            raise ValueError(
                "dof_mode='mocap_weld' requires mocap_body_name and weld_name"
            )
        return _MocapWeldMode(model, body_name, mocap_body_name, weld_name)
    raise ValueError("Unknown dof_mode: %r" % dof_mode)


# ---- Episode runners ----------------------------------------------------- #

PoseFn = Callable[[object, object], Tuple[np.ndarray, np.ndarray]]
KeypointFn = Callable[[object, object], Dict[str, np.ndarray]]
SuccessFn = Callable[[np.ndarray, np.ndarray], bool]


def _record_keypoints_step(rec_keypoints, kps, keypoint_names):
    for name in keypoint_names:
        rec_keypoints[name].append(kps[name].copy())


def _print_per_kp_distances(kps_array, goal_keypoints, keypoint_names):
    """Per-kp final-distance printout for the viewer runner. Lets a
    user diagnose why a visually-good drape was flagged FAIL: e.g.
    the handle kp is the only one over its threshold."""
    dists = np.linalg.norm(kps_array - goal_keypoints, axis=1)
    parts = ["%s=%.4f" % (name, d) for name, d in zip(keypoint_names, dists)]
    # ``flush=True`` is critical when this runs under ``conda run`` --
    # subprocess piping leaves stdout block-buffered and prints would
    # otherwise only surface after process exit.
    print("      per-kp dist: %s  | mean=%.4f"
          % ("  ".join(parts), float(dists.mean())),
          flush=True)


def run_episode(
    policy, model, data, start_pos, start_quat, goal_keypoints,
    *,
    body_name: str,
    dof_mode: str = "free",
    mocap_body_name: Optional[str] = None,
    weld_name: Optional[str] = None,
    pose_fn: PoseFn,
    keypoint_names: List[str],
    keypoint_fn: KeypointFn,
    success_fn: SuccessFn,
    dt: float = 0.005,
    max_steps: int = 2000,
    pd_gains: Optional[Dict[str, float]] = None,
    settle_steps: int = 0,
    prepare_state_fn: Optional[Callable] = None,
    robot_keypoint_names: Optional[List[str]] = None,
    robot_keypoint_fn: Optional[KeypointFn] = None,
    object_keypoint_names: Optional[List[str]] = None,
    object_keypoint_fn: Optional[KeypointFn] = None,
    velocity_control: bool = False,
    max_lin_vel: Optional[float] = None,
    max_ang_vel: Optional[float] = None,
):
    """Synchronous force-PD eval loop.

    ``settle_steps`` is for deformable tasks: physics is stepped that many
    times before the policy starts (so the cloth can rest on the floor).

    ``prepare_state_fn(model, data, start_pos, start_quat)`` runs after
    ``ctrl.set_pose`` but before ``mj_forward``. Tasks with auxiliary joints
    coupled to the controlled body (e.g. the faucet's hinge, welded to the
    gripper proxy) use it to write those joints' qpos so the constraint
    solver doesn't have to absorb a large initial mismatch.

    ``mocap_body_name`` / ``weld_name`` are required when
    ``dof_mode='mocap_weld'``: the body is driven by writing the mocap
    target each step instead of applying ``qfrc_applied`` directly.
    """
    if pd_gains is None:
        pd_gains = pd_gains_for_policy(policy)
    ctrl = _make_dof_mode(model, body_name, dof_mode,
                          mocap_body_name=mocap_body_name, weld_name=weld_name)

    mujoco.mj_resetData(model, data)
    ctrl.set_pose(model, data, start_pos, start_quat)
    if prepare_state_fn is not None:
        prepare_state_fn(model, data, start_pos, start_quat)
    mujoco.mj_forward(model, data)

    for _ in range(settle_steps):
        mujoco.mj_step(model, data)

    # After settle, the controlled body's actual pose may differ from the
    # commanded ``start_pos`` (cloth dropped onto the floor, etc). Read it
    # back so the policy sees the true initial state.
    actual_start_pos, actual_start_quat, _, _ = ctrl.read_pose_and_velocity(model, data)
    policy.reset(actual_start_pos, actual_start_quat)

    rec_positions = [actual_start_pos.copy()]
    rec_quaternions = [actual_start_quat.copy()]
    rec_keypoints = {name: [] for name in keypoint_names}
    _record_keypoints_step(rec_keypoints, keypoint_fn(model, data), keypoint_names)

    policy_dt = getattr(policy, "control_dt", dt)
    steps_per_policy = max(int(round(policy_dt / dt)), 1)

    prev_target_pos = actual_start_pos.copy()
    prev_target_quat = actual_start_quat.copy()
    next_target_pos = actual_start_pos.copy()
    next_target_quat = actual_start_quat.copy()
    des_vel_ff = np.zeros(3)
    des_omega_ff = np.zeros(3)

    for step in range(max_steps):
        sub = step % steps_per_policy
        if sub == 0:
            obs = build_observation(
                model, data, step, dt,
                pose_fn=pose_fn,
                keypoint_names=keypoint_names,
                keypoint_fn=keypoint_fn,
                robot_keypoint_names=robot_keypoint_names,
                robot_keypoint_fn=robot_keypoint_fn,
                object_keypoint_names=object_keypoint_names,
                object_keypoint_fn=object_keypoint_fn,
            )
            prev_target_pos = next_target_pos.copy()
            prev_target_quat = next_target_quat.copy()
            next_target_pos, next_target_quat = policy.get_action(obs)

            des_vel_ff = (next_target_pos - prev_target_pos) / (steps_per_policy * dt)
            des_omega_ff = _quat_error_axis_angle(next_target_quat, prev_target_quat) / (
                steps_per_policy * dt
            )

        alpha = (sub + 1) / steps_per_policy
        des_pos = prev_target_pos + alpha * (next_target_pos - prev_target_pos)
        des_quat = slerp(prev_target_quat, next_target_quat, alpha)

        cur_pos, cur_quat, cur_vel, cur_omega = ctrl.read_pose_and_velocity(model, data)

        if velocity_control and dof_mode == "free":
            # Direct qvel write: body advances at the velocity needed to
            # reach des_pos/des_quat in one dt. Contacts still resolve
            # via mj_step's solver, but with rate-limited velocity to
            # stay below the per-step travel distance the constraint
            # solver can correct (rod radius ~5 mm at dt=5 ms means
            # max_lin_vel ≈ 0.3 m/s is the practical ceiling before
            # tunneling through the rod).
            v_world = (des_pos - cur_pos) / dt
            rot_err_world = _quat_error_axis_angle(des_quat, cur_quat)
            omega_world = rot_err_world / dt
            R_b_w = quat_to_rotmat(cur_quat)
            omega_local = R_b_w.T @ omega_world
            if max_lin_vel is not None:
                n = float(np.linalg.norm(v_world))
                if n > max_lin_vel:
                    v_world = v_world * (max_lin_vel / n)
            if max_ang_vel is not None:
                n = float(np.linalg.norm(omega_local))
                if n > max_ang_vel:
                    omega_local = omega_local * (max_ang_vel / n)
            data.qvel[ctrl.dof_adr:ctrl.dof_adr + 3] = v_world
            data.qvel[ctrl.dof_adr + 3:ctrl.dof_adr + 6] = omega_local
            data.qfrc_applied[ctrl.dof_adr:ctrl.dof_adr + 6] = 0.0
        else:
            force, torque = compute_pd_wrench(
                cur_pos, cur_quat, cur_vel, cur_omega,
                des_pos, des_quat,
                des_vel=des_vel_ff, des_omega_world=des_omega_ff,
                **pd_gains,
            )
            ctrl.apply_pd(data, force, torque)
        ctrl.set_mocap_target(data, des_pos, des_quat)

        mujoco.mj_step(model, data)

        actual_pos, actual_quat, _, _ = ctrl.read_pose_and_velocity(model, data)

        if ctrl.resync_policy_state_to_actual:
            policy.pos = actual_pos.copy()
            policy.quat = actual_quat.copy()

        rec_positions.append(actual_pos)
        rec_quaternions.append(actual_quat)
        kps = keypoint_fn(model, data)
        _record_keypoints_step(rec_keypoints, kps, keypoint_names)

        kps_array = np.stack([kps[name] for name in keypoint_names], axis=0)
        if success_fn(kps_array, goal_keypoints):
            break

    rec_positions = np.array(rec_positions)
    rec_quaternions = np.array(rec_quaternions)
    rec_keypoints = {name: np.array(v) for name, v in rec_keypoints.items()}

    metrics = compute_metrics(rec_positions, rec_keypoints, goal_keypoints, dt, success_fn)
    metrics["trajectory_pos"] = rec_positions
    metrics["trajectory_quat"] = rec_quaternions
    return metrics


def run_episode_async(
    policy, model, data, start_pos, start_quat, goal_keypoints,
    *,
    body_name: str,
    dof_mode: str = "free",
    mocap_body_name: Optional[str] = None,
    weld_name: Optional[str] = None,
    pose_fn: PoseFn,
    keypoint_names: List[str],
    keypoint_fn: KeypointFn,
    success_fn: SuccessFn,
    dt: float = 0.005,
    max_steps: int = 2000,
    pd_gains: Optional[Dict[str, float]] = None,
    settle_steps: int = 0,
    prepare_state_fn: Optional[Callable] = None,
    robot_keypoint_names: Optional[List[str]] = None,
    robot_keypoint_fn: Optional[KeypointFn] = None,
    object_keypoint_names: Optional[List[str]] = None,
    object_keypoint_fn: Optional[KeypointFn] = None,
    velocity_control: bool = False,
    max_lin_vel: Optional[float] = None,
    max_ang_vel: Optional[float] = None,
):
    """Async eval loop: physics on main thread, policy on a worker thread."""
    # velocity_control / max_*_vel are accepted but ignored in async
    # mode (the existing async loop uses compute_pd_wrench only).
    del velocity_control, max_lin_vel, max_ang_vel  # noqa: F841
    import threading
    if pd_gains is None:
        pd_gains = pd_gains_for_policy(policy)
    ctrl = _make_dof_mode(model, body_name, dof_mode,
                          mocap_body_name=mocap_body_name, weld_name=weld_name)

    mujoco.mj_resetData(model, data)
    ctrl.set_pose(model, data, start_pos, start_quat)
    if prepare_state_fn is not None:
        prepare_state_fn(model, data, start_pos, start_quat)
    mujoco.mj_forward(model, data)
    for _ in range(settle_steps):
        mujoco.mj_step(model, data)
    actual_start_pos, actual_start_quat, _, _ = ctrl.read_pose_and_velocity(model, data)
    policy.reset(actual_start_pos, actual_start_quat)

    data_ctrl = mujoco.MjData(model)
    data_ctrl.qpos[:] = data.qpos[:]
    data_ctrl.qvel[:] = data.qvel[:]
    mujoco.mj_forward(model, data_ctrl)
    if hasattr(policy, "set_physics"):
        policy.set_physics(model, data_ctrl)

    rec_positions = [actual_start_pos.copy()]
    rec_quaternions = [actual_start_quat.copy()]
    rec_keypoints = {name: [] for name in keypoint_names}
    _record_keypoints_step(rec_keypoints, keypoint_fn(model, data), keypoint_names)

    state_lock = threading.Lock()
    shared_qpos = np.array(data.qpos, copy=True)
    shared_qvel = np.array(data.qvel, copy=True)
    shared_step = [0]

    target_lock = threading.Lock()
    target_pos = np.array(actual_start_pos, copy=True)
    target_quat = np.array(actual_start_quat, copy=True)

    stop_event = threading.Event()
    ctrl_error = [None]

    def controller_loop():
        nonlocal target_pos, target_quat
        try:
            while not stop_event.is_set():
                with state_lock:
                    qpos_snap = shared_qpos.copy()
                    qvel_snap = shared_qvel.copy()
                    step_snap = shared_step[0]

                data_ctrl.qpos[:] = qpos_snap
                data_ctrl.qvel[:] = qvel_snap
                mujoco.mj_forward(model, data_ctrl)

                obs = build_observation(
                    model, data_ctrl, step_snap, dt,
                    pose_fn=pose_fn,
                    keypoint_names=keypoint_names,
                    keypoint_fn=keypoint_fn,
                    robot_keypoint_names=robot_keypoint_names,
                    robot_keypoint_fn=robot_keypoint_fn,
                    object_keypoint_names=object_keypoint_names,
                    object_keypoint_fn=object_keypoint_fn,
                )
                if ctrl.resync_policy_state_to_actual:
                    if hasattr(policy, "pos"):
                        policy.pos = obs["object_pos"].copy()
                    if hasattr(policy, "quat"):
                        policy.quat = obs["object_quat"].copy()

                des_pos, des_quat = policy.get_action(obs)

                new_pos = np.asarray(des_pos, dtype=float).copy()
                new_quat = np.asarray(des_quat, dtype=float).copy()
                with target_lock:
                    target_pos = new_pos
                    target_quat = new_quat
        except Exception as e:
            ctrl_error[0] = e
            stop_event.set()

    ctrl_thread = threading.Thread(target=controller_loop, daemon=True)
    ctrl_thread.start()

    try:
        for step in range(max_steps):
            with target_lock:
                t_pos = target_pos.copy()
                t_quat = target_quat.copy()

            cur_pos, cur_quat, cur_vel, cur_omega = ctrl.read_pose_and_velocity(model, data)

            force, torque = compute_pd_wrench(
                cur_pos, cur_quat, cur_vel, cur_omega,
                t_pos, t_quat,
                des_vel=None, des_omega_world=None,
                **pd_gains,
            )
            ctrl.apply_pd(data, force, torque)
            ctrl.set_mocap_target(data, t_pos, t_quat)
            mujoco.mj_step(model, data)

            with state_lock:
                shared_qpos[:] = data.qpos[:]
                shared_qvel[:] = data.qvel[:]
                shared_step[0] = step

            actual_pos, actual_quat, _, _ = ctrl.read_pose_and_velocity(model, data)
            rec_positions.append(actual_pos)
            rec_quaternions.append(actual_quat)
            kps = keypoint_fn(model, data)
            _record_keypoints_step(rec_keypoints, kps, keypoint_names)

            kps_array = np.stack([kps[name] for name in keypoint_names], axis=0)
            if success_fn(kps_array, goal_keypoints):
                break

            if ctrl_error[0] is not None:
                break
    finally:
        stop_event.set()
        ctrl_thread.join(timeout=5.0)

    if ctrl_error[0] is not None:
        raise ctrl_error[0]

    rec_positions = np.array(rec_positions)
    rec_quaternions = np.array(rec_quaternions)
    rec_keypoints = {name: np.array(v) for name, v in rec_keypoints.items()}

    metrics = compute_metrics(rec_positions, rec_keypoints, goal_keypoints, dt, success_fn)
    metrics["trajectory_pos"] = rec_positions
    metrics["trajectory_quat"] = rec_quaternions
    return metrics


def run_episode_with_viewer(
    policy, model, data, start_poses, goal_keypoints,
    *,
    body_name: str,
    dof_mode: str = "free",
    mocap_body_name: Optional[str] = None,
    weld_name: Optional[str] = None,
    pose_fn: PoseFn,
    keypoint_names: List[str],
    keypoint_fn: KeypointFn,
    success_fn: SuccessFn,
    dt: float = 0.005,
    max_steps: int = 2000,
    pd_gains: Optional[Dict[str, float]] = None,
    settle_steps: int = 0,
    repeat: int = 1,
    demo: Optional[dict] = None,
    prepare_state_fn: Optional[Callable] = None,
    robot_keypoint_names: Optional[List[str]] = None,
    robot_keypoint_fn: Optional[KeypointFn] = None,
    object_keypoint_names: Optional[List[str]] = None,
    object_keypoint_fn: Optional[KeypointFn] = None,
    velocity_control: bool = False,
    max_lin_vel: Optional[float] = None,
    max_ang_vel: Optional[float] = None,
):
    """Same as ``run_episode`` but drives a passive viewer.

    ``start_poses`` is a list of ``(start_pos, start_quat)`` tuples; each
    cycle plays every pose once (in order). With ``repeat > 1`` the entire
    list is cycled that many times; ``repeat == 0`` loops until the user
    closes the viewer. If ``demo`` is given, ``policy.load_demo(demo)`` is
    called before each episode.
    """
    import time
    import mujoco.viewer
    if pd_gains is None:
        pd_gains = pd_gains_for_policy(policy)
    ctrl = _make_dof_mode(model, body_name, dof_mode,
                          mocap_body_name=mocap_body_name, weld_name=weld_name)

    with mujoco.viewer.launch_passive(model, data) as viewer:
        cycle = 0
        while viewer.is_running():
            if repeat > 0 and cycle >= repeat:
                break
            cycle += 1

            for ep_idx, (start_pos, start_quat) in enumerate(start_poses):
                if not viewer.is_running():
                    break
                if repeat != 1 or len(start_poses) > 1:
                    label = "ep %d/%d" % (ep_idx + 1, len(start_poses))
                    if repeat == 0:
                        prefix = "cycle %d, " % cycle
                    elif repeat == 1:
                        prefix = ""
                    else:
                        prefix = "cycle %d/%d, " % (cycle, repeat)
                    print("  " + prefix + label)

                if demo is not None:
                    policy.load_demo(demo)

                mujoco.mj_resetData(model, data)
                ctrl.set_pose(model, data, start_pos, start_quat)
                if prepare_state_fn is not None:
                    prepare_state_fn(model, data, start_pos, start_quat)
                mujoco.mj_forward(model, data)
                for _ in range(settle_steps):
                    mujoco.mj_step(model, data)
                actual_start_pos, actual_start_quat, _, _ = ctrl.read_pose_and_velocity(model, data)
                policy.reset(actual_start_pos, actual_start_quat)

                policy_dt = getattr(policy, "control_dt", dt)
                steps_per_policy = max(int(round(policy_dt / dt)), 1)
                prev_target_pos = actual_start_pos.copy()
                prev_target_quat = actual_start_quat.copy()
                next_target_pos = actual_start_pos.copy()
                next_target_quat = actual_start_quat.copy()
                des_vel_ff = np.zeros(3)
                des_omega_ff = np.zeros(3)

                for step in range(max_steps):
                    if not viewer.is_running():
                        break

                    sub = step % steps_per_policy
                    if sub == 0:
                        obs = build_observation(
                            model, data, step, dt,
                            pose_fn=pose_fn,
                            keypoint_names=keypoint_names,
                            keypoint_fn=keypoint_fn,
                            robot_keypoint_names=robot_keypoint_names,
                            robot_keypoint_fn=robot_keypoint_fn,
                            object_keypoint_names=object_keypoint_names,
                            object_keypoint_fn=object_keypoint_fn,
                        )
                        prev_target_pos = next_target_pos.copy()
                        prev_target_quat = next_target_quat.copy()
                        next_target_pos, next_target_quat = policy.get_action(obs)

                        des_vel_ff = (next_target_pos - prev_target_pos) / (steps_per_policy * dt)
                        des_omega_ff = _quat_error_axis_angle(next_target_quat, prev_target_quat) / (
                            steps_per_policy * dt
                        )

                    alpha = (sub + 1) / steps_per_policy
                    des_pos = prev_target_pos + alpha * (next_target_pos - prev_target_pos)
                    des_quat = slerp(prev_target_quat, next_target_quat, alpha)

                    cur_pos, cur_quat, cur_vel, cur_omega = ctrl.read_pose_and_velocity(model, data)
                    if velocity_control and dof_mode == "free":
                        v_world = (des_pos - cur_pos) / dt
                        rot_err_world = _quat_error_axis_angle(des_quat, cur_quat)
                        omega_world = rot_err_world / dt
                        R_b_w = quat_to_rotmat(cur_quat)
                        omega_local = R_b_w.T @ omega_world
                        if max_lin_vel is not None:
                            n = float(np.linalg.norm(v_world))
                            if n > max_lin_vel:
                                v_world = v_world * (max_lin_vel / n)
                        if max_ang_vel is not None:
                            n = float(np.linalg.norm(omega_local))
                            if n > max_ang_vel:
                                omega_local = omega_local * (max_ang_vel / n)
                        data.qvel[ctrl.dof_adr:ctrl.dof_adr + 3] = v_world
                        data.qvel[ctrl.dof_adr + 3:ctrl.dof_adr + 6] = omega_local
                        data.qfrc_applied[ctrl.dof_adr:ctrl.dof_adr + 6] = 0.0
                    else:
                        force, torque = compute_pd_wrench(
                            cur_pos, cur_quat, cur_vel, cur_omega, des_pos, des_quat,
                            des_vel=des_vel_ff, des_omega_world=des_omega_ff,
                            **pd_gains,
                        )
                        ctrl.apply_pd(data, force, torque)
                    ctrl.set_mocap_target(data, des_pos, des_quat)
                    mujoco.mj_step(model, data)

                    actual_pos, actual_quat, _, _ = ctrl.read_pose_and_velocity(model, data)
                    if ctrl.resync_policy_state_to_actual:
                        policy.pos = actual_pos.copy()
                        policy.quat = actual_quat.copy()

                    viewer.sync()
                    time.sleep(dt)

                    kps = keypoint_fn(model, data)
                    kps_array = np.stack([kps[name] for name in keypoint_names], axis=0)
                    if step % 100 == 0:
                        print("    step %d" % step, flush=True)
                        _print_per_kp_distances(kps_array, goal_keypoints, keypoint_names)
                    if success_fn(kps_array, goal_keypoints):
                        print("    SUCCESS at step %d" % step, flush=True)
                        _print_per_kp_distances(kps_array, goal_keypoints, keypoint_names)
                        for _ in range(40):
                            if not viewer.is_running():
                                break
                            viewer.sync()
                            time.sleep(dt)
                        break
                else:
                    # Loop exhausted max_steps without success.
                    final_kps = keypoint_fn(model, data)
                    final_kps_arr = np.stack(
                        [final_kps[name] for name in keypoint_names], axis=0
                    )
                    print("    TIMEOUT at step %d" % max_steps, flush=True)
                    _print_per_kp_distances(final_kps_arr, goal_keypoints, keypoint_names)

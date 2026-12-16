"""Base MuJoCo robot controller with grasp FSM.

Robot-agnostic controller that handles:
  - Joint/actuator ID lookup from RobotConfig
  - FSM: IDLE -> PREGRASP -> GRASP -> MOVE
  - Position control with gravity compensation
  - Jacobian-based velocity IK
  - ZMQ/LCM message handling

Subclasses implement gripper-specific methods:
  _setup_gripper, _open_gripper, _close_gripper, _get_gripper_width
"""

import threading
import time
from abc import ABC, abstractmethod

import mujoco
import numpy as np

from poil.transport.messages.grasp_command_t import grasp_command_t
from poil.transport.messages.grasp_done_t import grasp_done_t
from poil.transport.messages.gripper_command_t import gripper_command_t
from poil.transport.messages.joint_state_t import joint_state_t

from poil.sim.robots.base import RobotConfig

# FSM states
IDLE = "IDLE"
PREGRASP = "PREGRASP"
GRASP = "GRASP"
CLOSING = "CLOSING"
MOVE = "MOVE"
RETURN_HOME = "RETURN_HOME"  # drive arm back to initial_arm_q, release gripper
HOLD = "HOLD"                # converged: stay at the goal, keep holding


class MuJoCoBaseController(ABC):
    """Base controller for a robot arm in MuJoCo with a grasp FSM + velocity control."""

    # Convergence threshold for position moves (radians)
    _POSITION_THRESHOLD = 0.02
    # Max position error clamp (radians) — limits torque spike
    _MAX_POS_ERROR = 0.5
    # Max joint speed for position moves (rad/s). Because _set_arm_ctrl
    # clips ctrl to q_cur ± v_max*dt, the actuator's steady-state gap
    # (and thus tracking velocity) scales with dt. 12 rad/s keeps
    # max_delta ≈ 0.06 rad at 200 Hz control (matching the old 50 Hz
    # behavior at 3 rad/s that grasps were tuned for).
    _MAX_JOINT_SPEED = 12.0
    # Max joint acceleration (rad/s^2) for the MOVE velocity reference. The DLS-IK
    # command dq can jump tick-to-tick (twist changes, near-singular directions);
    # bounding how fast dq may change gives the reference FINITE acceleration, so
    # no velocity step (= infinite accel = jerk/"teleport") reaches the grasped
    # object. Larger = snappier but jerkier; ~20 keeps carry smooth yet responsive.
    _MAX_JOINT_ACCEL = 20.0
    # Calm retract speed for RETURN_HOME (rad/s). The default 12 rad/s snaps the
    # arm home almost instantly once BCSDM converges; 1.5 rad/s reads as a
    # deliberate "done" retract.
    _RETURN_HOME_SPEED = 1.5

    # ── GRASP phase: straight-line Cartesian descent (pregrasp -> grasp) ──
    # Joint-space interpolation to the grasp config can take a curved EE path
    # that jams into the object; instead descend in task space along the
    # approach axis toward the FK pose of q_grasp, then close.
    _GRASP_POS_TOL = 0.006     # m   reach tolerance to trigger CLOSING
    _GRASP_ROT_TOL = 0.10      # rad reach tolerance (orientation)
    _GRASP_TIMEOUT = 4.0       # s   close anyway if contact stalls us short
    _GRASP_KP_POS = 3.0
    _GRASP_KP_ROT = 2.5
    _GRASP_V_MAX = 0.10        # m/s
    _GRASP_W_MAX = 1.2         # rad/s
    _GRASP_DAMPING = 0.05      # DLS lambda

    def __init__(
        self,
        robot_config: RobotConfig,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        transport,
        max_joint_vel: float = 1.0,
        damping: float = 0.05,
        stale_timeout: float = 0.2,
        kp: float | None = None,
        kd: float | None = None,
        singularity_threshold: float = 0.05,
        nullspace_gain: float = 0.5,
        pregrasp_speed: float | None = None,
        pregrasp_duration: float | None = None,
        pregrasp_dwell: float = 0.0,
        grasp_v_max: float | None = None,
        grasp_w_max: float | None = None,
    ):
        self.robot_config = robot_config
        self.model = model
        self.data = data
        self._transport = transport
        self.max_joint_vel = max_joint_vel
        self.damping = damping
        self.stale_timeout = stale_timeout
        self.singularity_threshold = singularity_threshold
        self.nullspace_gain = nullspace_gain
        self._velocity_lookahead = robot_config.velocity_lookahead
        self._pregrasp_speed = (
            float(pregrasp_speed) if pregrasp_speed is not None else self._MAX_JOINT_SPEED
        )
        self._pregrasp_duration = (
            float(pregrasp_duration) if pregrasp_duration is not None else None
        )
        self._pregrasp_dwell = float(pregrasp_dwell)
        self._grasp_v_max = (
            float(grasp_v_max) if grasp_v_max is not None else self._GRASP_V_MAX
        )
        self._grasp_w_max = (
            float(grasp_w_max) if grasp_w_max is not None else self._GRASP_W_MAX
        )

        # ── Look up arm joint IDs ──
        self._joint_ids = []
        for name in robot_config.arm_joint_names:
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if jid == -1:
                raise ValueError(f"Joint {name!r} not found in model")
            self._joint_ids.append(jid)

        # ── Look up arm actuator IDs ──
        self._arm_actuator_ids = []
        for name in robot_config.arm_actuator_names:
            aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
            if aid == -1:
                raise ValueError(f"Actuator {name!r} not found in model")
            self._arm_actuator_ids.append(aid)

        # ── Look up gripper joint IDs ──
        self._gripper_joint_ids = []
        for name in robot_config.gripper_joint_names:
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if jid == -1:
                raise ValueError(f"Gripper joint {name!r} not found in model")
            self._gripper_joint_ids.append(jid)
        self._gripper_qpos_addrs = [
            model.jnt_qposadr[jid] for jid in self._gripper_joint_ids
        ]

        # ── Look up gripper actuator IDs ──
        self._gripper_actuator_ids = []
        for name in robot_config.gripper_actuator_names:
            aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
            if aid == -1:
                raise ValueError(f"Gripper actuator {name!r} not found in model")
            self._gripper_actuator_ids.append(aid)

        # End-effector body
        self._ee_body_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_BODY, robot_config.ee_body_name
        )

        # qpos addresses for arm joints
        self._qpos_addrs = [model.jnt_qposadr[jid] for jid in self._joint_ids]

        # Joint limits from config
        self._joint_limits_lower = robot_config.joint_limits_lower.copy()
        self._joint_limits_upper = robot_config.joint_limits_upper.copy()

        # Override joint limits in the model
        if robot_config.joint_limits_override:
            for i, jid in enumerate(self._joint_ids):
                name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jid)
                if name in robot_config.joint_limits_override:
                    lo, hi = robot_config.joint_limits_override[name]
                    model.jnt_range[jid] = [lo, hi]
                    model.jnt_limited[jid] = 1
            print("[SimController] Joint limits overridden from config")

        # Cap joint damping
        for jid in self._joint_ids:
            dof = model.jnt_dofadr[jid]
            if model.dof_damping[dof] > robot_config.max_joint_damping:
                old = model.dof_damping[dof]
                model.dof_damping[dof] = robot_config.max_joint_damping
                jname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jid)
                print(f"[SimController] {jname} damping: {old:.0f} -> {robot_config.max_joint_damping}")

        # Override actuator gains if specified
        if kp is not None:
            for aid in self._arm_actuator_ids:
                model.actuator_gainprm[aid, 0] = kp
                model.actuator_biasprm[aid, 1] = -kp
            print(f"[SimController] Actuator kp = {kp}")
        if kd is not None:
            for aid in self._arm_actuator_ids:
                model.actuator_biasprm[aid, 2] = -kd
            print(f"[SimController] Actuator kd = {kd}")

        # Gravity-compensate the whole robot subtree (base + all descendants),
        # not just joint-bearing bodies — the hand/flange has mass but no joint,
        # so the old joint-only loop left it uncompensated. (Requires the model
        # to be compiled with gravcomp support: at least one body has gravcomp>0
        # in the XML — see link0 in panda.xml. Without that this loop is a silent
        # no-op.) The manipulated object is a separate free body, not in this
        # subtree, so it still feels gravity.
        robot_body_ids = set()
        base_bid = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_BODY, robot_config.base_body_name,
        )
        if base_bid >= 0:
            for bid in range(model.nbody):
                anc = bid
                while anc > 0:
                    if anc == base_bid:
                        robot_body_ids.add(bid)
                        break
                    anc = int(model.body_parentid[anc])
        for bid in robot_body_ids:
            model.body_gravcomp[bid] = 1.0
        print(f"[SimController] body_gravcomp enabled for {len(robot_body_ids)} bodies")

        # Robot-specific gripper setup
        self._setup_gripper(model)

        # Thread-safe command storage
        self._lock = threading.Lock()
        self._cmd: gripper_command_t | None = None
        self._cmd_timestamp_us: int = 0

        # Grasp command storage
        self._grasp_lock = threading.Lock()
        self._grasp_cmd: grasp_command_t | None = None

        # Subscribe to commands
        transport.subscribe("GRIPPER_COMMAND", self._on_gripper_command)
        transport.subscribe("GRASP_COMMAND", self._on_grasp_command)

        # FSM state
        self._state = IDLE
        self._step_count = 0
        self._grasp_target_q: np.ndarray | None = None  # target for PREGRASP/GRASP
        self._grasp_q_pregrasp: np.ndarray | None = None
        self._grasp_q_grasp: np.ndarray | None = None
        self._grasp_width: float = 0.07  # gripper width for grasp (meters)
        # When True, convergence parks the arm at the goal still holding the
        # object instead of releasing and retracting.  Off by default: the
        # release is what the other experiments' scripted demos expect.
        self.hold_after_converge: bool = False
        self.grip_close_seconds: float = 0.0
        self._close_from_width: float = 0.0
        self._close_start_step: int = 0
        self._is_holding: bool = False
        # Cartesian GRASP-phase target (EE/hand pose = FK of q_grasp) + scratch
        # MjData for that FK (so we never mutate the live data mid-loop).
        self._fk_data = mujoco.MjData(model)
        self._grasp_target_pos: np.ndarray | None = None
        self._grasp_target_R: np.ndarray | None = None
        self._grasp_enter_step: int = 0
        self._pregrasp_reached_step: int = 0
        self._pregrasp_enter_step: int = 0
        self._pregrasp_start_q: np.ndarray | None = None

        # Set initial joint positions to a safe pose and remember it for gravity comp
        initial_q = robot_config.initial_arm_q.copy()
        self._hold_q = initial_q.copy()
        self._rest_q = initial_q.copy()  # fixed reference for nullspace bias
        # Integrated velocity reference: q_ref += dq * dt each MOVE tick.
        # Target leads q_ref by lookahead so steady-state qvel matches dq.
        # Reset to current q on IDLE -> MOVE transition.
        self._q_ref = initial_q.copy()
        # Previous-tick joint velocity command, for the MOVE acceleration limit.
        # Reset to 0 whenever the velocity reference is reseeded (phase entry).
        self._dq_prev = np.zeros(len(self._arm_actuator_ids))
        for i, addr in enumerate(self._qpos_addrs):
            data.qpos[addr] = initial_q[i]
        for i, aid in enumerate(self._arm_actuator_ids):
            data.ctrl[aid] = initial_q[i]

        # Gripper starts open — also set finger qpos so there's no transient
        self._open_gripper(0.07)
        open_width = 0.07
        n_fingers = len(self._gripper_qpos_addrs)
        for addr in self._gripper_qpos_addrs:
            data.qpos[addr] = open_width / max(n_fingers, 1)

    # ------------------------------------------------------------------
    # Abstract methods (robot-specific)
    # ------------------------------------------------------------------

    @abstractmethod
    def _setup_gripper(self, model: mujoco.MjModel) -> None:
        """Robot-specific gripper setup (e.g., friction, condim)."""

    @abstractmethod
    def _open_gripper(self, target_width: float = 0.07) -> None:
        """Open gripper to target width (meters)."""

    @abstractmethod
    def _close_gripper(self) -> None:
        """Close gripper."""

    @abstractmethod
    def _get_gripper_width(self) -> float:
        """Return current gripper width (meters)."""

    # ------------------------------------------------------------------
    # Message callbacks
    # ------------------------------------------------------------------

    def _on_gripper_command(self, channel, raw_data):
        msg = gripper_command_t.decode(raw_data)
        with self._lock:
            self._cmd = msg
            self._cmd_timestamp_us = msg.timestamp_us
            if self._state == IDLE:
                print(f"[SimFSM] Received GRIPPER_COMMAND in IDLE "
                      f"(v_lin={list(msg.velocity_linear)})")

    def _on_grasp_command(self, channel, raw_data):
        msg = grasp_command_t.decode(raw_data)
        with self._grasp_lock:
            self._grasp_cmd = msg

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _get_joint_angles(self) -> np.ndarray:
        return np.array([self.data.qpos[addr] for addr in self._qpos_addrs])

    def _squeeze(self, dt: float) -> None:
        """Command the grasp: ramped shut over ``grip_close_seconds``, then held.

        Uses _open_gripper (a WIDTH setpoint) on the way down and _close_gripper
        at the end, so the final state is the same force-limited squeeze as
        before — the ramp only changes how the jaws get there.
        """
        if self.grip_close_seconds <= 0.0:
            self._close_gripper()
            return
        elapsed = (self._step_count - self._close_start_step) * dt
        u = elapsed / self.grip_close_seconds
        if u >= 1.0:
            self._close_gripper()
        else:
            self._open_gripper(max(0.0, (1.0 - u) * self._close_from_width))

    def _tcp_pos_world(self) -> np.ndarray:
        """TCP position in world = hand_origin + tcp_offset * hand_z_world."""
        R_hand = self.data.xmat[self._ee_body_id].reshape(3, 3)
        return self.data.xpos[self._ee_body_id] + R_hand[:, 2] * self.robot_config.tcp_offset

    def _compute_jacobian(self, q: np.ndarray) -> np.ndarray:
        """6×n_arm Jacobian at the hand (flange) body origin, world frame.

        Paired with a twist recovered at the flange on the sender side.
        """
        n_dofs = self.robot_config.n_arm_dofs
        jacp = np.zeros((3, self.model.nv))
        jacr = np.zeros((3, self.model.nv))
        mujoco.mj_jacBody(self.model, self.data, jacp, jacr, self._ee_body_id)

        dof_addrs = [self.model.jnt_dofadr[jid] for jid in self._joint_ids]
        J = np.zeros((6, n_dofs))
        for col, dof_addr in enumerate(dof_addrs):
            J[:3, col] = jacp[:, dof_addr]
            J[3:, col] = jacr[:, dof_addr]
        return J

    def _set_arm_ctrl(self, q_target: np.ndarray, dt: float = 0.02,
                      max_speed: float = None) -> None:
        """Set position actuator targets, clamped for smooth motion.

        Two clamps applied:
        1. Speed limit: max delta = max_speed * dt          (smooth interpolation)
        2. Torque limit: max delta = _MAX_POS_ERROR         (prevents torque spikes)
        The tighter of the two wins. ``max_speed`` defaults to _MAX_JOINT_SPEED;
        pass a smaller value (e.g. RETURN_HOME) for a calmer move.

        Gravity compensation is handled by model.body_gravcomp (set in __init__),
        which MuJoCo applies automatically every physics step.
        """
        if max_speed is None:
            max_speed = self._MAX_JOINT_SPEED
        q_cur = self._get_joint_angles()
        max_delta = min(self._MAX_POS_ERROR, max_speed * dt)
        q_clamped = np.clip(
            q_target,
            q_cur - max_delta,
            q_cur + max_delta,
        )
        for i, aid in enumerate(self._arm_actuator_ids):
            self.data.ctrl[aid] = q_clamped[i]

        self._hold_q = q_target.copy()

    def _at_target(self, q_target: np.ndarray) -> bool:
        """Check if current joint angles are close to target."""
        q = self._get_joint_angles()
        return np.max(np.abs(q - q_target)) < self._POSITION_THRESHOLD

    def _fk_ee_pose(self, q: np.ndarray):
        """EE (hand) world pose at arm config q, via scratch MjData (no live mutation)."""
        fd = self._fk_data
        fd.qpos[:] = self.data.qpos
        for i, addr in enumerate(self._qpos_addrs):
            fd.qpos[addr] = q[i]
        mujoco.mj_forward(self.model, fd)
        return (fd.xpos[self._ee_body_id].copy(),
                fd.xmat[self._ee_body_id].reshape(3, 3).copy())

    @staticmethod
    def _rot_err(R_cur: np.ndarray, R_tgt: np.ndarray) -> np.ndarray:
        """World-frame axis-angle rotation taking R_cur to R_tgt (paired with jacr)."""
        R_e = R_tgt @ R_cur.T
        angle = np.arccos(np.clip((np.trace(R_e) - 1.0) / 2.0, -1.0, 1.0))
        if angle < 1e-6:
            return np.zeros(3)
        axis = np.array([R_e[2, 1] - R_e[1, 2],
                         R_e[0, 2] - R_e[2, 0],
                         R_e[1, 0] - R_e[0, 1]]) / (2.0 * np.sin(angle))
        return axis * angle

    def _cartesian_grasp_step(self, dt: float) -> bool:
        """One DLS velocity-IK step toward the grasp EE pose. Returns True when
        the EE has reached it (within tol) so the caller can transition to CLOSING."""
        q = self._get_joint_angles()
        ee_pos = self.data.xpos[self._ee_body_id].copy()
        ee_R = self.data.xmat[self._ee_body_id].reshape(3, 3).copy()
        pos_err = self._grasp_target_pos - ee_pos
        rot_err = self._rot_err(ee_R, self._grasp_target_R)
        reached = (np.linalg.norm(pos_err) < self._GRASP_POS_TOL and
                   np.linalg.norm(rot_err) < self._GRASP_ROT_TOL)
        v = np.clip(self._GRASP_KP_POS * pos_err, -self._grasp_v_max, self._grasp_v_max)
        w = np.clip(self._GRASP_KP_ROT * rot_err, -self._grasp_w_max, self._grasp_w_max)
        twist = np.concatenate([v, w])
        J = self._compute_jacobian(q)
        n = self.robot_config.n_arm_dofs
        J_pinv = J.T @ np.linalg.inv(J @ J.T + self._GRASP_DAMPING ** 2 * np.eye(6))
        # gentle nullspace bias toward the cached grasp config keeps the arm sane
        dq = J_pinv @ twist + (np.eye(n) - J_pinv @ J) @ (0.3 * (self._grasp_q_grasp - q))
        self._q_ref = np.clip(self._q_ref + dq * dt,
                              self._joint_limits_lower, self._joint_limits_upper)
        q_target = np.clip(self._q_ref + dq * self._velocity_lookahead,
                           self._joint_limits_lower, self._joint_limits_upper)
        for i, aid in enumerate(self._arm_actuator_ids):
            self.data.ctrl[aid] = q_target[i]
        self._hold_q = q_target.copy()
        return reached

    # ------------------------------------------------------------------
    # Main step
    # ------------------------------------------------------------------

    def step(self, dt: float) -> None:
        """FSM step: process commands and update actuator controls."""
        self._step_count += 1
        q = self._get_joint_angles()

        # ── IDLE: wait for GRASP_COMMAND or GRIPPER_COMMAND ──
        if self._state == IDLE:
            self._set_arm_ctrl(self._hold_q, dt)

            with self._grasp_lock:
                grasp_cmd = self._grasp_cmd
                self._grasp_cmd = None  # consume

            # GRIPPER_COMMAND in IDLE -> skip grasp, go straight to MOVE
            if grasp_cmd is None:
                with self._lock:
                    cmd = self._cmd
                if cmd is not None:
                    self._q_ref = self._get_joint_angles()  # seed ref to actual q
                    self._dq_prev[:] = 0.0
                    self._state = MOVE
                    print("[SimFSM] IDLE -> MOVE (received GRIPPER_COMMAND, skipping grasp)")
                    return

            if grasp_cmd is not None:
                self._grasp_q_pregrasp = np.array(grasp_cmd.joint_angles_pregrasp)
                self._grasp_q_grasp = np.array(grasp_cmd.joint_angles_grasp)
                self._grasp_width = grasp_cmd.width
                self._grasp_target_q = self._grasp_q_pregrasp
                # Cartesian target for the GRASP phase = EE/hand pose at q_grasp.
                self._grasp_target_pos, self._grasp_target_R = self._fk_ee_pose(self._grasp_q_grasp)
                self._pregrasp_enter_step = self._step_count
                self._pregrasp_start_q = self._get_joint_angles()
                self._set_arm_ctrl(self._pregrasp_start_q, dt)
                self._open_gripper(self._grasp_width + 0.01)  # open wider than object
                self._state = PREGRASP
                print(f"[SimFSM] IDLE -> PREGRASP "
                      f"(target deg: {np.degrees(self._grasp_q_pregrasp).round(1)}, "
                      f"gripper: open)")
            return

        # ── PREGRASP: move to pregrasp joint config (gripper open) ──
        if self._state == PREGRASP:
            if self._pregrasp_duration is not None and self._pregrasp_duration > 0.0:
                if self._pregrasp_start_q is None:
                    self._pregrasp_start_q = q.copy()
                    self._pregrasp_enter_step = self._step_count
                elapsed = (self._step_count - self._pregrasp_enter_step) * dt
                u = np.clip(elapsed / self._pregrasp_duration, 0.0, 1.0)
                u = u * u * (3.0 - 2.0 * u)
                q_cmd = self._pregrasp_start_q + u * (self._grasp_q_pregrasp - self._pregrasp_start_q)
                self._set_arm_ctrl(q_cmd, dt)
            else:
                self._set_arm_ctrl(self._grasp_q_pregrasp, dt, max_speed=self._pregrasp_speed)
            self._open_gripper(self._grasp_width + 0.01)

            if self._step_count % 250 == 0:
                err = np.abs(q - self._grasp_q_pregrasp)
                print(f"[PREGRASP] max_err={np.degrees(err.max()):.2f} worst_joint={err.argmax()}")
                print(f"  q_cur(deg)   = {np.degrees(q).round(1)}")
                print(f"  q_target(deg)= {np.degrees(self._grasp_q_pregrasp).round(1)}")

            if self._at_target(self._grasp_q_pregrasp):
                if self._pregrasp_reached_step == 0:
                    self._pregrasp_reached_step = self._step_count
                    if self._pregrasp_dwell > 0.0:
                        print(f"[PREGRASP] reached; dwell {self._pregrasp_dwell:.2f}s before descent")
                dwell_elapsed = (self._step_count - self._pregrasp_reached_step) * dt
                if dwell_elapsed < self._pregrasp_dwell:
                    return
                # Hand off to a straight-line Cartesian descent toward the grasp.
                self._q_ref = self._get_joint_angles()
                self._dq_prev[:] = 0.0
                self._grasp_enter_step = self._step_count
                self._pregrasp_reached_step = 0
                self._pregrasp_start_q = None
                self._state = GRASP
                print(f"[SimFSM] PREGRASP -> GRASP "
                      f"(cartesian descent to {np.round(self._grasp_target_pos, 3).tolist()})")
            return

        # ── GRASP: straight-line CARTESIAN descent to the grasp pose, then close ──
        if self._state == GRASP:
            self._open_gripper(self._grasp_width + 0.01)
            reached = self._cartesian_grasp_step(dt)
            elapsed = (self._step_count - self._grasp_enter_step) * dt

            if self._step_count % 250 == 0:
                ee_pos = self.data.xpos[self._ee_body_id]
                perr = np.linalg.norm(self._grasp_target_pos - ee_pos)
                print(f"[GRASP] cartesian pos_err={perr*1000:.1f}mm  t={elapsed:.2f}s")

            # Close when the EE reaches the grasp pose, OR when contact stalls the
            # descent (timeout): the object is between the fingers either way.
            if reached or elapsed > self._GRASP_TIMEOUT:
                self._close_gripper()
                self._closing_step = 0
                self._q_ref = self._get_joint_angles()  # seed for upcoming MOVE
                self._dq_prev[:] = 0.0
                self._state = CLOSING
                ee_pos = self.data.xpos[self._ee_body_id]
                perr = np.linalg.norm(self._grasp_target_pos - ee_pos)
                print(f"[SimFSM] GRASP -> CLOSING ("
                      f"{'reached' if reached else 'timeout/contact'}, "
                      f"pos_err={perr*1000:.1f}mm, t={elapsed:.2f}s)")
            return

        # ── CLOSING: hold grasp pose, wait for gripper to close, then MOVE ──
        if self._state == CLOSING:
            self._set_arm_ctrl(self._grasp_q_grasp, dt)
            if self._closing_step == 0:
                self._close_start_step = self._step_count
                self._close_from_width = self._get_gripper_width()
                if self.grip_close_seconds > 0.0:
                    print(f"[SimFSM] closing over {self.grip_close_seconds:.2f}s "
                          f"from {self._close_from_width * 1000:.0f}mm")
            self._squeeze(dt)
            self._closing_step += 1

            # Publish GRASP_DONE immediately after issuing the close command so
            # the pipeline can start tracking without a fixed post-close dwell.
            # The MOVE state keeps commanding the gripper closed, so the grasp
            # can continue settling while Phase H / tracker warm-up proceeds.
            if self._closing_step * dt >= 0.0:
                gw = self._get_gripper_width()
                print(f"[SimFSM] Gripper closed (width={gw*1000:.1f}mm)")

                done_msg = grasp_done_t()
                done_msg.timestamp_us = int(time.time() * 1e6)
                done_msg.success = True
                self._transport.publish("GRASP_DONE", done_msg.encode())
                print("[SimFSM] CLOSING -> MOVE (published GRASP_DONE)")
                self._is_holding = True
                self._state = MOVE
            return

        # ── MOVE: follow GRIPPER_COMMAND velocity commands ──
        if self._state == MOVE:
            if self._is_holding:
                self._squeeze(dt)

            if self._step_count % 250 == 0:
                gw = self._get_gripper_width()
                print(f"[MOVE] gripper: width={gw*1000:.1f}mm")

            with self._lock:
                cmd = self._cmd
                cmd_ts = self._cmd_timestamp_us

            # BCSDM signals task completion by publishing converged=True as
            # its last command before exiting the control loop. Release the
            # object and transition to RETURN_HOME so the arm retracts
            # instead of holding at the goal pose.
            if cmd is not None and cmd.converged:
                if self.hold_after_converge:
                    # Stay at the goal, still holding.  The release is what
                    # makes a converged run's final object pose ambiguous: the
                    # object drops from wherever the gripper let go, so a GT
                    # distance measured afterwards scores the drop, not the
                    # control.  Holding keeps the terminal pose the controller
                    # actually reached, which is the thing being evaluated.
                    self._state = HOLD
                    print("[SimFSM] MOVE -> HOLD (BCSDM converged; staying at "
                          "the goal, gripper still closed)")
                else:
                    self._open_gripper(0.07)
                    self._is_holding = False
                    self._state = RETURN_HOME
                    print(f"[SimFSM] MOVE -> RETURN_HOME (BCSDM converged; "
                          f"driving to initial pose "
                          f"{np.degrees(self._rest_q).round(1)} deg)")
                return

            if cmd is None:
                self._set_arm_ctrl(self._hold_q, dt)
                return

            age = time.time() - cmd_ts * 1e-6
            if age > self.stale_timeout:
                if self._step_count % 250 == 0:
                    print(f"[MOVE] Stale command (age={age:.2f}s > {self.stale_timeout}s)")
                self._set_arm_ctrl(self._hold_q, dt)
                return

            v_lin = np.array(cmd.velocity_linear)
            v_ang = np.array(cmd.velocity_angular)

            J = self._compute_jacobian(q)
            v = np.concatenate([v_lin, v_ang])

            # Singularity-robust pseudoinverse (Nakamura-Hanafusa):
            #   dq = V diag(σ/(σ² + λ²)) Uᵀ v
            # λ² ramps in quadratically only when σ_min < ε, so well-
            # conditioned directions are inverted exactly and only the
            # near-singular direction is damped.
            U, S, Vt = np.linalg.svd(J, full_matrices=False)
            sigma_min = float(S[-1])
            eps = self.singularity_threshold
            if sigma_min < eps:
                lam_sq = (1.0 - (sigma_min / eps) ** 2) * self.damping ** 2
            else:
                lam_sq = 0.0
            S_inv = S / (S ** 2 + lam_sq)
            dq_primary = Vt.T @ (S_inv * (U.T @ v))

            # Nullspace bias: uses arm redundancy to drift joints toward
            # the rest posture without disturbing the commanded TCP twist.
            # On a 6-DOF arm (no redundancy) the projector collapses to 0.
            N = np.eye(J.shape[1]) - Vt.T @ Vt
            dq_null = -self.nullspace_gain * (q - self._rest_q)
            dq = dq_primary + N @ dq_null

            dq_pre_clamp = dq.copy()
            max_dq = np.max(np.abs(dq))
            if max_dq > self.max_joint_vel:
                dq *= self.max_joint_vel / max_dq

            # Acceleration limit: bound how fast the velocity command may change
            # per tick, so the reference has finite acceleration. Without this the
            # DLS-IK dq can step (0 -> max, or reverse) between ticks -> unbounded
            # accel -> jerk that flings the grasped object out of the fingers.
            max_ddq = self._MAX_JOINT_ACCEL * dt
            dq = self._dq_prev + np.clip(dq - self._dq_prev, -max_ddq, max_ddq)
            self._dq_prev = dq.copy()

            # Velocity servo: anchor the position reference at the *current*
            # measured configuration on every MOVE tick, then step forward by
            # the commanded dq.  The older controller integrated an internal
            # q_ref across time; after a physical/object perturbation the real
            # joints could move but q_ref did not, so the position actuator
            # snapped the arm back toward the pre-perturbation reference.  For
            # perturbation/invariance demos we want compliance: continue the
            # task velocity from wherever the robot actually is now.
            self._q_ref = q + dq * dt
            self._q_ref = np.clip(
                self._q_ref,
                self._joint_limits_lower,
                self._joint_limits_upper,
            )

            q_target = np.clip(
                self._q_ref + dq * self._velocity_lookahead,
                self._joint_limits_lower,
                self._joint_limits_upper,
            )

            # Bypass _set_arm_ctrl's per-tick speed clamp — the lead step
            # (~dq * 0.1) intentionally exceeds the IDLE/PREGRASP rate limit.
            for i, aid in enumerate(self._arm_actuator_ids):
                self.data.ctrl[aid] = q_target[i]
            self._hold_q = q_target.copy()

            # Diagnostic: compare desired EE twist vs actual (J @ qvel_arm in world)
            if self._step_count % 25 == 0:
                dof_addrs = [self.model.jnt_dofadr[jid] for jid in self._joint_ids]
                qvel_arm = np.array([self.data.qvel[a] for a in dof_addrs])
                v_actual = J @ qvel_arm  # world-frame EE twist (6,)
                v_act_lin, v_act_ang = v_actual[:3], v_actual[3:]
                ee_pos = self._tcp_pos_world()
                q_cur_after_clamp = self._get_joint_angles()
                cmd_dq = q_target - q_cur_after_clamp
                aids = self._arm_actuator_ids
                ctrl_now = np.array([self.data.ctrl[a] for a in aids])
                force_now = np.array([self.data.actuator_force[a] for a in aids])
                gain = self.model.actuator_gainprm[aids, 0]
                bias = self.model.actuator_biasprm[aids, 1]
                print(
                    f"[MOVE-DIAG] age={age*1000:5.1f}ms σ_min={sigma_min:.3f} λ²={lam_sq:.4f}\n"
                    f"  v_des_lin = {v_lin.round(4)}  |v|={np.linalg.norm(v_lin):.4f} m/s\n"
                    f"  v_act_lin = {v_act_lin.round(4)}  |v|={np.linalg.norm(v_act_lin):.4f} m/s\n"
                    f"  v_des_ang = {v_ang.round(4)}  |w|={np.linalg.norm(v_ang):.4f} rad/s\n"
                    f"  v_act_ang = {v_act_ang.round(4)}  |w|={np.linalg.norm(v_act_ang):.4f} rad/s\n"
                    f"  ee_pos    = {ee_pos.round(4)}\n"
                    f"  dq_ik     = {dq_pre_clamp.round(4)}  max|dq_ik|={np.max(np.abs(dq_pre_clamp)):.4f}\n"
                    f"  dq_clamp  = {dq.round(4)}  cmd_step={cmd_dq.round(4)}\n"
                    f"  q (deg)   = {np.degrees(q).round(1)}\n"
                    f"  q_target  = {q_target.round(4)}\n"
                    f"  ctrl      = {ctrl_now.round(4)}\n"
                    f"  act_force = {force_now.round(4)}\n"
                    f"  gain/bias = {gain.round(1)} / {bias.round(1)}\n"
                    f"  dof_addrs = {list(dof_addrs)}  qpos_addrs = {list(self._qpos_addrs)}\n"
                    f"  qvel_all  = {np.asarray(self.data.qvel).round(3)}"
                )
            return

        # ── HOLD: converged and staying put, object still gripped ──
        if self._state == HOLD:
            self._set_arm_ctrl(self._hold_q, dt)
            self._squeeze(dt)
            return

        # ── RETURN_HOME: drive back to initial_arm_q, keep gripper open ──
        if self._state == RETURN_HOME:
            self._set_arm_ctrl(self._rest_q, dt, max_speed=self._RETURN_HOME_SPEED)
            self._open_gripper(0.07)

            if self._step_count % 250 == 0:
                err = np.abs(q - self._rest_q)
                print(f"[RETURN_HOME] max_err={np.degrees(err.max()):.2f} "
                      f"worst_joint={err.argmax()}")

            if self._at_target(self._rest_q):
                self._hold_q = self._rest_q.copy()
                self._state = IDLE
                print("[SimFSM] RETURN_HOME -> IDLE (reached default pose)")
            return

    # ------------------------------------------------------------------
    # Publishing
    # ------------------------------------------------------------------

    def publish_joint_state(self) -> None:
        """Publish JOINT_STATE: [q1..qN, gripper_width]."""
        q = self._get_joint_angles()
        gw = self._get_gripper_width()

        msg = joint_state_t()
        msg.timestamp_us = int(time.time() * 1e6)
        msg.n_joints = self.robot_config.n_arm_dofs + 1
        msg.joint_angles = list(q) + [gw]

        self._transport.publish("JOINT_STATE", msg.encode())

"""Franka Emika Panda 7-DOF kinematics: FK, Jacobian, IK.

Same interface as PiperKinematics so they can be swapped in check_ik_feasibility.
Kinematic chain derived directly from the MJCF body transforms in panda.xml.
"""

import math

import numpy as np
from scipy.optimize import lsq_linear


def _rot_x(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def _rot_z(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def _make_T(pos, R):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = pos
    return T


_RZ_CACHE = {}


def _Rz_4x4(angle):
    """Rz as 4×4 homogeneous (cached for 0.0)."""
    if angle == 0.0:
        return np.eye(4)
    return _make_T([0, 0, 0], _rot_z(angle))


class PandaKinematics:
    """FK and geometric Jacobian for the 7-DOF Franka Emika Panda.

    Kinematic chain matches ``model/franka_emika_panda/panda.xml``.
    Each joint rotates about the local z-axis of its body frame.
    """

    # Joint limits (radians) — from panda.xml
    JOINT_LIMITS_LOWER = np.array([
        -2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973,
    ])
    JOINT_LIMITS_UPPER = np.array([
        2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973,
    ])
    IK_LIMITS_LOWER = JOINT_LIMITS_LOWER.copy()
    IK_LIMITS_UPPER = JOINT_LIMITS_UPPER.copy()

    # Neutral "home" posture (matches the scene `home` keyframe / RobotConfig
    # initial_arm_q) — used as the default nullspace rest target in ik().
    Q_HOME = np.array([0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785])

    # Graspnet → Panda EE rotation convention
    # Panda hand frame: Z = approach (toward fingertips), Y = width (finger slide)
    R_GRASP_TO_EE = np.array([
        [0, 0, 1],
        [0, 1, 0],
        [-1, 0, 0],
    ], dtype=np.float64)

    # 180° flip around approach axis (Z) — equivalent for parallel gripper
    R_FLIP_Z = np.array([[-1, 0, 0], [0, -1, 0], [0, 0, 1]], dtype=np.float64)

    # Pre-joint body transforms from MJCF (parent-after-joint → child-before-joint)
    _body_T = [
        _make_T([0, 0, 0.333], np.eye(3)),                     # link0 → link1
        _make_T([0, 0, 0], _rot_x(-math.pi / 2)),              # link1 → link2
        _make_T([0, -0.316, 0], _rot_x(math.pi / 2)),          # link2 → link3
        _make_T([0.0825, 0, 0], _rot_x(math.pi / 2)),          # link3 → link4
        _make_T([-0.0825, 0.384, 0], _rot_x(-math.pi / 2)),    # link4 → link5
        _make_T([0, 0, 0], _rot_x(math.pi / 2)),               # link5 → link6
        _make_T([0.088, 0, 0], _rot_x(math.pi / 2)),           # link6 → link7
    ]

    # Flange: link7 → hand (EE)
    _flange_T = _make_T([0, 0, 0.107], _rot_z(-math.pi / 4))

    def fk(self, joint_angles):
        """Forward kinematics — cumulative transforms from base.

        Parameters
        ----------
        joint_angles : array-like (7,)
            Joint angles in radians.

        Returns
        -------
        list of 8 ndarrays (4, 4)
            ``[T_base (=I), T_after_j1, …, T_after_j7]``.
        """
        q = np.asarray(joint_angles, dtype=float)
        T_cum = np.eye(4)
        transforms = [T_cum.copy()]
        for i in range(7):
            T_cum = T_cum @ self._body_T[i] @ _Rz_4x4(q[i])
            transforms.append(T_cum.copy())
        return transforms

    def ee_pose(self, joint_angles):
        """End-effector (hand frame) 4×4 transform in base frame."""
        return self.fk(joint_angles)[-1] @ self._flange_T

    def jacobian(self, joint_angles):
        """Geometric Jacobian (6×7).

        Parameters
        ----------
        joint_angles : array-like (7,)

        Returns
        -------
        J : ndarray (6, 7)
            Rows 0-2 = linear velocity, rows 3-5 = angular velocity.
        """
        q = np.asarray(joint_angles, dtype=float)

        # Compute pre-joint frames (after body transform, before joint rotation)
        T_cum = np.eye(4)
        pre_joint = []
        for i in range(7):
            T_cum = T_cum @ self._body_T[i]
            pre_joint.append(T_cum.copy())
            T_cum = T_cum @ _Rz_4x4(q[i])

        # EE position
        T_ee = T_cum @ self._flange_T
        o_ee = T_ee[:3, 3]

        J = np.zeros((6, 7))
        for i in range(7):
            z_i = pre_joint[i][:3, 2]   # joint axis in world frame
            o_i = pre_joint[i][:3, 3]   # joint origin in world frame
            J[:3, i] = np.cross(z_i, o_ee - o_i)
            J[3:, i] = z_i
        return J

    def ik(self, T_target, q_init=None, max_iter=100, pos_tol=1e-2, rot_tol=3e-1,
           damping=0.01, max_dq=0.3, pos_weight=10.0, nullspace_weight=0.1,
           q_rest=None, joint_limit_padding=0.0, freeze_active_limit_joints=False,
           active_limit_margin=1e-4, limit_avoid_weight=0.0,
           limit_avoid_margin=0.2, verbose=False):
        """Iterative Jacobian-based IK (damped least-squares).

        Parameters
        ----------
        T_target : ndarray (4, 4) — desired EE pose in base frame
        q_init   : ndarray (7,) — initial guess (uses midrange if None)
        max_iter : int
        pos_tol  : float — position convergence (meters)
        rot_tol  : float — orientation convergence (radians, axis-angle norm)
        damping  : float — DLS damping factor
        nullspace_weight : float — strength of the secondary posture task that
            uses the Panda's 7-DOF redundancy to drift joints toward ``q_rest``,
            keeping them off their limits. 0 reproduces the old pure-DLS
            behavior (which readily parks a joint at its limit).
        q_rest : ndarray (7,) — posture target for the nullspace bias; defaults
            to the neutral home posture ``Q_HOME`` (natural elbow config; keeps
            the arm in a comfortable, well-conditioned part of the workspace).
        joint_limit_padding : float — solve inside bounds shrunk by this much
            (rad), so a solution has room left before the hard limits.  Ignored
            if the padding would close a joint's range entirely.
        freeze_active_limit_joints : bool — pin joints already sitting on a
            (padded) bound instead of letting them slide along it.
        active_limit_margin : float — how close to a bound counts as "on" it.
        limit_avoid_weight, limit_avoid_margin : soft inward pull that ramps up
            within ``limit_avoid_margin`` of a padded bound.  Acts before the
            bound binds, so the solver is steered rather than clipped.
        verbose  : bool  — print convergence diagnostics on failure

        The five limit parameters exist so this class is substitutable for
        ``PiperKinematics`` in ``run_grasp.check_ik_feasibility``, which forwards
        them from the ``grasp.task_*`` config keys.  Same names, same semantics;
        defaults reproduce the previous behaviour exactly.

        Returns
        -------
        q : ndarray (7,) — joint angles, or None if failed
        """
        if q_init is None:
            q_init = self.Q_HOME.copy()
        q = np.array(q_init, dtype=float)
        q_rest = self.Q_HOME if q_rest is None else np.asarray(q_rest, dtype=float)

        pad = max(0.0, float(joint_limit_padding))
        q_lower = self.IK_LIMITS_LOWER + pad
        q_upper = self.IK_LIMITS_UPPER - pad
        if np.any(q_lower >= q_upper):      # padding would close a joint's range
            q_lower = self.IK_LIMITS_LOWER.copy()
            q_upper = self.IK_LIMITS_UPPER.copy()
        q = np.clip(q, q_lower, q_upper)

        p_target = T_target[:3, 3]
        R_target = T_target[:3, :3]

        for it in range(max_iter):
            T_cur = self.ee_pose(q)
            p_err = p_target - T_cur[:3, 3]
            R_err = R_target @ T_cur[:3, :3].T
            trace = np.clip((np.trace(R_err) - 1) / 2, -1, 1)
            angle = math.acos(trace)
            if angle < 1e-10:
                w_err = np.zeros(3)
            else:
                w_err = (angle / (2 * math.sin(angle))) * np.array([
                    R_err[2, 1] - R_err[1, 2],
                    R_err[0, 2] - R_err[2, 0],
                    R_err[1, 0] - R_err[0, 1],
                ])

            if np.linalg.norm(p_err) < pos_tol and angle < rot_tol:
                return q

            v = np.concatenate([p_err, w_err])
            J = self.jacobian(q)

            W = np.ones(6)
            W[:3] = pos_weight
            Jw = W[:, None] * J
            vw = W * v

            n = 7
            # Secondary posture task: bias dq toward (q_rest - q) so the arm's
            # redundant DOF drifts to mid-range instead of parking a joint at a
            # limit. Weak vs the task rows (pos_weight), so it only acts in the
            # directions the 6-DOF task leaves free (the nullspace).
            A_parts = [Jw, damping * np.eye(n), nullspace_weight * np.eye(n)]
            b_parts = [vw, np.zeros(n), nullspace_weight * (q_rest - q)]
            if limit_avoid_weight > 0.0 and limit_avoid_margin > 0.0:
                # Inward pull that ramps up inside the margin, so the solver is
                # steered away from a bound before the bound has to clip it.
                dist_lo = q - q_lower
                dist_hi = q_upper - q
                dq_avoid = np.zeros(n)
                near_lo = dist_lo < limit_avoid_margin
                near_hi = dist_hi < limit_avoid_margin
                dq_avoid[near_lo] += ((limit_avoid_margin - dist_lo[near_lo])
                                      / limit_avoid_margin * max_dq)
                dq_avoid[near_hi] -= ((limit_avoid_margin - dist_hi[near_hi])
                                      / limit_avoid_margin * max_dq)
                A_parts.append(limit_avoid_weight * np.eye(n))
                b_parts.append(limit_avoid_weight * dq_avoid)
            A = np.vstack(A_parts)
            b = np.concatenate(b_parts)
            lb = np.maximum(q_lower - q, -max_dq)
            ub = np.minimum(q_upper - q,  max_dq)
            if freeze_active_limit_joints:
                active = np.logical_or(q <= q_lower + active_limit_margin,
                                       q >= q_upper - active_limit_margin)
                lb[active] = 0.0
                ub[active] = 0.0

            # Guard against lb >= ub at joint limits
            tight = lb >= ub
            if np.any(tight):
                mid = (lb[tight] + ub[tight]) / 2
                lb[tight] = mid - 1e-6
                ub[tight] = mid + 1e-6

            res = lsq_linear(A, b, bounds=(lb, ub))
            dq = res.x
            q = np.clip(q + dq, q_lower, q_upper)

        # Failure diagnostics
        T_final = self.ee_pose(q)
        final_pos_err = np.linalg.norm(p_target - T_final[:3, 3])
        R_err_final = R_target @ T_final[:3, :3].T
        trace_f = np.clip((np.trace(R_err_final) - 1) / 2, -1, 1)
        final_rot_err = math.acos(trace_f)

        at_limit = np.logical_or(
            np.abs(q - q_lower) < 1e-4,
            np.abs(q - q_upper) < 1e-4,
        )
        if verbose:
            print(f"  IK failed after {max_iter} iters:"
                  f" pos={final_pos_err*1000:.1f}mm"
                  f" rot={math.degrees(final_rot_err):.1f}°")
            print(f"    target pos: {p_target}")
            print(f"    q (deg): {np.degrees(q).round(1)}")
            if np.any(at_limit):
                print(f"    AT LIMIT joints: {np.where(at_limit)[0]}")
        return None

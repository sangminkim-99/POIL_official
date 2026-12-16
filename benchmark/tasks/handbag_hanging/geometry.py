"""Handbag-hanging geometry constants and pose-sampling boxes.

The handle is a stiff leather-strap arch (half-ellipse of single-axis hinges)
whose apex is a free ``keystone`` body the controller grasps via a soft mocap
weld. Both arms descend to the bag's two top corners (sewn by ``connect``
equalities). Because each hinge bends only about local +y and its ``springref``
equals its compile-time angle, the strap holds the arch shape with no stored
torque and the bag cannot spin about the handle axis.

Task: starting with the bag dangling from the grasp, carry the handle over the
wall-mounted hook bar and drape it so the bar threads through the handle loop;
the bag then hangs from the hook. (Insertion-style threading, not a pickup.)

All arch/scene geometry lives in ``strap_geometry`` (single source of truth,
shared with the XML generator and keypoints). This module re-exports the
task-facing names and adds the trajectory / pose-sampling constants.
"""

import numpy as np
import mujoco
from poil.bcsdm.rigid_body import euler_to_quat, quat_to_rotmat

from benchmark.tasks.handbag_hanging import strap_geometry as sg


# ---------------------------------------------------------------------------
# Body-name conventions (the run loop / keypoints / demo gen import these).
# ---------------------------------------------------------------------------
CONTROL_BODY_NAME = sg.KEYSTONE_BODY            # "keystone" -- the grasped apex
MOCAP_BODY_NAME = "grip"                         # mocap target the policy drives
WELD_NAME = "grasp"                              # soft mocap weld
BAG_BODY_NAME = "bag"

HANDLE_BODY_NAMES = list(sg.HANDLE_BODY_NAMES)   # left tip -> apex -> right tip
N_HANDLE_BODIES = len(HANDLE_BODY_NAMES)

# ---------------------------------------------------------------------------
# Bag geometry (matches assets/handbag.xml via strap_geometry).
# ---------------------------------------------------------------------------
BAG_HALF_X = sg.BAG_HALF_X
BAG_HALF_Y = sg.BAG_HALF_Y
BAG_HALF_Z = sg.BAG_HALF_Z

# Strap segment geometry (for keypoint surface sampling; segments vary slightly
# in length so keypoints.py uses strap_geometry.handle_body_capsule_specs()).
SEG_RADIUS = sg.STRAP_T

# ---------------------------------------------------------------------------
# Wall-hook geometry, exposed under ROD_* names (success.py / keypoints.py /
# demo_generator import these). The "rod" is the hook bar running along world
# -y at height HOOK_Z; the handle arch drapes over it.
# ---------------------------------------------------------------------------
ROD_HEIGHT = sg.HOOK_Z                           # 0.44 -- bar axis z
ROD_RADIUS = sg.HOOK_RADIUS                       # 0.009
ROD_TIP_Y = sg.HOOK_Y_FAR                         # 0.01 -- free end of bar
ROD_BASE_Y = sg.HOOK_Y_NEAR                       # 0.11 -- near the wall
ROD_MID_Y = sg.HOOK_Y_MID                         # 0.06

# ---------------------------------------------------------------------------
# Trajectory.
#
# The grasp starts holding the handle apex above the dangling bag (GRIP world
# pose). The threading motion carries the apex up and toward the hook bar's
# y, lowers so the bar passes through the handle loop, then (in demo gen)
# releases so the bag hangs from the hook.
#
#   W0 START   : grasp at start pose (bag dangles below).
#   W1 CARRY   : up & toward the bar (x=0, y=HANG_Y, high z); quat -> identity.
#   W2 DESCEND : lower toward the bar.
#   W3 DRAPE   : lower so the bar threads through the handle loop.
#   (demo gen adds RELEASE + WITHDRAW; eval holds the drape pose.)
# ---------------------------------------------------------------------------
HANG_Y = sg.HOOK_Y_MID                            # 0.06 -- thread at bar mid-y
CARRY_Z = 0.52
DESCEND_Z = 0.5
DRAPE_Z = 0.47
WITHDRAW = np.array([0.0, -0.12, 0.42])

FLOOR_Z = 0                                        # floor world height

Q_GRASP_DEFAULT = euler_to_quat(0.0, 0.0, 0.0)

GOAL_POS = np.array([0.0, HANG_Y, DRAPE_Z])
GOAL_QUAT = Q_GRASP_DEFAULT.copy()

# ---------------------------------------------------------------------------
# Pose-sampling distributions for the grasp (keystone) START pose. The bag
# dangles from this pose; the policy must carry it to the hook. Mirrors the
# wire/old-handbag structure: sample (x, y) box + yaw about world z, fixed z.
# ---------------------------------------------------------------------------
START_Z = float(sg.GRIP[2])                       # 0.42 -- grasp start height
TRAIN_Z = START_Z                                  # alias kept for demo gen API

TRAIN_X_RANGE = (-0.1, 0.1)
TRAIN_Y_RANGE = (-0.25, -0.15)
# Full yaw range: the demo's LIFT segment slerps start_quat -> identity, so
# the handle is de-yawed back to the threading orientation before CARRY
# begins. Any start yaw is therefore recoverable by the policy.
TRAIN_YAW_RANGE = (-np.pi, np.pi)

# Far (OOD) eval distribution used in Table II (rejection-sampled outside Near).
WIDE_X_RANGE = (-0.80, 0.80)
WIDE_Y_RANGE = (-0.25, -0.15)
WIDE_YAW_RANGE = (-np.pi, np.pi)

# Settle: bag dangles from the grasp and the arch damps its transients.
# ~0.8 s at dt=0.002.
SETTLE_STEPS = 2000


# ---------------------------------------------------------------------------
# Start-pose placement.
#
# The bag is back to a standalone free body (not in the strap's kinematic
# tree), so when the keystone is moved to a new start pose, the bag stays at
# its compile pose unless we rigidly carry it with the same transform. Else
# the two `connect` equalities start violated and settle yanks the apex off
# the grip. ``place_bag_for_start`` applies the keystone's start transform
# (relative to the compile grasp pose) to the bag at episode start.
# ---------------------------------------------------------------------------
GRIP_COMPILE = np.asarray(sg.GRIP, dtype=float)               # (0,-0.20,GRIP_Z)
BAG_OFFSET_FROM_GRIP = np.asarray(sg.BAG_START, dtype=float) - GRIP_COMPILE


def place_bag_for_start(model, data, start_pos, start_quat):
    """Rigidly carry the bag's free-joint qpos with the keystone's start
    transform, so the strap->bag connect equalities are satisfied at t=0.

    Run after the controlled body (keystone) is placed, before mj_forward."""
    start_pos = np.asarray(start_pos, dtype=float)
    start_quat = np.asarray(start_quat, dtype=float)
    R = quat_to_rotmat(start_quat)
    bag_pos = start_pos + R @ BAG_OFFSET_FROM_GRIP

    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, BAG_BODY_NAME)
    jadr = int(model.jnt_qposadr[int(model.body_jntadr[bid])])
    dofadr = int(model.jnt_dofadr[int(model.body_jntadr[bid])])
    data.qpos[jadr:jadr + 3] = bag_pos
    data.qpos[jadr + 3:jadr + 7] = start_quat
    data.qvel[dofadr:dofadr + 6] = 0.0


def keystone_pose_for_bag(bag_x, bag_y, yaw=0.0):
    """Keystone start pose corresponding to a bag at (bag_x, bag_y) with yaw.
    The keystone sits ARCH_HEIGHT above the bag top, yawed about world +z."""
    pos = np.array([bag_x, bag_y, START_Z])
    quat = euler_to_quat(0.0, 0.0, float(yaw))
    return pos, quat

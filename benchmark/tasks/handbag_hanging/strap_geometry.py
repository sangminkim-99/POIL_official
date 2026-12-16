"""Shared arch-strap geometry for the handbag-hanging task.

Single source of truth for the leather-handle arch so the XML generator
(``_generate_handbag_xml.py``), the task constants (``geometry.py``), and
the keypoint sampler (``keypoints.py``) never drift.

Design (from the validated handbag_claude model):

  * The handle is a half-ellipse arch of ``M = 2*HALF_N`` capsule segments.
    The arch apex sits at a free-floating ``keystone`` sphere; the two arms
    descend to the bag's two top corners and are sewn there by ``connect``
    equalities. The grasp is a soft weld from a mocap body (``grip``) to the
    keystone, so the controller drives the apex of the handle.

  * Each hinge rotates about local +y only (the arch lives in the x-z plane),
    so there is no twist DOF -> the bag cannot spin about the handle axis.
    Each joint's ``springref`` equals its compile-time bend angle, so the
    strap's rest pose IS the arch shape: zero stored torque at t=0 (this is
    what makes the lift stable; a flat-rest strap fires a torque burst when
    the weld activates and flings the bag).

All lengths in metres, angles in radians.
"""

import numpy as np

# ---- Arch knobs -------------------------------------------------------------
HALF_N = 8                  # segments per side
ARCH_SPAN = 0.14            # full width of the arch (x)
ARCH_HEIGHT = 0.1         # apex height above the arch ends (z)
STRAP_T = 0.004             # capsule radius
STIFFNESS = 0.01             # per-hinge bending stiffness
DAMPING = 0.02              # per-hinge damping 
SEG_MASS = 0.015            # per-segment mass (kg); keystone uses the same
KEYSTONE_RADIUS = 0.006

M = 2 * HALF_N              # 16 segments total

# ---- Bag --------------------------------------------------------------------
BAG_HALF_X = 0.07
BAG_HALF_Y = 0.025
BAG_HALF_Z = 0.03
BAG_MASS = 1.0                # bumped: heavier resists drag during flop

# Bag start pose (world). The strap is sized so its two arm ends land exactly
# on the bag's two top corners (BAG_HALF_X, +-, BAG_HALF_Z) at compile time,
# making the closing connect equalities zero-error at t=0. The bag is a free
# body in the worldbody; both strap tips pin to its two top corners via
# position-only `connect` equalities (briefcase-style two-point suspension).
# No flop hinge -- the bag dangles upright under gravity, BAG_MASS keeps the
# residual roll DOF (rotation about the connect line) damped during carry.
BAG_START = np.array([0.0, -0.20, 0.0])

# ---- Grip / keystone (handle apex) ------------------------------------------
# Apex world pose. keystone z = bag_top_z + ARCH_HEIGHT so the arms span the
# full arch height down to the bag corners.
GRIP = np.array([0.0, -0.20, BAG_START[2] + BAG_HALF_Z + ARCH_HEIGHT])  # (0,-0.20,0.42)

# ---- Wall + hook ------------------------------------------------------------
# Hook bar runs along -y at HOOK_Z; the handle arch drapes over it. The wall
# is sized so its bottom sits on the floor (FLOOR_Z, kept in sync with
# geometry.FLOOR_Z) and its top is a small clearance above the hook.
HOOK_Z = 0.44                           # absolute world height of the bar
HOOK_RADIUS = 0.009
_WALL_BOTTOM_Z = 0
_WALL_TOP_Z = HOOK_Z + 0.10
WALL_POS = np.array([0.0, 0.15, 0.5 * (_WALL_BOTTOM_Z + _WALL_TOP_Z)])
WALL_HALF = np.array([0.15, 0.01, 0.5 * (_WALL_TOP_Z - _WALL_BOTTOM_Z)])
HOOK_Y_NEAR = WALL_POS[1] - 0.04       # 0.11 (near wall)
HOOK_Y_FAR = WALL_POS[1] - 0.14        # 0.01 (free end)
HOOK_Y_MID = 0.5 * (HOOK_Y_NEAR + HOOK_Y_FAR)


def _arch_nodes():
    """Half-ellipse node positions in the x-z plane, apex (node HALF_N) at
    the origin. Returns (nodes[M+1, 2], seg_vec[M, 2], seg_len[M], abs_ang[M])."""
    t = np.linspace(np.pi, 0.0, M + 1)
    nodes = np.stack([(ARCH_SPAN / 2) * np.cos(t), -ARCH_HEIGHT * np.sin(t)], axis=1)
    nodes = nodes - nodes[HALF_N]                 # apex at origin
    seg = np.diff(nodes, axis=0)
    seg_len = np.linalg.norm(seg, axis=1)
    abs_ang = np.arctan2(seg[:, 1], seg[:, 0])    # world angle of each segment
    return nodes, seg, seg_len, abs_ang


_NODES, _SEG, SEG_LEN, ABS_ANG = _arch_nodes()


# right side: apex -> +x end, segments HALF_N..M-1 in order.
RIGHT_ORDER = list(range(HALF_N, M))
# left side: apex -> -x end, segments HALF_N-1..0 reversed AND each segment's
# direction reversed (so effective angle is ang + pi).
LEFT_ORDER = list(range(HALF_N - 1, -1, -1))


class SegSpec:
    """One strap segment as emitted into the kinematic tree."""
    __slots__ = ("name", "side", "k", "pos", "euler", "springref", "length")

    def __init__(self, name, side, k, pos, euler, springref, length):
        self.name = name
        self.side = side          # "r" or "l"
        self.k = k                # index within the side (0 = nearest apex)
        self.pos = pos            # (3,) offset in parent frame
        self.euler = euler        # rotation about +y (rad) relative to parent
        self.springref = springref
        self.length = length      # capsule length (geom fromto 0..length on +x)


def _side_specs(side, order, reverse_dir):
    specs = []
    prev_ang = None
    for k, si in enumerate(order):
        L = float(SEG_LEN[si])
        ang = float(ABS_ANG[si]) + (np.pi if reverse_dir else 0.0)
        if k == 0:
            pos = (0.0, 0.0, 0.0)
            rel = ang                       # parent (keystone) has angle 0
            springref = 0.0
        else:
            pos = (float(SEG_LEN[order[k - 1]]), 0.0, 0.0)
            rel = ang - prev_ang
            springref = rel
        specs.append(SegSpec(
            name="%s_b%d" % (side, k), side=side, k=k,
            pos=pos, euler=rel, springref=springref, length=L,
        ))
        prev_ang = ang
    return specs


RIGHT_SPECS = _side_specs("r", RIGHT_ORDER, reverse_dir=False)
LEFT_SPECS = _side_specs("l", LEFT_ORDER, reverse_dir=True)

# Connect-equality anchor on each side's last body (its outer tip, local +x).
RIGHT_END_BODY = RIGHT_SPECS[-1].name        # r_b7
LEFT_END_BODY = LEFT_SPECS[-1].name          # l_b7
RIGHT_END_ANCHOR = SEG_LEN[M - 1]            # outer tip of last right segment
LEFT_END_ANCHOR = SEG_LEN[0]                 # outer tip of last left segment

# Handle body order left-tip -> apex(keystone) -> right-tip, for keypoint
# layout and success-criterion chain ordering.
KEYSTONE_BODY = "keystone"
HANDLE_BODY_NAMES = (
    [s.name for s in reversed(LEFT_SPECS)]   # l_b7 .. l_b0
    + [KEYSTONE_BODY]
    + [s.name for s in RIGHT_SPECS]          # r_b0 .. r_b7
)


def handle_body_capsule_specs():
    """Per-handle-body local capsule geometry for surface sampling, in the
    same order as ``HANDLE_BODY_NAMES``. Each entry is
    ``(center_local, axis_local, radius, half_length)``.

    Side segments: capsule fromto (0,0,0)->(length,0,0), so the center is at
    (length/2, 0, 0) along local +x. The keystone is a small sphere centered
    at its body origin (axis arbitrary, half_length 0)."""
    by_name = {s.name: s for s in (LEFT_SPECS + RIGHT_SPECS)}
    specs = []
    for name in HANDLE_BODY_NAMES:
        if name == KEYSTONE_BODY:
            specs.append((np.zeros(3), np.array([1.0, 0.0, 0.0]),
                          KEYSTONE_RADIUS, 0.0))
        else:
            L = by_name[name].length
            specs.append((np.array([L / 2, 0.0, 0.0]),
                          np.array([1.0, 0.0, 0.0]), STRAP_T, L / 2))
    return specs

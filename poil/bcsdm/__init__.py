"""Shared Point-set BCSDM controller package.

Used by both the 4-task simulation control benchmark (Sec. IV-B) and the
end-to-end closed-loop execution pipeline with MVTracker (Sec. IV-C).
"""

from poil.bcsdm.trajectory import (
    DemoTrajectory,
    NearestPointResult,
    RigidDemoTrajectory,
    RigidNearestPointResult,
    rigid_procrustes,
)
from poil.bcsdm.rigid_body import (
    apply_rigid_body_velocity,
    euler_to_quat,
    quat_multiply,
    quat_to_rotmat,
    recover_rigid_body_velocity,
    skew_symmetric,
    slerp,
    smooth_interp,
)
from poil.bcsdm.controller import PointSetBCSDMController

__all__ = [
    "DemoTrajectory",
    "NearestPointResult",
    "RigidDemoTrajectory",
    "RigidNearestPointResult",
    "rigid_procrustes",
    "apply_rigid_body_velocity",
    "euler_to_quat",
    "quat_multiply",
    "quat_to_rotmat",
    "recover_rigid_body_velocity",
    "skew_symmetric",
    "slerp",
    "smooth_interp",
    "PointSetBCSDMController",
]

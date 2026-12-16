"""Pick-place-on-plate geometry constants.

Floor scene: mug starts somewhere on the floor in a box near -X, plate
sits on the floor at +X. The trajectory is lift -> translate -> place
(no obstacle in the way; this is a sanity check for instant_policy).
"""

import numpy as np
from poil.bcsdm.rigid_body import euler_to_quat


# Plate (matches assets/plate.xml: pos=(0.20, 0, 0.005), cylinder size=(0.06, 0.005)).
PLATE_CENTER_XY = np.array([0.20, 0.0])
PLATE_HALF_THICKNESS = 0.005
PLATE_TOP_Z = 2 * PLATE_HALF_THICKNESS   # 0.01

# Object half-height (matches assets/small_mug.xml). Despite the name,
# the asset is now a 6 cm cube — half-edge = 0.030. Variable name kept
# for compatibility with pipeline code that imports it.
MUG_HALF_HEIGHT = 0.030

# Cube start: box on the floor centered around (-0.20, 0).
#
# Paper convention: TRAIN is a 0.20 m (X) × 0.10 m (Y) rectangle plus
# yaw ∈ [-π, π]. WIDE doubles both extents (0.40 × 0.20) and
# rejection-samples out the train box. The same convention is used for
# insertion and shelf_relocation.
START_X_RANGE = (-0.30, -0.10)
START_Y_RANGE = (-0.05, 0.05)
START_Z = MUG_HALF_HEIGHT                 # 0.030 — cube rests on floor

# Far (OOD) eval distribution used in Table II (rejection-sampled outside Near).
WIDE_X_RANGE = (-0.30, -0.10)
WIDE_Y_RANGE = (-0.40, 0.40)

# Goal: mug centered on plate top with a fixed yaw (every demo
# converges to the SAME goal pose regardless of start yaw — gives
# downstream policies a single target to learn).
GOAL_XY = PLATE_CENTER_XY.copy()
GOAL_Z = PLATE_TOP_Z + MUG_HALF_HEIGHT     # 0.055
GOAL_QUAT = euler_to_quat(0, 0, 0)

# Lift waypoint: ~10 cm above plate top.
LIFT_Z = 0.20

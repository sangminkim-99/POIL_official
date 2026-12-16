"""Rod geometry constants and pose-sampling boxes for the insertion task.

These match ``assets/wall_rod.xml`` and the demo trajectory generator.
"""

import numpy as np
from poil.bcsdm.rigid_body import euler_to_quat


# ---------------------------------------------------------------------------
# Rod geometry (matches assets/wall_rod.xml)
# ---------------------------------------------------------------------------
ROD_WALL_Y = 0.5          # wall position
ROD_RADIUS = 0.008
ROD_HALFLEN = 0.10
ROD_HEIGHT = 0.20         # z position of rod center
ROD_TIP_Y = ROD_WALL_Y - ROD_HALFLEN * 2   # 0.30 (tip, far from wall)
ROD_BASE_Y = ROD_WALL_Y                     # 0.50 (wall surface)

# Goal orientation: handle faces +y (toward rod), mug upright
Q_HANDLE_TOWARD_ROD = euler_to_quat(0, 0, 0)

# Rod entrance: just in front of rod tip
ROD_ENTRANCE_POS = np.array([-0.05, ROD_TIP_Y - 0.02, ROD_HEIGHT])
# Insertion target: deep along rod (close to wall)
ROD_INSERT_POS = np.array([-0.05, ROD_WALL_Y - 0.07, ROD_HEIGHT])

# Training-time sampling box. ``generate_initial_poses`` draws from this box;
# ``generate_wide_eval_poses`` treats this box as IN-distribution and samples
# only points OUTSIDE it.
#
# Paper convention: TRAIN is a 0.20 m (X) × 0.10 m (Y) rectangle plus
# yaw ∈ [-π, π]. WIDE doubles both extents (0.40 × 0.20) and
# rejection-samples out the train box. The same convention is used for
# pick_place and shelf_relocation.
#
# Y range backs off from the rod tip (y=0.30) by up to 10 cm: insertion
# is the dominant motion in the full task, and a 5-cm approach window
# was too narrow to register as randomization in the success table.
TRAIN_X_RANGE = (-0.10, 0.10)
TRAIN_Y_RANGE = (0.20, 0.30)
TRAIN_Z = 0.045
# Far (OOD) eval distribution used in Table II (rejection-sampled outside Near).
WIDE_X_RANGE = (-0.80, 0.80)
WIDE_Y_RANGE = (0.20, 0.30)

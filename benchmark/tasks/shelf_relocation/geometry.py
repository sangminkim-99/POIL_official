"""Shelf-relocation geometry constants and pose-sampling boxes.

The shelf is an open-front cubby with a single horizontal divider:
the book starts upright on the lower shelf board and must end up
inserted into a slot between four static books on the top shelf.
A naive end-pose-only policy will interpolate straight from start
→ goal, cutting through the top board — that's one failure mode
the task exposes. The second failure mode is yaw misalignment:
the slot is only ~2× a book's thickness, so the policy must rotate
the book to the slot orientation before descending into it.

These match ``assets/shelf.xml`` + ``assets/book.xml`` and the demo
trajectory generator.
"""

import numpy as np
from poil.bcsdm.rigid_body import euler_to_quat


# ---------------------------------------------------------------------------
# Shelf geometry (matches assets/shelf.xml)
# ---------------------------------------------------------------------------
SHELF_OUTER_W = 0.60                      # x extent
SHELF_OUTER_H = 0.30                      # z extent
SHELF_OUTER_D = 0.30                      # y extent
SHELF_WALL_THICKNESS = 0.01

SHELF_FRONT_Y = 0.30                      # open face (y)
SHELF_BACK_Y = SHELF_FRONT_Y + SHELF_OUTER_D     # 0.60
SHELF_LEFT_X = -SHELF_OUTER_W / 2           # -0.30
SHELF_RIGHT_X = SHELF_OUTER_W / 2          # +0.30

LOWER_SHELF_TOP_Z = 0.10                  # top surface of lower shelf board
TOP_BOARD_TOP_Z = SHELF_OUTER_H            # 0.30 (top of structure)

# ---------------------------------------------------------------------------
# Book geometry (matches assets/book.xml).
# Book is upright on the shelf with its spine (+Y face) toward the front
# when yaw=0. Dimensions are half-extents in the body's local frame:
#   X (thickness, spine-to-spine when shelved) : 0.030 m -> half 0.015
#   Y (cover-to-cover, spine in +Y direction)  : 0.120 m -> half 0.060
#   Z (height)                                 : 0.150 m -> half 0.075
# ---------------------------------------------------------------------------
BOOK_HALF_THICKNESS = 0.015
BOOK_HALF_WIDTH = 0.060
BOOK_HALF_HEIGHT = 0.075

# Kept for compatibility with pipeline code that imports MUG_HALF_HEIGHT.
MUG_HALF_HEIGHT = BOOK_HALF_HEIGHT

# ---------------------------------------------------------------------------
# Top-shelf slot (matches assets/shelf.xml).
#
# Four static books sit on the top board at z-center 0.375, y-center 0.45.
# Inner book centers at x = ±0.045 (each 0.030 m thick) bound a 0.060 m
# gap centered at x = 0. The in-hand book must descend into this gap.
# ---------------------------------------------------------------------------
SLOT_WIDTH = 0.060                                   # gap along X
SLOT_CENTER_XY = np.array([0.0, 0.45])
SLOT_CENTER_Z = TOP_BOARD_TOP_Z + BOOK_HALF_HEIGHT   # 0.375

# Static-book center positions (book.xml: static_book_far_left/left/right/far_right).
# Kept here so InstantPolicy / PointPolicy adapters can reference the same
# numerical values when picking landmark anchors.
STATIC_BOOK_FAR_LEFT_X = -0.075
STATIC_BOOK_LEFT_X = -0.045
STATIC_BOOK_RIGHT_X = +0.045
STATIC_BOOK_FAR_RIGHT_X = +0.075
STATIC_BOOK_Y = 0.45
STATIC_BOOK_Z = SLOT_CENTER_Z

# ---------------------------------------------------------------------------
# Book placement
# ---------------------------------------------------------------------------
# The book body's local frame has its center at the geometric center, so
# to rest on a surface at world z = z_surf set book center z = z_surf +
# BOOK_HALF_HEIGHT.
START_Z = LOWER_SHELF_TOP_Z + BOOK_HALF_HEIGHT       # 0.175
GOAL_Z = SLOT_CENTER_Z                                # 0.375

# Goal pose: book centered in the slot, upright, spine facing +Y (yaw=0).
# The book is 180°-symmetric about its vertical axis (front cover vs.
# back cover) — success.py treats yaw=0 and yaw=π as both correct.
GOAL_POS = np.array([SLOT_CENTER_XY[0], SLOT_CENTER_XY[1], GOAL_Z])
GOAL_QUAT = euler_to_quat(0, 0, 0)

# ---------------------------------------------------------------------------
# Demo waypoints (intermediate). The trajectory is:
#   start -> PULL_OUT -> LIFT -> OVER_SLOT -> GOAL
# ``PULL_OUT_Y`` clears the front face (y=0.30) by 10 cm.
# ``LIFT_Z`` sits 10 cm above the static books' top (z = 0.45).
# ---------------------------------------------------------------------------
PULL_OUT_Y = 0.20                          # 10 cm in front of shelf opening
LIFT_Z = 0.55                              # 10 cm above static-book tops

# ---------------------------------------------------------------------------
# Pose-sampling distributions.
#
# Paper convention: TRAIN is a 0.20 m (X) × 0.10 m (Y) rectangle plus
# yaw ∈ [-π, π]. WIDE is ~2× train extents bounded by the bay
# clearance and rejection-samples out the train box. The same
# convention is used for insertion and pick_place.
#
# TRAIN box:  starts inside the bay on the lower shelf. Yaw is
#             random; goal is fixed, so demos converge to the same
#             final keypoints (up to 180° book symmetry).
# WIDE box:   OOD eval — wider x/y range still inside the bay.
#             Rejection sampler in demo_generator excludes the train
#             box, so every WIDE pose is strictly out of distribution.
# ---------------------------------------------------------------------------
TRAIN_X_RANGE = (-0.10, 0.10)
TRAIN_Y_RANGE = (0.40, 0.50)
TRAIN_Z = START_Z

# WIDE: as far as the book fits on the lower shelf without colliding
# with sidewalls or the back wall, accounting for arbitrary yaw — the
# book's bounding-circle radius (corner of the X×Y rectangle) is
# sqrt(0.015² + 0.060²) ≈ 0.062 m, so leave at least that much
# clearance from each interior wall face.
#   sidewalls interior: |x| < 0.29 - 0.062 ≈ 0.228
#   front opening:      y > 0.30 + 0.062 ≈ 0.362
#   back wall front:    y < 0.59 - 0.062 ≈ 0.528
# Far (OOD) eval distribution used in Table II (rejection-sampled outside Near).
WIDE_X_RANGE = (-0.28, 0.28)
WIDE_Y_RANGE = (0.40, 0.50)

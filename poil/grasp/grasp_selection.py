#!/usr/bin/env python3
"""Grasp detection client pipeline.

Runs in the ``mvtrack2control`` conda environment.  Captures multi-camera RGBD,
segments object & part via Rex-Omni + SAM2, sends RGBD + object mask to the
AnyGrasp server (run_grasp_server.py) over LCM, receives grasp candidates,
filters by part proximity, and publishes the best grasp as GRASP_COMMAND.

Requires run_grasp_server.py to be running in the ``anygrasp`` env.

Phases:
  A. Startup (parse args, load config)
  B. Capture RGBD snapshot from live cameras (or load from disk)
  C. Object & part segmentation (Rex-Omni + SAM2)
  D. Send GRASP_REQUEST, receive GRASP_RESULT from server
  E. Build part point cloud, filter grasps by part proximity
  F. Publish best grasp pose over LCM (GRASP_COMMAND)
  G. Visualization (optional, --debug)
"""

import argparse
import json
import math
import os
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from poil.transport.config import load_config
from poil.transport.messages import grasp_candidates_t, grasp_command_t, grasp_request_t, grasp_result_t
from poil.transport.receiver import RealWorldReceiver
from poil.transport.transport import create_transport


# ──────────────────────────────────────────────────────────────────────────────
# Phase B: Capture RGBD snapshot
# ──────────────────────────────────────────────────────────────────────────────


def capture_snapshot(receiver: RealWorldReceiver, output_dir: str) -> str:
    """Grab the latest frame from each camera and save in load_multiview_data format."""
    os.makedirs(output_dir, exist_ok=True)

    data = receiver.get_tracking_data()
    rgbs = data["rgbs"]    # (V, K, H, W, 3) float32 [0-255]
    depths = data["depths"]  # (V, K, H, W, 1) float32, scaled
    V = rgbs.shape[0]
    scale_factor = receiver.config.scale_factor

    views_json = []
    for i in range(V):
        rgb = rgbs[i, -1].astype(np.uint8)  # (H, W, 3) RGB
        depth = depths[i, -1, :, :, 0] / scale_factor  # unscale -> meters

        rgb_path = os.path.join(output_dir, f"rgb_{i}.png")
        cv2.imwrite(rgb_path, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

        depth_path = os.path.join(output_dir, f"depth_{i}.npy")
        np.save(depth_path, depth.astype(np.float32))

        cam = receiver.config.cameras[i]
        intr = receiver.intrinsics[i]
        if intr is None:
            raise RuntimeError(
                f"Camera {i} intrinsics not received from sender. "
                "Ensure run_sender.py is running and CAMERA_INFO is being published."
            )
        extr = receiver.extrinsics[i]

        views_json.append({
            "camera_name": cam.name,
            "intrinsic": intr.tolist(),
            "extrinsic": extr.tolist(),
            "dist_coeffs": cam.dist_coeffs.tolist(),
        })

    cameras_path = os.path.join(output_dir, "cameras.json")
    with open(cameras_path, "w") as f:
        json.dump({"views": views_json}, f, indent=2)

    print(f"[Snapshot] Saved {V} views to {output_dir}")
    return output_dir


# ──────────────────────────────────────────────────────────────────────────────
# Phase C: Object & part segmentation
# ──────────────────────────────────────────────────────────────────────────────


def segment_object_and_part(
    data_dir: str,
    object_phrase: str,
    part_phrase: str,
    device: str = "cuda",
) -> tuple:
    """Segment object and part in each view using Rex-Omni + SAM2.

    Returns
    -------
    object_masks : list of (H, W) bool arrays
    part_masks : list of (H, W) bool arrays
    mv_data : MultiViewData
    """
    from PIL import Image as PILImage

    from poil.perception.grounding import SemanticGrounder
    from poil.perception.segmentor import SAM2Segmentor
    from poil.perception.pointcloud import load_multiview_data

    mv_data = load_multiview_data(data_dir)
    grounder = SemanticGrounder()
    segmentor = SAM2Segmentor(device=device)

    object_masks = []
    part_masks = []

    for view in mv_data.views:
        print(f"\n  [View {view.view_idx}] Segmenting...")
        rgb_pil = view.rgb

        # Step 1: Ground the object phrase
        obj_preds = grounder.ground_phrases(rgb_pil, [object_phrase])
        obj_boxes = [
            det["coords"]
            for det in obj_preds.get(object_phrase, [])
            if det.get("type") == "box"
        ]
        if not obj_boxes:
            print(f"    WARNING: No object detected for '{object_phrase}' in view {view.view_idx}")
            H, W = np.asarray(rgb_pil).shape[:2]
            object_masks.append(np.zeros((H, W), dtype=bool))
            part_masks.append(np.zeros((H, W), dtype=bool))
            continue

        obj_box = obj_boxes[0]
        print(f"    Object box: {[f'{c:.1f}' for c in obj_box]}")

        # Step 2: Segment object with SAM2
        segmentor.set_image(rgb_pil)
        obj_mask, obj_score = segmentor.segment_box(obj_box)
        print(f"    Object mask: {obj_mask.sum()} pixels, score={obj_score:.3f}")
        object_masks.append(obj_mask)

        # Step 3: Crop to object bbox, ground part phrase within crop
        x0, y0, x1, y1 = [int(c) for c in obj_box]
        rgb_np = np.asarray(rgb_pil)
        H, W = rgb_np.shape[:2]
        x0c, y0c = max(0, x0), max(0, y0)
        x1c, y1c = min(W, x1), min(H, y1)
        crop = rgb_np[y0c:y1c, x0c:x1c]
        crop_pil = PILImage.fromarray(crop)

        part_preds = grounder.ground_phrases(crop_pil, [part_phrase])
        part_boxes_crop = [
            det["coords"]
            for det in part_preds.get(part_phrase, [])
            if det.get("type") == "box"
        ]
        if not part_boxes_crop:
            print(f"    WARNING: No part detected for '{part_phrase}' in view {view.view_idx}")
            part_masks.append(np.zeros((H, W), dtype=bool))
            continue

        # Map part bbox from crop coords back to full image coords
        px0, py0, px1, py1 = part_boxes_crop[0]
        part_box_full = [px0 + x0c, py0 + y0c, px1 + x0c, py1 + y0c]
        print(f"    Part box (full): {[f'{c:.1f}' for c in part_box_full]}")

        # Step 4: Segment part with SAM2 (image already set)
        part_mask, part_score = segmentor.segment_box(part_box_full)
        part_mask = part_mask.astype(bool) & obj_mask.astype(bool)
        print(f"    Part mask: {part_mask.sum()} pixels, score={part_score:.3f}")
        part_masks.append(part_mask)

    return object_masks, part_masks, mv_data


# ──────────────────────────────────────────────────────────────────────────────
# Phase D: Request grasps from server via LCM
# ──────────────────────────────────────────────────────────────────────────────


def request_grasps(
    mv_data,
    object_masks: list,
    max_gripper_width: float,
    gripper_height: float,
    top_down_grasp: bool,
    transport=None,
    lcm_url: str = "",
    timeout: float = 30.0,
) -> dict:
    """Send GRASP_REQUEST and wait for GRASP_RESULT from the server.

    When a shared transport is passed (e.g. from RealWorldReceiver), its
    handler thread already pumps messages, so we only subscribe a callback
    and wait.  When no transport is given we create our own and run a
    handle_timeout loop.

    Returns
    -------
    result : dict with keys num_grasps, translations, rotations, widths, scores
    """
    own_transport = transport is None
    if own_transport:
        transport = create_transport(lcm_url=lcm_url)

    req = grasp_request_t.from_views(
        views=mv_data.views,
        object_masks=object_masks,
        max_gripper_width=max_gripper_width,
        gripper_height=gripper_height,
        top_down_grasp=top_down_grasp,
    )

    result_holder = {"result": None}
    received = threading.Event()

    def on_result(channel, data):
        try:
            msg = grasp_result_t.decode(data)
            result_holder["result"] = msg.unpack()
            received.set()
        except Exception as e:
            print(f"  ERROR decoding GRASP_RESULT: {e}")

    transport.subscribe("GRASP_RESULT", on_result)

    stop_flag = threading.Event()
    if own_transport:
        # No external handler thread — pump messages ourselves
        def handle_loop():
            while not stop_flag.is_set():
                transport.handle_timeout(100)

        thread = threading.Thread(target=handle_loop, daemon=True)
        thread.start()

    payload_kb = len(req.payload_data) / 1024
    print(f"  Sending GRASP_REQUEST ({payload_kb:.0f} KB, {len(mv_data.views)} views)...")
    transport.publish("GRASP_REQUEST", req.encode())

    print(f"  Waiting for GRASP_RESULT (timeout={timeout}s)...")
    if not received.wait(timeout=timeout):
        stop_flag.set()
        raise TimeoutError(
            f"No GRASP_RESULT received within {timeout}s. "
            "Is run_grasp_server.py running in the anygrasp env?"
        )

    stop_flag.set()
    return result_holder["result"]


# ──────────────────────────────────────────────────────────────────────────────
# Phase E: Build part point cloud, filter grasps by part proximity
# ──────────────────────────────────────────────────────────────────────────────


# How much to shrink a mask before unprojecting it.  See build_part_cloud.
GRASP_MASK_EROSION_PX = 1


def build_scene_masks(mv_data, bounds=None, object_masks=None):
    """Per-view masks covering the whole SCENE, not just the target object.

    AnyGrasp was trained on cluttered scenes: a table with things on it, seen
    from one camera.  Handing it a cloud that is only the object is out of that
    distribution in two ways at once — there is no supporting surface to reason
    about, and its collision check has nothing to collide with, so it proposes
    grasps that a real gripper would drive through the table on the way in.
    Sending the scene and picking a grasp near the object afterwards keeps the
    input in distribution and moves the selection to where we can see it.

    ``bounds`` is (xmin, xmax, ymin, ymax, zmin, zmax) in WORLD coordinates,
    and it matters: without it the cloud is the whole room, and AnyGrasp's
    workspace limits are derived from the cloud's own extent.

    ``object_masks``, when given, are OR-ed back in, so a target the bounds
    would have clipped is still fully present.
    """
    from poil.perception.pointcloud import unproject_depth

    masks = []
    for i, view in enumerate(mv_data.views):
        valid = np.asarray(view.depth) > 0
        if bounds is not None:
            ys, xs = np.where(valid)
            pts, _ = unproject_depth(
                depth=view.depth, mask=valid,
                intrinsic=view.intrinsic, extrinsic=view.extrinsic)
            lo = np.asarray(bounds[0::2], dtype=float)
            hi = np.asarray(bounds[1::2], dtype=float)
            inside = np.all((pts >= lo) & (pts <= hi), axis=1)
            keep = np.zeros_like(valid)
            keep[ys[inside], xs[inside]] = True
            valid = keep
        if object_masks is not None and i < len(object_masks):
            valid |= np.asarray(object_masks[i]).astype(bool)
        masks.append(valid)
        print(f"    View {i}: scene mask {int(valid.sum())} px"
              + (f" (bounds-cropped)" if bounds is not None else ""))
    return masks

# Statistical outlier removal on the grasp part cloud.  Off: it was sized
# against a tabletop smear this sensor no longer produces, and the cloud it
# trims is the one that decides which grasps are near the part.
GRASP_PART_OUTLIER_REMOVAL = False


def build_part_cloud(mv_data, part_masks: list):
    """Build merged part point cloud in world frame for proximity filtering."""
    from poil.perception.pointcloud import (
        PointCloud3D,
        erode_mask,
        merge_pointclouds,
        statistical_outlier_removal,
        unproject_depth,
    )

    part_clouds = []
    for view, mask in zip(mv_data.views, part_masks):
        # 1 px, not 2.  The erosion is there to keep the mask's own boundary
        # pixels out of the cloud, and on this cell's ZED (measured
        # 2026-08-25) the boundary no longer carries depth at all — only ~2/3
        # of an object mask does — so a thicker kernel only eats interior.
        mask_eroded = erode_mask(mask, erosion_px=GRASP_MASK_EROSION_PX)
        pts, _ = unproject_depth(
            depth=view.depth,
            mask=mask_eroded,
            intrinsic=view.intrinsic,
            extrinsic=view.extrinsic,
        )
        if len(pts) > 0:
            part_clouds.append(PointCloud3D(
                points=pts.astype(np.float32),
                source_view=np.full(len(pts), view.view_idx, dtype=np.int32),
            ))

    cloud = merge_pointclouds(part_clouds)
    if GRASP_PART_OUTLIER_REMOVAL and len(cloud.points) > 0:
        cloud = statistical_outlier_removal(cloud)
    print(f"  Part cloud: {len(cloud.points)} points")
    return cloud


def build_scene_collision_tree(
    mv_data, object_masks: list, T_world_to_base: np.ndarray,
    max_points: int = 40000,
    workspace_bounds=None,
    start_q: np.ndarray | None = None,
    remove_start_robot_radius: float = 0.0,
    robot_type: str = "piper",
    tcp_offset: float | None = None,
    gripper_width: float | None = None,
    geom_override: dict | None = None,
):
    """KDTree of the *static environment* (scene minus the grasped object), in the
    robot base frame — the obstacle set for the post-grasp collision metric.

    The object being grasped is removed (``~object_mask`` per view): the gripper
    and the carried object legitimately occupy the object's rest volume, so
    counting those points would flag every grasp. Everything else the depth
    cameras saw — table, walls, rack, neighboring clutter — stays as obstacles.

    Points are transformed world→base so they share the frame the IK sweep works
    in (``kin.fk`` gives link poses in base frame). Randomly capped to
    ``max_points`` to bound the per-query cost; a random cap preserves the
    *relative* point density that the k-nearest-neighbor clearance relies on.

    Returns ``(tree, n_points)`` where ``tree`` is a ``scipy.spatial.KDTree`` (or
    ``None`` if no obstacle points survive).
    """
    from scipy.spatial import KDTree
    from poil.perception.pointcloud import unproject_depth

    pts_world = []
    for view, obj_mask in zip(mv_data.views, object_masks):
        env_mask = ~np.asarray(obj_mask, dtype=bool)  # scene minus object
        pts, _ = unproject_depth(
            depth=view.depth,
            mask=env_mask,
            intrinsic=view.intrinsic,
            extrinsic=view.extrinsic,
        )
        if len(pts) > 0:
            pts_world.append(pts.astype(np.float64))

    if not pts_world:
        print("  Collision tree: no environment points found.")
        return None, 0

    P = np.concatenate(pts_world, axis=0)

    # Crop to the workspace AABB (world frame) to drop the robot's own home-pose
    # points (and far clutter) before they become phantom obstacles.
    if workspace_bounds is not None:
        b = np.asarray(workspace_bounds, dtype=float)
        keep = ((P[:, 0] >= b[0]) & (P[:, 0] <= b[1]) &
                (P[:, 1] >= b[2]) & (P[:, 1] <= b[3]) &
                (P[:, 2] >= b[4]) & (P[:, 2] <= b[5]))
        n_before = len(P)
        P = P[keep]
        print(f"  Collision tree: workspace crop {n_before} -> {len(P)} points "
              f"(bounds x[{b[0]},{b[1]}] y[{b[2]},{b[3]}] z[{b[4]},{b[5]}])")
        if len(P) == 0:
            print("  Collision tree: workspace crop removed all points.")
            return None, 0

    # world → base so it matches the IK sweep / fk frame
    P_base = (T_world_to_base[:3, :3] @ P.T).T + T_world_to_base[:3, 3]
    if start_q is not None and remove_start_robot_radius > 0.0:
        if robot_type == "panda":
            from poil.grasp.panda_kinematics import PandaKinematics
            kin = PandaKinematics()
        else:
            from realworld.piper_control import PiperKinematics
            kin = PiperKinematics()
        centers, radii = _robot_link_spheres(
            kin, np.asarray(start_q, dtype=float),
            tcp_offset=tcp_offset,
            gripper_width=gripper_width,
            robot_type=robot_type,
            geom_override=geom_override,
        )
        n_before = len(P_base)
        keep = np.ones(n_before, dtype=bool)
        point_tree = KDTree(P_base)
        for c, r in zip(centers, radii):
            idx = point_tree.query_ball_point(c, float(r) + remove_start_robot_radius)
            keep[np.asarray(idx, dtype=int)] = False
        P_base = P_base[keep]
        print(f"  Collision tree: start-robot filter {n_before} -> {len(P_base)} "
              f"points (clearance {remove_start_robot_radius:.3f}m)")
        if len(P_base) == 0:
            print("  Collision tree: start-robot filter removed all points.")
            return None, 0

    if len(P_base) > max_points:
        sel = np.random.choice(len(P_base), max_points, replace=False)
        P_base = P_base[sel]

    print(f"  Collision tree: {len(P_base)} environment points (base frame)")
    return KDTree(P_base), len(P_base)


def antipodal_scores(grasp_data, indices, part_cloud, n_normal: int = 12) -> np.ndarray:
    """Antipodal / force-closure alignment in [0, 1] for each grasp in ``indices``.

    Grasp frame (graspnetAPI): Y = finger-closing axis. For each side we take the
    nearest part-cloud point to the open fingertip ``center ± (width/2)·Y`` as the
    **contact** (nearest, not a radius ball, so a slightly-loose gripper width
    still lands on the surface). At each contact we estimate the local surface
    normal by PCA over its ``n_normal`` nearest neighbors.

    The score is the force-closure condition: each contact normal must align with
    the **line joining the two contacts** ``d`` (not the nominal Y axis — the real
    contact pair may be offset). ``min(|n₁·d̂|, |n₂·d̂|)`` is 1 when both fingers
    press squarely along the grasp line (squeeze passes through both friction
    cones), 0 when either just grazes the surface. MIN over the two so a grasp
    scores high only if BOTH sides are well-seated.
    """
    from scipy.spatial import KDTree

    pts = np.asarray(part_cloud.points)
    tree = KDTree(pts)
    k = int(min(n_normal, len(pts)))

    def normal_at(p):
        _, idx = tree.query(p, k=k)
        Q = pts[np.atleast_1d(idx)]
        Q = Q - Q.mean(axis=0)
        _, _, Vt = np.linalg.svd(Q, full_matrices=False)
        return Vt[-1]  # smallest-variance direction = surface normal

    out = np.zeros(len(indices))
    for j, gi in enumerate(indices):
        c = grasp_data["translations"][gi]
        R = grasp_data["rotations"][gi]
        w = float(grasp_data["widths"][gi])
        y = R[:, 1] / (np.linalg.norm(R[:, 1]) + 1e-9)  # closing axis

        contacts, normals = [], []
        for sgn in (+1.0, -1.0):
            _, i0 = tree.query(c + sgn * (w / 2.0) * y)  # contact = nearest surface pt
            contacts.append(pts[i0])
            normals.append(normal_at(pts[i0]))

        d = contacts[0] - contacts[1]                    # contact-to-contact line
        dn = np.linalg.norm(d)
        if dn < 1e-6:                                    # both fingers hit one point
            out[j] = 0.0
            continue
        d_hat = d / dn
        # Each normal aligned with the grasp line = squeeze within both cones.
        out[j] = min(abs(float(normals[0] @ d_hat)),
                     abs(float(normals[1] @ d_hat)))
    return out


def _norm01(x: np.ndarray) -> np.ndarray:
    """Min-max normalize to [0, 1]; all-equal (incl. singletons) -> all ones."""
    lo, hi = float(np.min(x)), float(np.max(x))
    return (x - lo) / (hi - lo) if hi > lo else np.ones_like(x)


def filter_grasps_by_part(
    grasp_data: dict,
    part_cloud,
    distance_threshold: float = 0.03,
    antipodal_weight: float = 0.0,
) -> tuple:
    """Filter grasps to keep only those near the target part.

    Among the kept grasps the best is normally the highest AnyGrasp score. When
    ``antipodal_weight > 0`` the pick is a convex blend on [0, 1]:
    ``(1-w)·norm(score) + w·antipodal`` (see :func:`antipodal_scores`). w=0
    reproduces the pure-score behavior exactly.

    Returns
    -------
    keep_indices : list of int — indices into grasp_data arrays
    best_idx : int or None — index of best grasp
    """
    from scipy.spatial import KDTree

    n = grasp_data["num_grasps"]
    if n == 0:
        print("  No grasps to filter.")
        return [], None

    translations = grasp_data["translations"]  # (N, 3)

    if len(part_cloud.points) == 0:
        print("  WARNING: Empty part cloud, returning all grasps unfiltered.")
        return list(range(n)), 0

    tree = KDTree(part_cloud.points)

    keep = []
    for i in range(n):
        dist, _ = tree.query(translations[i])
        if dist < distance_threshold:
            keep.append(i)

    print(f"  Part filter: {len(keep)}/{n} grasps within {distance_threshold:.3f}m of part")

    if not keep:
        # Fallback: closest grasp to part centroid
        print("  WARNING: No grasps passed filter. Selecting closest to part centroid.")
        centroid = part_cloud.points.mean(axis=0)
        dists = np.linalg.norm(translations - centroid, axis=1)
        best = int(np.argmin(dists))
        print(f"  Closest distance: {dists[best]:.4f}m")
        return [best], best

    scores = grasp_data["scores"][keep]
    if antipodal_weight > 0.0 and len(part_cloud.points) >= 4:
        anti = antipodal_scores(grasp_data, keep, part_cloud)
        blended = (1.0 - antipodal_weight) * _norm01(scores) + antipodal_weight * anti
        best_local = int(np.argmax(blended))
        print(f"  Antipodal blend (w={antipodal_weight:.2f}): "
              f"best antipodal={anti[best_local]:.3f}, "
              f"score-rank-1 antipodal={anti[int(np.argmax(scores))]:.3f}")
    else:
        best_local = int(np.argmax(scores))
    best_idx = keep[best_local]
    return keep, best_idx


# ──────────────────────────────────────────────────────────────────────────────
# Phase F.5: IK feasibility check (desktop-side, pure math)
# ──────────────────────────────────────────────────────────────────────────────


def _manipulability(kin, q: np.ndarray) -> float:
    """Yoshikawa manipulability ``sqrt(det(J Jᵀ))`` — 0 at a singularity.

    A larger value means the configuration is farther from a singularity, so
    the arm has more freedom to keep tracking small task motions in every
    Cartesian direction. Used to prefer task paths that stay well-conditioned.
    """
    J = kin.jacobian(q)
    return math.sqrt(max(float(np.linalg.det(J @ J.T)), 0.0))


# Per-robot geometry for the sphere-swept collision model, in the EE frame
# (+Z = approach axis, +Y = finger-slide/width axis, X = hand thickness normal;
# see ``*Kinematics.R_GRASP_TO_EE``). The two arms differ enough that sharing one
# set of numbers makes the metric wrong for whichever arm it was not tuned on:
# the Piper's EE frame is link6 (the gripper mount itself, not a Panda-style
# flange), its links are thinner, and its jaws really do slide with the commanded
# width. Every field can still be overridden per-config (see GraspConfig).
#
#   link_radius     capsule radius for the arm links (m)
#   hand_half_width half-span of the hand plate along Y (m)
#   hand_radius     hand-plate sphere radius ≈ half its thickness (m)
#   hand_z          approach-axis heights at which the hand-plate rows sit (m)
#   jaw_y/jaw_z/jaw_r  one sphere per jaw, standing in for the finger volume
#   jaw_tracks_width   True → jaw_y is derived from the grasp width instead
#                      (jaw_y is then the pad offset outside the finger gap)
_ROBOT_COLLISION_GEOM = {
    # Tuned against the Panda URDF in visualize_collision_spheres.py.
    "panda": {
        "link_radius": 0.06,
        "hand_half_width": 0.045, "hand_radius": 0.024, "hand_z": (0.0, 0.0584),
        "jaw_y": 0.06, "jaw_z": 0.02, "jaw_r": 0.05, "jaw_tracks_width": False,
        # Explicit sphere list; None = generate from the scalars above.
        # See _explicit_spheres().
        "spheres": None,
    },
    # Measured off piper_description.xml with the gripper open (all in the link6
    # frame): gripper_base spans z 0→0.063, y ±0.0725, x ±0.035; each finger
    # body spans z 0.059→0.136, x ±0.028, and its pad centre sits at
    # |y| = width/2 + 0.010, z ≈ 0.096. Arm links are ±0.05 at their thickest.
    "piper": {
        "link_radius": 0.03,
        "hand_half_width": 0.05, "hand_radius": 0.02, "hand_z": (0.05,),
        "jaw_y": 0.013, "jaw_z": 0.12, "jaw_r": 0.02, "jaw_tracks_width": True,
        "spheres": None,
    },
}


def resolve_collision_geom(robot_type: str, override=None) -> dict:
    """Merge a geometry ``override`` over the ``robot_type`` preset.

    ``override`` is a plain dict of the :data:`_ROBOT_COLLISION_GEOM` fields —
    typically the ``grasp.collision_geom`` block of a pipeline YAML, or a file
    dumped by ``visualize_collision_spheres.py --dump-geom``. Only the keys it
    contains are replaced, so a config can retune the jaws alone. Unknown keys
    raise, so a typo'd field fails loudly instead of silently doing nothing.
    """
    geom = dict(_ROBOT_COLLISION_GEOM.get(robot_type,
                                          _ROBOT_COLLISION_GEOM["piper"]))
    if override:
        unknown = set(override) - set(geom)
        if unknown:
            raise KeyError(
                f"unknown collision_geom field(s) for {robot_type!r}: "
                f"{sorted(unknown)}; valid: {sorted(geom)}")
        geom.update({k: v for k, v in override.items() if v is not None})
    return geom


def _gripper_local_spheres(geom: dict, tcp_offset: float,
                           gripper_width: float | None = None):
    """Sphere model of the parallel gripper in the EE (hand) frame.

    Hand-frame convention (see ``PandaKinematics.R_GRASP_TO_EE``): +Z is the
    approach axis (hand origin → fingertips), +Y is the finger-slide/width axis,
    X is the hand thickness normal. ``geom`` is one entry of
    :data:`_ROBOT_COLLISION_GEOM` (already merged with any config overrides).

    The arm sphere sweep alone stops at the hand *base*, so the wide flat hand and
    the jaws — the parts that actually touch the object/scene — carry no spheres
    and never enter the cost. This adds them:

      * hand body — rows of spheres spanning the hand width in Y, at the
        ``hand_z`` heights (a flat wide plate; ``hand_radius`` ≈ half its
        thickness), clamped to never sit past the fingertips at ``tcp_offset``;
      * gripper jaws — one large sphere on each of the hand's left/right sides,
        standing in for the finger volume. On the Panda these are fixed (the thin
        per-finger sphere lines were dropped: the wide jaws cover the contact
        volume more faithfully); on the Piper they follow the commanded
        ``gripper_width``, which is how its fingers actually move.

    Returns ``(local_centers (S,3), radii (S,))`` in the hand frame.
    """
    hw = geom["hand_half_width"]
    centers, radii = [], []

    # Flat hand body: rows spread across the hand width in Y.
    for z in geom["hand_z"]:
        z = float(min(z, tcp_offset))
        for y in np.linspace(-hw, hw, 5):
            centers.append([0.0, float(y), z])
            radii.append(geom["hand_radius"])

    # Gripper jaws: one sphere on each of the hand's left/right sides.
    jaw_y = geom["jaw_y"]
    if geom.get("jaw_tracks_width") and gripper_width is not None:
        jaw_y = 0.5 * float(gripper_width) + jaw_y
    for sgn in (-1.0, 1.0):
        centers.append([0.0, sgn * jaw_y, float(min(geom["jaw_z"], tcp_offset))])
        radii.append(geom["jaw_r"])

    return np.asarray(centers), np.asarray(radii)


def spheres_from_generated(kin, q, robot_type="piper", geom_override=None,
                           n_per_link=4, skip_base_links=2, tcp_offset=None,
                           gripper_width=None):
    """The GENERATED sphere model, re-expressed as an explicit per-frame list.

    Seeds the tuner: you start from exactly what the pipeline scores with today
    and edit down from there, rather than from an empty scene.  Every generated
    sphere is assigned to the frame it belongs to and converted into that
    frame's local coordinates, so the result reproduces the generated model at
    ``q`` AND keeps following the arm at every other configuration.

    Arm spheres are generated by interpolating BETWEEN two consecutive link
    origins, so a sphere at parameter ``t`` along segment ``i`` is only rigidly
    attached to frame ``i`` when the segment is a rigid body — which it is: both
    origins belong to the same link, the joint that moves them apart is at the
    segment's far end.  Assigning the whole segment to frame ``i`` is therefore
    exact, not an approximation.
    """
    geom = resolve_collision_geom(robot_type, geom_override)
    Ts = kin.fk(q)
    origins = [T[:3, 3] for T in Ts]
    T_ee = kin.ee_pose(q)
    origins.append(T_ee[:3, 3])

    out = []
    for i in range(skip_base_links, len(origins) - 1):
        a, b = origins[i], origins[i + 1]
        T = Ts[i] if i < len(Ts) else T_ee
        R_inv = T[:3, :3].T
        for t in np.linspace(0.0, 1.0, n_per_link):
            world = a + t * (b - a)
            local = R_inv @ (world - T[:3, 3])
            out.append({"frame": i, "xyz": [float(v) for v in local],
                        "r": float(geom["link_radius"])})

    w = gripper_width if gripper_width is not None else geom.get("max_width", 0.08)
    if tcp_offset is not None:
        loc, rad = _gripper_local_spheres(geom, tcp_offset, w)
        tracks = bool(geom.get("jaw_tracks_width"))
        n_hand = len(geom["hand_z"]) * 5          # the flat-hand rows
        for j, (c, r) in enumerate(zip(loc, rad)):
            e = {"frame": "ee", "xyz": [float(v) for v in c], "r": float(r)}
            if tracks and j >= n_hand:            # the jaw pair follows the width
                e["xyz"][1] -= np.sign(e["xyz"][1]) * 0.5 * float(w)
                e["tracks_width"] = True
            out.append(e)
    return out


def _explicit_spheres(kin, q, spheres, tcp_offset=None, gripper_width=None):
    """Build world-frame spheres from an explicit per-FRAME sphere list.

    Each entry is ``{"frame": <int|"ee">, "xyz": [x, y, z], "r": radius}``:

      * ``frame`` — index into ``kin.fk(q)`` (0 = base, last = the final joint
        frame), or the string ``"ee"`` for the hand frame (``kin.ee_pose(q)``);
      * ``xyz`` — the centre in THAT frame's local coordinates, so the sphere is
        rigidly attached to the link and follows it through the whole task sweep;
      * ``r`` — radius in metres.

    This is the hand-tuned alternative to the generated model.  The generated one
    lays ``n_per_link`` spheres of one ``link_radius`` along each FK segment,
    which is conservative by construction — it inflates thin links to the fattest
    link's radius and cannot be trimmed where the arm is actually slim.  That
    over-approximation is what makes clear configurations report penetration.
    An explicit list can follow the real link volumes, and because each sphere
    names its frame it can be edited per link.

    ``jaw_tracks_width`` still applies to ``"ee"`` spheres via ``gripper_width``:
    an entry may set ``"tracks_width": true`` to have its local +/-Y offset grow
    with half the commanded opening, which is how the Piper's fingers move.
    """
    Ts = kin.fk(q)
    frames = {i: T for i, T in enumerate(Ts)}
    if tcp_offset is not None or True:
        frames["ee"] = kin.ee_pose(q)

    centers, radii = [], []
    for sp in spheres:
        key = sp.get("frame", "ee")
        if not isinstance(key, str):
            key = int(key)
        T = frames.get(key)
        if T is None:
            raise KeyError(
                f"collision sphere names frame {key!r}, which this arm does not "
                f"have (valid: 0..{len(Ts) - 1} or 'ee')")
        local = np.asarray(sp["xyz"], dtype=float).copy()
        if sp.get("tracks_width") and gripper_width is not None:
            local[1] += np.sign(local[1]) * 0.5 * float(gripper_width)
        centers.append(T[:3, :3] @ local + T[:3, 3])
        radii.append(float(sp["r"]))
    if not centers:
        return np.empty((0, 3)), np.empty((0,))
    return np.asarray(centers), np.asarray(radii)


def _robot_link_spheres(kin, q, n_per_link: int = 4, skip_base_links: int = 2,
                        link_radius: float | None = None,
                        tcp_offset: float | None = None,
                        gripper_width: float | None = None,
                        hand_half_width: float | None = None,
                        hand_radius: float | None = None,
                        finger_radius: float | None = None,
                        robot_type: str = "piper", geom_override: dict | None = None):
    """Sphere-swept approximation of the arm + gripper at ``q`` (base frame).

    ``kin.fk(q)`` returns the cumulative link frames ``[T_base, T_j1, …, T_jN]``;
    consecutive origins bound each physical link. We sample ``n_per_link`` points
    along every segment (plus the flange→EE segment) and treat each as a sphere
    center — a cheap capsule proxy that is conservative enough for a clearance
    metric without any mesh model.

    ``skip_base_links`` drops the first N segments (near the base): those links
    barely move and sit right on top of the table/mount the depth camera also
    saw, so including them would flag a static, unavoidable "collision" on every
    grasp.

    When ``tcp_offset`` is given the gripper is appended too (hand + fingers, see
    :func:`_gripper_local_spheres`), transformed by ``kin.ee_pose(q)``; the flat
    wide hand and the fingers therefore contribute to the collision cost. Pass
    ``gripper_width`` (grasp width, m) so the fingers sit at their real spread; if
    omitted, the max opening (0.08) is used as a conservative over-estimate.

    ``robot_type`` picks the arm/gripper geometry from
    :data:`_ROBOT_COLLISION_GEOM`. ``geom_override`` (a dict of the same fields,
    e.g. a pipeline YAML's ``grasp.collision_geom``) is merged over that preset,
    and the ``link_radius`` / ``hand_half_width`` / ``hand_radius`` scalars win
    over both when not None. (``finger_radius`` is accepted for API compatibility
    but unused — the wide jaw spheres replaced the thin per-finger lines.) NOTE
    the arms differ in DOF, so the sphere model must be derived from ``kin.fk``
    alone — never index a fixed link (Piper's ``fk`` returns 7 frames, the
    Panda's 8).

    Returns ``(centers (S,3), radii (S,))`` — per-sphere radii so the thin fingers
    are not over-inflated to the fat ``link_radius``.
    """
    geom = resolve_collision_geom(robot_type, geom_override)
    for key, val in (("link_radius", link_radius),
                     ("hand_half_width", hand_half_width),
                     ("hand_radius", hand_radius)):
        if val is not None:
            geom[key] = val

    if geom.get("spheres"):
        # Explicit list wins outright: it IS the model, so a half-edited mix of
        # hand-placed and generated spheres can never be what gets scored.
        return _explicit_spheres(kin, q, geom["spheres"],
                                 tcp_offset=tcp_offset,
                                 gripper_width=gripper_width)

    Ts = kin.fk(q)
    origins = [T[:3, 3] for T in Ts]
    T_ee = kin.ee_pose(q)
    origins.append(T_ee[:3, 3])  # flange → EE (hand) origin
    origins = np.asarray(origins)

    centers, radii = [], []
    for i in range(skip_base_links, len(origins) - 1):
        a, b = origins[i], origins[i + 1]
        for t in np.linspace(0.0, 1.0, n_per_link):
            centers.append(a + t * (b - a))
            radii.append(geom["link_radius"])

    if tcp_offset is not None:
        w = gripper_width if gripper_width is not None else 0.08
        loc, rad = _gripper_local_spheres(geom, tcp_offset, w)
        world = (T_ee[:3, :3] @ loc.T).T + T_ee[:3, 3]
        centers.extend(list(world))
        radii.extend(list(rad))

    if not centers:
        return np.empty((0, 3)), np.empty((0,))
    return np.asarray(centers), np.asarray(radii)


def _config_penetration(tree, centers, radii, safety_margin: float,
                        k_neighbors: int = 3, return_per_sphere: bool = False):
    """Worst obstacle penetration of a sphere-swept config against ``tree``.

    For each sphere we take the distance to its ``k_neighbors``-th nearest
    obstacle point (a *radius-search* robustness trick: a single stray outlier
    point can't trigger a collision — the k-th neighbor only gets close when a
    genuine surface is near). The signed clearance of the sphere surface is
    ``d_k - radius`` (``radii`` is per-sphere: fat links, thin fingers); the hinge
    penetration is::

        pen = max(0, safety_margin - (d_k - radius))

    which starts rising once the surface enters the ``safety_margin`` band and
    keeps rising as it overlaps. Returns the max over all spheres (0 if clear).

    Note: point clouds are a surface, not a volume, so ``d_k`` saturates for deep
    penetrations — this metric is faithful near contact (the regime that decides
    ranking) and merely *under*-reports very deep overlaps.
    """
    if tree is None or len(centers) == 0:
        return (0.0, np.zeros(len(centers))) if return_per_sphere else 0.0
    k = min(k_neighbors, tree.n)
    if k == 0:
        return (0.0, np.zeros(len(centers))) if return_per_sphere else 0.0
    d, _ = tree.query(centers, k=k)
    d_k = d if k == 1 else d[:, -1]          # k-th nearest per sphere
    clearance = d_k - np.asarray(radii)
    pen = np.maximum(0.0, safety_margin - clearance)
    if return_per_sphere:
        return float(pen.max()), pen
    return float(pen.max())


def _task_reach_sweep(kin, T_grasp_world, T_world_to_base, q_grasp, task_motion,
                      collect=False, ik_kwargs=None, collision=None,
                      tcp_offset=None, gripper_width=None, robot_type="piper"):
    """Sweep IK along the post-grasp task path (object held rigidly).

    Once grasped, the object and the end-effector move together, so the object's
    world-frame incremental motion ``M[t]`` (with ``M[0] = I``) applies verbatim
    to the grasp EE pose::

        T_ee_world(t) = M[t] @ T_grasp_world

    IK is warm-started from the previous waypoint's solution (natural continuity
    check) and the sweep stops at the first unreachable waypoint — from there on
    the arm cannot carry the object further, so the path is blocked.

    Returns a dict with ``task_reach_fraction`` (∈[0,1]), ``task_min_manip``
    (worst manipulability along the reached path), ``task_max_dq`` (largest
    per-step joint jump — a big value flags an elbow/wrist reconfiguration) and
    ``task_n_reached``. When ``collect`` is True the per-waypoint joint solutions
    are also returned as ``task_qs`` (list of (dof,) arrays) for visualization.

    ``ik_kwargs`` are forwarded to ``kin.ik`` — the sweep passes a tighter
    orientation tolerance / balanced position weight here, so a waypoint only
    counts as reached if the arm holds the object's *orientation* too, not just
    its position.

    ``collision`` (optional) enables an environment-clearance metric evaluated at
    every reached waypoint. It is a dict ``{tree, link_radius, safety_margin,
    n_per_link, k_neighbors, skip_base_links, hand_radius, finger_radius,
    hand_half_width}`` (see :func:`build_scene_collision_tree` /
    :func:`_config_penetration`). ``tcp_offset`` + ``gripper_width`` place the
    gripper spheres so the wide hand and fingers enter the cost. The sweep then
    also returns:

      ``task_collision_cost``  — arc-length-weighted path integral of the
          per-waypoint penetration ``Σ_t pen(q_t)·‖Δx_t‖`` (a CHOMP-style
          obstacle cost: deep *and* sustained collisions dominate, brief grazes
          are cheap; arc-length weighting makes it invariant to waypoint density
          and to the arm slowing down).
      ``task_max_penetration`` — worst single-waypoint penetration (m); a hard
          safety gate can be applied to this upstream.
      ``task_collision_frac``  — fraction of reached waypoints in collision.
    """
    ik_kwargs = ik_kwargs or {}
    use_coll = collision is not None and collision.get("tree") is not None
    total = len(task_motion)
    if total == 0:
        out = {"task_reach_fraction": 1.0, "task_min_manip": float("inf"),
               "task_max_dq": 0.0, "task_n_reached": 0}
        if use_coll:
            out.update(task_collision_cost=0.0, task_max_penetration=0.0,
                       task_collision_frac=0.0)
        if collect:
            out["task_qs"] = []
        return out

    q_prev = np.asarray(q_grasp, dtype=float)
    reached = 0
    min_manip = float("inf")
    max_dq = 0.0
    qs = [] if collect else None
    # Per-waypoint collision-sphere frames (world coords + per-sphere penetration)
    # for the debug inspector — only when both the task path and the collision
    # tree are being visualized/checked.
    spheres = [] if (collect and use_coll) else None
    T_base_to_world = np.linalg.inv(T_world_to_base) if spheres is not None else None
    coll_cost = 0.0
    max_pen = 0.0
    n_coll = 0
    x_prev = None
    for M in task_motion:
        T_ee_base = T_world_to_base @ (M @ T_grasp_world)
        q_t = kin.ik(T_ee_base, q_init=q_prev, **ik_kwargs)
        if q_t is None:
            break
        max_dq = max(max_dq, float(np.linalg.norm(q_t - q_prev)))
        min_manip = min(min_manip, _manipulability(kin, q_t))
        if use_coll:
            centers, radii = _robot_link_spheres(
                kin, q_t,
                n_per_link=collision.get("n_per_link", 4),
                skip_base_links=collision.get("skip_base_links", 2),
                link_radius=collision.get("link_radius"),
                tcp_offset=tcp_offset,
                gripper_width=gripper_width,
                hand_half_width=collision.get("hand_half_width"),
                hand_radius=collision.get("hand_radius"),
                finger_radius=collision.get("finger_radius"),
                robot_type=robot_type,
                geom_override=collision.get("geom"),
            )
            pen, pen_per = _config_penetration(
                collision["tree"], centers, radii,
                safety_margin=collision.get("safety_margin", 0.02),
                k_neighbors=collision.get("k_neighbors", 3),
                return_per_sphere=True,
            )
            x_t = T_ee_base[:3, 3]
            dx = 0.0 if x_prev is None else float(np.linalg.norm(x_t - x_prev))
            coll_cost += pen * dx
            max_pen = max(max_pen, pen)
            if pen > 0.0:
                n_coll += 1
            x_prev = x_t
            if spheres is not None:
                centers_w = (T_base_to_world[:3, :3] @ centers.T).T + T_base_to_world[:3, 3]
                spheres.append({"centers": centers_w,
                                "radii": np.asarray(radii),
                                "pen": np.asarray(pen_per)})
        if collect:
            qs.append(q_t)
        q_prev = q_t
        reached += 1

    out = {"task_reach_fraction": reached / total, "task_min_manip": min_manip,
           "task_max_dq": max_dq, "task_n_reached": reached}
    if use_coll:
        out.update(
            task_collision_cost=coll_cost,
            task_max_penetration=max_pen,
            task_collision_frac=(n_coll / reached) if reached else 0.0,
        )
    if collect:
        out["task_qs"] = qs
    if spheres is not None:
        out["task_spheres"] = spheres
    return out


def polish_ik(kin, T_target, q_seed, pos_tol=5e-4, rot_tol=5e-3, max_iter=200):
    """Re-solve from ``q_seed`` without the posture bias, to a tight tolerance.

    The seeding solve carries ``nullspace_weight`` to keep the arm off its joint
    limits, but that term is stacked into the SAME least-squares as the task
    rather than projected into its nullspace -- so it trades pose error against
    posture and settles at a residual instead of converging.  With the default
    1 cm / 17 deg acceptance that residual is invisible, and on real grasps it
    runs 3-10 mm.  Over a 50 mm pregrasp pullback, 7 mm IS 8 degrees of tilt,
    which is what makes a pregrasp look diagonal rather than pulled straight
    back along the gripper's axis.

    Two stages rather than one tight solve, because the bias is doing real work:
    it picks the posture.  This keeps that choice and removes only the
    steady-state error it costs -- in practice a few degrees of motion, not a
    different configuration.  Returns ``q_seed`` unchanged if the polish does
    not converge, so it can only refine a solution, never lose one.
    """
    q = kin.ik(T_target, q_init=q_seed, max_iter=max_iter, pos_tol=pos_tol,
               rot_tol=rot_tol, nullspace_weight=0.0, limit_avoid_weight=0.0)
    return q_seed if q is None else q


def check_ik_feasibility(
    grasp_data: dict,
    keep_indices: list,
    T_world_to_base: np.ndarray,
    tcp_offset: float = 0.12,
    pregrasp_offset: float = 0.05,
    q_init: np.ndarray | None = None,
    verbose: bool = False,
    robot_type: str = "piper",
    task_motion: np.ndarray | None = None,
    task_min_reach: float = 1.0,
    store_task_path: bool = False,
    task_ik_kwargs: dict | None = None,
    collision: dict | None = None,
    collision_max_pen_gate: float | None = None,
    task_rollout_fn=None,
    return_rejected: bool = False,
    ik_polish: bool = True,
) -> list[dict] | tuple[list[dict], list[dict]]:
    """Check IK feasibility for each grasp candidate.

    Mirrors the VISUALIZE logic from run_control.py: tries both orientations
    (original and 180-flipped around approach axis) for each candidate.

    When ``task_motion`` is given (a sequence of world-frame incremental object
    motions ``M[t]``, ``M[0]=I``, from a synthetic BCSDM rollout), each grasp
    that is itself reachable is further required to *carry out the task*: the arm
    must be able to follow the whole EE path induced by the object motion. Grasps
    that reach less than ``task_min_reach`` of the path are rejected, and the
    per-grasp task metrics are stored in the returned dict.

    When ``collision`` is given (see :func:`build_scene_collision_tree`), the task
    sweep also scores each grasp's whole post-grasp path against the environment
    point cloud, returning ``task_collision_cost`` / ``task_max_penetration`` /
    ``task_collision_frac``. Set ``collision_max_pen_gate`` to hard-reject any
    grasp whose worst penetration exceeds it (a graded cost still ranks the
    survivors); leave it 0 to keep collision purely as a ranking signal.

    Args:
        grasp_data: dict with translations, rotations, widths, scores arrays.
        keep_indices: indices into grasp_data to check.
        T_world_to_base: (4, 4) world-to-robot-base transform.
        tcp_offset: link6-to-fingertip distance along approach axis (m).
        pregrasp_offset: pullback distance along approach axis (m).
        q_init: initial joint angles for IK seed. None for midrange.
        robot_type: "piper" or "panda".
        task_motion: (T, 4, 4) world-frame incremental object motions, or None to
            skip the post-grasp task check.
        task_min_reach: minimum fraction of the task path a grasp must be able to
            follow to be kept (1.0 = the entire path).
        task_ik_kwargs: extra kwargs forwarded to kin.ik for the task sweep only
            (e.g. tighter rot_tol / balanced pos_weight so reach_fraction reflects
            rigid-hold orientation feasibility). Does not affect the grasp/pregrasp
            reach IK.

    Returns:
        List of feasible grasp dicts, each containing:
            index, pos_world, R_ee, width, score, flipped,
            q_pregrasp, q_grasp, T_pregrasp_base, T_grasp_base
        and, when task_motion is given: task_reach_fraction, task_min_manip,
        task_max_dq, task_n_reached; and, when collision is given:
        task_collision_cost, task_max_penetration, task_collision_frac.

        When ``return_rejected`` is True, returns ``(feasible, rejected)`` where
        ``rejected`` holds the attempts that failed, each with a ``reject_reason``
        ("pregrasp_ik" | "grasp_ik" | "task_reach" | "collision") plus whatever
        diagnostics were computed (task_reach_fraction / task_n_reached and, when
        ``store_task_path``, the partial ``task_qs`` up to where IK broke). This
        lets a caller visualize *why* nothing was feasible instead of dying.
    """
    if robot_type == "panda":
        from poil.grasp.panda_kinematics import PandaKinematics
        kin = PandaKinematics()
        R_G2E = PandaKinematics.R_GRASP_TO_EE
        R_FLIP = PandaKinematics.R_FLIP_Z
    else:
        from realworld.piper_control import PiperKinematics
        kin = PiperKinematics()
        R_G2E = PiperKinematics.R_GRASP_TO_EE
        R_FLIP = PiperKinematics.R_FLIP_Z

    if q_init is None:
        q_init = (kin.JOINT_LIMITS_LOWER + kin.JOINT_LIMITS_UPPER) / 2.0

    feasible = []
    rejected = []
    task_rollout_times = []

    def _record_reject(gi, R_ee, flip_idx, w, score, reason,
                       T_g=None, q_pre=None, q_grp=None, task_info=None):
        """Stash a failed attempt (for optional debug visualization).

        ``q_pregrasp`` + ``q_grasp`` are recorded whenever they exist so a caller
        can still *execute* a rejected grasp — e.g. run_pipeline's "run the best
        rejected anyway" fallback, which drives the grasp that carried the object
        furthest before IK broke. Only ``task_reach`` / ``collision`` rejects have
        both; ``pregrasp_ik`` has neither and ``grasp_ik`` only the pregrasp.
        """
        if not return_rejected:
            return
        entry = {"index": gi, "pos_world": grasp_data["translations"][gi],
                 "R_ee": R_ee, "width": w, "score": score,
                 "flipped": flip_idx == 1, "reject_reason": reason}
        if T_g is not None:
            entry["T_grasp_world"] = T_g
        if q_pre is not None:
            entry["q_pregrasp"] = q_pre
        if q_grp is not None:
            entry["q_grasp"] = q_grp
        if task_info:
            entry.update(task_info)
        rejected.append(entry)

    for gi in keep_indices:
        pos_world = grasp_data["translations"][gi]
        R_grasp = grasp_data["rotations"][gi]
        w = grasp_data["widths"][gi]
        score = grasp_data["scores"][gi]

        R_ee_orig = R_grasp @ R_G2E
        R_ee_flip = R_ee_orig @ R_FLIP

        for flip_idx, R_ee in enumerate([R_ee_orig, R_ee_flip]):
            orient_tag = "flip" if flip_idx else "orig"
            if verbose:
                print(f"\n  Grasp #{gi} ({orient_tag})  pos=({pos_world[0]:.3f},{pos_world[1]:.3f},{pos_world[2]:.3f})")

            tcp_shift = R_ee @ np.array([0.0, 0.0, -tcp_offset])
            pregrasp_shift = R_ee @ np.array([0.0, 0.0, -pregrasp_offset])

            T_g = np.eye(4)
            T_g[:3, :3] = R_ee
            T_g[:3, 3] = pos_world + tcp_shift
            T_p = T_g.copy()
            T_p[:3, 3] = T_g[:3, 3] + pregrasp_shift

            T_grasp_base = T_world_to_base @ T_g
            T_pregrasp_base = T_world_to_base @ T_p

            if verbose:
                p_base = T_grasp_base[:3, 3]
                print(f"    grasp in base: ({p_base[0]:.3f},{p_base[1]:.3f},{p_base[2]:.3f})")
                print(f"    --- pregrasp IK ---")
            q_pre = kin.ik(T_pregrasp_base, q_init=q_init, verbose=verbose)
            if q_pre is not None and ik_polish:
                q_pre = polish_ik(kin, T_pregrasp_base, q_pre)
            if q_pre is None:
                if verbose:
                    print(f"    pregrasp FAILED")
                _record_reject(gi, R_ee, flip_idx, w, score, "pregrasp_ik", T_g=T_g)
                continue
            if verbose:
                print(f"    --- grasp IK ---")
            q_grp = kin.ik(T_grasp_base, q_init=q_pre, verbose=verbose)
            if q_grp is not None and ik_polish:
                q_grp = polish_ik(kin, T_grasp_base, q_grp)
            if q_grp is None:
                if verbose:
                    print(f"    grasp FAILED")
                _record_reject(gi, R_ee, flip_idx, w, score, "grasp_ik", T_g=T_g,
                               q_pre=q_pre)
                continue

            # Post-grasp task reachability: can the arm carry the object along
            # the whole rolled-out task path from this grasp? (T_g is the grasp
            # EE pose in world frame.)
            task_info = {}
            if task_motion is not None:
                if task_rollout_fn is not None:
                    t_task0 = time.perf_counter()
                    task_info = task_rollout_fn(
                        kin=kin, T_grasp_world=T_g, T_world_to_base=T_world_to_base,
                        q_grasp=q_grp, collect=store_task_path, collision=collision,
                        tcp_offset=tcp_offset, gripper_width=w, robot_type=robot_type,
                    )
                    dt_task = time.perf_counter() - t_task0
                    task_rollout_times.append(dt_task)
                else:
                    t_task0 = time.perf_counter()
                    task_info = _task_reach_sweep(
                        kin, T_g, T_world_to_base, q_grp, task_motion,
                        collect=store_task_path, ik_kwargs=task_ik_kwargs,
                        collision=collision, tcp_offset=tcp_offset, gripper_width=w,
                        robot_type=robot_type,
                    )
                    dt_task = time.perf_counter() - t_task0
                    task_rollout_times.append(dt_task)
                _med_hist = np.asarray(
                    task_info.get("task_debug_median_dist", [np.nan]), dtype=float)
                _finite_med = _med_hist[np.isfinite(_med_hist)]
                _best_med = float(_finite_med.min()) if len(_finite_med) else float("nan")
                _tau_hist = np.asarray(
                    task_info.get("task_debug_phase_tau", [np.nan]), dtype=float)
                _tau_final = float(_tau_hist[-1]) if len(_tau_hist) else float("nan")
                _twist_res = np.asarray(task_info.get(
                    "task_debug_twist_residual_norm", [np.nan]), dtype=float)
                _fk_jac = np.asarray(task_info.get(
                    "task_debug_fk_jacobian_error_norm", [np.nan]), dtype=float)
                _qdot_jump = np.asarray(task_info.get(
                    "task_debug_qdot_jump_norm", [np.nan]), dtype=float)
                _margin = np.asarray(task_info.get(
                    "task_debug_min_joint_margin", [np.nan]), dtype=float)
                _clip_scale = np.asarray(task_info.get(
                    "task_debug_hard_limit_scale", [np.nan]), dtype=float)
                _finite_res = _twist_res[np.isfinite(_twist_res)]
                _finite_fk_jac = _fk_jac[np.isfinite(_fk_jac)]
                _finite_qdot_jump = _qdot_jump[np.isfinite(_qdot_jump)]
                _finite_margin = _margin[np.isfinite(_margin)]
                _n_hard_clip = int(np.sum(_clip_scale < 0.999999))
                print(
                    f"    task #{gi} {orient_tag}: "
                    f"reach={task_info.get('task_reach_fraction', 0.0):.3f} "
                    f"conv={task_info.get('task_converged', False)} "
                    f"steps={task_info.get('task_steps', task_info.get('task_n_reached', 0))} "
                    f"waypoints={task_info.get('task_n_reached', 0)} "
                    f"final_med={task_info.get('task_final_median_dist', float('nan'))*1000:.1f}mm "
                    f"best_med={_best_med*1000:.1f}mm "
                    f"tau={_tau_final:.2f} "
                    f"Jres={np.mean(_finite_res) if len(_finite_res) else float('nan'):.3f} "
                    f"FK-J={np.mean(_finite_fk_jac) if len(_finite_fk_jac) else float('nan'):.3f} "
                    f"dqjump={np.max(_finite_qdot_jump) if len(_finite_qdot_jump) else float('nan'):.3f} "
                    f"margin={np.min(_finite_margin)*1000 if len(_finite_margin) else float('nan'):.1f}mm "
                    f"hardclip={_n_hard_clip} "
                    f"roll={task_info.get('task_rollout_sec', dt_task):.2f}s "
                    f"coll={task_info.get('task_collision_sec', 0.0):.2f}s "
                    f"fk={task_info.get('task_time_fk', 0.0):.2f}s "
                    f"bcsdm={task_info.get('task_time_bcsdm', 0.0):.2f}s "
                    f"manip={task_info.get('task_time_manip', 0.0):.2f}s "
                    f"jac={task_info.get('task_time_jac', 0.0):.2f}s "
                    f"solve={task_info.get('task_time_solve', 0.0):.2f}s "
                    f"total={dt_task:.2f}s"
                )
                if task_info["task_reach_fraction"] < task_min_reach:
                    if verbose:
                        print(f"    task-infeasible: reach="
                              f"{task_info['task_reach_fraction']:.2f} "
                              f"< {task_min_reach:.2f} — trying other orientation")
                    _record_reject(gi, R_ee, flip_idx, w, score, "task_reach",
                                   T_g=T_g, q_pre=q_pre, q_grp=q_grp,
                                   task_info=task_info)
                    continue  # this orientation can't finish the task; try flip
                if collision_max_pen_gate is not None and \
                        task_info.get("task_max_penetration", 0.0) > collision_max_pen_gate:
                    if verbose:
                        print(f"    collision-infeasible: max_pen="
                              f"{task_info['task_max_penetration']*1e3:.1f}mm "
                              f"> {collision_max_pen_gate*1e3:.1f}mm — trying other "
                              f"orientation")
                    _record_reject(gi, R_ee, flip_idx, w, score, "collision",
                                   T_g=T_g, q_pre=q_pre, q_grp=q_grp,
                                   task_info=task_info)
                    continue  # path drives the arm/object through the environment

            feasible.append({
                "index": gi,
                "pos_world": pos_world,
                "R_ee": R_ee,
                "width": w,
                "score": score,
                "flipped": flip_idx == 1,
                "q_pregrasp": q_pre,
                "q_grasp": q_grp,
                "T_pregrasp_base": T_pregrasp_base,
                "T_grasp_base": T_grasp_base,
                "T_grasp_world": T_g,
                **task_info,
            })
            break  # first solvable orientation wins

    print(f"  IK feasibility: {len(feasible)}/{len(keep_indices)} grasps solvable")
    if task_rollout_times:
        ts = np.asarray(task_rollout_times, dtype=float)
        print(f"  Task feasibility timing: n={len(ts)} "
              f"total={ts.sum():.2f}s mean={ts.mean():.2f}s "
              f"min={ts.min():.2f}s max={ts.max():.2f}s")
        task_infos = [
            g for g in feasible + rejected
            if "task_rollout_sec" in g or "task_collision_sec" in g
        ]
        if task_infos:
            rs = np.asarray([g.get("task_rollout_sec", 0.0) for g in task_infos])
            cs = np.asarray([g.get("task_collision_sec", 0.0) for g in task_infos])
            steps = np.asarray([g.get("task_steps", 0) for g in task_infos])
            print(f"    robot rollout: total={rs.sum():.2f}s "
                  f"mean={rs.mean():.2f}s steps_mean={steps.mean():.0f}")
            print(f"    sparse collision: total={cs.sum():.2f}s "
                  f"mean={cs.mean():.2f}s")
            for key, label in [
                ("task_time_fk", "fk"),
                ("task_time_bcsdm", "bcsdm"),
                ("task_time_manip", "manip"),
                ("task_time_jac", "jac"),
                ("task_time_solve", "solve"),
            ]:
                vals = np.asarray([g.get(key, 0.0) for g in task_infos])
                print(f"    {label}: total={vals.sum():.2f}s "
                      f"mean={vals.mean():.2f}s")
    if return_rejected:
        return feasible, rejected
    return feasible


# ──────────────────────────────────────────────────────────────────────────────
# Phase F: Publish grasp pose over LCM
# ──────────────────────────────────────────────────────────────────────────────


def publish_grasp(grasp_data: dict, idx: int, transport=None, lcm_url: str = "") -> None:
    """Publish the selected grasp pose on GRASP_COMMAND channel."""
    if transport is None:
        transport = create_transport(lcm_url=lcm_url)
    lc = transport

    msg = grasp_command_t()
    msg.timestamp_us = int(time.time() * 1e6)
    msg.position = grasp_data["translations"][idx].tolist()
    msg.rotation = grasp_data["rotations"][idx].flatten().tolist()
    msg.width = float(grasp_data["widths"][idx])
    msg.score = float(grasp_data["scores"][idx])

    lc.publish("GRASP_COMMAND", msg.encode())

    print(f"\n  Published GRASP_COMMAND:")
    print(f"    Position: [{msg.position[0]:.4f}, {msg.position[1]:.4f}, {msg.position[2]:.4f}]")
    print(f"    Score: {msg.score:.4f}")
    print(f"    Width: {msg.width:.4f}m")
    R = np.array(msg.rotation).reshape(3, 3)
    print(f"    Rotation:\n      {R[0]}\n      {R[1]}\n      {R[2]}")


def publish_grasp_candidates(grasp_data: dict, indices: list, transport=None, lcm_url: str = "") -> None:
    """Publish all filtered grasp candidates on GRASP_CANDIDATES (sorted by score desc)."""
    if transport is None:
        transport = create_transport(lcm_url=lcm_url)
    lc = transport

    # Sort by score descending
    scores = grasp_data["scores"][indices]
    order = np.argsort(-scores)
    sorted_indices = [indices[i] for i in order]

    msg = grasp_candidates_t()
    msg.timestamp_us = int(time.time() * 1e6)
    msg.n_grasps = len(sorted_indices)
    msg.positions = [grasp_data["translations"][i].tolist() for i in sorted_indices]
    msg.rotations = [grasp_data["rotations"][i].flatten().tolist() for i in sorted_indices]
    msg.widths = [float(grasp_data["widths"][i]) for i in sorted_indices]
    msg.scores = [float(grasp_data["scores"][i]) for i in sorted_indices]

    lc.publish("GRASP_CANDIDATES", msg.encode())

    print(f"\n  Published GRASP_CANDIDATES: {msg.n_grasps} grasps")
    print(f"    Best score: {msg.scores[0]:.4f}")
    print(f"    Worst score: {msg.scores[-1]:.4f}")


# ──────────────────────────────────────────────────────────────────────────────
# Phase G: Visualization (optional)
# ──────────────────────────────────────────────────────────────────────────────


def _gripper_lines(center, R, width, depth):
    """Build gripper wireframe as line segments in world frame.

    Gripper convention (graspnetAPI):
        X = depth/approach direction (into object)
        Y = opening/width direction (between fingers)
        Z = height direction

    Gripper shape (viewed from +Z, looking down):

        ───  left finger   ───  right finger
        |                     |
        +─────────────────────+   base bar
                  |
                  |               tail (approach handle)

    Returns (N, 2, 3) array of line segment endpoints.
    """
    tail_length = 0.04
    finger_length = depth if depth > 0 else 0.02

    # Key points in local gripper frame
    #   origin = grasp center (between finger tips)
    #   base = pulled back along -X by finger_length
    #   tail = pulled further back along -X
    hw = width / 2.0

    pts_local = np.array([
        # Left finger: tip → base
        [0, -hw, 0],
        [-finger_length, -hw, 0],
        # Right finger: tip → base
        [0, hw, 0],
        [-finger_length, hw, 0],
        # Base bar: left → right
        [-finger_length, -hw, 0],
        [-finger_length, hw, 0],
        # Tail: base center → back
        [-finger_length, 0, 0],
        [-finger_length - tail_length, 0, 0],
    ], dtype=np.float64)  # (8, 3) = 4 line segments × 2 endpoints

    # Transform to world frame
    pts_world = (R @ pts_local.T).T + center
    return pts_world.reshape(-1, 2, 3).astype(np.float32)  # (4, 2, 3)


def visualize_grasps(
    mv_data,
    object_masks: list,
    part_cloud,
    grasp_data: dict,
    keep_indices: list,
    best_idx,
    port: int = 8080,
    viser_server=None,
):
    """Visualize point clouds and grasp candidates with viser.

    If viser_server is provided, adds scene elements to it and returns
    immediately (non-blocking).  Otherwise creates its own server and
    blocks until Ctrl+C.
    """
    from poil.perception.pointcloud import (
        PointCloud3D,
        erode_mask,
        merge_pointclouds,
        unproject_depth,
    )

    # Build full scene cloud + object cloud for visualization
    scene_clouds = []
    obj_clouds = []
    for view, mask in zip(mv_data.views, object_masks):
        # Full scene (all valid depth)
        full_mask = np.ones_like(mask, dtype=bool)
        pts_all, cols_all = unproject_depth(
            depth=view.depth,
            mask=full_mask,
            intrinsic=view.intrinsic,
            extrinsic=view.extrinsic,
            rgb=np.asarray(view.rgb),
        )
        if len(pts_all) > 0:
            scene_clouds.append(PointCloud3D(points=pts_all.astype(np.float32), colors=cols_all))

        # Object only
        mask_eroded = erode_mask(mask, erosion_px=GRASP_MASK_EROSION_PX)
        pts, cols = unproject_depth(
            depth=view.depth,
            mask=mask_eroded,
            intrinsic=view.intrinsic,
            extrinsic=view.extrinsic,
            rgb=np.asarray(view.rgb),
        )
        if len(pts) > 0:
            obj_clouds.append(PointCloud3D(points=pts.astype(np.float32), colors=cols))
    scene_cloud = merge_pointclouds(scene_clouds)
    obj_cloud = merge_pointclouds(obj_clouds)

    owns_server = viser_server is None
    if owns_server:
        import viser
        server = viser.ViserServer(host="0.0.0.0", port=port)
    else:
        server = viser_server

    # World frame
    server.scene.add_frame("/world", show_axes=True, axes_length=0.1, axes_radius=0.003)

    # Full scene point cloud (small, semi-transparent via smaller point size)
    if len(scene_cloud.points) > 0:
        sc_colors = scene_cloud.colors if scene_cloud.colors is not None else np.full((len(scene_cloud.points), 3), 150, dtype=np.uint8)
        # Subsample if too many points (keep visualization responsive)
        max_scene_pts = 100_000
        if len(scene_cloud.points) > max_scene_pts:
            idx = np.random.choice(len(scene_cloud.points), max_scene_pts, replace=False)
            sc_pts = scene_cloud.points[idx]
            sc_colors = sc_colors[idx]
        else:
            sc_pts = scene_cloud.points
        server.scene.add_point_cloud(
            "/scene",
            points=sc_pts.astype(np.float32),
            colors=sc_colors.astype(np.uint8),
            point_size=0.002,
            point_shape="rounded",
        )

    # Object point cloud (slightly larger points)
    if len(obj_cloud.points) > 0:
        colors = obj_cloud.colors if obj_cloud.colors is not None else np.full_like(obj_cloud.points, 150, dtype=np.uint8)
        server.scene.add_point_cloud(
            "/object",
            points=obj_cloud.points.astype(np.float32),
            colors=colors.astype(np.uint8),
            point_size=0.003,
            point_shape="rounded",
        )

    # Part point cloud (green)
    if len(part_cloud.points) > 0:
        green = np.full((len(part_cloud.points), 3), [0, 255, 0], dtype=np.uint8)
        server.scene.add_point_cloud(
            "/part",
            points=part_cloud.points.astype(np.float32),
            colors=green,
            point_size=0.005,
            point_shape="rounded",
        )

    # Grasp candidates as gripper wireframes
    for i in keep_indices:
        R = grasp_data["rotations"][i]
        t = grasp_data["translations"][i]
        w = grasp_data["widths"][i]
        d = grasp_data.get("depths", np.zeros(len(grasp_data["widths"])))[i] if "depths" in grasp_data else 0.02

        lines = _gripper_lines(t, R, w, d)  # (4, 2, 3)

        if i == best_idx:
            name = f"/grasps/best"
            color = np.array([[255, 0, 0]], dtype=np.uint8)  # red
            line_width = 4.0
        else:
            name = f"/grasps/candidate_{i}"
            score = grasp_data["scores"][i]
            # Blue (low) → Red (high) by score
            r = int(min(255, score * 255))
            b = int(min(255, (1 - score) * 255))
            color = np.array([[r, 0, b]], dtype=np.uint8)
            line_width = 2.0

        # Tile color for each vertex pair
        n_segs = lines.shape[0]
        colors_line = np.tile(color, (n_segs, 2, 1))  # (4, 2, 3)

        server.scene.add_line_segments(
            name,
            points=lines,
            colors=colors_line,
            line_width=line_width,
        )

    n_viz = len(keep_indices)
    print(f"\n  [Viz] Added {n_viz} grasp candidates + point cloud to viser")

    if owns_server:
        print(f"  [Viz] Viser running at http://localhost:{port}")
        print("  Press Ctrl+C to stop.")
        try:
            while True:
                time.sleep(0.1)
        except KeyboardInterrupt:
            pass


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(
        description="Grasp detection client (runs in mvtrack2control env, "
                    "requires run_grasp_server.py in anygrasp env)"
    )

    # Camera / receiver
    parser.add_argument(
        "--config", type=str, default="realworld/configs/camera_config.yaml",
        help="Path to camera_config.yaml",
    )

    # AnyGrasp params (forwarded to server)
    parser.add_argument("--max-gripper-width", type=float, default=0.08,
                        help="Maximum gripper width in meters (<=0.1)")
    parser.add_argument("--gripper-height", type=float, default=0.03,
                        help="Gripper height in meters")
    parser.add_argument("--top-down-grasp", action="store_true", default=True,
                        help="Only output top-down grasps (default: True)")

    # Segmentation phrases
    parser.add_argument("--object-phrase", type=str, required=True,
                        help="Phrase describing the object (e.g., 'coffee mug')")
    parser.add_argument("--part-phrase", type=str, required=True,
                        help="Phrase describing the graspable part (e.g., 'mug handle')")

    # Filtering
    parser.add_argument("--part-distance-threshold", type=float, default=0.03,
                        help="Max distance (m) from grasp center to nearest part point")
    parser.add_argument("--antipodal-weight", type=float, default=0.0,
                        help="Blend object-normal antipodal score into the grasp "
                             "score when picking best (0=off, convex blend on [0,1])")

    # Snapshot
    parser.add_argument("--snapshot-dir", type=str, default=None,
                        help="Use pre-saved RGBD data instead of live capture")
    parser.add_argument("--output", type=str, default=None,
                        help="Output directory (default: auto-generated in results/)")

    # Server
    parser.add_argument("--server-timeout", type=float, default=30.0,
                        help="Timeout waiting for grasp server response (seconds)")

    # Other
    parser.add_argument("--device", type=str, default="cuda", help="Torch device")
    parser.add_argument("--debug", action="store_true", help="Enable viser visualization")
    parser.add_argument("--port", type=int, default=8080, help="Viser server port")

    args = parser.parse_args()

    # ── Phase A: Startup ──────────────────────────────────────────────────
    print("=" * 60)
    print("PHASE A: Startup")
    print("=" * 60)

    config = load_config(args.config)
    lcm_url = config.lcm_url

    if args.output is None:
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        output_dir = os.path.join("results", f"grasp_{timestamp}")
    else:
        output_dir = args.output
    os.makedirs(output_dir, exist_ok=True)
    print(f"[Output] {output_dir}")

    # ── Phase B: Capture RGBD snapshot ────────────────────────────────────
    print(f"\n{'=' * 60}")
    print("PHASE B: Capture RGBD snapshot")
    print(f"{'=' * 60}")

    if args.snapshot_dir is not None:
        snapshot_dir = args.snapshot_dir
        print(f"[Snapshot] Using pre-saved data from {snapshot_dir}")
    else:
        receiver = RealWorldReceiver(config)
        receiver.start()
        print("[Receiver] Waiting for full camera window...")
        while not receiver.has_full_window():
            time.sleep(0.1)
        print("[Receiver] Full window available.")

        snapshot_dir = os.path.join(output_dir, "snapshot")
        capture_snapshot(receiver, snapshot_dir)
        receiver.stop()

    # ── Phase C: Object & part segmentation ───────────────────────────────
    print(f"\n{'=' * 60}")
    print("PHASE C: Object & part segmentation")
    print(f"{'=' * 60}")

    object_masks, part_masks, mv_data = segment_object_and_part(
        data_dir=snapshot_dir,
        object_phrase=args.object_phrase,
        part_phrase=args.part_phrase,
        device=args.device,
    )

    # Save masks for debugging
    mask_dir = os.path.join(output_dir, "masks")
    os.makedirs(mask_dir, exist_ok=True)
    for i, (om, pm) in enumerate(zip(object_masks, part_masks)):
        cv2.imwrite(os.path.join(mask_dir, f"object_mask_{i}.png"),
                     (om.astype(np.uint8) * 255))
        cv2.imwrite(os.path.join(mask_dir, f"part_mask_{i}.png"),
                     (pm.astype(np.uint8) * 255))
    print(f"\n  Saved masks to {mask_dir}")

    # ── Phase D: Send request to AnyGrasp server ─────────────────────────
    print(f"\n{'=' * 60}")
    print("PHASE D: Request grasps from server")
    print(f"{'=' * 60}")

    try:
        grasp_data = request_grasps(
            mv_data=mv_data,
            object_masks=object_masks,
            max_gripper_width=args.max_gripper_width,
            gripper_height=args.gripper_height,
            top_down_grasp=args.top_down_grasp,
            lcm_url=lcm_url,
            timeout=args.server_timeout,
        )
    except TimeoutError as e:
        print(f"\nERROR: {e}")
        return

    n_grasps = grasp_data["num_grasps"]
    print(f"  Received {n_grasps} grasps from server")

    if n_grasps == 0:
        print("\nERROR: Server returned no grasps.")
        return

    # ── Phase E: Filter grasps by part proximity ──────────────────────────
    print(f"\n{'=' * 60}")
    print("PHASE E: Filter grasps by part proximity")
    print(f"{'=' * 60}")

    part_cloud = build_part_cloud(mv_data, part_masks)

    keep_indices, best_idx = filter_grasps_by_part(
        grasp_data, part_cloud,
        distance_threshold=args.part_distance_threshold,
        antipodal_weight=args.antipodal_weight,
    )

    if best_idx is not None:
        print(f"\n  Best grasp (index {best_idx}):")
        print(f"    Position: {grasp_data['translations'][best_idx]}")
        print(f"    Score: {grasp_data['scores'][best_idx]:.4f}")
        print(f"    Width: {grasp_data['widths'][best_idx]:.4f}m")

    # ── Phase F: Publish grasp pose over LCM ──────────────────────────────
    print(f"\n{'=' * 60}")
    print("PHASE F: Publish grasp pose over LCM")
    print(f"{'=' * 60}")

    if len(keep_indices) > 0:
        publish_grasp_candidates(grasp_data, keep_indices, lcm_url=lcm_url)
    else:
        print("  No grasps to publish.")

    # ── Phase G: Visualization ────────────────────────────────────────────
    if args.debug:
        print(f"\n{'=' * 60}")
        print("PHASE G: Visualization")
        print(f"{'=' * 60}")
        visualize_grasps(
            mv_data, object_masks, part_cloud,
            grasp_data, keep_indices, best_idx,
            port=args.port,
        )

    print(f"\n{'=' * 60}")
    print("DONE")
    print(f"{'=' * 60}")
    print(f"Results saved to {output_dir}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Extract semantic keypoints, track with MVTracker, and fit BCSDM models.

Three-stage pipeline for realworld recorded RGBD data:
  Stage 1 (keypoints): Semantic grounding + SAM2 → handle point cloud → FPS keypoints
  Stage 2 (tracking):  MVTracker offline sliding-window tracking across all frames
  Stage 3 (bcsdm):     Clean trajectories + train per-keypoint BCSDM models

Usage:
    # Full pipeline
    python realworld/scripts/extract_and_fit.py \
        --data-dir data/03031722_mug_rack \
        --object-phrase "red mug" \
        --part-phrase "handle of mug" \
        --n-keypoints 10 \
        --output-dir results/03031722_mug_rack

    # Individual stages
    python realworld/scripts/extract_and_fit.py ... --stage keypoints
    python realworld/scripts/extract_and_fit.py ... --stage tracking
    python realworld/scripts/extract_and_fit.py ... --stage bcsdm

    # Skip stage 1 with precomputed query points
    python realworld/scripts/extract_and_fit.py ... \
        --query-points results/03031722_mug_rack/query_points.npy
"""

import argparse
import json
import os
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import ImageDraw

# Project root & third_party (mvtracker, rex_omni)
PROJECT_ROOT = str(Path(__file__).resolve().parents[2])
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, os.path.join(PROJECT_ROOT, "third_party"))


def load_camera_params(data_dir):
    """Load intrinsics and extrinsics from cameras.json or legacy .npy files."""
    cameras_json = os.path.join(data_dir, "cameras.json")
    if os.path.exists(cameras_json):
        with open(cameras_json) as f:
            cam_data = json.load(f)
        views = cam_data["views"]
        intrs = np.array([v["intrinsic"] for v in views], dtype=np.float32)
        extrs = np.array([v["extrinsic"] for v in views], dtype=np.float32)
        return intrs, extrs, len(views)
    intr = np.load(os.path.join(data_dir, "intrinsics.npy")).astype(np.float32)
    extrs = np.load(os.path.join(data_dir, "extrinsics.npy")).astype(np.float32)
    num_cameras = extrs.shape[0]
    if intr.ndim == 2:
        intr = np.broadcast_to(intr[None], (num_cameras, 3, 3)).copy()
    return intr, extrs, num_cameras


def _save_mask_pngs(out_dir, tag, view_idx, rgb_np, depth, mask,
                    erosion_px=0, depth_edge_rel_threshold=0.20,
                    crop_bbox=None):
    """Write what the mask covers and what survives conditioning, as one PNG.

    Three panels: the frame, the raw mask, and the mask after erosion + the
    depth-edge filter with GREEN for kept and RED for dropped.  The red is the
    whole point — a mask that looks right and a cloud that bleeds backwards are
    the same picture until you can see which pixels were thrown away and which
    were not.
    """
    import cv2
    from poil.perception.pointcloud import condition_mask, paste_crop_mask

    # Grounding returns crop-space masks; depth is full-frame.  Same paste the
    # cloud builder does, so this shows the mask the cloud was actually built
    # from rather than a differently-aligned one.
    m = paste_crop_mask(mask, crop_bbox or (0, 0), depth.shape)
    if m.sum() == 0:
        return None
    kept = condition_mask(m, depth, erosion_px=erosion_px,
                          depth_edge_rel_threshold=depth_edge_rel_threshold)
    rgb = np.asarray(rgb_np)[:, :, :3].astype(np.uint8)

    raw = rgb.copy()
    raw[m] = (0.45 * raw[m] + 0.55 * np.array([255, 255, 0])).astype(np.uint8)
    cond = rgb.copy()
    cond[m & ~kept] = [255, 0, 0]
    cond[kept] = [0, 255, 0]

    panel = np.hstack([rgb, raw, cond])
    lab = np.zeros((26, panel.shape[1], 3), np.uint8)
    cv2.putText(lab, f"{tag} view {view_idx}: rgb | mask {int(m.sum())} px | "
                     f"kept {int(kept.sum())} (green) dropped {int((m & ~kept).sum())} "
                     f"(red)  erosion={erosion_px}",
                (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    out = np.vstack([lab, panel])
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"mask_{tag}_view{view_idx}.png")
    cv2.imwrite(path, cv2.cvtColor(out, cv2.COLOR_RGB2BGR))
    # The bare masks too, for anything that wants to reuse them.
    cv2.imwrite(os.path.join(out_dir, f"mask_{tag}_view{view_idx}_raw.png"),
                (m * 255).astype(np.uint8))
    cv2.imwrite(os.path.join(out_dir, f"mask_{tag}_view{view_idx}_kept.png"),
                (kept * 255).astype(np.uint8))
    return path


def _jsonable_predictions(predictions):
    out = {}
    for phrase, dets in predictions.items():
        out[phrase] = []
        for det in dets:
            item = dict(det)
            if "coords" in item:
                item["coords"] = [float(x) for x in item["coords"]]
            out[phrase].append(item)
    return out


def _draw_box_rgb(image, box, color, label=None, width=3):
    img = image.copy()
    draw = ImageDraw.Draw(img)
    x0, y0, x1, y1 = [float(x) for x in box]
    draw.rectangle([(x0, y0), (x1, y1)], outline=color, width=width)
    if label:
        draw.text((x0 + 2, max(0, y0 - 12)), label, fill=color)
    return img


# ── Stage 1: Semantic Handle Keypoint Extraction ─────────────────────────

def run_keypoints(args, grounder=None, segmentor=None):
    """Extract handle keypoints from first frame using grounding + SAM2 + FPS.

    Parameters
    ----------
    args : namespace with data_dir, output_dir, object_phrase, part_phrase, etc.
    grounder : SemanticGrounder or None — if provided, reuse existing model.
    segmentor : SAM2Segmentor or None — if provided, reuse existing model.
    """
    from PIL import Image

    from poil.perception.grounding import GroundingPhrase
    from poil.perception.pointcloud import (
        unproject_depth,
        merge_pointclouds,
        statistical_outlier_removal,
        erode_mask,
        PointCloud3D,
    )
    from poil.perception.matcher_3d import spatial_fps_3d

    data_dir = args.data_dir
    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)

    # Load camera params
    with open(os.path.join(data_dir, "cameras.json")) as f:
        cam_data = json.load(f)
    views = cam_data["views"]
    num_cameras = len(views)
    print(f"[Stage 1] {num_cameras} cameras")

    # Load first frame
    all_frame_dirs = sorted(
        d for d in os.listdir(os.path.join(data_dir, "frames"))
        if os.path.isdir(os.path.join(data_dir, "frames", d))
    )
    first_frame = os.path.join(data_dir, "frames", all_frame_dirs[0])

    # Init models (or reuse provided ones)
    owns_models = grounder is None
    if grounder is None:
        from poil.perception.grounding import SemanticGrounder
        grounder = SemanticGrounder()
    if segmentor is None:
        from poil.perception.segmentor import SAM2Segmentor
        segmentor = SAM2Segmentor()

    # ── Part clouds: the SAME path the transfer stage uses ───────────────────
    # This used to be a second implementation — per-view grounding, its own
    # unprojection, its own filtering — and the two drifted: the config's
    # `part_detection_mode: concat` was honoured only by the transfer stage, so
    # here a view grounded "mug handle" to the whole mug and the fused cloud
    # became the mug.  Keypoints sampled on that cloud sit outside the part the
    # transfer stage fits its warp on, and the warp extrapolates them across the
    # room.  One path means one answer, and a fix lands in both places at once.
    from poil.perception.semantic_transfer import SemanticTransferPipeline3D
    from poil.perception.pointcloud import CameraView, MultiViewData

    cam_views, vis_images = [], []
    grounding_dir = os.path.join(output_dir, "vis_grounding")
    os.makedirs(grounding_dir, exist_ok=True)
    for cam_idx in range(num_cameras):
        rgb_pil = Image.open(
            os.path.join(first_frame, f"rgb_{cam_idx}.png")).convert("RGB")
        depth = np.load(os.path.join(first_frame, f"depth_{cam_idx}.npy")).astype(np.float32)
        depth = np.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0)
        depth[depth < 0] = 0.0
        depth[depth > 2.0] = 0.0
        intrinsic = np.array(views[cam_idx]["intrinsic"], dtype=np.float64)
        extrinsic = np.array(views[cam_idx]["extrinsic"], dtype=np.float64)
        cam_views.append(CameraView(view_idx=cam_idx, rgb=rgb_pil, depth=depth,
                                    intrinsic=intrinsic, extrinsic=extrinsic))
        vis_images.append((cam_idx, np.asarray(rgb_pil).copy(), intrinsic, extrinsic))
    mv_data = MultiViewData(views=cam_views, data_dir=data_dir)

    obj_phrase = GroundingPhrase(name="object", phrase=args.object_phrase)
    part_phrase = GroundingPhrase(name="part", phrase=args.part_phrase)
    concat = str(getattr(args, "part_detection_mode", "concat")) == "concat"

    # No DINOv2: keypoints come from geometry (FPS on the part cloud), not from
    # features, so the extractor would be a gigabyte loaded and never read.
    st = SemanticTransferPipeline3D(
        grounder=grounder, segmentor=segmentor, load_extractor=False,
        part_min_object_overlap=float(getattr(args, "part_min_object_overlap", 0.5)),
        part_view_consensus_radius=float(
            getattr(args, "part_view_consensus_radius", 0.05)),
        depth_edge_rel_threshold=float(
            getattr(args, "depth_edge_rel_threshold", 0.20)),
        # Phase 0 builds the DEMO cloud, so it takes the demo's erosion.
        demo_erosion_px=int(getattr(args, "demo_erosion_px", 1)),
    )
    print(f"  [Phase 0] part detection: {'concat' if concat else 'per-view'} "
          f"(same grounding as the transfer stage)")
    if concat:
        per_view = st._process_views_concat(
            mv_data, obj_phrase, [part_phrase], label="demo",
            draw_labels=bool(getattr(args, "concat_labels", False)))
    else:
        per_view = st._process_views(mv_data, obj_phrase, [part_phrase], label="demo")

    # Masks to disk before anything consumes them: the part cloud is built from
    # these, so when it comes out wrong this says whether the mask or the depth
    # was at fault.
    for vi, vr in enumerate(per_view):
        if not vr:
            continue
        view = mv_data.views[vi]
        rgb_np = np.asarray(view.rgb)
        if vr.get("object_mask") is not None:
            _save_mask_pngs(grounding_dir, "object", view.view_idx, rgb_np,
                            view.depth, vr["object_mask"],
                            erosion_px=st.demo_erosion_px,
                            depth_edge_rel_threshold=st.depth_edge_rel_threshold,
                            crop_bbox=vr.get("crop_bbox"))
        for pname, entries in (vr.get("part_masks") or {}).items():
            if not entries:
                continue
            pm = entries[0][0] if isinstance(entries[0], tuple) else entries[0]
            _save_mask_pngs(grounding_dir, f"part_{pname}", view.view_idx,
                            rgb_np, view.depth, pm,
                            erosion_px=st.demo_erosion_px,
                            depth_edge_rel_threshold=st.depth_edge_rel_threshold,
                            crop_bbox=vr.get("crop_bbox"))
    print(f"  [Phase 0] masks -> {grounding_dir}/mask_*.png")

    clouds_by_part = st._build_clouds(mv_data, per_view, [part_phrase],
                                      erosion_px=st.demo_erosion_px)
    clouds = clouds_by_part.get(part_phrase.name, [])
    if clouds:
        clouds = st._view_consensus_filter(
            clouds, st.part_view_consensus_radius, part_phrase.name)

    # Step 6: Merge and clean
    merged = merge_pointclouds(clouds)
    print(f"\n  Merged cloud: {len(merged.points)} points")

    if getattr(args, "outlier_removal", True):
        cleaned = statistical_outlier_removal(merged, k_neighbors=20,
                                              std_ratio=2.0)
        print(f"  After outlier removal: {len(cleaned.points)} points")
    else:
        cleaned = merged
        print("  Outlier removal: off (semantic_transfer.outlier_removal)")

    # Step 7: FPS keypoint selection
    n_kp = min(args.n_keypoints, len(cleaned.points))
    selected_idx = spatial_fps_3d(cleaned.points, n_kp)
    keypoints = cleaned.points[selected_idx].astype(np.float32)
    print(f"  Selected {len(keypoints)} keypoints via FPS")

    n_control = len(keypoints)

    # ── Support keypoints (optional) — needs grounder/segmentor alive ──
    support_keypoints = _generate_support_keypoints(
        args, keypoints, clouds, vis_images, data_dir, views,
        grounder=grounder, segmentor=segmentor,
    )

    # Free models AFTER support generation if we own them.
    if owns_models:
        del grounder, segmentor
        import gc
        gc.collect()
        torch.cuda.empty_cache()
    if support_keypoints is not None and len(support_keypoints) > 0:
        print(f"  Support keypoints: {len(support_keypoints)}")
        all_keypoints = np.concatenate([keypoints, support_keypoints], axis=0).astype(np.float32)
    else:
        all_keypoints = keypoints

    # Save
    qp_path = os.path.join(output_dir, "query_points.npy")
    np.save(qp_path, all_keypoints)
    print(f"  Saved: {qp_path} shape={all_keypoints.shape} "
          f"(control={n_control}, support={len(all_keypoints) - n_control})")

    # Save n_control_keypoints metadata
    meta_path = os.path.join(output_dir, "keypoint_meta.npz")
    np.savez(meta_path, n_control=np.array(n_control))
    print(f"  Saved: {meta_path}")

    # Save point cloud for reference
    pc_path = os.path.join(output_dir, "handle_pointcloud.npy")
    np.save(pc_path, cleaned.points)
    print(f"  Saved: {pc_path}")

    # Draw projected keypoints on visualization images
    vis_dir = os.path.join(output_dir, "vis_keypoints")
    os.makedirs(vis_dir, exist_ok=True)
    for cam_idx, vis, intr, extr in vis_images:
        for ki, kp in enumerate(all_keypoints):
            pt_h = np.array([*kp, 1.0])
            pt_cam = (extr @ pt_h)[:3]
            if pt_cam[2] <= 0:
                continue
            u = int(intr[0, 0] * pt_cam[0] / pt_cam[2] + intr[0, 2])
            v = int(intr[1, 1] * pt_cam[1] / pt_cam[2] + intr[1, 2])
            if 0 <= u < vis.shape[1] and 0 <= v < vis.shape[0]:
                if ki < n_control:
                    # Control keypoints: magenta
                    cv2.circle(vis, (u, v), 5, (255, 0, 255), -1)
                    cv2.circle(vis, (u, v), 5, (255, 255, 255), 1)
                else:
                    # Support keypoints: cyan, smaller
                    cv2.circle(vis, (u, v), 3, (0, 255, 255), -1)
                    cv2.circle(vis, (u, v), 3, (128, 128, 128), 1)
        cv2.imwrite(os.path.join(vis_dir, f"cam_{cam_idx}.png"),
                    cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))
    print(f"  Saved visualizations to {vis_dir}/")

    return all_keypoints


def _generate_support_keypoints(args, control_keypoints, part_clouds, vis_images, data_dir, views,
                                grounder=None, segmentor=None):
    """Generate support keypoints to improve tracking quality.

    Support keypoints are tracked alongside control keypoints but not used for
    control.  More tracked points → better MVTracker accuracy.

    Args:
        args: Parsed CLI args (needs enable_support_keypoints, support_keypoint_types,
              n_support_keypoints, object_phrase).
        control_keypoints: (N_ctrl, 3) control keypoints already selected.
        part_clouds: List of PointCloud3D from part segmentation (for reusing models).
        vis_images: List of (cam_idx, vis_img, intrinsic, extrinsic) from stage 1.
        data_dir: Path to recorded RGBD data.
        views: Camera views from cameras.json.

    Returns:
        (M, 3) float32 array of support keypoints, or None if disabled.
    """
    if not getattr(args, "enable_support_keypoints", False):
        return None

    types = getattr(args, "support_keypoint_types", [])
    if not types:
        return None

    n_support = getattr(args, "n_support_keypoints", 20)
    all_support = []

    for stype in types:
        if stype == "object_mask":
            pts = _support_from_object_mask(args, control_keypoints, data_dir, views, n_support,
                                          grounder=grounder, segmentor=segmentor)
            if pts is not None:
                all_support.append(pts)
                print(f"    object_mask: {len(pts)} support points")
        elif stype == "scene_grid":
            pts = _support_from_scene_grid(args, control_keypoints, vis_images, data_dir, views, n_support)
            if pts is not None:
                all_support.append(pts)
                print(f"    scene_grid: {len(pts)} support points")
        else:
            print(f"    WARNING: Unknown support keypoint type '{stype}', skipping")

    if not all_support:
        return None
    return np.concatenate(all_support, axis=0).astype(np.float32)


def _support_from_object_mask(args, control_keypoints, data_dir, views, n_points,
                              grounder=None, segmentor=None):
    """Sample support keypoints from the full object mask (not just the part).

    Uses the same grounding + SAM pipeline but segments the whole object instead
    of the part, then selects FPS points that are not too close to existing
    control keypoints.
    """
    from PIL import Image

    from poil.perception.grounding import GroundingPhrase
    from poil.perception.pointcloud import (
        unproject_depth,
        merge_pointclouds,
        statistical_outlier_removal,
        condition_mask,
        PointCloud3D,
    )
    from poil.perception.matcher_3d import spatial_fps_3d

    # Load models only if not provided externally
    owns_models = grounder is None or segmentor is None
    if owns_models:
        from poil.perception.grounding import SemanticGrounder
        from poil.perception.segmentor import SAM2Segmentor
        if grounder is None:
            grounder = SemanticGrounder()
        if segmentor is None:
            segmentor = SAM2Segmentor()

    num_cameras = len(views)

    # Load first frame
    all_frame_dirs = sorted(
        d for d in os.listdir(os.path.join(data_dir, "frames"))
        if os.path.isdir(os.path.join(data_dir, "frames", d))
    )
    first_frame = os.path.join(data_dir, "frames", all_frame_dirs[0])

    clouds = []
    for cam_idx in range(num_cameras):
        rgb_path = os.path.join(first_frame, f"rgb_{cam_idx}.png")
        depth_path = os.path.join(first_frame, f"depth_{cam_idx}.npy")

        rgb_pil = Image.open(rgb_path).convert("RGB")
        depth = np.load(depth_path).astype(np.float32)
        depth = np.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0)
        depth[depth < 0] = 0.0
        depth[depth > 2.0] = 0.0

        intrinsic = np.array(views[cam_idx]["intrinsic"], dtype=np.float64)
        extrinsic = np.array(views[cam_idx]["extrinsic"], dtype=np.float64)
        rgb_np = np.asarray(rgb_pil)

        # Detect and segment object (not part)
        obj_phrase = [GroundingPhrase(name="object", phrase=args.object_phrase)]
        obj_result = grounder.ground_image(rgb_pil, obj_phrase, label=f"cam{cam_idx}_support_obj")
        obj_box = obj_result.get_best_box(args.object_phrase)
        if obj_box is None:
            continue

        segmentor.set_image(rgb_pil)
        obj_mask, _ = segmentor.segment_box(list(obj_box))
        obj_mask = obj_mask.astype(bool)
        if obj_mask.sum() == 0:
            continue

        # Same conditioning the part clouds get.  These points become
        # MVTracker anchors, so a pixel that bled onto the background is worse
        # here than in a part cloud: it is an anchor that will not move with the
        # object, and the tracker has no way to notice.
        _save_mask_pngs(
            os.path.join(args.output_dir, "vis_grounding"), "support_object",
            cam_idx, rgb_np, depth, obj_mask,
            erosion_px=int(getattr(args, "demo_erosion_px", 1)),
            depth_edge_rel_threshold=float(
                getattr(args, "depth_edge_rel_threshold", 0.20)))
        obj_mask = condition_mask(
            obj_mask, depth,
            erosion_px=int(getattr(args, "demo_erosion_px", 1)),
            depth_edge_rel_threshold=float(
                getattr(args, "depth_edge_rel_threshold", 0.20)))
        if obj_mask.sum() == 0:
            continue

        points, colors = unproject_depth(
            depth=depth, mask=obj_mask, intrinsic=intrinsic, extrinsic=extrinsic, rgb=rgb_np,
        )
        if len(points) > 0:
            clouds.append(PointCloud3D(
                points=points, colors=colors,
                source_view=np.full(len(points), cam_idx, dtype=np.int32),
                region_name="object",
            ))

    # Free models only if we loaded them
    if owns_models:
        del grounder, segmentor
        import gc
        gc.collect()
    torch.cuda.empty_cache()

    if not clouds:
        return None

    merged = merge_pointclouds(clouds)
    cleaned = statistical_outlier_removal(merged, k_neighbors=20, std_ratio=2.0)
    if len(cleaned.points) < 3:
        return None

    # FPS selection, then exclude points too close to control keypoints
    n_candidates = min(n_points * 3, len(cleaned.points))
    candidate_idx = spatial_fps_3d(cleaned.points, n_candidates)
    candidates = cleaned.points[candidate_idx]

    # Filter out candidates within 5mm of any control keypoint
    min_dist = 0.005
    keep = []
    for pt in candidates:
        dists = np.linalg.norm(control_keypoints - pt, axis=1)
        if dists.min() > min_dist:
            keep.append(pt)
    keep = np.array(keep) if keep else np.zeros((0, 3))

    if len(keep) == 0:
        return None

    # Take up to n_points via FPS on the filtered set
    n_final = min(n_points, len(keep))
    if n_final < len(keep):
        final_idx = spatial_fps_3d(keep, n_final)
        return keep[final_idx].astype(np.float32)
    return keep.astype(np.float32)


def _support_from_scene_grid(args, control_keypoints, vis_images, data_dir, views, n_points):
    """Generate support keypoints by sampling a 2D grid on each camera image.

    Places an equally-spaced grid (e.g. 8x8 or 10x10) over each camera's
    image, reads the depth at each grid point, and backprojects to 3D.
    Duplicate/close points across cameras are merged via FPS.

    Args:
        n_points: Target number of support points (controls grid density).
    """
    from poil.perception.pointcloud import unproject_depth, PointCloud3D

    num_cameras = len(views)
    all_frame_dirs = sorted(
        d for d in os.listdir(os.path.join(data_dir, "frames"))
        if os.path.isdir(os.path.join(data_dir, "frames", d))
    )
    first_frame = os.path.join(data_dir, "frames", all_frame_dirs[0])

    # Grid size per camera — aim for ~n_points total across all cameras
    grid_side = getattr(args, "support_grid_size", 8)

    all_pts = []
    for cam_idx in range(num_cameras):
        depth = np.load(os.path.join(first_frame, f"depth_{cam_idx}.npy")).astype(np.float32)
        depth = np.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0)
        depth[depth < 0] = 0.0
        depth[depth > 2.0] = 0.0

        intrinsic = np.array(views[cam_idx]["intrinsic"], dtype=np.float64)
        extrinsic = np.array(views[cam_idx]["extrinsic"], dtype=np.float64)
        H, W = depth.shape

        # Equally-spaced 2D grid on the image (with margin from edges)
        margin_px = 10
        us = np.linspace(margin_px, W - 1 - margin_px, grid_side).astype(int)
        vs = np.linspace(margin_px, H - 1 - margin_px, grid_side).astype(int)
        uu, vv = np.meshgrid(us, vs)
        uu, vv = uu.ravel(), vv.ravel()

        # Read depth at each grid point
        E_inv = np.linalg.inv(extrinsic)
        fx, fy = intrinsic[0, 0], intrinsic[1, 1]
        cx, cy = intrinsic[0, 2], intrinsic[1, 2]

        for u, v in zip(uu, vv):
            d = depth[v, u]
            if d <= 0:
                continue
            # Backproject to camera frame then to world
            x_cam = (u - cx) * d / fx
            y_cam = (v - cy) * d / fy
            pt_cam = np.array([x_cam, y_cam, d, 1.0])
            pt_world = (E_inv @ pt_cam)[:3]
            all_pts.append(pt_world)

    if not all_pts:
        return None

    all_pts = np.array(all_pts, dtype=np.float32)

    # Remove points too close to control keypoints
    min_dist = 0.005
    keep = []
    for pt in all_pts:
        dists = np.linalg.norm(control_keypoints - pt, axis=1)
        if dists.min() > min_dist:
            keep.append(pt)

    if not keep:
        return None

    pts = np.array(keep, dtype=np.float32)

    # Subsample to n_points via FPS if needed
    if len(pts) > n_points:
        from poil.perception.matcher_3d import spatial_fps_3d
        idx = spatial_fps_3d(pts, n_points)
        pts = pts[idx]

    return pts


# ── Stage 2: MVTracker Offline Tracking ──────────────────────────────────

def run_tracking(args, query_points=None, mvtracker=None):
    """Track keypoints across all frames using MVTracker sliding window.

    Args:
        args: Namespace with data_dir, output_dir, checkpoint, device, etc.
        query_points: (N, 3) array of 3D query points (optional, loaded from file if None).
        mvtracker: Pre-loaded MVTrackerOnline instance (optional). If provided, the model
                   is reused and NOT freed after tracking. If None, a new model is loaded
                   and freed after use.

    Returns:
        MVTrackerOnline instance if mvtracker was provided externally (caller manages lifecycle),
        None otherwise (model is freed internally).
    """
    # Load camera params (inline helper above)

    data_dir = args.data_dir
    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)

    SCALE_FACTOR = args.scale_factor
    K = args.window_len
    STRIDE = args.stride
    device = args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu"

    # Load query points
    if query_points is None:
        qp_path = args.query_points or os.path.join(output_dir, "query_points.npy")
        query_points = np.load(qp_path).astype(np.float32)
    print(f"[Stage 2] {len(query_points)} query points")

    # Load camera params
    intrs_raw, extrs_raw, num_cameras = load_camera_params(data_dir)
    extrs = extrs_raw.copy()
    extrs[:, :3, 3] *= SCALE_FACTOR
    print(f"  {num_cameras} cameras, scale={SCALE_FACTOR}")

    # Discover frames
    frames_dir = os.path.join(data_dir, "frames")
    frame_dirs = sorted(
        d for d in os.listdir(frames_dir)
        if os.path.isdir(os.path.join(frames_dir, d))
    )
    n_frames = len(frame_dirs)
    print(f"  {n_frames} frames")

    # Format query points for MVTracker: (N, 4) with [time=0, x*S, y*S, z*S]
    qp_scaled = query_points * SCALE_FACTOR
    zeros = np.zeros((qp_scaled.shape[0], 1), dtype=np.float32)
    qp_mvt = torch.from_numpy(np.hstack((zeros, qp_scaled))).to(device)
    N = qp_mvt.shape[0]
    print(f"  Query points formatted: {N}x4")

    # Load MVTracker (or reuse externally provided instance)
    owns_mvtracker = mvtracker is None
    if owns_mvtracker:
        from mvtracker.models.core.mvtracker.mvtracker_online import MVTrackerOnline

        mvtracker = MVTrackerOnline(hidden_size=256, fmaps_dim=128)
        mvtracker.load_state_dict(torch.load(args.checkpoint, map_location=device))
        mvtracker.to(device).eval()
        print(f"  MVTracker loaded on {device}")
    else:
        print(f"  MVTracker reused (external)")
    mvtracker.init_video_online_processing()
    mvtracker.step = STRIDE

    # Sliding window
    B = num_cameras
    rgb_deques = [deque(maxlen=K) for _ in range(B)]
    depth_deques = [deque(maxlen=K) for _ in range(B)]
    first_call = True
    frames_since_last_call = 0

    # Collect per-frame predictions from all window timesteps
    all_tracks = []  # list of (N, 3) arrays in scaled coords
    track_frame_indices = []

    video_frames = [] if args.save_video else None

    for frame_idx in range(n_frames):
        fdir = os.path.join(frames_dir, frame_dirs[frame_idx])

        for cam_idx in range(B):
            rgb_bgr = cv2.imread(
                os.path.join(fdir, f"rgb_{cam_idx}.png"), cv2.IMREAD_COLOR
            )
            rgb_deques[cam_idx].append(rgb_bgr.astype(np.float32))

            depth = np.load(os.path.join(fdir, f"depth_{cam_idx}.npy")).astype(np.float32)
            depth = np.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0)
            depth[depth < 0] = 0.0
            depth[depth > args.depth_max] = 0.0
            depth_deques[cam_idx].append(depth * SCALE_FACTOR)

        frames_since_last_call += 1

        if len(rgb_deques[0]) < K:
            print(f"  Frame {frame_idx}: buffering ({len(rgb_deques[0])}/{K})")
            continue

        if not first_call and frames_since_last_call < STRIDE:
            continue

        # Build arrays
        rgbs = np.array(rgb_deques, dtype=np.float32)  # (B, K, H, W, 3)
        depths = np.array(depth_deques, dtype=np.float32)[:, :, :, :, None]

        intrs_tiled = (
            np.broadcast_to(intrs_raw[:, None, :, :], (B, K, 3, 3))
            .copy().astype(np.float32)
        )
        extrs_tiled = (
            np.broadcast_to(extrs[:, None, :, :], (B, K, 4, 4))
            .copy().astype(np.float32)
        )

        num_new_img = K if first_call else frames_since_last_call
        print(f"  Frame {frame_idx}: tracking ({num_new_img} new)")

        # (B, K, H, W, C) → (B, K, C, H, W)
        rgbs_t = rgbs.transpose(0, 1, 4, 2, 3)
        depths_t = depths.transpose(0, 1, 4, 2, 3)

        rgb_window = torch.from_numpy(rgbs_t).to(device)
        depth_window = torch.from_numpy(depths_t).to(device)
        intr_t = torch.from_numpy(intrs_tiled).to(device)
        extr_t = torch.from_numpy(extrs_tiled).to(device)

        with torch.no_grad():
            t0 = time.time()
            results = mvtracker(
                rgbs=rgb_window[None],
                depths=depth_window[None],
                intrs=intr_t[None],
                extrs=extr_t[None, :, :, 0:3, :],
                query_points=qp_mvt[None],
                num_new_img=num_new_img,
                iters=4,
            )
            print(f"    Tracking time: {time.time() - t0:.3f}s")

        pred_tracks = results["traj_e"]  # (1, K, N, 3)
        pred_vis = results["vis_e"]      # (1, K, N)

        # Extract predictions for all new frames in this window
        # First call: all K frames (indices 0..K-1 → frames 0..K-1)
        # Subsequent: last STRIDE frames (indices K-STRIDE..K-1)
        if first_call:
            t_start = 0
            frame_offset = frame_idx - K + 1  # first frame in window
        else:
            t_start = K - num_new_img
            frame_offset = frame_idx - num_new_img + 1

        for t in range(t_start, K):
            f_idx = frame_offset + t - t_start
            if f_idx < 0 or f_idx >= n_frames:
                continue
            # Skip if we already have this frame (from previous window overlap)
            f_id = int(frame_dirs[f_idx])
            if track_frame_indices and f_id <= track_frame_indices[-1]:
                continue
            tracked_3d = pred_tracks[0, t].cpu().numpy()  # (N, 3)
            vis_scores = pred_vis[0, t].cpu().numpy()      # (N,)
            all_tracks.append(tracked_3d.copy())
            track_frame_indices.append(f_id)

        # Build video frame (use last frame in window for visualization)
        t_last = K - 1
        if video_frames is not None:
            view_imgs = []
            for cam_idx in range(B):
                rgb_frame = rgb_window[cam_idx, t_last].permute(1, 2, 0).cpu().numpy()
                rgb_frame = np.clip(rgb_frame, 0, 255).astype(np.uint8)

                E = extr_t[cam_idx, t_last].cpu().numpy()
                K_mat = intr_t[cam_idx, t_last].cpu().numpy()

                tracked_3d_last = pred_tracks[0, t_last].cpu().numpy()
                pts_h = np.concatenate([tracked_3d_last, np.ones((N, 1))], axis=1)
                pts_cam = (E @ pts_h.T).T[:, :3]
                in_front = pts_cam[:, 2] > 0
                z = pts_cam[:, 2].copy()
                z[z <= 0] = 1e-6
                u = K_mat[0, 0] * pts_cam[:, 0] / z + K_mat[0, 2]
                v = K_mat[1, 1] * pts_cam[:, 1] / z + K_mat[1, 2]

                H_img, W_img = rgb_frame.shape[:2]
                for i in range(N):
                    if not in_front[i]:
                        continue
                    px, py = int(round(u[i])), int(round(v[i]))
                    if 0 <= px < W_img and 0 <= py < H_img:
                        color = (0, 255, 0) if vis_scores[i] > 0.3 else (0, 0, 255)
                        cv2.circle(rgb_frame, (px, py), 4, color, -1)
                        cv2.circle(rgb_frame, (px, py), 4, (255, 255, 255), 1)
                view_imgs.append(rgb_frame)

            grid = np.concatenate(view_imgs, axis=1)
            video_frames.append(grid)

        first_call = False
        frames_since_last_call = 0

    # Unscale back to meters
    all_tracks_arr = np.array(all_tracks) / SCALE_FACTOR  # (T, N, 3)
    track_frame_indices = np.array(track_frame_indices)
    print(f"\n  Tracked: {all_tracks_arr.shape[0]} windows, {N} keypoints")

    # Save
    traj_path = os.path.join(output_dir, "tracked_trajectories.npz")
    np.savez(
        traj_path,
        trajectories=all_tracks_arr,
        frame_indices=track_frame_indices,
        query_points=query_points,
    )
    print(f"  Saved: {traj_path}")

    # Free MVTracker only if we loaded it ourselves
    if owns_mvtracker:
        del mvtracker
        import gc
        gc.collect()
        torch.cuda.empty_cache()
        print("  Freed MVTracker model")
        mvtracker = None
    else:
        print("  MVTracker retained (external ownership)")

    # Save video
    if video_frames and args.save_video:
        vid_path = args.save_video
        os.makedirs(os.path.dirname(vid_path) or ".", exist_ok=True)
        h, w = video_frames[0].shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(vid_path, fourcc, 10, (w, h))
        for frame in video_frames:
            writer.write(frame)
        writer.release()
        print(f"  Saved video: {vid_path} ({len(video_frames)} frames)")

    # Visualize tracked trajectories
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    vis_dir = os.path.join(output_dir, "vis_tracking")
    os.makedirs(vis_dir, exist_ok=True)
    cmap = plt.cm.tab10

    # 3D trajectory plot
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")
    for i in range(N):
        traj_i = all_tracks_arr[:, i, :]  # (T, 3)
        ax.plot(traj_i[:, 0], traj_i[:, 1], traj_i[:, 2],
                color=cmap(i % 10), linewidth=1.5, alpha=0.8, label=f"kp_{i}")
        ax.scatter(*traj_i[0], color=cmap(i % 10), s=40, marker="o", zorder=5)
        ax.scatter(*traj_i[-1], color=cmap(i % 10), s=40, marker="x", zorder=5)
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.set_zlabel("z (m)")
    ax.set_title(f"Tracked Keypoint Trajectories ({all_tracks_arr.shape[0]} frames)")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(vis_dir, "tracked_trajectories_3d.png"), dpi=150)
    plt.close(fig)
    print(f"  Saved: {vis_dir}/tracked_trajectories_3d.png")

    # Per-axis over time
    fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
    axis_labels = ["x (m)", "y (m)", "z (m)"]
    for d, (ax, label) in enumerate(zip(axes, axis_labels)):
        for i in range(N):
            ax.plot(track_frame_indices, all_tracks_arr[:, i, d],
                    color=cmap(i % 10), linewidth=1, alpha=0.8, label=f"kp_{i}")
        ax.set_ylabel(label)
        ax.grid(True, alpha=0.3)
        if d == 0:
            ax.legend(fontsize=6, ncol=5, loc="upper right")
    axes[-1].set_xlabel("Frame index")
    fig.suptitle("Tracked Keypoint Positions Over Time")
    fig.tight_layout()
    fig.savefig(os.path.join(vis_dir, "tracked_trajectories_axes.png"), dpi=150)
    plt.close(fig)
    print(f"  Saved: {vis_dir}/tracked_trajectories_axes.png")

    # Interactive viser visualization
    if args.viser:
        _viser_tracking_viewer(
            data_dir, all_tracks_arr, track_frame_indices,
            intrs_raw, extrs_raw, num_cameras, args.depth_max,
        )

    return mvtracker  # None if owned internally, model instance if external


def _viser_tracking_viewer(
    data_dir, trajectories, frame_indices,
    intrs_raw, extrs_raw, num_cameras, depth_max,
    downsample=4, host="0.0.0.0", port=8080,
):
    """Launch interactive viser viewer for tracked trajectories.

    Shows per-camera RGBD point clouds at the current frame, trajectory
    curves for each keypoint, and current keypoint positions as spheres.
    A slider scrubs through tracked frames.
    """
    import viser

    n_windows, n_kp, _ = trajectories.shape
    frames_dir = os.path.join(data_dir, "frames")
    # Build a mapping from frame index → directory name
    all_frame_dirs = sorted(
        d for d in os.listdir(frames_dir)
        if os.path.isdir(os.path.join(frames_dir, d))
    )
    frame_dir_map = {int(d): d for d in all_frame_dirs}

    server = viser.ViserServer(host=host, port=port)
    print(f"\n  Viser server at http://localhost:{port}")

    # Consistent colors per keypoint
    cmap_colors = [
        [0.12, 0.47, 0.71], [1.0, 0.50, 0.05], [0.17, 0.63, 0.17],
        [0.84, 0.15, 0.16], [0.58, 0.40, 0.74], [0.55, 0.34, 0.29],
        [0.89, 0.47, 0.76], [0.50, 0.50, 0.50], [0.74, 0.74, 0.13],
        [0.09, 0.75, 0.81],
    ]

    # Draw full trajectory curves (static)
    for i in range(n_kp):
        traj_pts = trajectories[:, i, :]  # (T, 3)
        if len(traj_pts) < 2:
            continue
        # Line segments: (T-1, 2, 3)
        segments = np.stack([traj_pts[:-1], traj_pts[1:]], axis=1)
        color = np.array(cmap_colors[i % len(cmap_colors)], dtype=np.float32)
        colors = np.tile(color, (segments.shape[0], 2, 1))
        server.scene.add_line_segments(
            name=f"/trajectories/kp_{i}",
            points=segments,
            colors=colors,
            line_width=3.0,
        )

    # GUI
    with server.gui.add_folder("Playback"):
        frame_slider = server.gui.add_slider(
            "Frame", min=0, max=n_windows - 1, step=1, initial_value=0,
        )
        frame_text = server.gui.add_text(
            "Info", initial_value="", disabled=True,
        )

    with server.gui.add_folder("Display"):
        point_size = server.gui.add_slider(
            "Point size", min=0.001, max=0.02, step=0.001, initial_value=0.005,
        )
        kp_size = server.gui.add_slider(
            "Keypoint size", min=0.003, max=0.03, step=0.001, initial_value=0.012,
        )
        show_pcd = server.gui.add_checkbox("Show point clouds", initial_value=True)
        edge_thresh = server.gui.add_slider(
            "Edge filter", min=0.01, max=0.20, step=0.01, initial_value=0.05,
        )

    pc_handles = [None] * num_cameras
    kp_handles = [None] * n_kp

    def update_frame(frame_idx):
        fidx = int(frame_indices[frame_idx])
        fdir = os.path.join(frames_dir, frame_dir_map[fidx])
        frame_text.value = f"Window {frame_idx}/{n_windows-1}, frame {fidx}"

        # Update point clouds
        if show_pcd.value:
            for cam_idx in range(num_cameras):
                rgb_bgr = cv2.imread(os.path.join(fdir, f"rgb_{cam_idx}.png"))
                depth = np.load(os.path.join(fdir, f"depth_{cam_idx}.npy")).astype(np.float32)
                depth = np.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0)
                depth[depth < 0] = 0.0
                depth[depth > depth_max] = 0.0

                intr = intrs_raw[cam_idx]
                extr = extrs_raw[cam_idx]
                pts, cols = _backproject_rgbd(
                    rgb_bgr, depth, intr, extr,
                    downsample=downsample,
                    edge_threshold=edge_thresh.value,
                )

                if pc_handles[cam_idx] is None:
                    pc_handles[cam_idx] = server.scene.add_point_cloud(
                        name=f"/point_clouds/cam_{cam_idx}",
                        points=pts,
                        colors=cols,
                        point_size=point_size.value,
                    )
                else:
                    pc_handles[cam_idx].points = pts
                    pc_handles[cam_idx].colors = cols
                    pc_handles[cam_idx].point_size = point_size.value
        else:
            for cam_idx in range(num_cameras):
                if pc_handles[cam_idx] is not None:
                    pc_handles[cam_idx].visible = False

        # Update keypoint spheres at current frame
        for i in range(n_kp):
            pos = trajectories[frame_idx, i]
            color = cmap_colors[i % len(cmap_colors)]
            rgba = [*color, 1.0]
            if kp_handles[i] is None:
                kp_handles[i] = server.scene.add_icosphere(
                    name=f"/keypoints/kp_{i}",
                    radius=kp_size.value,
                    color=color,
                )
            kp_handles[i].position = tuple(pos)

    @frame_slider.on_update
    def _(_):
        update_frame(int(frame_slider.value))

    @point_size.on_update
    def _(_):
        for h in pc_handles:
            if h is not None:
                h.point_size = point_size.value

    @show_pcd.on_update
    def _(_):
        update_frame(int(frame_slider.value))

    @edge_thresh.on_update
    def _(_):
        update_frame(int(frame_slider.value))

    # Initial render
    update_frame(0)

    print("  Viser viewer running. Ctrl+C to exit.")
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        pass


def _filter_depth_edges(depth, rel_threshold=0.05):
    """Remove flying pixels at depth discontinuities.

    For each pixel, check if any neighbor has a depth that differs by more
    than rel_threshold * depth. These are edge artifacts from the L515.

    Returns a boolean mask (same shape as depth) where True = keep.
    """
    valid = depth > 0
    keep = valid.copy()

    # Shift depth in 4 directions and compare
    for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
        shifted = np.roll(depth, (dy, dx), axis=(0, 1))
        shifted_valid = np.roll(valid, (dy, dx), axis=(0, 1))
        # Where both pixels have valid depth, check relative difference
        both_valid = valid & shifted_valid
        diff = np.abs(depth - shifted)
        threshold = rel_threshold * depth
        keep &= ~(both_valid & (diff > threshold))

    return keep


def _backproject_rgbd(rgb_bgr, depth, intrinsic, extrinsic, downsample=4,
                      edge_threshold=0.05):
    """Backproject RGBD to world-frame colored points (numpy, CPU).

    Filters out flying pixels at depth edges before backprojection.

    Returns (points, colors) with points (M, 3) float32 and colors (M, 3) float32 [0,1].
    """
    H, W = depth.shape
    # Downsample
    rgb_ds = rgb_bgr[::downsample, ::downsample]
    depth_ds = depth[::downsample, ::downsample]
    h, w = depth_ds.shape

    # Filter depth edges (flying pixels)
    keep = _filter_depth_edges(depth_ds, rel_threshold=edge_threshold)
    valid = (depth_ds > 0) & keep

    vs, us = np.where(valid)
    if len(vs) == 0:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.float32)

    z = depth_ds[vs, us].astype(np.float64)
    # Account for downsample in pixel coords
    u_full = us.astype(np.float64) * downsample
    v_full = vs.astype(np.float64) * downsample

    fx, fy = intrinsic[0, 0], intrinsic[1, 1]
    cx, cy = intrinsic[0, 2], intrinsic[1, 2]
    x_cam = (u_full - cx) * z / fx
    y_cam = (v_full - cy) * z / fy
    pts_cam = np.stack([x_cam, y_cam, z], axis=-1)

    E_inv = np.linalg.inv(extrinsic)
    pts_world = (E_inv[:3, :3] @ pts_cam.T).T + E_inv[:3, 3]

    # Colors: BGR → RGB, [0, 1]
    colors = rgb_ds[vs, us][:, ::-1].astype(np.float32) / 255.0

    return pts_world.astype(np.float32), colors


# ── Stage 3: Clean Trajectories + Analytical GVF Visualization ───────────

def run_gvf(args, skip_visualization=False):
    """Clean tracked trajectories and optionally visualize analytical GVF rollouts.

    Parameters
    ----------
    args : namespace with output_dir, num_resample, gvf_eta, etc.
    skip_visualization : bool — if True, only clean + save trajectories, skip plots.
    """
    from poil.bcsdm.trajectory import DemoTrajectory

    output_dir = args.output_dir
    gvf_dir = os.path.join(output_dir, "gvf")
    os.makedirs(gvf_dir, exist_ok=True)

    # Load tracked trajectories
    traj_path = os.path.join(output_dir, "tracked_trajectories.npz")
    data = np.load(traj_path)
    trajectories = data["trajectories"]  # (T, N_all, 3)
    frame_indices = data["frame_indices"]
    n_windows, n_all, _ = trajectories.shape

    # Only use control keypoints for GVF (ignore support keypoints)
    meta_path = os.path.join(output_dir, "keypoint_meta.npz")
    if os.path.exists(meta_path):
        meta = np.load(meta_path)
        n_kp = int(meta["n_control"])
        trajectories = trajectories[:, :n_kp, :]
        print(f"[Stage 3] {n_windows} windows, {n_kp} control keypoints (of {n_all} total)")
    else:
        n_kp = n_all
        print(f"[Stage 3] {n_windows} windows, {n_kp} keypoints")

    # Estimate times from frame indices (assume ~10 FPS recording)
    fps_est = 10.0
    times = frame_indices.astype(np.float64) / fps_est

    # Clean trajectories using centroid-synchronized approach
    kp_names = [f"kp_{i}" for i in range(n_kp)]
    kp_data = {}
    for i in range(n_kp):
        kp_data[kp_names[i]] = trajectories[:, i, :]  # (T, 3)

    print("  Cleaning trajectories...")
    cleaned = _clean_all_keypoints_generic(
        kp_data, times, kp_names,
        num_resample=args.num_resample,
        min_dist=0.001,
        loop_threshold=0.01,
    )

    # Build DemoTrajectory per keypoint and save
    demo_trajectories = {}
    save_data = {}
    for name in kp_names:
        clean_pos, clean_times = cleaned[name]
        demo_traj = DemoTrajectory(positions=clean_pos, times=clean_times)
        demo_trajectories[name] = demo_traj
        save_data[f"{name}_positions"] = clean_pos
        save_data[f"{name}_times"] = clean_times
        print(f"    {name}: {demo_traj.num_points} pts, "
              f"T={demo_traj.total_time:.2f}s, "
              f"start={clean_pos[0]}, end={clean_pos[-1]}")

    clean_path = os.path.join(output_dir, "cleaned_trajectories.npz")
    np.savez(clean_path, **save_data)
    print(f"  Saved: {clean_path}")

    if skip_visualization:
        print("  Skipping GVF visualization (skip_visualization=True)")
        return

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from BCSDM.integrator import Integrator
    from BCSDM.vector_fields import guidance_vector_field

    # ── Plot 1: Raw vs cleaned trajectories ──
    eta = args.gvf_eta
    print(f"\n  Plotting raw vs cleaned trajectories...")
    fig = plt.figure(figsize=(14, 6))

    ax1 = fig.add_subplot(121, projection="3d")
    ax1.set_title("Raw tracked trajectories")
    cmap = plt.cm.tab10
    for i, name in enumerate(kp_names):
        raw = trajectories[:, i, :]
        ax1.plot(raw[:, 0], raw[:, 1], raw[:, 2],
                 color=cmap(i % 10), linewidth=1, alpha=0.7, label=name)
        ax1.scatter(*raw[0], color=cmap(i % 10), s=30, marker="o", zorder=5)
        ax1.scatter(*raw[-1], color=cmap(i % 10), s=30, marker="x", zorder=5)
    ax1.set_xlabel("x"); ax1.set_ylabel("y"); ax1.set_zlabel("z")
    ax1.legend(fontsize=6, ncol=2)

    ax2 = fig.add_subplot(122, projection="3d")
    ax2.set_title("Cleaned + resampled trajectories")
    for i, name in enumerate(kp_names):
        clean_pos = demo_trajectories[name].positions
        ax2.plot(clean_pos[:, 0], clean_pos[:, 1], clean_pos[:, 2],
                 color=cmap(i % 10), linewidth=1.5, alpha=0.8, label=name)
        ax2.scatter(*clean_pos[0], color=cmap(i % 10), s=30, marker="o", zorder=5)
        ax2.scatter(*clean_pos[-1], color=cmap(i % 10), s=30, marker="x", zorder=5)
    ax2.set_xlabel("x"); ax2.set_ylabel("y"); ax2.set_zlabel("z")
    ax2.legend(fontsize=6, ncol=2)

    fig.tight_layout()
    fig.savefig(os.path.join(gvf_dir, "trajectories_raw_vs_clean.png"), dpi=150)
    plt.close(fig)
    print(f"  Saved: {gvf_dir}/trajectories_raw_vs_clean.png")

    # ── Plot 2: Analytical GVF rollouts from offset starts ──
    print(f"\n  Running analytical GVF rollouts (eta={eta})...")
    integrator = Integrator(dt=0.005, v_max=2.0, max_steps=10000, convergence_threshold=0.005)

    offsets = [
        np.array([0.02, 0.0, 0.0]),
        np.array([0.0, 0.02, 0.0]),
        np.array([-0.02, 0.0, 0.02]),
    ]
    offset_colors = ["red", "green", "orange"]
    offset_labels = ["+x", "+y", "-x+z"]

    n_cols = min(n_kp, 5)
    n_rows = (n_kp + n_cols - 1) // n_cols
    fig = plt.figure(figsize=(5 * n_cols, 5 * n_rows))

    for i, name in enumerate(kp_names):
        demo_traj = demo_trajectories[name]
        ax = fig.add_subplot(n_rows, n_cols, i + 1, projection="3d")

        # Demo trajectory
        dp = demo_traj.positions
        ax.plot(dp[:, 0], dp[:, 1], dp[:, 2], "b-", linewidth=2, label="demo")
        ax.scatter(*dp[0], c="blue", s=50, marker="o", zorder=5)
        ax.scatter(*dp[-1], c="blue", s=50, marker="*", zorder=5)

        # Rollout from offset starts
        for offset, oc, ol in zip(offsets, offset_colors, offset_labels):
            x0 = demo_traj.positions[0] + offset
            result = integrator.simulate_nonparametric(x0, eta=eta, traj=demo_traj)
            rp = result.positions
            ax.plot(rp[:, 0], rp[:, 1], rp[:, 2],
                    color=oc, linewidth=1.2, alpha=0.8, label=f"{ol}")
            ax.scatter(*rp[0], color=oc, s=30, marker="o", zorder=5)
            status = "conv" if result.converged else f"d={result.final_distance:.4f}"
            print(f"    {name} {ol}: {status} ({len(rp)} steps)")

        ax.set_title(f"{name} (eta={eta})", fontsize=9)
        ax.legend(fontsize=6)

    fig.suptitle(f"Analytical GVF Rollouts (eta={eta})", fontsize=13)
    fig.tight_layout()
    fig.savefig(os.path.join(gvf_dir, "gvf_rollouts.png"), dpi=150)
    plt.close(fig)
    print(f"  Saved: {gvf_dir}/gvf_rollouts.png")

    # ── Plot 3: Convergence distance over time ──
    print(f"\n  Plotting convergence curves...")
    fig, axes = plt.subplots(1, min(n_kp, 5), figsize=(4 * min(n_kp, 5), 4))
    if n_kp == 1:
        axes = [axes]
    else:
        axes = axes.flatten()

    for i, name in enumerate(kp_names[:5]):
        demo_traj = demo_trajectories[name]
        ax = axes[i]

        for offset, oc, ol in zip(offsets, offset_colors, offset_labels):
            x0 = demo_traj.positions[0] + offset
            result = integrator.simulate_nonparametric(x0, eta=eta, traj=demo_traj)
            # Distance to trajectory at each step
            dists = [demo_traj.nearest_point(p).distance for p in result.positions]
            ax.plot(result.times[:len(dists)], dists, color=oc, label=ol)

        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Distance to traj (m)")
        ax.set_title(name, fontsize=9)
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)
        ax.set_yscale("log")

    fig.suptitle(f"GVF Convergence (eta={eta})")
    fig.tight_layout()
    fig.savefig(os.path.join(gvf_dir, "convergence.png"), dpi=150)
    plt.close(fig)
    print(f"  Saved: {gvf_dir}/convergence.png")

    # ── Plot 4: Vector field slice (2D projection) for first keypoint ──
    print(f"\n  Plotting GVF vector field slice...")
    name0 = kp_names[0]
    traj0 = demo_trajectories[name0]
    pos0 = traj0.positions

    # Pick the plane spanned by the trajectory's first two PCA components
    centroid = pos0.mean(axis=0)
    centered = pos0 - centroid
    _, _, Vt = np.linalg.svd(centered, full_matrices=False)
    e1, e2 = Vt[0], Vt[1]  # two principal directions

    # Project trajectory onto this plane
    proj_traj = centered @ np.array([e1, e2]).T  # (N, 2)

    # Build grid around trajectory
    margin = 0.03
    x_min, x_max = proj_traj[:, 0].min() - margin, proj_traj[:, 0].max() + margin
    y_min, y_max = proj_traj[:, 1].min() - margin, proj_traj[:, 1].max() + margin
    gx = np.linspace(x_min, x_max, 20)
    gy = np.linspace(y_min, y_max, 20)
    GX, GY = np.meshgrid(gx, gy)

    U = np.zeros_like(GX)
    V = np.zeros_like(GY)
    for r in range(GX.shape[0]):
        for c in range(GX.shape[1]):
            p_2d = np.array([GX[r, c], GY[r, c]])
            p_3d = centroid + p_2d[0] * e1 + p_2d[1] * e2
            vel_3d = guidance_vector_field(p_3d, eta, traj0)
            vel_2d = np.array([vel_3d @ e1, vel_3d @ e2])
            U[r, c] = vel_2d[0]
            V[r, c] = vel_2d[1]

    fig, ax = plt.subplots(figsize=(8, 7))
    speed = np.sqrt(U**2 + V**2)
    ax.quiver(GX, GY, U, V, speed, cmap="coolwarm", alpha=0.7, scale=None)
    ax.plot(proj_traj[:, 0], proj_traj[:, 1], "b-", linewidth=2.5, label="demo", zorder=3)
    ax.scatter(proj_traj[0, 0], proj_traj[0, 1], c="green", s=80, marker="o",
               zorder=5, label="start")
    ax.scatter(proj_traj[-1, 0], proj_traj[-1, 1], c="red", s=80, marker="*",
               zorder=5, label="goal")

    # Overlay rollout projections
    for offset, oc, ol in zip(offsets, offset_colors, offset_labels):
        x0 = traj0.positions[0] + offset
        result = integrator.simulate_nonparametric(x0, eta=eta, traj=traj0)
        proj_roll = (result.positions - centroid) @ np.array([e1, e2]).T
        ax.plot(proj_roll[:, 0], proj_roll[:, 1], color=oc, linewidth=1.5,
                alpha=0.8, label=f"rollout {ol}", zorder=4)

    ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
    ax.set_title(f"GVF Vector Field — {name0} (eta={eta})")
    ax.legend(fontsize=8)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(gvf_dir, "vector_field_slice.png"), dpi=150)
    plt.close(fig)
    print(f"  Saved: {gvf_dir}/vector_field_slice.png")


def _clean_all_keypoints_generic(kp_data, times, kp_names,
                                  num_resample=200, min_dist=0.001,
                                  loop_threshold=0.01):
    """Clean all keypoint trajectories consistently (generic version).

    Same logic as BCSDM.mujoco_demo.replay_bcsdm.clean_all_keypoints but
    accepts a plain dict of {name: (T, 3) array} instead of npz.
    """
    n_raw = len(times)

    # Centroid as reference
    all_kps = np.stack([kp_data[name] for name in kp_names], axis=0)  # (K, T, 3)
    ref_pos = np.mean(all_kps, axis=0)  # (T, 3)

    # 1. Remove stationary frames
    kept = [0]
    for i in range(1, n_raw):
        if np.linalg.norm(ref_pos[i] - ref_pos[kept[-1]]) >= min_dist:
            kept.append(i)
    if kept[-1] != n_raw - 1:
        kept.append(n_raw - 1)
    kept = np.array(kept)
    print(f"    Stationary removal: {n_raw} -> {len(kept)} frames")

    # 2. Remove loops
    filtered_ref = ref_pos[kept]
    n_before = len(filtered_ref)
    result_idx = [0]
    i = 0
    while i < n_before - 1:
        latest_close = -1
        for j in range(n_before - 1, i + 2, -1):
            if np.linalg.norm(filtered_ref[j] - filtered_ref[i]) < loop_threshold:
                latest_close = j
                break
        if latest_close > 0:
            result_idx.append(latest_close)
            i = latest_close
        else:
            i += 1
            result_idx.append(i)
    if result_idx[-1] != n_before - 1:
        result_idx.append(n_before - 1)
    deloop_idx = np.array(result_idx)
    final_idx = kept[deloop_idx]
    if len(deloop_idx) < n_before:
        print(f"    Loop removal: {n_before} -> {len(deloop_idx)} frames")

    # 3. Arc length along reference
    filtered_ref = ref_pos[final_idx]
    seg_lens = np.linalg.norm(np.diff(filtered_ref, axis=0), axis=1)
    arc_length = np.concatenate([[0], np.cumsum(seg_lens)])
    total_length = arc_length[-1]

    if total_length < 1e-6 or len(final_idx) < 3:
        result = {}
        for name in kp_names:
            kp = kp_data[name][final_idx]
            t = np.linspace(0, max(times[-1] - times[0], 1.0), len(final_idx))
            result[name] = (kp, t)
        return result

    # 4. Resample
    target_s = np.linspace(0, total_length, num_resample)
    original_duration = max(times[final_idx[-1]] - times[final_idx[0]], 0.1)
    clean_times = np.linspace(0, original_duration, num_resample)

    result = {}
    for name in kp_names:
        raw_kp = kp_data[name][final_idx]
        clean_kp = np.zeros((num_resample, 3))
        for d in range(3):
            clean_kp[:, d] = np.interp(target_s, arc_length, raw_kp[:, d])
        result[name] = (clean_kp, clean_times)

    print(f"    Resampled: {num_resample} pts, arc={total_length:.4f}m, T={original_duration:.2f}s")
    return result


# ── CLI ──────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Extract keypoints, track, and fit BCSDM"
    )
    parser.add_argument("--data-dir", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)

    # Stage selection
    parser.add_argument(
        "--stage", type=str, default=None,
        choices=["keypoints", "tracking", "gvf"],
        help="Run only a specific stage (default: run all)",
    )

    # Stage 1 args
    parser.add_argument("--object-phrase", type=str, default="red mug")
    parser.add_argument("--part-phrase", type=str, default="handle of mug")
    parser.add_argument("--n-keypoints", type=int, default=10)
    parser.add_argument("--part-mask-erode-px", type=int, default=2,
                        help="Erode the segmented part mask by this many pixels "
                             "before depth unprojection.")

    # Support keypoints (tracked but not used for control, improve tracking quality)
    parser.add_argument("--enable-support-keypoints", action="store_true",
                        help="Add extra support keypoints to improve tracking")
    parser.add_argument("--support-keypoint-types", type=str, nargs="+",
                        default=["object_mask"],
                        choices=["object_mask", "scene_grid"],
                        help="Types of support keypoints to generate")
    parser.add_argument("--n-support-keypoints", type=int, default=20,
                        help="Number of support keypoints per type")
    parser.add_argument("--support-grid-size", type=int, default=8,
                        help="Grid side length for scene_grid type (e.g. 8 → 8x8 per camera)")

    # Stage 2 args
    parser.add_argument("--query-points", type=str, default=None,
                        help="Precomputed query points .npy (skips stage 1)")
    parser.add_argument("--checkpoint", type=str,
                        default="MVTracker/checkpoints/mvtracker_200000_june2025.pth")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--scale-factor", type=float, default=6.0)
    parser.add_argument("--window-len", type=int, default=12)
    parser.add_argument("--stride", type=int, default=6)
    parser.add_argument("--depth-max", type=float, default=2.0)
    parser.add_argument("--save-video", type=str, default=None)
    parser.add_argument("--viser", action="store_true",
                        help="Launch interactive viser viewer after tracking")

    # Stage 3 args
    parser.add_argument("--gvf-eta", type=float, default=2.0,
                        help="GVF convergence rate for rollout visualization")
    parser.add_argument("--num-resample", type=int, default=200)

    args = parser.parse_args()

    stages = [args.stage] if args.stage else ["keypoints", "tracking", "gvf"]

    query_points = None

    # If query points provided, skip stage 1
    if args.query_points and "keypoints" in stages:
        stages = [s for s in stages if s != "keypoints"]
        query_points = np.load(args.query_points).astype(np.float32)
        print(f"Using precomputed query points: {args.query_points} ({len(query_points)} pts)")

    for stage in stages:
        print(f"\n{'='*60}")
        print(f"  STAGE: {stage}")
        print(f"{'='*60}\n")

        if stage == "keypoints":
            query_points = run_keypoints(args)
            if query_points is None:
                print("Stage 1 failed. Aborting.")
                return

        elif stage == "tracking":
            run_tracking(args, query_points=query_points)

        elif stage == "gvf":
            run_gvf(args)

    print(f"\nAll stages complete. Results in: {args.output_dir}/")


if __name__ == "__main__":
    main()

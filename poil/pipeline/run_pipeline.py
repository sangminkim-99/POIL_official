#!/usr/bin/env python3
"""Unified pipeline: config YAML → extract_and_fit → transfer → grasp → BCSDM control.

Loads a single YAML config with all phrases and parameters, then runs:

  Phase 0: Offline prep — auto-run extract_and_fit if demo trajectories don't exist
  Phase A: Startup — load config, start receiver + tracker
  Phase B: Semantic transfer — build GroundingConfig from config phrases, user approval
           (done before grasping so the object is in its undisturbed pose)
  Phase C: Capture RGBD snapshot for grasp
  Phase D: Object & part segmentation (Rex-Omni + SAM2)
  Phase E: Request grasps from AnyGrasp server
  Phase F: Filter grasps & publish GRASP_CANDIDATES via LCM
  Phase G: Wait for grasp execution (user presses Enter)
  Phase H: Prepare BCSDM controller + tracker query points from affine + cleaned trajectories
  Phase I: Tracking + control loop (publish GRIPPER_COMMAND via LCM)
  Phase J: Cleanup

Usage:
    python realworld/scripts/run_pipeline.py --config configs/pipeline/red_mug.yaml
    python realworld/scripts/run_pipeline.py --config configs/pipeline/red_mug.yaml --output results/test

Requires:
  - run_grasp_server.py running in the ``anygrasp`` env
  - run_sender.py running on the camera machine
  - run_control.py running on the robot machine (receives LCM commands)
"""

import argparse
import gc
import importlib.util
import json
import os
import shutil
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

# Add project root & third_party (mvtracker, rex_omni) to path
_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "third_party"))

from poil.transport.config import load_config
from poil.pipeline.config import load_pipeline_config
from poil.transport.receiver import RealWorldReceiver
from poil.perception.tracker import GTTrackerInterface, TrackerInterface
from poil.transport.transport import create_transport

# Grasp pipeline functions (from run_grasp.py)
from poil.grasp.grasp_selection import (
    _norm01,
    _config_penetration,
    _manipulability,
    _robot_link_spheres,
    antipodal_scores,
    build_part_cloud,
    build_scene_collision_tree,
    capture_snapshot,
    _task_reach_sweep,
    build_scene_masks,
    check_ik_feasibility,
    filter_grasps_by_part,
    publish_grasp_candidates,
    request_grasps,
    visualize_grasps,
)

# Control loop (from run_receiver.py)
from poil.pipeline.receiver_utils import (
    run_control_loop,
    run_debug_control_loop,
)


# ──────────────────────────────────────────────────────────────────────────────
# Phase 0: Offline prep — auto extract_and_fit
# ──────────────────────────────────────────────────────────────────────────────


def run_extract_and_fit_if_needed(pcfg, output_dir, grounder=None, segmentor=None):
    """Run extract_and_fit stages if query_points or cleaned_trajectories are missing.

    Args:
        pcfg: PipelineConfig instance.
        output_dir: Output directory for extract_and_fit results.
        grounder: Pre-loaded SemanticGrounder (optional, avoids reload).
        segmentor: Pre-loaded SAM2Segmentor (optional, avoids reload).

    Returns:
        (query_points, cleaned_traj_path, mvtracker) — (N,3) array, path to NPZ,
        and MVTrackerOnline instance (or None if tracking was cached).
    """
    from poil.perception.extract_and_fit import run_gvf, run_keypoints, run_tracking

    qp_path = os.path.join(output_dir, "query_points.npy")
    clean_path = os.path.join(output_dir, "cleaned_trajectories.npz")

    # Build a SimpleNamespace that mimics the argparse args expected by extract_and_fit
    demo_cfg = pcfg.demo
    args = SimpleNamespace(
        data_dir=demo_cfg.data_dir,
        output_dir=output_dir,
        object_phrase=demo_cfg.object_phrase,
        part_phrase=demo_cfg.part_phrase,
        n_keypoints=demo_cfg.n_keypoints,
        # Phase 0 grounds the demo's part with the same code (and therefore the
        # same settings) as the transfer stage; passing these through is what
        # keeps "the config said concat" true on both sides.
        part_detection_mode=pcfg.semantic_transfer.part_detection_mode,
        concat_labels=pcfg.semantic_transfer.concat_labels,
        depth_edge_rel_threshold=getattr(
            pcfg.semantic_transfer, "depth_edge_rel_threshold", 0.20),
        demo_erosion_px=getattr(
            pcfg.semantic_transfer, "demo_erosion_px", 1),
        outlier_removal=getattr(
            pcfg.semantic_transfer, "outlier_removal", True),
        cluster_filter=getattr(
            pcfg.semantic_transfer, "cluster_filter", True),
        part_min_object_overlap=getattr(pcfg.semantic_transfer,
                                        "part_min_object_overlap", 0.5),
        checkpoint=pcfg.checkpoint,
        device=pcfg.device,
        scale_factor=6.0,
        window_len=12,
        stride=6,
        depth_max=2.0,
        save_video=None,
        viser=False,
        gvf_eta=2.0,
        num_resample=200,
        query_points=None,
        # Support keypoints
        enable_support_keypoints=getattr(demo_cfg, "enable_support_keypoints", False),
        support_keypoint_types=getattr(demo_cfg, "support_keypoint_types", ["object_mask"]),
        n_support_keypoints=getattr(demo_cfg, "n_support_keypoints", 20),
    )

    query_points = None

    if os.path.exists(qp_path):
        query_points = np.load(qp_path).astype(np.float32)
        print(f"[Phase 0] Found existing query_points: {qp_path} ({len(query_points)} pts)")
    else:
        print("[Phase 0] Running keypoint extraction...")
        query_points = run_keypoints(args, grounder=grounder, segmentor=segmentor)
        if query_points is None:
            raise RuntimeError("Keypoint extraction failed — no point clouds from any view")

    # Load n_control from metadata (or assume all are control if no metadata)
    meta_path = os.path.join(output_dir, "keypoint_meta.npz")
    if os.path.exists(meta_path):
        n_control = int(np.load(meta_path)["n_control"])
    else:
        n_control = len(query_points)
    print(f"[Phase 0] {n_control} control keypoints, {len(query_points) - n_control} support keypoints")

    mvtracker = None
    if os.path.exists(clean_path):
        print(f"[Phase 0] Found existing cleaned_trajectories: {clean_path}")
    else:
        traj_path = os.path.join(output_dir, "tracked_trajectories.npz")
        if os.path.exists(traj_path):
            print(f"[Phase 0] Found existing tracked_trajectories: {traj_path}")
        else:
            print("[Phase 0] Running MVTracker offline tracking...")
            # Load MVTracker here so we can reuse it in Phase H
            from mvtracker.models.core.mvtracker.mvtracker_online import MVTrackerOnline
            mvtracker = MVTrackerOnline(hidden_size=256, fmaps_dim=128)
            mvtracker.load_state_dict(torch.load(args.checkpoint, map_location=args.device))
            mvtracker.to(args.device).eval()
            print(f"[Phase 0] MVTracker loaded on {args.device}")
            # Pass to run_tracking — it will reset state but not free the model
            run_tracking(args, query_points=query_points, mvtracker=mvtracker)

        print("[Phase 0] Running trajectory cleaning...")
        run_gvf(args, skip_visualization=True)

    # Return only control keypoints for downstream affine transform
    control_query_points = query_points[:n_control]
    return control_query_points, clean_path, mvtracker


# ──────────────────────────────────────────────────────────────────────────────
# Phase A helper: extract demo snapshot from first frame of recording
# ──────────────────────────────────────────────────────────────────────────────


def extract_demo_snapshot(demo_data_dir, output_dir):
    """Copy first frame of recorded RGBD + cameras.json as a snapshot directory.

    Args:
        demo_data_dir: Path to recorded RGBD sequence (with frames/ and cameras.json).
        output_dir: Where to write the snapshot.

    Returns:
        output_dir path.
    """
    os.makedirs(output_dir, exist_ok=True)

    # Copy cameras.json
    src_cameras = os.path.join(demo_data_dir, "cameras.json")
    dst_cameras = os.path.join(output_dir, "cameras.json")
    shutil.copy2(src_cameras, dst_cameras)

    # Find first frame directory
    frames_dir = os.path.join(demo_data_dir, "frames")
    frame_dirs = sorted(
        d for d in os.listdir(frames_dir)
        if os.path.isdir(os.path.join(frames_dir, d))
    )
    first_frame = os.path.join(frames_dir, frame_dirs[0])

    # Copy rgb_*.png and depth_*.npy files
    for fname in os.listdir(first_frame):
        if fname.startswith("rgb_") and fname.endswith(".png"):
            shutil.copy2(os.path.join(first_frame, fname), os.path.join(output_dir, fname))
        elif fname.startswith("depth_") and fname.endswith(".npy"):
            shutil.copy2(os.path.join(first_frame, fname), os.path.join(output_dir, fname))

    print(f"[Demo Snapshot] Extracted first frame from {demo_data_dir} → {output_dir}")
    return output_dir


# ──────────────────────────────────────────────────────────────────────────────
# Phase B: Semantic transfer with programmatic GroundingConfig
# ──────────────────────────────────────────────────────────────────────────────


def run_semantic_transfer(
    receiver, pcfg, demo_snapshot_dir, base_output_dir, device,
    grounder=None, segmentor=None,
):
    """Capture snapshot, run semantic transfer, return affine matrix.

    No approval loop or visualization — runs once and returns.
    Does NOT free models — caller is responsible for cleanup.

    Args:
        grounder: Pre-loaded SemanticGrounder (optional, avoids reload).
        segmentor: Pre-loaded SAM2Segmentor (optional, avoids reload).

    Returns (affine_matrix, transfer_output_dir, snapshot_dir, pipeline,
    target_per_view, mv_data, demo_part_pts, target_part_pts) or None on failure.
    (demo_part_pts / target_part_pts are (N,3) merged part clouds for OAReg.)
    """
    from poil.perception.grounding import create_simple_config
    from poil.perception.semantic_transfer import SemanticTransferPipeline3D

    # Build GroundingConfig from pipeline config phrases
    grounding_config = create_simple_config(
        demo_object_phrase=pcfg.demo.object_phrase,
        target_object_phrase=pcfg.target.object_phrase,
        demo_phrases=[pcfg.demo.part_phrase],
        target_phrases=[pcfg.target.part_phrase],
    )

    st_cfg = pcfg.semantic_transfer
    table_cut_z = getattr(st_cfg, "table_cut_z", None)
    # DINOv2 is a gigabyte of model whose features only feature-based matching
    # reads.  sim3 is correspondence-free (PCA moments + chamfer) and the part
    # warp downstream is OAReg, which is geometric too — so on this config
    # nothing ever looks at them.  Load it only when it will be read.
    _method = getattr(st_cfg, "matching_method", "affine")
    _needs_dino = _method != "sim3" and float(
        getattr(st_cfg, "feature_weight", 0.0) or 0.0) > 0.0
    if not _needs_dino:
        print(f"  [transfer] matching_method={_method}: skipping DINOv2 "
              f"(geometry-only matching does not read its features)")
    pipeline = SemanticTransferPipeline3D(
        device=device, grounder=grounder, segmentor=segmentor,
        load_extractor=_needs_dino,
        target_table_cut_z=table_cut_z,
        depth_edge_rel_threshold=getattr(
            st_cfg, "depth_edge_rel_threshold", 0.20),
        match_fps_n=getattr(st_cfg, "match_fps_n", 15),
        part_min_object_overlap=getattr(
            st_cfg, "part_min_object_overlap", 0.5),
        demo_erosion_px=getattr(st_cfg, "demo_erosion_px", 1),
        target_erosion_px=getattr(st_cfg, "target_erosion_px", 0),
        outlier_removal=getattr(st_cfg, "outlier_removal", True),
        cluster_filter=getattr(st_cfg, "cluster_filter", True),
    )

    # Capture snapshot from live cameras
    snapshot_dir = os.path.join(base_output_dir, "snapshot")
    capture_snapshot(receiver, snapshot_dir)

    # Part detection mode: "per_view" (default) or "concat"
    concat_views = bool(st_cfg and st_cfg.part_detection_mode == "concat")
    concat_labels = bool(st_cfg and st_cfg.concat_labels)

    # Run semantic transfer
    transfer_output = os.path.join(base_output_dir, "transfer")
    print(f"\n[SemanticTransfer] Running 3D pipeline "
          f"(part detection: {'concat' if concat_views else 'per_view'})...")
    result = pipeline.run(
        demo_data_dir=demo_snapshot_dir,
        target_data_dir=snapshot_dir,
        config=grounding_config,
        output_dir=transfer_output,
        concat_views=concat_views,
        concat_labels=concat_labels,
        matching_method=getattr(st_cfg, "matching_method", "affine"),
    )

    # Load affine matrix from saved JSON
    affine_json = os.path.join(transfer_output, "4_matching", "affine_matrix.json")
    if not os.path.exists(affine_json):
        print("[ERROR] Semantic transfer did not produce affine_matrix.json.")
        print("  Check output in:", transfer_output)
        # Free models on failure
        import gc
        del pipeline
        torch.cuda.empty_cache()
        gc.collect()
        return None

    with open(affine_json) as f:
        affine_data = json.load(f)
    affine_matrix = np.array(affine_data["affine_matrix"])  # (3, 4)
    avg_sim = affine_data.get("avg_similarity", 0.0)
    n_corr = len(affine_data.get("correspondences", []))
    print(f"[Result] {n_corr} correspondences, avg similarity: {avg_sim:.4f}")

    # Extract target object masks and mv_data from pipeline result
    target_per_view = result.get("target_per_view", [])
    from poil.perception.pointcloud import load_multiview_data, merge_pointclouds
    mv_data = load_multiview_data(snapshot_dir)

    # Merged demo / target PART clouds (for optional OAReg non-rigid transfer).
    # The table cut already happened inside the transfer pipeline, where the
    # clouds are built — these are the same clouds, so only the outlier/cluster
    # denoise is left to do here.
    def _merge_pts(clouds, tag=""):
        if not clouds:
            return None
        merged = merge_pointclouds(list(clouds.values()))
        pts = np.asarray(merged.points) if len(merged.points) else None
        return denoise_part_cloud(
            pts, tag=tag,
            outlier_removal=getattr(st_cfg, "outlier_removal", True),
            cluster_filter=getattr(st_cfg, "cluster_filter", True))

    demo_part_pts = _merge_pts(result.get("demo_clouds"), tag="demo part")
    target_part_pts = _merge_pts(result.get("target_clouds"), tag="target part")

    return (affine_matrix, transfer_output, snapshot_dir, pipeline,
            target_per_view, mv_data, demo_part_pts, target_part_pts)


def segment_grasp_part_with_models(
    grounder, segmentor, mv_data, object_masks, grasp_part_phrase,
):
    """Segment grasp part using already-loaded Rex-Omni + SAM2 models.

    Reuses models from the semantic transfer pipeline to avoid reloading.

    Returns
    -------
    part_masks : list of (H, W) bool arrays (one per view)
    """
    from PIL import Image as PILImage

    part_masks = []

    for view, obj_mask in zip(mv_data.views, object_masks):
        print(f"\n  [View {view.view_idx}] Segmenting grasp part...")
        rgb_pil = view.rgb
        H, W = np.asarray(rgb_pil).shape[:2]

        if obj_mask.sum() == 0:
            print(f"    WARNING: No object mask for view {view.view_idx}, skipping")
            part_masks.append(np.zeros((H, W), dtype=bool))
            continue

        # Find object bbox from mask, tight crop. The grounder itself enforces
        # a minimum image size (Qwen2.5-VL patch factor) by upscaling, so we
        # don't need to pad the crop bbox here.
        ys, xs = np.where(obj_mask)
        x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
        x0c, y0c = max(0, x0), max(0, y0)
        x1c, y1c = min(W, x1), min(H, y1)
        crop = np.asarray(rgb_pil)[y0c:y1c, x0c:x1c]
        crop_pil = PILImage.fromarray(crop)

        part_preds = grounder.ground_phrases(crop_pil, [grasp_part_phrase])
        part_boxes_crop = [
            det["coords"]
            for det in part_preds.get(grasp_part_phrase, [])
            if det.get("type") == "box"
        ]
        if not part_boxes_crop:
            print(f"    WARNING: No part detected for '{grasp_part_phrase}' in view {view.view_idx}")
            part_masks.append(np.zeros((H, W), dtype=bool))
            continue

        # Map part bbox from crop coords back to full image coords
        px0, py0, px1, py1 = part_boxes_crop[0]
        part_box_full = [px0 + x0c, py0 + y0c, px1 + x0c, py1 + y0c]
        print(f"    Part box (full): {[f'{c:.1f}' for c in part_box_full]}")

        # Segment part with SAM2
        segmentor.set_image(rgb_pil)
        part_mask, part_score = segmentor.segment_box(part_box_full)
        part_mask = part_mask.astype(bool) & obj_mask.astype(bool)
        print(f"    Part mask: {part_mask.sum()} pixels, score={part_score:.3f}")
        part_masks.append(part_mask)

    return part_masks


def generate_support_from_masks(
    target_control_qp, object_masks, mv_data, n_points, edge_bias=True,
):
    """Generate support keypoints from pre-computed object masks + depth.

    Unlike _target_support_from_object_mask(), this does NOT reload
    Rex-Omni or SAM2 — it uses the masks already computed in Phase B.

    ``edge_bias`` (default True): prefer DISTINCTIVE surface regions (high local
    RGB variance) over smooth/textureless ones before the FPS spread. Smooth,
    low-texture patches are appearance-ambiguous — MVTracker cannot localize them
    under object rotation (they drift ~40mm), whereas distinctive/edge regions
    stay trackable (~13-20mm). Validated in scripts/test_object_rotation_tracking.py
    (low-contrast mug rotation: random-FPS 38mm -> distinctive 20mm). No object
    model needed — the score comes straight from the RGBD point colors.

    Returns (M, 3) float32 array, or None.
    """
    from poil.perception.matcher_3d import spatial_fps_3d
    from poil.perception.pointcloud import (
        PointCloud3D,
        merge_pointclouds,
        statistical_outlier_removal,
        unproject_depth,
    )

    clouds = []
    for view, obj_mask in zip(mv_data.views, object_masks):
        if obj_mask.sum() == 0:
            continue

        depth = view.depth.astype(np.float32)
        depth = np.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0)
        depth[depth < 0] = 0.0
        depth[depth > 2.0] = 0.0

        rgb_np = np.asarray(view.rgb)
        points, colors = unproject_depth(
            depth=depth, mask=obj_mask.astype(bool),
            intrinsic=view.intrinsic, extrinsic=view.extrinsic, rgb=rgb_np,
        )
        if len(points) > 0:
            clouds.append(PointCloud3D(
                points=points, colors=colors,
                source_view=np.full(len(points), view.view_idx, dtype=np.int32),
                region_name="object",
            ))

    if not clouds:
        return None

    merged = merge_pointclouds(clouds)
    cleaned = statistical_outlier_removal(merged, k_neighbors=20, std_ratio=2.0)
    if len(cleaned.points) < 3:
        return None

    # Prefer DISTINCTIVE surface regions — smooth/textureless patches are
    # appearance-ambiguous and drift under object rotation (~38mm), whereas
    # silhouette/edge regions (handle, rim) stay trackable (~18mm). Score each
    # point by the 2D image-gradient magnitude at its reprojection into whichever
    # source view sees it, keep the top half, then FPS within it for spatial
    # spread. No object model needed — the score comes from the RGBD images.
    # Validated in scripts/test_object_rotation_tracking.py (low-contrast
    # porcelain mug, 90° rotation: random-FPS 37mm -> edge-biased 18mm; 3D
    # color-variance was only 34mm, so 2D image gradient is used).
    pool_pts = cleaned.points
    if edge_bias and len(cleaned.points) > 30:
        try:
            import cv2 as _cv2
            P = cleaned.points.astype(np.float64)
            best = np.zeros(len(P), np.float32)
            for view in mv_data.views:
                gray = _cv2.cvtColor(
                    np.asarray(view.rgb).astype(np.uint8), _cv2.COLOR_RGB2GRAY
                ).astype(np.float32)
                gmag = (np.abs(_cv2.Sobel(gray, _cv2.CV_32F, 1, 0, ksize=3))
                        + np.abs(_cv2.Sobel(gray, _cv2.CV_32F, 0, 1, ksize=3)))
                H_, W_ = gray.shape
                E = np.asarray(view.extrinsic)   # world -> camera
                Kk = np.asarray(view.intrinsic)
                pc = (E[:3, :3] @ P.T + E[:3, 3:4]).T   # (N, 3) camera coords
                z = pc[:, 2]
                px = (Kk @ pc.T).T
                zsafe = np.where(z != 0, z, 1e-9)
                u = np.round(px[:, 0] / zsafe).astype(int)
                v = np.round(px[:, 1] / zsafe).astype(int)
                inb = (z > 0) & (u >= 0) & (u < W_) & (v >= 0) & (v < H_)
                s = np.zeros(len(P), np.float32)
                s[inb] = gmag[v[inb], u[inb]]
                best = np.maximum(best, s)
            keep_m = best >= np.percentile(best, 50)
            if keep_m.sum() >= n_points:
                pool_pts = cleaned.points[keep_m]
        except Exception as _e:
            print(f"[support] edge-bias skipped ({_e}); using plain FPS")
            pool_pts = cleaned.points

    # FPS candidates, excluding points too close to control keypoints
    n_candidates = min(n_points * 3, len(pool_pts))
    candidate_idx = spatial_fps_3d(pool_pts, n_candidates)
    candidates = pool_pts[candidate_idx]

    min_dist = 0.005
    keep = []
    for pt in candidates:
        dists = np.linalg.norm(target_control_qp - pt, axis=1)
        if dists.min() > min_dist:
            keep.append(pt)

    if not keep:
        return None

    keep = np.array(keep, dtype=np.float32)
    n_final = min(n_points, len(keep))
    if n_final < len(keep):
        final_idx = spatial_fps_3d(keep, n_final)
        return keep[final_idx]
    return keep


# ──────────────────────────────────────────────────────────────────────────────
# Phase H: Prepare BCSDM from cleaned_trajectories + affine transform
# ──────────────────────────────────────────────────────────────────────────────


def _pca_frame(points):
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) < 3:
        return None, None, None
    c = pts.mean(axis=0)
    X = pts - c
    if not np.all(np.isfinite(X)):
        return None, None, None
    _, s, vh = np.linalg.svd(X, full_matrices=False)
    frame = vh.T
    if np.linalg.det(frame) < 0:
        frame[:, -1] *= -1.0
    radius = float(np.sqrt(np.mean(np.sum(X * X, axis=1))))
    if radius < 1e-9:
        return None, None, None
    return c, frame, radius


def _chamfer_normalized(a, b, radius):
    """Symmetric nearest-neighbor Chamfer, normalized by source cloud radius."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if len(a) == 0 or len(b) == 0 or radius < 1e-9:
        return np.inf
    try:
        from scipy.spatial import cKDTree
        da = cKDTree(b).query(a, k=1)[0]
        db = cKDTree(a).query(b, k=1)[0]
    except Exception:
        d2 = np.sum((a[:, None, :] - b[None, :, :]) ** 2, axis=-1)
        da = np.sqrt(np.min(d2, axis=1))
        db = np.sqrt(np.min(d2, axis=0))
    return float(0.5 * (np.mean(da) + np.mean(db)) / radius)


def _translation_align_to_reference(ref, mov, iters=10):
    """Align ``mov`` to ``ref`` with translation-only ICP.

    Rotation is intentionally fixed; this only absorbs uncertainty in the
    estimated 180-degree rotation center.  Uses median nearest-neighbor offsets
    for outlier robustness.
    """
    ref = np.asarray(ref, dtype=np.float64)
    aligned = np.asarray(mov, dtype=np.float64).copy()
    if len(ref) == 0 or len(aligned) == 0:
        return aligned, np.zeros(3, dtype=np.float64)
    total_t = np.zeros(3, dtype=np.float64)
    try:
        from scipy.spatial import cKDTree
        for _ in range(max(1, int(iters))):
            nn = cKDTree(ref).query(aligned, k=1)[1]
            delta = np.median(ref[nn] - aligned, axis=0)
            if not np.all(np.isfinite(delta)):
                break
            aligned += delta
            total_t += delta
            if float(np.linalg.norm(delta)) < 1e-6:
                break
    except Exception:
        delta = np.median(ref, axis=0) - np.median(aligned, axis=0)
        aligned += delta
        total_t += delta
    return aligned, total_t


def _source_rot180_symmetry_scores(source_pts, center, frame, radius):
    """Return source self-symmetry scores for 180 deg rotations about PCA axes."""
    pts = np.asarray(source_pts, dtype=np.float64)
    centered = pts - center
    scores = []
    raw_scores = []
    translations = []
    for axis in range(3):
        R = frame @ np.diag([1.0 if i == axis else -1.0 for i in range(3)]) @ frame.T
        rotated = center + centered @ R.T
        raw_scores.append(_chamfer_normalized(pts, rotated, radius))
        aligned, trans = _translation_align_to_reference(pts, rotated, iters=10)
        scores.append(_chamfer_normalized(pts, aligned, radius))
        translations.append(trans)
    return scores, raw_scores, translations


def make_oareg_prealign_candidates(source_pts, target_pts, affine_matrix,
                                   signs_mode="pca_rot4",
                                   source_sym_threshold=0.12):
    """Return named 4x4 pre-alignments for OAReg multi-init.

    The first candidate is always the already-computed sim3/affine alignment.
    Extra PCA candidates flip paired axes only, so det(R)=+1 and the initial
    transform stays a proper rotation. This is aimed at symmetric handles where
    the correct local frame can be 180 degrees away from the default PCA frame.
    """
    pre_T = np.eye(4, dtype=np.float64)
    pre_T[:3, :4] = np.asarray(affine_matrix, dtype=np.float64)
    candidates = [("rigid", pre_T)]

    if signs_mode not in ("pca_rot4", "source_sym_rot180"):
        return candidates

    cs, Us, rs = _pca_frame(source_pts)
    ct, Ut, rt = _pca_frame(target_pts)
    if cs is None or ct is None:
        return candidates

    signs_by_axis = {
        None: (1.0, 1.0, 1.0),      # pca_ppp: no PCA sign flip
        0: (1.0, -1.0, -1.0),       # pca_pnn: 180 deg about source PCA axis 0
        1: (-1.0, 1.0, -1.0),       # pca_npn: 180 deg about source PCA axis 1
        2: (-1.0, -1.0, 1.0),       # pca_nnp: 180 deg about source PCA axis 2
    }
    if signs_mode == "source_sym_rot180":
        scores, raw_scores, translations = _source_rot180_symmetry_scores(
            source_pts, cs, Us, rs)
        print("[PartTransfer] source rot180 self-symmetry scores "
              f"(translation-aligned Chamfer/RMS-radius): "
              f"axis0={scores[0]:.4f} raw={raw_scores[0]:.4f}, "
              f"axis1={scores[1]:.4f} raw={raw_scores[1]:.4f}, "
              f"axis2={scores[2]:.4f} raw={raw_scores[2]:.4f}; "
              f"threshold={source_sym_threshold:.4f}")
        seen = {np.round(pre_T[:3, :4], 6).tobytes(): "rigid"}
        for axis, score in enumerate(scores):
            if score <= source_sym_threshold:
                # Source-side symmetry alternative: apply the baseline sim3 to
                # source points after rotating them 180 deg about this source PCA
                # axis. This compares "baseline sim3" vs "source-symmetry-rotated
                # sim3" instead of comparing absolute PCA sign conventions.
                r_src = Us @ np.diag(signs_by_axis[axis]) @ Us.T
                q_src = np.eye(4, dtype=np.float64)
                q_src[:3, :3] = r_src
                q_src[:3, 3] = cs - r_src @ cs
                T = pre_T @ q_src
                key = np.round(T[:3, :4], 6).tobytes()
                name = f"srcsym_axis{axis}"
                if key in seen:
                    print(f"  [PartTransfer] skip {name} "
                          f"(duplicate of {seen[key]} pre-align)")
                    continue
                seen[key] = name
                candidates.append((name, T))
                print(f"  [PartTransfer] allow source symmetry rot180 about "
                      f"PCA axis {axis}: {name} "
                      f"(score={score:.4f}, raw={raw_scores[axis]:.4f}, "
                      f"|dt|={np.linalg.norm(translations[axis]) * 1000:.1f}mm)")
            else:
                print(f"  [PartTransfer] skip source symmetry rot180 about "
                      f"PCA axis {axis} "
                      f"(score={score:.4f}, raw={raw_scores[axis]:.4f}, "
                      f"|dt|={np.linalg.norm(translations[axis]) * 1000:.1f}mm)")
        print("[PartTransfer] final pre-align candidates: "
              + ", ".join(name for name, _ in candidates))
        return candidates

    scale = rt / max(rs, 1e-9)
    seen = {np.round(pre_T[:3, :4], 6).tobytes(): "rigid"}
    for _, signs in signs_by_axis.items():
        S = np.diag(signs)
        R = Ut @ S @ Us.T
        if np.linalg.det(R) < 0:
            continue
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = scale * R
        T[:3, 3] = ct - scale * R @ cs
        key = np.round(T[:3, :4], 6).tobytes()
        if key in seen:
            print(f"  [PartTransfer] skip pca_{''.join('p' if s > 0 else 'n' for s in signs)} "
                  f"(duplicate of {seen[key]} pre-align)")
            continue
        name = "pca_" + "".join("p" if s > 0 else "n" for s in signs)
        seen[key] = name
        candidates.append((name, T))
    print("[PartTransfer] final pre-align candidates: "
          + ", ".join(name for name, _ in candidates))
    return candidates


def _sim3_rotation_part(T):
    """Closest proper rotation to the linear part of a Sim(3)/affine transform."""
    R = np.asarray(T, dtype=np.float64)[:3, :3]
    U, _, Vt = np.linalg.svd(R)
    R0 = U @ Vt
    if np.linalg.det(R0) < 0:
        U[:, -1] *= -1
        R0 = U @ Vt
    return R0


def _rotation_angle_deg(R):
    c = (np.trace(R) - 1.0) * 0.5
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def _prealign_angle_from_rigid_deg(candidate_T, rigid_T):
    R = _sim3_rotation_part(candidate_T)
    R_ref = _sim3_rotation_part(rigid_T)
    return _rotation_angle_deg(R @ R_ref.T)


def _filter_prealign_candidates_by_angle(candidates, max_angle_deg):
    if max_angle_deg is None or max_angle_deg <= 0:
        return candidates
    rigid = next((T for name, T in candidates if name == "rigid"), None)
    if rigid is None:
        return candidates
    out = []
    for name, T in candidates:
        angle = _prealign_angle_from_rigid_deg(T, rigid)
        if name != "rigid" and angle > float(max_angle_deg):
            print(f"  [PartTransfer] skip {name}: pre-align is "
                  f"{angle:.1f}deg from rigid (> {float(max_angle_deg):.1f}deg)")
            continue
        out.append((name, T))
    return out


def _candidate_name_allowed_for_oareg_mode(name, signs_mode):
    if name in ("rigid", "cached"):
        return True
    if signs_mode == "pca_rot4":
        return name.startswith("pca_")
    if signs_mode == "source_sym_rot180":
        return name.startswith("srcsym_axis")
    return True


def fit_target_trajectory(demo_query_points, cleaned_traj_path,
                          affine_matrix=None, transfer_warp_fn=None,
                          goal_warp_fn=None, goal_warp_rigid=True,
                          verbose=True):
    """Demo trajectory -> the path the TARGET object should take.

    Factored out of :func:`build_bcsdm_controller` so that anything wanting to
    SHOW this path draws the same thing the controller will follow.  Composing
    the two warps naively (goal_warp(part_warp(trajectory))) is not it and is
    badly wrong: the part warp is fitted on a handle-sized cloud and only ever
    applied to the KEYPOINTS, while the trajectory is re-expressed for the
    target's shape by a per-frame rigid fit.  Applied to a path that leaves the
    handle's neighbourhood, the warp extrapolates without bound — end points a
    metre off the table.

    Returns ``(target_qp, fitted, goal_warp_fn_remaining, shared_times)``.
    """
    from poil.bcsdm.trajectory import rigid_procrustes

    N = len(demo_query_points)
    if transfer_warp_fn is not None:
        # OAReg non-rigid part transfer: map demo keypoints -> target with the
        # fitted TPS warp (which already folds in the sim3 pre-alignment), in
        # place of the single rigid/affine map.
        target_qp = np.asarray(
            transfer_warp_fn(demo_query_points.astype(np.float64)),
            dtype=np.float32,
        )  # (N, 3)
    else:
        ones = np.ones((N, 1), dtype=np.float64)
        demo_h = np.hstack([demo_query_points.astype(np.float64), ones])  # (N, 4)
        target_qp = (demo_h @ affine_matrix.T).astype(np.float32)  # (N, 3)

    data = np.load(cleaned_traj_path)
    target_rest = target_qp.astype(np.float64)  # (N, 3)
    demo_stack = np.stack(
        [data[f"kp_{i}_positions"] for i in range(N)], axis=1
    )  # (T, N, 3)
    shared_times = data["kp_0_times"]
    T_frames = demo_stack.shape[0]

    fitted = np.zeros_like(demo_stack)
    for t in range(T_frames):
        R_t, T_t = rigid_procrustes(target_rest, demo_stack[t])
        fitted[t] = (R_t @ target_rest.T).T + T_t

    # Rigidify the goal warp PER TIMESTEP: the object is rigid, so at every frame
    # its N keypoints must be a rigid transform of the rest shape — but the
    # non-rigid TPS goal_warp_fn, applied per-point, distorts the inter-keypoint
    # geometry within a frame. So at each frame we TPS-warp that frame's N
    # keypoints, then fit a rigid SE(3) (Kabsch) from the frame's keypoints onto
    # their warped positions and keep the rigid pose. This tracks the TPS
    # trajectory frame-by-frame (so it matches the drawn warped path) while forcing
    # each frame back to a valid rigid configuration. The terminal frame sits on
    # the goal (TPS reliable there), so it lands on the goal; a single global rigid
    # would instead be dragged off by the TPS carry-path extrapolation.
    if goal_warp_rigid and goal_warp_fn is not None and T_frames > 0:
        fitted64 = fitted.astype(np.float64)                       # (T, N, 3)
        warped_all = np.asarray(
            goal_warp_fn(fitted64.reshape(-1, 3)), dtype=np.float64
        ).reshape(fitted64.shape)                                  # per-point TPS
        max_res = 0.0
        for t in range(T_frames):
            R_t, T_t = rigid_procrustes(fitted64[t], warped_all[t])  # per-frame Kabsch
            fitted64[t] = (R_t @ fitted64[t].T).T + T_t
            max_res = max(max_res, float(
                np.linalg.norm(fitted64[t] - warped_all[t], axis=1).max()))
        fitted = fitted64.astype(demo_stack.dtype)
        print(f"[BCSDM] goal warp rigidified per-timestep (Kabsch each of "
              f"{T_frames} frames); max intra-frame rigid residual "
              f"{max_res * 1000:.1f}mm.")
        goal_warp_fn = None  # consumed — skip the per-point warp below


    return target_qp, fitted, goal_warp_fn, shared_times


def build_bcsdm_controller(
    affine_matrix,
    demo_query_points,
    cleaned_traj_path,
    bcsdm_cfg,
    goal_se3=None,
    goal_warp_fn=None,
    transfer_warp_fn=None,
    goal_warp_rigid=False,
):
    """Build a BCSDMController from the affine transform + cleaned demo trajectory.

    Grasp- and tracker-independent core shared by two callers:
      * prepare_bcsdm_and_tracker_from_affine (deploy: also sets tracker points)
      * the Phase F.5 task-feasibility rollout (grasp selection)

    Applies the affine to the demo keypoints, denoises the cleaned demo
    trajectory via per-frame rigid Procrustes onto the target rest shape,
    optionally adapts it to a moved goal (goal_se3 / goal_warp_fn), and
    constructs the controller (control keypoints only — support keypoints are a
    tracker concern and not needed here).

    Returns (bcsdm, N, target_qp).
    """
    from poil.bcsdm.trajectory import DemoTrajectory, RigidDemoTrajectory, rigid_procrustes
    from poil.bcsdm import PointSetBCSDMController as BCSDMController

    target_qp, fitted, goal_warp_fn, shared_times = fit_target_trajectory(
        demo_query_points, cleaned_traj_path, affine_matrix=affine_matrix,
        transfer_warp_fn=transfer_warp_fn, goal_warp_fn=goal_warp_fn,
        goal_warp_rigid=goal_warp_rigid)
    N = len(demo_query_points)

    demo_trajectories = {}
    all_positions = []  # for RigidDemoTrajectory
    for i in range(N):
        positions = fitted[:, i, :]  # (T, 3)
        if goal_warp_fn is not None:
            positions = np.asarray(goal_warp_fn(positions), dtype=positions.dtype)
        elif goal_se3 is not None:
            positions = (goal_se3[:3, :3] @ positions.T).T + goal_se3[:3, 3]
        demo_trajectories[f"kp_{i}"] = DemoTrajectory(positions=positions, times=shared_times)
        all_positions.append(positions)

    rigid_trajectory = None
    if getattr(bcsdm_cfg, "use_rigid", False) and N > 0:
        stacked = np.stack(all_positions, axis=1)  # (T, N, 3)
        rigid_trajectory = RigidDemoTrajectory(positions=stacked, times=shared_times)

    bcsdm = BCSDMController(
        demo_trajectories=demo_trajectories,
        rigid_trajectory=rigid_trajectory,
        eta=bcsdm_cfg.eta,
        velocity_scale=bcsdm_cfg.velocity_scale,
        v_max=bcsdm_cfg.v_max,
        omega_max=bcsdm_cfg.omega_max,
        convergence_threshold=bcsdm_cfg.convergence_threshold,
        phase_mode=bcsdm_cfg.phase_mode,
        tau_percentile=bcsdm_cfg.tau_percentile,
        dt=bcsdm_cfg.dt,
        use_ransac=bcsdm_cfg.use_ransac,
        ransac_threshold=bcsdm_cfg.ransac_threshold,
        ransac_iters=bcsdm_cfg.ransac_iters,
        tau_ema_alpha=bcsdm_cfg.tau_ema_alpha,
        tau_weight_sigma=bcsdm_cfg.tau_weight_sigma,
        rigid_body_damping=bcsdm_cfg.rigid_body_damping,
        cvf_saturation_dist=bcsdm_cfg.cvf_saturation_dist,
        velocity_ema_alpha=bcsdm_cfg.velocity_ema_alpha,
    )
    return bcsdm, N, target_qp


def rollout_bcsdm(bcsdm, n_control, target_query_points, dt=0.02, max_steps=5000):
    """Forward-simulate BCSDM from the target keypoints → (T, N, 3) positions.

    Rigid-body rollout: at each step BCSDM returns (v_linear, omega) about the
    keypoint centroid and the keypoints are integrated as a rigid body. Grasp-
    and tracker-independent. Shared by visualize_expected_trajectory (deploy viz)
    and the Phase F.5 task-feasibility check.

    Returns (all_positions (T, N, 3), converged bool).
    """
    N = n_control
    kp = target_query_points[:N].astype(np.float64).copy()
    gripper_pos = kp.mean(axis=0)
    all_positions = [kp.copy()]

    bcsdm._step_count = 0
    bcsdm.phase_tau = 0.0

    converged = False
    for _ in range(max_steps):
        result = bcsdm.step(tracked_kps_world=kp, gripper_pos=gripper_pos)
        v_lin = result["v_linear"]
        omega = result["omega"]
        for i in range(N):
            r = kp[i] - gripper_pos
            kp[i] = kp[i] + (v_lin + np.cross(omega, r)) * dt
        gripper_pos = gripper_pos + v_lin * dt
        all_positions.append(kp.copy())
        if result.get("converged", False):
            converged = True
            break

    return np.array(all_positions), converged


def object_motion_from_rollout(all_positions, stride=1):
    """Convert rollout keypoints (T, N, 3) → world-frame rigid object motions.

    ``M[t]`` maps the rest keypoints (t=0) to their pose at time t::

        all_positions[t] ≈ R_t @ all_positions[0] + T_t,   M[t] = [[R_t, T_t], [0, 1]]

    ``M[0] = I``. Subsampled by ``stride`` to bound the per-grasp IK sweep length
    (the last frame is always kept so the full path end is checked).
    """
    from poil.bcsdm.trajectory import rigid_procrustes

    rest = all_positions[0].astype(np.float64)
    n = len(all_positions)
    idxs = list(range(0, n, max(1, stride)))
    if idxs[-1] != n - 1:
        idxs.append(n - 1)

    motions = []
    for t in idxs:
        R_t, T_t = rigid_procrustes(rest, all_positions[t].astype(np.float64))
        M = np.eye(4)
        M[:3, :3] = R_t
        M[:3, 3] = T_t
        motions.append(M)
    return np.array(motions)


def _held_task_ik_kwargs(pcfg):
    """The task sweep's IK settings, read the same way the grasp path reads them.

    ``rot_tol`` first, because leaving it out does not fall back to something
    strict: ``kin.ik``'s default is 0.3 rad — 17 deg — against the 3 deg this
    sweep is supposed to use.  The object is held RIGIDLY, so a waypoint only
    counts if the arm keeps its orientation there too; at 17 deg the IK trades
    orientation away to reach, every waypoint passes, and ``reach`` comes back
    optimistic for candidates the arm cannot actually carry.
    """
    kw = {
        "rot_tol": float(np.radians(getattr(pcfg.grasp, "task_rot_tol_deg", 3.0))),
        "pos_weight": float(getattr(pcfg.grasp, "task_pos_weight", 10.0)),
    }
    if getattr(pcfg.grasp, "task_nullspace_weight", None) is not None:
        kw["nullspace_weight"] = float(pcfg.grasp.task_nullspace_weight)
    if getattr(pcfg.grasp, "task_joint_limit_padding_deg", 0.0) > 0.0:
        kw["joint_limit_padding"] = float(np.radians(
            pcfg.grasp.task_joint_limit_padding_deg))
    if getattr(pcfg.grasp, "task_freeze_limit_joints", False):
        kw["freeze_active_limit_joints"] = True
    if getattr(pcfg.grasp, "task_limit_avoid_weight", 0.0) > 0.0:
        kw["limit_avoid_weight"] = pcfg.grasp.task_limit_avoid_weight
        kw["limit_avoid_margin"] = float(np.radians(
            pcfg.grasp.task_limit_avoid_margin_deg))
    return kw


def build_collision_context(pcfg, mv_data, object_masks, T_world_to_base,
                            q_start, label="collision tree"):
    """Scene KDTree + the metric's tuning, as the dict the task sweep expects.

    Shared by the two places that need it — the grasp path, which scores every
    candidate grasp's post-grasp path, and the ``--skip-grasp`` path, which has
    no grasp to score but still has to decide WHICH symmetric warp candidate the
    arm should follow.  Returns ``None`` when the check is off, the inputs are
    missing, or no obstacle points survive the crop.
    """
    if not getattr(pcfg.grasp, "collision_check", False):
        return None
    if mv_data is None or object_masks is None:
        return None
    t0 = time.perf_counter()
    tree, _n = build_scene_collision_tree(
        mv_data, object_masks, T_world_to_base,
        max_points=pcfg.grasp.collision_max_points,
        workspace_bounds=pcfg.grasp.collision_workspace_bounds,
        start_q=q_start,
        remove_start_robot_radius=pcfg.grasp.collision_remove_start_robot_radius,
        robot_type=getattr(pcfg, "robot_type", "piper"),
        tcp_offset=pcfg.grasp.tcp_offset,
        gripper_width=pcfg.grasp.max_gripper_width,
        geom_override=pcfg.grasp.collision_geom,
    )
    print(f"  [timing] {label} build: {time.perf_counter() - t0:.2f}s")
    if tree is None:
        return None
    return {
        "tree": tree,
        "link_radius": pcfg.grasp.collision_link_radius,
        "safety_margin": pcfg.grasp.collision_safety_margin,
        "n_per_link": pcfg.grasp.collision_n_per_link,
        "k_neighbors": pcfg.grasp.collision_k_neighbors,
        "skip_base_links": pcfg.grasp.collision_skip_base_links,
        "hand_radius": pcfg.grasp.collision_hand_radius,
        "finger_radius": pcfg.grasp.collision_finger_radius,
        "hand_half_width": pcfg.grasp.collision_hand_half_width,
        "geom": pcfg.grasp.collision_geom,
    }


def _env_points_world(collision, T_world_to_base):
    """The collision tree's points back in world frame, for the inspector."""
    if collision is None:
        return None
    try:
        bp = np.asarray(collision["tree"].data)
        T_b2w = np.linalg.inv(T_world_to_base)
        return (T_b2w[:3, :3] @ bp.T).T + T_b2w[:3, 3]
    except Exception:
        return None


def _inspect_held_candidates(rows, T_held, q_held, pcfg, viser_server,
                             robot_base_to_world, T_world_to_base,
                             env_points_world=None, ranked=None):
    """Browse the held-pose candidate sweeps in the task-feasibility inspector.

    The grasp path already has this: two sliders, one over the things being
    chosen and one over the rollout's timesteps, with the robot driven to the
    IK solution that carries the object at that timestep.  With the object
    already in the gripper the thing being chosen is the WARP CANDIDATE rather
    than the grasp, but everything the inspector animates — the object motion
    ``M[t]``, the joint path ``q(t)`` that follows it, the collision spheres —
    is produced by the same sweep.  So this adapts each row into the dict shape
    the inspector reads instead of growing a second viewer.

    The "grasp" for every candidate is the same one: the pose the arm is
    already holding in.  Returns the accepted row, or None if the user skipped.
    """
    if viser_server is None:
        # The inspector's headless path returns candidates[0], which is the
        # order they were generated in, not the ranked pick — silently
        # overriding the ranking with it would be worse than not showing a UI.
        return None
    ok = [r for r in rows if r["error"] is None]
    if not ok:
        return None
    R_held, p_held = T_held[:3, :3], T_held[:3, 3]
    fgs = []
    for i, r in enumerate(ok):
        info = r.get("info", {}) or {}
        # info first: the sweep's own keys (task_qs, task_spheres, the debug
        # series, task_reach_fraction) are what the inspector animates, and the
        # explicit keys below must win where the names overlap.
        fgs.append({
            **info,
            "index": i,
            "pos_world": p_held,
            "width": float(pcfg.grasp.max_gripper_width),
            "score": float(r["reach"]),
            "q_grasp": np.asarray(q_held, dtype=float),
            "task_motion": r.get("task_motion"),
            "task_rest_kp": r.get("task_rest_kp"),
            "oareg_candidate": r["name"],
            "_held_row": r,
        })
    grasp_data = {"rotations": np.repeat(R_held[None], len(fgs), axis=0)}
    picked = visualize_task_feasibility_interactive(
        fgs, grasp_data, None,
        rest_keypoints=ok[0].get("task_rest_kp"),
        T_world_to_base=T_world_to_base, viser_server=viser_server,
        robot_base_to_world=robot_base_to_world,
        robot_type=getattr(pcfg, "robot_type", "piper"),
        tcp_offset=pcfg.grasp.tcp_offset, auto_select=False,
        env_points_world=env_points_world, item_label="Candidate",
        ranked_index=(ok.index(ranked) if ranked in ok else None))
    if picked is None:
        print("  [Task feasibility] inspector skipped — keeping the ranked pick")
        return None
    row = picked["_held_row"]
    print(f"  [Task feasibility] inspector accepted '{row['name']}'")
    return row


def select_candidate_from_held_pose(
        candidates, q_now, robot_base_to_world, T_world_to_base, pcfg,
        affine_matrix, demo_query_points, cleaned_traj_path, goal_se3,
        goal_warp_fn, collision=None, task_ik_kwargs=None, collect=False):
    """Pick the OAReg candidate whose carry is reachable FROM WHERE THE ARM IS.

    The normal path decides this while choosing a grasp: every candidate is put
    through the task sweep for every grasp, and the mapping whose best grasp
    carries furthest wins.  With the object already held there is no grasp to
    choose — but the question the sweep answers is still open, and it is the one
    that matters.  A symmetric part gives OAReg two plausible handle alignments;
    they send the mug to mirror-image places, and which is right is decided by
    whether the ARM can actually follow it from the pose it is holding in.

    So: one "grasp", the current TCP pose, swept through each candidate's
    rollout.  Returns ``(best, rows)`` where rows is every candidate's result in
    the order given, for printing.  ``best`` is None when none could be rolled
    out at all.
    """
    from poil.pipeline.receiver_utils import _compute_gripper_pose_world

    robot_type = getattr(pcfg, "robot_type", "piper")
    if robot_type == "panda":
        from poil.grasp.panda_kinematics import PandaKinematics as _Kin
    else:
        from realworld.piper_control import PiperKinematics as _Kin
    kin = _Kin()

    # TWO poses, and the difference is the whole point.  _task_reach_sweep IKs
    # its argument directly (`kin.ik(T_world_to_base @ M @ T_grasp_world)`), and
    # `kin.ee_pose` is the FLANGE — so the sweep must be handed a flange pose.
    # The grasp path gets this right by construction: check_ik_feasibility pulls
    # the AnyGrasp point BACK by tcp_offset (`pos_world + R_ee @ [0,0,-tcp]`)
    # before IK.  Asking _compute_gripper_pose_world for the TCP here and then
    # feeding it to the same sweep pushed the flange FORWARD to where the
    # fingertips belong instead — the arm was planned tcp_offset (106 mm on this
    # cell) too deep at every waypoint, which both misplaces the rendered arm
    # and drives it into the scene the collision metric is scoring against.
    T_held = np.asarray(_compute_gripper_pose_world(
        q_now, robot_base_to_world, robot_type=robot_type,
        tcp_offset=0.0), dtype=np.float64)                  # flange — for IK
    T_held_tcp = np.asarray(_compute_gripper_pose_world(
        q_now, robot_base_to_world, robot_type=robot_type,
        tcp_offset=pcfg.grasp.tcp_offset), dtype=np.float64)  # TCP — for drawing
    print(f"  [Held pose] flange at ({T_held[0, 3]:.3f}, {T_held[1, 3]:.3f}, "
          f"{T_held[2, 3]:.3f})  TCP at ({T_held_tcp[0, 3]:.3f}, "
          f"{T_held_tcp[1, 3]:.3f}, {T_held_tcp[2, 3]:.3f})  "
          f"(tcp_offset {pcfg.grasp.tcp_offset * 1000:.1f} mm)")

    rows = []
    for cand in candidates:
        row = {"name": cand.name, "warp_fn": cand.warp_fn,
               "reach": 0.0, "converged": False, "final_med": float("nan"),
               "error": None}
        try:
            bcsdm_cfg_task = SimpleNamespace(**vars(pcfg.bcsdm))
            bcsdm_cfg_task.use_ransac = getattr(
                pcfg.grasp, "task_use_ransac", False)
            b, n_ctrl, tqp = build_bcsdm_controller(
                affine_matrix=affine_matrix,
                demo_query_points=demo_query_points,
                cleaned_traj_path=cleaned_traj_path,
                bcsdm_cfg=bcsdm_cfg_task,
                goal_se3=goal_se3,
                goal_warp_fn=goal_warp_fn,
                transfer_warp_fn=cand.warp_fn,
                goal_warp_rigid=pcfg.goal_matching.rigidify_warp,
            )
            roll, conv = rollout_bcsdm(
                b, n_ctrl, tqp,
                dt=pcfg.grasp.task_rollout_dt,
                max_steps=pcfg.grasp.task_rollout_max_steps,
            )
            motion = object_motion_from_rollout(
                roll, stride=pcfg.grasp.task_stride)
            # How far the object actually travelled in the rollout, so a
            # candidate that barely moved is distinguishable from one that
            # carried properly and only then ran out of reach.
            row.update(
                steps=int(len(roll) - 1),
                dt=float(pcfg.grasp.task_rollout_dt),
                sim_s=float((len(roll) - 1) * pcfg.grasp.task_rollout_dt),
                n_waypoints=int(len(motion)),
                path_len=float(np.linalg.norm(
                    np.diff(roll.mean(axis=1), axis=0), axis=1).sum()),
                hit_cap=bool(not conv and len(roll) - 1
                             >= pcfg.grasp.task_rollout_max_steps),
            )
            info = _task_reach_sweep(
                kin, T_held, T_world_to_base, np.asarray(q_now, dtype=float),
                motion, collect=collect, ik_kwargs=task_ik_kwargs,
                collision=collision, tcp_offset=pcfg.grasp.tcp_offset,
                gripper_width=pcfg.grasp.max_gripper_width,
                robot_type=robot_type)
            row.update(
                reach=float(info.get("task_reach_fraction", 0.0)),
                converged=bool(conv),
                final_med=float(info.get("task_final_median_dist", float("nan"))),
                max_pen=float(info.get("task_max_penetration", 0.0)),
                task_motion=motion, task_rest_kp=tqp[:n_ctrl], info=info,
            )
        except Exception as e:
            row["error"] = f"{type(e).__name__}: {e}"
        rows.append(row)
        if row["error"]:
            print(f"    candidate {row['name']:>14}: FAILED ({row['error']})")
        else:
            print(f"    candidate {row['name']:>14}: reach="
                  f"{row['reach']:.3f}  final_med="
                  f"{row['final_med'] * 1000:.1f} mm  "
                  f"pen={row.get('max_pen', 0.0) * 1000:.1f} mm")
            print(f"    {'':>14}  rollout: {row.get('steps', 0)} steps x "
                  f"{row.get('dt', 0.0):.3f}s = {row.get('sim_s', 0.0):.1f}s "
                  f"sim, {row.get('n_waypoints', 0)} waypoints "
                  f"(stride {pcfg.grasp.task_stride}), object moved "
                  f"{row.get('path_len', 0.0) * 1000:.0f} mm, "
                  f"converged={row['converged']}"
                  f"{'  [HIT STEP CAP]' if row.get('hit_cap') else ''}")

    ok = [r for r in rows if r["error"] is None]
    if not ok:
        return None, rows, T_held
    # Order: how far the arm can carry it, then whether it collides, then how
    # close the object ends to the goal, then the penetration depth itself.
    #
    # The collision term has to be a GATE, not a final tie-break.  As a fourth
    # key it was dead code: final_med is a continuous float, so two candidates
    # never tie on it, and a mirror candidate that drove the mug through the
    # rack would still win on a 1 mm better final distance.  The grasp path does
    # not have this problem because collision_max_pen_gate hard-rejects there
    # (check_ik_feasibility); this is the same gate, expressed as a rank key so
    # that a colliding candidate still gets picked when it is the only one left.
    gate = getattr(pcfg.grasp, "collision_max_pen_gate", None)
    def _rank(r):
        pen = float(r.get("max_pen", 0.0))
        collides = 1 if (gate is not None and pen > gate) else 0
        return (-r["reach"], collides, r["final_med"], pen)
    best = sorted(ok, key=_rank)[0]
    return best, rows, T_held_tcp


def make_robot_coupled_task_rollout(
    bcsdm_factory,
    n_control,
    target_query_points,
    dt=0.05,
    max_steps=2000,
    stride=5,
    damping=0.05,
    max_joint_vel=1.0,
    collision_samples=10,
    bounded_dls=False,
    orientation_weight=1.0,
    terminal_orientation_weight=None,
    terminal_phase_margin=0.05,
    terminal_activation_distance=0.06,
    qdot_smoothness_weight=0.0,
    max_joint_accel=None,
):
    """Return a per-grasp BCSDM rollout that is closed over robot kinematics.

    Unlike the object-only rollout, each BCSDM twist is projected through the
    current robot Jacobian and the next keypoint state is generated from FK.
    This catches motions that the current arm posture cannot actually realize.
    ``bounded_dls`` solves the damped least-squares problem under instantaneous
    velocity and joint-position bounds instead of clipping the unconstrained
    solution afterwards.  It is opt-in while being evaluated against existing
    cached runs. ``orientation_weight`` only changes the robot's DLS tradeoff:
    it preserves the BCSDM object twist, but lets a limit-constrained arm favor
    translational tracking over rotational tracking when set below one.  A
    separate ``terminal_orientation_weight`` applies that tradeoff only once
    BCSDM has reached its terminal phase.
    """
    rest_kp = target_query_points[:n_control].astype(np.float64).copy()
    stride = max(1, int(stride))

    def _rollout(*, kin, T_grasp_world, T_world_to_base, q_grasp, collect=False,
                 collision=None, tcp_offset=None, gripper_width=None,
                 robot_type="piper"):
        bcsdm = bcsdm_factory()
        q = np.asarray(q_grasp, dtype=float).copy()
        q_lower = np.asarray(kin.JOINT_LIMITS_LOWER, dtype=float)
        q_upper = np.asarray(kin.JOINT_LIMITS_UPPER, dtype=float)
        T_base_to_world = np.linalg.inv(T_world_to_base)
        R_w2b = T_world_to_base[:3, :3]

        task_qs = []
        motions = []
        spheres = []
        reached = 0
        min_manip = float("inf")
        max_dq = 0.0
        max_sat = 0.0
        qdot_prev = np.zeros_like(q)
        max_qdot_jump = 0.0
        coll_cost = 0.0
        max_pen = 0.0
        n_coll = 0
        converged = False
        use_coll = collision is not None and collision.get("tree") is not None
        T_ee0_world = T_base_to_world @ kin.ee_pose(q)
        T_world_from_ee0 = np.linalg.inv(T_ee0_world)
        rollout_qs = []
        rollout_dbg = []
        time_fk = 0.0
        time_bcsdm = 0.0
        time_jac = 0.0
        time_solve = 0.0
        time_manip = 0.0
        t_rollout0 = time.perf_counter()

        bcsdm.reset()
        for step in range(max_steps + 1):
            t0 = time.perf_counter()
            T_ee_base = kin.ee_pose(q)
            T_ee_world = T_base_to_world @ T_ee_base
            M = T_ee_world @ T_world_from_ee0
            kp = (M[:3, :3] @ rest_kp.T).T + M[:3, 3]
            time_fk += time.perf_counter() - t0

            t0 = time.perf_counter()
            result = bcsdm.step(
                tracked_kps_world=kp,
                gripper_pos=T_ee_world[:3, 3],
            )
            time_bcsdm += time.perf_counter() - t0
            reached = step + 1
            debug_entry = None
            if step % stride == 0 or step == max_steps:
                motions.append(M.copy())
                rollout_qs.append(q.copy())
                debug_entry = {
                    "median_dist": float(result.get("median_dist", np.nan)),
                    "max_dist": float(result.get("max_dist", np.nan)),
                    "v_norm": float(result.get("v_norm", np.nan)),
                    "omega_norm": float(result.get("omega_norm", np.nan)),
                    "phase_tau": float(result.get("phase_tau", np.nan)),
                    "step": int(result.get("step", step)),
                    "converged": bool(result.get("converged", False)),
                    "desired_twist_base": np.full(6, np.nan),
                    "jacobian_twist_base": np.full(6, np.nan),
                    "realized_twist_base": np.full(6, np.nan),
                    "twist_residual_norm": np.nan,
                    "fk_jacobian_error_norm": np.nan,
                    "min_joint_margin": float(np.min(
                        np.minimum(q - q_lower, q_upper - q))),
                    "hard_limit_scale": 1.0,
                    "qdot_jump_norm": np.nan,
                }
                rollout_dbg.append(debug_entry)
                if collect:
                    task_qs.append(q.copy())
            t0 = time.perf_counter()
            min_manip = min(min_manip, _manipulability(kin, q))
            time_manip += time.perf_counter() - t0
            if result.get("converged", False):
                converged = True
                break

            v_world = np.asarray(result["v_linear"], dtype=float)
            omega_world = np.asarray(result["omega"], dtype=float)
            twist_base = np.concatenate([
                R_w2b @ v_world,
                R_w2b @ omega_world,
            ])
            t0 = time.perf_counter()
            J = kin.jacobian(q)
            time_jac += time.perf_counter() - t0
            t0 = time.perf_counter()
            solve_orientation_weight = float(orientation_weight)
            if (terminal_orientation_weight is not None
                    and result.get("phase_tau", -np.inf)
                    >= bcsdm.total_time - float(terminal_phase_margin)
                    and result.get("median_dist", np.inf)
                    <= float(terminal_activation_distance)):
                solve_orientation_weight = float(terminal_orientation_weight)
            J_solve = J.copy()
            twist_solve = twist_base.copy()
            if solve_orientation_weight != 1.0:
                J_solve[3:] *= solve_orientation_weight
                twist_solve[3:] *= solve_orientation_weight
            JJt = J_solve @ J_solve.T
            if bounded_dls:
                # Bounded damped least squares: solve the same objective as
                # ordinary DLS, but impose both per-step position bounds and
                # qdot bounds during the solve.  This avoids a single joint
                # being hard-clipped after an otherwise valid 6D solution.
                from scipy.optimize import lsq_linear
                vel_limit = (float(max_joint_vel)
                             if max_joint_vel is not None and max_joint_vel > 0
                             else np.inf)
                dq_lo_base = np.maximum(-vel_limit, (q_lower - q) / dt)
                dq_hi_base = np.minimum(vel_limit, (q_upper - q) / dt)
                dq_lo = dq_lo_base.copy()
                dq_hi = dq_hi_base.copy()
                if max_joint_accel is not None and max_joint_accel > 0:
                    accel_step = float(max_joint_accel) * dt
                    dq_lo = np.maximum(dq_lo, qdot_prev - accel_step)
                    dq_hi = np.minimum(dq_hi, qdot_prev + accel_step)
                    bad = dq_lo > dq_hi
                    if np.any(bad):
                        # Joint-position safety has priority if an acceleration
                        # bound conflicts with a hard limit at the edge.
                        dq_lo[bad] = dq_lo_base[bad]
                        dq_hi[bad] = dq_hi_base[bad]
                tight = dq_lo >= dq_hi
                if np.any(tight):
                    center = 0.5 * (dq_lo[tight] + dq_hi[tight])
                    dq_lo[tight] = center - 1e-9
                    dq_hi[tight] = center + 1e-9
                A_terms = [J_solve, float(damping) * np.eye(J.shape[1])]
                b_terms = [twist_solve, np.zeros(J.shape[1])]
                if qdot_smoothness_weight and qdot_smoothness_weight > 0:
                    smooth = float(np.sqrt(qdot_smoothness_weight))
                    A_terms.append(smooth * np.eye(J.shape[1]))
                    b_terms.append(smooth * qdot_prev)
                A_dls = np.vstack(A_terms)
                b_dls = np.concatenate(b_terms)
                dq = lsq_linear(A_dls, b_dls, bounds=(dq_lo, dq_hi),
                                lsmr_tol="auto").x
            else:
                dq = J_solve.T @ np.linalg.solve(
                    JJt + (float(damping) ** 2) * np.eye(6), twist_solve)
            time_solve += time.perf_counter() - t0
            if max_joint_vel is not None and max_joint_vel > 0:
                before = float(np.max(np.abs(dq)))
                if before > max_joint_vel:
                    dq = dq * (max_joint_vel / before)
                    max_sat = max(max_sat, before / max_joint_vel)
            if (not bounded_dls and max_joint_accel is not None
                    and max_joint_accel > 0):
                accel_step = float(max_joint_accel) * dt
                dq = np.clip(dq, qdot_prev - accel_step,
                             qdot_prev + accel_step)

            q_unclipped = q + dq * dt
            q_next = np.clip(q_unclipped, q_lower, q_upper)
            qdot_jump = float(np.linalg.norm(dq - qdot_prev))
            max_qdot_jump = max(max_qdot_jump, qdot_jump)
            # A post-hoc hard clip changes the commanded screw motion. Record
            # its severity so a replay can distinguish it from normal DLS
            # damping or the configured qdot saturation.
            hard_limit_scale = 1.0
            if np.any(np.abs(q_next - q_unclipped) > 1e-10):
                raw_step = np.linalg.norm(q_unclipped - q)
                kept_step = np.linalg.norm(q_next - q)
                hard_limit_scale = (kept_step / raw_step
                                    if raw_step > 1e-12 else 1.0)
            if debug_entry is not None:
                T_next_base = kin.ee_pose(q_next)
                # First-order spatial twist from the *actual* FK step, in
                # base/world coordinates (the robot base frame is static).
                R_cur = T_ee_base[:3, :3]
                R_next = T_next_base[:3, :3]
                R_dot = (R_next - R_cur) / dt
                W_world = R_dot @ R_cur.T
                omega_real = np.array([
                    W_world[2, 1] - W_world[1, 2],
                    W_world[0, 2] - W_world[2, 0],
                    W_world[1, 0] - W_world[0, 1],
                ]) * 0.5
                realized = np.concatenate([
                    (T_next_base[:3, 3] - T_ee_base[:3, 3]) / dt,
                    omega_real,
                ])
                predicted = J @ dq
                debug_entry.update(
                    desired_twist_base=twist_base.copy(),
                    jacobian_twist_base=predicted,
                    realized_twist_base=realized,
                    twist_residual_norm=float(np.linalg.norm(predicted - twist_base)),
                    fk_jacobian_error_norm=float(np.linalg.norm(realized - predicted)),
                    min_joint_margin=float(np.min(
                        np.minimum(q_next - q_lower, q_upper - q_next))),
                    hard_limit_scale=hard_limit_scale,
                    qdot_jump_norm=qdot_jump,
                )
            max_dq = max(max_dq, float(np.linalg.norm(q_next - q)))
            if np.allclose(q_next, q, atol=1e-7) and not result.get("converged", False):
                break
            qdot_prev = dq.copy()
            q = q_next

        rollout_sec = time.perf_counter() - t_rollout0
        collision_sec = 0.0
        final_med = float(result.get("median_dist", float("inf"))) if "result" in locals() else float("inf")
        dbg_med = np.asarray([d["median_dist"] for d in rollout_dbg], dtype=float)
        dbg_max = np.asarray([d["max_dist"] for d in rollout_dbg], dtype=float)
        dbg_v = np.asarray([d["v_norm"] for d in rollout_dbg], dtype=float)
        dbg_w = np.asarray([d["omega_norm"] for d in rollout_dbg], dtype=float)
        dbg_tau = np.asarray([d["phase_tau"] for d in rollout_dbg], dtype=float)
        dbg_desired_twist = np.asarray(
            [d["desired_twist_base"] for d in rollout_dbg], dtype=float)
        dbg_jacobian_twist = np.asarray(
            [d["jacobian_twist_base"] for d in rollout_dbg], dtype=float)
        dbg_realized_twist = np.asarray(
            [d["realized_twist_base"] for d in rollout_dbg], dtype=float)
        dbg_twist_residual = np.asarray(
            [d["twist_residual_norm"] for d in rollout_dbg], dtype=float)
        dbg_fk_jacobian_error = np.asarray(
            [d["fk_jacobian_error_norm"] for d in rollout_dbg], dtype=float)
        dbg_joint_margin = np.asarray(
            [d["min_joint_margin"] for d in rollout_dbg], dtype=float)
        dbg_hard_limit_scale = np.asarray(
            [d["hard_limit_scale"] for d in rollout_dbg], dtype=float)
        dbg_qdot_jump = np.asarray(
            [d["qdot_jump_norm"] for d in rollout_dbg], dtype=float)
        total = max(1, max_steps + 1)
        reach_fraction = 1.0 if converged else min(0.999, reached / total)
        if use_coll and rollout_qs:
            t_coll0 = time.perf_counter()
            n_samp = min(max(1, int(collision_samples)), len(rollout_qs))
            sample_idxs = np.unique(
                np.linspace(0, len(rollout_qs) - 1, n_samp, dtype=int)
            )
            x_prev = None
            for si in sample_idxs:
                q_s = rollout_qs[int(si)]
                centers, radii = _robot_link_spheres(
                    kin, q_s,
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
                T_s = kin.ee_pose(q_s)
                x_t = T_s[:3, 3]
                dx = 0.0 if x_prev is None else float(np.linalg.norm(x_t - x_prev))
                coll_cost += pen * dx
                max_pen = max(max_pen, pen)
                if pen > 0.0:
                    n_coll += 1
                x_prev = x_t
                if collect:
                    centers_w = (T_base_to_world[:3, :3] @ centers.T).T + T_base_to_world[:3, 3]
                    spheres.append({"centers": centers_w,
                                    "radii": np.asarray(radii),
                                    "pen": np.asarray(pen_per),
                                    "time_idx": int(si)})
            collision_sec = time.perf_counter() - t_coll0

        out = {
            "task_reach_fraction": reach_fraction,
            "task_min_manip": min_manip,
            "task_max_dq": max_dq,
            "task_n_reached": len(motions),
            "task_robot_coupled": True,
            "task_converged": converged,
            "task_final_median_dist": final_med,
            "task_max_joint_vel_saturation": max_sat,
            "task_max_qdot_jump": max_qdot_jump,
            "task_motion": np.asarray(motions),
            "task_rollout_sec": rollout_sec,
            "task_collision_sec": collision_sec,
            "task_steps": reached,
            "task_debug_median_dist": dbg_med,
            "task_debug_max_dist": dbg_max,
            "task_debug_v_norm": dbg_v,
            "task_debug_omega_norm": dbg_w,
            "task_debug_phase_tau": dbg_tau,
            "task_debug_desired_twist_base": dbg_desired_twist,
            "task_debug_jacobian_twist_base": dbg_jacobian_twist,
            "task_debug_realized_twist_base": dbg_realized_twist,
            "task_debug_twist_residual_norm": dbg_twist_residual,
            "task_debug_fk_jacobian_error_norm": dbg_fk_jacobian_error,
            "task_debug_min_joint_margin": dbg_joint_margin,
            "task_debug_hard_limit_scale": dbg_hard_limit_scale,
            "task_debug_qdot_jump_norm": dbg_qdot_jump,
            "task_bounded_dls": bool(bounded_dls),
            "task_orientation_weight": float(orientation_weight),
            "task_terminal_orientation_weight": terminal_orientation_weight,
            "task_terminal_activation_distance": float(terminal_activation_distance),
            "task_qdot_smoothness_weight": float(qdot_smoothness_weight),
            "task_max_joint_accel": max_joint_accel,
            "task_time_fk": time_fk,
            "task_time_bcsdm": time_bcsdm,
            "task_time_jac": time_jac,
            "task_time_solve": time_solve,
            "task_time_manip": time_manip,
        }
        if use_coll:
            out.update(
                task_collision_cost=coll_cost,
                task_max_penetration=max_pen,
                task_collision_frac=(n_coll / len(spheres)) if spheres else 0.0,
            )
        if collect:
            out["task_qs"] = task_qs
        if collect and use_coll:
            out["task_spheres"] = spheres
        return out

    return _rollout


def prepare_bcsdm_and_tracker_from_affine(
    affine_matrix,
    demo_query_points,
    cleaned_traj_path,
    tracker,
    config,
    bcsdm_cfg,
    demo_cfg=None,
    target_snapshot_dir=None,
    target_object_phrase=None,
    precomputed_support_qp=None,
    goal_se3=None,
    goal_warp_fn=None,
    transfer_warp_fn=None,
    goal_warp_rigid=False,
):
    """Set up BCSDMController and tracker query points using affine transform.

    Instead of correspondences → generate_demo_trajectories, this:
    1. Loads cleaned_trajectories.npz (already has DemoTrajectory data)
    2. Applies affine to demo query_points → target query points
    3. Optionally generates support keypoints from the target scene
    4. Sets tracker query points (control + support)
    5. Optionally applies goal_se3 to demo trajectories (goal adaptation)
    6. Creates BCSDMController (uses only control keypoints)

    Args:
        affine_matrix: (3, 4) affine from semantic transfer.
        demo_query_points: (N, 3) demo control keypoints in world frame.
        cleaned_traj_path: Path to cleaned_trajectories.npz.
        tracker: TrackerInterface instance.
        config: SystemConfig (camera config).
        bcsdm_cfg: BCSDMConfig instance.
        demo_cfg: DemoConfig instance (for support keypoint settings). Optional.
        target_snapshot_dir: Path to target snapshot (rgb/depth/cameras.json).
            Used for object_mask support keypoints. Optional.
        goal_se3: (4, 4) SE(3) transform for goal adaptation. If provided,
            demo trajectory positions are transformed by this rigid transform
            before feeding to BCSDMController, so the controller drives the
            robot toward the moved goal.
        goal_warp_fn: Optional callable (N,3)->(N,3) for non-rigid goal
            adaptation (e.g. OAReg TPS warp). Applied to demo trajectory
            positions instead of goal_se3. Mutually exclusive with goal_se3;
            if both are given, goal_warp_fn takes precedence.
        transfer_warp_fn: Optional callable (N,3)->(N,3) mapping demo keypoints
            to the target (OAReg non-rigid PART transfer). When given it REPLACES
            the affine for computing target keypoints. Distinct from goal_warp_fn
            (which adapts the goal): this warps the object correspondence itself.

    Returns:
        (bcsdm_controller, n_control_keypoints).
    """
    # Build the controller + target keypoints (grasp/tracker-independent core).
    bcsdm, N, target_qp = build_bcsdm_controller(
        affine_matrix, demo_query_points, cleaned_traj_path, bcsdm_cfg,
        goal_se3=goal_se3, goal_warp_fn=goal_warp_fn,
        transfer_warp_fn=transfer_warp_fn,
        goal_warp_rigid=goal_warp_rigid,
    )

    print(f"[BCSDM] Affine transform: {N} demo keypoints → {N} target keypoints")
    print(f"  Demo centroid:   {demo_query_points.mean(axis=0)}")
    print(f"  Target centroid: {target_qp.mean(axis=0)}")

    # Use pre-computed support keypoints if available, otherwise generate
    if precomputed_support_qp is not None:
        support_qp = precomputed_support_qp
        print(f"[BCSDM] Using {len(support_qp)} pre-computed support keypoints")
    else:
        support_qp = _generate_target_support_keypoints(
            target_control_qp=target_qp,
            demo_cfg=demo_cfg,
            target_snapshot_dir=target_snapshot_dir,
            object_phrase=target_object_phrase,
        )

    if support_qp is not None and len(support_qp) > 0:
        all_qp = np.concatenate([target_qp, support_qp], axis=0).astype(np.float32)
        print(f"[Tracker] Set {len(all_qp)} query points "
              f"({N} control + {len(support_qp)} support)")
    else:
        all_qp = target_qp
        print(f"[Tracker] Set {N} query points (control)")

    tracker.set_query_points(all_qp)

    return bcsdm, N, target_qp


def _generate_target_support_keypoints(
    target_control_qp,
    demo_cfg=None,
    target_snapshot_dir=None,
    object_phrase=None,
    grounder=None,
    segmentor=None,
):
    """Generate support keypoints for the target scene.

    - object_mask: Segment the target object with SAM, backproject to 3D, FPS sample.
    - scene_grid: Generate a new grid around target control keypoints.

    Args:
        target_control_qp: (N, 3) target control keypoints.
        demo_cfg: DemoConfig with support keypoint settings.
        target_snapshot_dir: Path to target snapshot dir with rgb/depth/cameras.json.
        object_phrase: Object phrase for grounding (e.g. target object phrase).

    Returns:
        (M, 3) float32 array of support keypoints, or None.
    """
    if demo_cfg is None or not getattr(demo_cfg, "enable_support_keypoints", False):
        return None

    types = getattr(demo_cfg, "support_keypoint_types", [])
    if not types:
        return None

    n_support = getattr(demo_cfg, "n_support_keypoints", 20)
    # Fall back to demo object phrase if no explicit target phrase
    if object_phrase is None:
        object_phrase = getattr(demo_cfg, "object_phrase", None)

    all_support = []

    for stype in types:
        if stype == "object_mask":
            pts = _target_support_from_object_mask(
                target_control_qp, object_phrase, target_snapshot_dir, n_support,
                grounder=grounder, segmentor=segmentor,
            )
            if pts is not None:
                all_support.append(pts)
                print(f"  [Support] object_mask: {len(pts)} points")

        elif stype == "scene_grid":
            pts = _target_support_from_grid(target_control_qp, target_snapshot_dir, n_support)
            if pts is not None:
                all_support.append(pts)
                print(f"  [Support] scene_grid: {len(pts)} points")

    if not all_support:
        return None
    return np.concatenate(all_support, axis=0).astype(np.float32)


def _target_support_from_object_mask(target_control_qp, object_phrase, snapshot_dir, n_points,
                                     grounder=None, segmentor=None):
    """Segment the target object with SAM and sample 3D support points.

    Uses the target snapshot (captured in Phase B) to detect and segment the
    object, backproject the mask to 3D, and select FPS points that don't
    overlap with control keypoints.
    """
    if snapshot_dir is None or object_phrase is None:
        return None

    cameras_json = os.path.join(snapshot_dir, "cameras.json")
    if not os.path.exists(cameras_json):
        return None

    from PIL import Image

    from poil.perception.grounding import GroundingPhrase
    from poil.perception.pointcloud import (
        unproject_depth,
        merge_pointclouds,
        statistical_outlier_removal,
        PointCloud3D,
    )

    # Load models only if not provided externally
    if grounder is None or segmentor is None:
        from poil.perception.grounding import SemanticGrounder
        from poil.perception.segmentor import SAM2Segmentor
        if grounder is None:
            grounder = SemanticGrounder()
        if segmentor is None:
            segmentor = SAM2Segmentor()
    from poil.perception.matcher_3d import spatial_fps_3d

    with open(cameras_json) as f:
        cam_data = json.load(f)
    views = cam_data["views"]
    num_cameras = len(views)

    clouds = []
    for cam_idx in range(num_cameras):
        rgb_path = os.path.join(snapshot_dir, f"rgb_{cam_idx}.png")
        depth_path = os.path.join(snapshot_dir, f"depth_{cam_idx}.npy")
        if not os.path.exists(rgb_path) or not os.path.exists(depth_path):
            continue

        rgb_pil = Image.open(rgb_path).convert("RGB")
        depth = np.load(depth_path).astype(np.float32)
        depth = np.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0)
        depth[depth < 0] = 0.0
        depth[depth > 2.0] = 0.0

        intrinsic = np.array(views[cam_idx]["intrinsic"], dtype=np.float64)
        extrinsic = np.array(views[cam_idx]["extrinsic"], dtype=np.float64)
        rgb_np = np.asarray(rgb_pil)

        # Detect and segment the object
        obj_phrase = [GroundingPhrase(name="object", phrase=object_phrase)]
        obj_result = grounder.ground_image(rgb_pil, obj_phrase, label=f"cam{cam_idx}_support")
        obj_box = obj_result.get_best_box(object_phrase)
        if obj_box is None:
            continue

        segmentor.set_image(rgb_pil)
        obj_mask, _ = segmentor.segment_box(list(obj_box))
        obj_mask = obj_mask.astype(bool)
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

    if not clouds:
        return None

    merged = merge_pointclouds(clouds)
    cleaned = statistical_outlier_removal(merged, k_neighbors=20, std_ratio=2.0)
    if len(cleaned.points) < 3:
        return None

    # FPS candidates, excluding points too close to control keypoints
    n_candidates = min(n_points * 3, len(cleaned.points))
    candidate_idx = spatial_fps_3d(cleaned.points, n_candidates)
    candidates = cleaned.points[candidate_idx]

    min_dist = 0.005
    keep = []
    for pt in candidates:
        dists = np.linalg.norm(target_control_qp - pt, axis=1)
        if dists.min() > min_dist:
            keep.append(pt)

    if not keep:
        return None

    keep = np.array(keep, dtype=np.float32)
    n_final = min(n_points, len(keep))
    if n_final < len(keep):
        final_idx = spatial_fps_3d(keep, n_final)
        return keep[final_idx]
    return keep


def _target_support_from_grid(target_control_qp, snapshot_dir, n_points, grid_side=8):
    """Sample a 2D grid on each camera image, backproject to 3D via depth.

    Places an equally-spaced grid (e.g. 8x8) over each camera's image,
    reads depth, and backprojects to world-frame 3D points. Merges across
    cameras via FPS.
    """
    if snapshot_dir is None:
        return None

    cameras_json = os.path.join(snapshot_dir, "cameras.json")
    if not os.path.exists(cameras_json):
        return None

    with open(cameras_json) as f:
        cam_data = json.load(f)
    views = cam_data["views"]
    num_cameras = len(views)

    all_pts = []
    for cam_idx in range(num_cameras):
        depth_path = os.path.join(snapshot_dir, f"depth_{cam_idx}.npy")
        if not os.path.exists(depth_path):
            continue

        depth = np.load(depth_path).astype(np.float32)
        depth = np.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0)
        depth[depth < 0] = 0.0
        depth[depth > 2.0] = 0.0

        intrinsic = np.array(views[cam_idx]["intrinsic"], dtype=np.float64)
        extrinsic = np.array(views[cam_idx]["extrinsic"], dtype=np.float64)
        H, W = depth.shape

        margin_px = 10
        us = np.linspace(margin_px, W - 1 - margin_px, grid_side).astype(int)
        vs = np.linspace(margin_px, H - 1 - margin_px, grid_side).astype(int)
        uu, vv = np.meshgrid(us, vs)
        uu, vv = uu.ravel(), vv.ravel()

        E_inv = np.linalg.inv(extrinsic)
        fx, fy = intrinsic[0, 0], intrinsic[1, 1]
        cx, cy = intrinsic[0, 2], intrinsic[1, 2]

        for u, v in zip(uu, vv):
            d = depth[v, u]
            if d <= 0:
                continue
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
        dists = np.linalg.norm(target_control_qp - pt, axis=1)
        if dists.min() > min_dist:
            keep.append(pt)

    if not keep:
        return None

    pts = np.array(keep, dtype=np.float32)

    if len(pts) > n_points:
        from poil.perception.matcher_3d import spatial_fps_3d
        idx = spatial_fps_3d(pts, n_points)
        pts = pts[idx]

    return pts


# ──────────────────────────────────────────────────────────────────────────────
# Phase 0.5: Visualize demo trajectories in viser
# ──────────────────────────────────────────────────────────────────────────────


# Viser shows the CURRENT scene by default and nothing from the demo.  The demo
# scene is a different room in the same coordinates — with both drawn, the two
# tables and two mugs overlap and it is genuinely hard to tell which mug the
# warped trajectory is heading for.  Set --show-demo-scene when the demo side is
# what you are debugging.
SHOW_DEMO_SCENE = False


def add_current_scene_cloud(viser_server, receiver, name="/scene",
                            scale_factor=None, max_depth=2.0, step=4,
                            point_size=0.002):
    """Add the live camera scene to viser with its own RGB colours.

    Returns the number of points added (0 if there is nothing to show), so a
    caller can fall back rather than leaving an empty viewer.
    """
    if viser_server is None or receiver is None:
        return 0
    if scale_factor is None:
        # The receiver scales depth for MVTracker; undoing it here keeps the
        # cloud in metres.  Taken from the receiver rather than a caller so the
        # two cannot disagree.
        scale_factor = float(getattr(receiver.config, "scale_factor", 1.0) or 1.0)
    try:
        recv_data = receiver.get_tracking_data()
    except Exception as e:
        print(f"[Viser] current scene unavailable: {e}")
        return 0
    if recv_data is None:
        return 0
    V = recv_data["rgbs"].shape[0]
    all_pts, all_colors = [], []
    for cam_idx in range(V):
        rgb = recv_data["rgbs"][cam_idx, -1].astype(np.uint8)
        depth = (recv_data["depths"][cam_idx, -1, :, :, 0] / scale_factor).astype(np.float32)
        depth[depth > max_depth] = 0.0
        K = receiver.intrinsics[cam_idx]
        E = receiver.extrinsics[cam_idx]
        if K is None or E is None:
            continue
        vs, us = np.where(depth > 0)
        if len(vs) == 0:
            continue
        z = depth[vs, us].astype(np.float64)
        pts_cam = np.stack([(us - K[0, 2]) * z / K[0, 0],
                            (vs - K[1, 2]) * z / K[1, 1], z], axis=-1)
        E_inv = np.linalg.inv(E)
        all_pts.append(((E_inv[:3, :3] @ pts_cam.T).T + E_inv[:3, 3])[::step].astype(np.float32))
        all_colors.append(rgb[vs, us][::step].astype(np.uint8))
    if not all_pts:
        return 0
    pts = np.concatenate(all_pts)
    viser_server.scene.add_point_cloud(
        name, points=pts, colors=np.concatenate(all_colors), point_size=point_size)
    return len(pts)


def _oareg_siren_weights(st_cfg):
    """CLI overrides for the PART transfer's OAReg run, or None for its defaults.

    Only the keys that were actually set: an explicit None would be forwarded
    as the string "None" by the flag builder, and OAReg's own defaults are the
    right fallback for anything this cell has no measurement for.
    """
    w = {}
    for key, attr in (("n_steps", "oareg_n_steps"),
                      ("llr_neighbors", "oareg_llr_neighbors")):
        v = getattr(st_cfg, attr, None)
        if v is not None:
            w[key] = int(v)
    return w or None


def denoise_part_cloud(pts, tag="", nb_neighbors=20, std_ratio=2.0,
                      cluster_eps=0.02, min_cluster_frac=0.2,
                      table_cut_z=None, outlier_removal=True,
                      cluster_filter=True, verbose=True):
    """Drop the depth noise a masked part cloud carries into registration.

    A mask over a thin part (a mug handle) is mostly boundary, and boundary
    depth on this sensor smears between the object and whatever is behind it —
    in practice a tail of points running down to the table and the floor.  A
    registration fitted to that tail is fitted to the table, so the cloud is
    cleaned before anyone registers it, not after something looks wrong:

    * statistical outlier removal takes out the sparse smear;
    * DBSCAN then keeps only clusters holding a real share of the points, which
      removes a compact blob of floor that survived step one because it is
      locally dense.

    Both steps are conservative — a part cloud that is already clean loses
    almost nothing, and the counts are printed so a cloud that loses a lot says
    so instead of quietly changing shape.

    Both are switchable, and both were sized against a smear this sensor no
    longer produces: measured 2026-08-25, the statistical pass drops 5% of the
    handle cloud and the cluster pass another 2%, while the cloud's real
    problem — 55-72% of the mask has no depth at all — is upstream of either.
    Removing points that the registration could have used, to fix an artifact
    that is gone, is a cost with no remaining benefit.
    """
    if pts is None or len(pts) < 50:
        return pts
    n0 = len(pts)

    # Table cut, in world z.  On this sensor a thin part is measured too far
    # back — the handle's own points, not just its edges, land at or under the
    # tabletop.  No amount of outlier statistics fixes that (the strays are
    # dense and locally consistent), but below the table there is no mug.
    # Off unless a height is given: it is only safe while the part of interest
    # is genuinely above the surface (a mug lying on its side is not).
    if table_cut_z is not None:
        keep = np.asarray(pts)[:, 2] > float(table_cut_z)
        if keep.sum() >= 50:
            if verbose and keep.sum() < len(pts):
                print(f"  [table cut {tag}] {len(pts)} -> {int(keep.sum())} pts "
                      f"(dropped below z={float(table_cut_z):.3f} m)")
            pts = np.asarray(pts)[keep]
        elif verbose:
            print(f"  [table cut {tag}] SKIPPED — would leave only "
                  f"{int(keep.sum())} points; is table_cut_z right?")

    try:
        import open3d as o3d
    except ImportError:
        return pts

    if not outlier_removal and not cluster_filter:
        return np.asarray(pts)

    pc = o3d.geometry.PointCloud()
    pc.points = o3d.utility.Vector3dVector(np.asarray(pts, dtype=np.float64))
    if outlier_removal:
        pc, _ = pc.remove_statistical_outlier(nb_neighbors=nb_neighbors,
                                              std_ratio=std_ratio)
    n1 = len(pc.points)

    labels = (np.asarray(pc.cluster_dbscan(eps=cluster_eps, min_points=10,
                                           print_progress=False))
              if cluster_filter else np.empty(0, dtype=int))
    if labels.size and labels.max() >= 0:
        keep = np.zeros(len(labels), dtype=bool)
        for lab in range(labels.max() + 1):
            m = labels == lab
            if m.sum() >= max(10, int(min_cluster_frac * len(labels))):
                keep |= m
        if keep.any():
            pc = pc.select_by_index(np.where(keep)[0])
    out = np.asarray(pc.points)
    if verbose and len(out) < n0:
        print(f"  [denoise {tag}] {n0} -> {n1} (outliers) -> {len(out)} pts "
              f"({100 * (1 - len(out) / n0):.1f}% removed)")
    return out if len(out) >= 50 else pts


def visualize_target_trajectories(cleaned_traj_path, demo_query_points,
                                  viser_server, part_warp_fn=None,
                                  goal_warp_fn=None, affine_matrix=None,
                                  goal_warp_rigid=True, prefix="/target_traj"):
    """Draw where the plan wants the TARGET object to go, in the live scene.

    The demo trajectory is in the demo's frame and the goal warp only moves its
    endpoint region; what a person actually wants to see is the path the mug in
    front of them is supposed to take.  That is the demo path pushed through the
    same two maps the controller will use — part transfer (demo keypoints ->
    target keypoints) then the goal warp — so if it comes out through the table
    or a metre off the rack, the plan is wrong before any grasp is scored.

    Drawn early, because the stages that consume it (grasp scoring, IK) can fail
    for their own reasons and hide it.
    """
    if viser_server is None or not os.path.exists(cleaned_traj_path):
        return 0
    import cv2 as _cv2

    target_qp, fitted, goal_warp_left, _ = fit_target_trajectory(
        demo_query_points, cleaned_traj_path, affine_matrix=affine_matrix,
        transfer_warp_fn=part_warp_fn, goal_warp_fn=goal_warp_fn,
        goal_warp_rigid=goal_warp_rigid)
    n_drawn = 0
    ends = []
    for i in range(fitted.shape[1]):
        pos = np.asarray(fitted[:, i, :], dtype=np.float64)
        if goal_warp_left is not None:
            pos = np.asarray(goal_warp_left(pos), dtype=np.float64)
        if len(pos) < 2:
            continue
        hue = int(180 * i / max(fitted.shape[1], 1))
        col = _cv2.cvtColor(np.array([[[hue, 200, 255]]], dtype=np.uint8),
                            _cv2.COLOR_HSV2RGB)[0, 0]
        seg = np.stack([pos[:-1], pos[1:]], axis=1).astype(np.float32)
        viser_server.scene.add_line_segments(
            f"{prefix}/kp_{i}", points=seg,
            colors=np.tile(col.astype(np.uint8), (len(seg), 2, 1)), line_width=3.0)
        viser_server.scene.add_point_cloud(
            f"{prefix}/start_{i}", points=pos[:1].astype(np.float32),
            colors=np.array([[255, 80, 80]], dtype=np.uint8), point_size=0.008)
        viser_server.scene.add_point_cloud(
            f"{prefix}/end_{i}", points=pos[-1:].astype(np.float32),
            colors=np.array([[80, 255, 80]], dtype=np.uint8), point_size=0.010)
        ends.append(pos[-1])
        n_drawn += 1
    if ends:
        c = np.mean(ends, axis=0)
        viser_server.scene.add_point_cloud(
            f"{prefix}/target_keypoints", points=target_qp.astype(np.float32),
            colors=np.tile(np.array([255, 255, 0], np.uint8),
                           (len(target_qp), 1)), point_size=0.008)
        print(f"[TargetTraj] {n_drawn} trajectories under {prefix} "
              f"(red=start, green=end, yellow=target keypoints); "
              f"start centroid {np.round(np.mean([e for e in ends], axis=0) * 0 + fitted[0].mean(0), 4)}"
              f" -> end centroid {np.round(c, 4)}")
    return n_drawn


def _render_cloud_overlays(out_dir, demo_snapshot_dir, cur_snapshot_dir,
                           src_pts, tgt_pts, anchors=None, max_px=4):
    """Project the goal clouds back into their own camera images and save PNGs.

    Left column is the demo side, right column the deploy side, one row per
    camera.  What the clouds ARE is then obvious: a mask that took the rack
    lights up the rack, and one that took half the room lights up half the
    room.
    """
    import json
    import os

    import cv2
    import numpy as np

    def _load(dirpath):
        if not dirpath or not os.path.isdir(dirpath):
            return None
        cj = os.path.join(dirpath, "cameras.json")
        if not os.path.exists(cj):
            return None
        with open(cj) as f:
            views = json.load(f)["views"]
        out = []
        for i, v in enumerate(views):
            img = cv2.imread(os.path.join(dirpath, f"rgb_{i}.png"))
            if img is None:
                continue
            out.append((img, np.asarray(v["intrinsic"], float),
                        np.asarray(v["extrinsic"], float)))
        return out

    def _paint(img, pts, color, anchor_pts=None):
        vis = img.copy()
        if pts is None or len(pts) == 0:
            return vis
        img_out, K, E = vis, None, None
        return vis

    sides = [("demo", _load(demo_snapshot_dir), src_pts, (60, 60, 230),
              None if anchors is None else anchors[:, 0]),
             ("deploy", _load(cur_snapshot_dir), tgt_pts, (230, 120, 40),
              None if anchors is None else anchors[:, 1])]
    panels = []
    for name, views, pts, color, anc in sides:
        if not views or pts is None:
            continue
        col = []
        for vi, (img, K, E) in enumerate(views):
            vis = img.copy()
            P = np.asarray(pts, float)
            cam = P @ E[:3, :3].T + E[:3, 3]
            ok = cam[:, 2] > 1e-6
            uv = (cam[ok, :2] / cam[ok, 2:3]) @ np.diag([K[0, 0], K[1, 1]]) + [K[0, 2], K[1, 2]]
            h, w = vis.shape[:2]
            for u, v in uv.astype(int):
                if 0 <= u < w and 0 <= v < h:
                    cv2.circle(vis, (u, v), 1, color, -1)
            if anc is not None and len(anc):
                ac = np.asarray(anc, float) @ E[:3, :3].T + E[:3, 3]
                for c in ac:
                    if c[2] > 1e-6:
                        u = int(K[0, 0] * c[0] / c[2] + K[0, 2])
                        v = int(K[1, 1] * c[1] / c[2] + K[1, 2])
                        cv2.drawMarker(vis, (u, v), (255, 255, 255),
                                       cv2.MARKER_TILTED_CROSS, 22, 3)
            cv2.putText(vis, f"{name} view {vi}: {len(P)} cloud points",
                        (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            col.append(vis)
        if col:
            wmin = min(c.shape[1] for c in col)
            panels.append(np.vstack([cv2.resize(c, (wmin, int(c.shape[0] * wmin / c.shape[1])))
                                     for c in col]))
    if not panels:
        print("  [GoalDebug] no snapshots to overlay")
        return
    hmax = max(p.shape[0] for p in panels)
    panels = [np.vstack([p, np.zeros((hmax - p.shape[0], p.shape[1], 3), np.uint8)])
              for p in panels]
    out = np.hstack(panels)
    path = os.path.join(out_dir, "clouds_on_images.png")
    cv2.imwrite(path, cv2.resize(out, None, fx=0.6, fy=0.6))
    print(f"  [GoalDebug] wrote {path}  (left = demo, right = deploy)")


class SessionFrameRecorder:
    """Save the camera stream with timestamps, from the grasp onwards.

    The control loop already records itself (`tracked_overlay.mp4`,
    `execution_tracking_log.npz`), but a result video has to start before that:
    the reach, the descent and the gripper close happen while the control loop
    does not yet exist.  This runs from the moment a grasp is commanded.

    Deliberately NO overlay at record time.  Drawing costs frames while the
    robot is moving, and it bakes in one choice of what to show; timestamps
    cost nothing and let any overlay be rebuilt afterwards from
    `execution_tracking_log.npz` (which carries the same clock) and the static
    context saved beside these frames.
    """

    def __init__(self, receiver, out_dir, fps=10.0, jpeg_quality=85,
                 samplers=None):
        # samplers: {name: callable() -> json-able}.  Sampled on the SAME clock
        # as the frame and written on the same line, so one row of index.jsonl
        # is the complete state at one instant — no cross-log time joining to
        # get the arm's pose for a given image.
        self.samplers = dict(samplers or {})
        self.receiver = receiver
        self.out_dir = out_dir
        self.frames_dir = os.path.join(out_dir, "frames")
        self.period = 1.0 / max(float(fps), 1e-6)
        self.jpeg_quality = int(jpeg_quality)
        self._thread = None
        self._running = False
        self.n_frames = 0

    def save_context(self, **arrays):
        """Whatever an offline overlay needs and the frames do not carry."""
        os.makedirs(self.out_dir, exist_ok=True)
        ctx = {}
        for i, (K, E) in enumerate(zip(self.receiver.intrinsics,
                                       self.receiver.extrinsics)):
            if K is not None:
                ctx[f"intrinsic_{i}"] = np.asarray(K)
            if E is not None:
                ctx[f"extrinsic_{i}"] = np.asarray(E)
        for k, v in arrays.items():
            if v is not None:
                ctx[k] = np.asarray(v)
        np.savez_compressed(os.path.join(self.out_dir, "context.npz"), **ctx)

    def start(self):
        if self._running:
            return
        os.makedirs(self.frames_dir, exist_ok=True)
        self._running = True
        self._index = open(os.path.join(self.out_dir, "index.jsonl"), "w")
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        print(f"[Session] recording frames -> {self.frames_dir}")

    def stop(self):
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=3.0)
        try:
            self._index.close()
        except Exception:
            pass
        print(f"[Session] {self.n_frames} frames + index.jsonl -> {self.out_dir}")

    def _loop(self):
        import cv2

        scale = float(getattr(self.receiver.config, "scale_factor", 1.0) or 1.0)
        t_next = time.time()
        while self._running:
            now = time.time()
            if now < t_next:
                time.sleep(min(0.005, t_next - now))
                continue
            t_next = max(now, t_next + self.period)
            try:
                with self.receiver._lock:
                    rgbs = [(s[-1].copy() if s else None)
                            for s in self.receiver._staged_rgb]
                if any(r is None for r in rgbs):
                    continue
                entry = {"i": self.n_frames, "t": now, "files": []}
                for name, fn_get in self.samplers.items():
                    try:
                        v = fn_get()
                        if v is None:
                            continue
                        entry[name] = (np.asarray(v).tolist()
                                       if isinstance(v, (np.ndarray, list, tuple))
                                       else v)
                    except Exception:
                        pass
                for cam, rgb in enumerate(rgbs):
                    fn = f"{self.n_frames:06d}_cam{cam}.jpg"
                    cv2.imwrite(os.path.join(self.frames_dir, fn),
                                cv2.cvtColor(rgb.astype(np.uint8), cv2.COLOR_RGB2BGR),
                                [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality])
                    entry["files"].append(fn)
                self._index.write(json.dumps(entry) + "\n")
                self._index.flush()
                self.n_frames += 1
            except Exception as e:
                print(f"[Session] frame skipped: {e}")
                time.sleep(0.2)


def dump_goal_transfer_debug(work_dir, out_dir, cleaned_traj_path,
                             demo_query_points, goal_warp_fn, part_warp_fn=None,
                             demo_snapshot_dir=None, cur_snapshot_dir=None):
    """Write down what the goal warp actually does to the trajectory, and where.

    "The end lands on the rack but the start does not move properly" is the
    signature of a warp used outside its support: the TPS is fitted on two
    clicked clouds around the GOAL, so near the goal it interpolates and far
    away — which is where the demo starts — it extrapolates, unconstrained.
    A picture of the result cannot separate that from a bad fit, so this writes
    the quantities that can:

      * the fitted clouds (source/target) and the clicked anchors, in world
        coordinates, so the frames can be checked rather than assumed;
      * the rigid pre-alignment, split from the non-rigid part;
      * per trajectory frame: distance to the source cloud (how far outside the
        support that frame is), the displacement the rigid init applies, and
        the EXTRA displacement the non-rigid field adds on top.

    The last column is the diagnostic: if it grows as the distance to the
    support grows, the field is extrapolating, and the fix is to damp it there
    — not to refit it.
    """
    import json
    import os

    import numpy as np
    from scipy.spatial import cKDTree

    os.makedirs(out_dir, exist_ok=True)

    def _ply(name, sub=None):
        for ext in (".ply", ".npy"):
            f = os.path.join(work_dir, sub or name, f"{name}{ext}")
            if os.path.exists(f):
                if ext == ".npy":
                    return np.asarray(np.load(f), dtype=np.float64)
                try:
                    import open3d as o3d
                    return np.asarray(o3d.io.read_point_cloud(f).points, dtype=np.float64)
                except Exception:
                    return None
        return None

    src_raw = _ply("source_raw", sub="source")
    src = _ply("source")
    tgt = _ply("target")
    anchors = None
    anc_path = os.path.join(work_dir, "images", "user_correspondence.npy")
    if os.path.exists(anc_path):
        anchors = np.asarray(np.load(anc_path), dtype=np.float64)
    T_pre = None
    pre_path = os.path.join(work_dir, "pre_alignment.npy")
    if os.path.exists(pre_path):
        T_pre = np.asarray(np.load(pre_path), dtype=np.float64).reshape(4, 4)

    data = np.load(cleaned_traj_path)
    N = len(demo_query_points)
    demo = np.stack([data[f"kp_{i}_positions"] for i in range(N)], axis=1)  # (T,N,3)
    T_frames = len(demo)
    flat = demo.reshape(-1, 3)

    pre = flat if T_pre is None else flat @ T_pre[:3, :3].T + T_pre[:3, 3]
    warped = np.asarray(goal_warp_fn(flat), dtype=np.float64) if goal_warp_fn else pre

    support = src_raw if src_raw is not None else src
    d_support = (cKDTree(support).query(flat)[0] if support is not None
                 else np.full(len(flat), np.nan))
    rigid_disp = np.linalg.norm(pre - flat, axis=1)
    nonrigid_disp = np.linalg.norm(warped - pre, axis=1)

    per_frame = {
        "support_dist_m": d_support.reshape(T_frames, N).mean(1),
        "rigid_disp_m": rigid_disp.reshape(T_frames, N).mean(1),
        "nonrigid_disp_m": nonrigid_disp.reshape(T_frames, N).mean(1),
    }
    np.savez(os.path.join(out_dir, "goal_warp_probe.npz"),
             demo=demo, pre=pre.reshape(demo.shape), warped=warped.reshape(demo.shape),
             **per_frame)

    def _stats(P):
        if P is None or len(P) == 0:
            return None
        return {"n": int(len(P)), "centroid": np.round(P.mean(0), 4).tolist(),
                "extent": np.round(P.max(0) - P.min(0), 4).tolist()}

    summary = {
        "work_dir": str(work_dir),
        "clouds": {"source_raw (demo goal region)": _stats(src_raw),
                   "source (after pre-align)": _stats(src),
                   "target (deploy goal region)": _stats(tgt)},
        "anchors_world": (None if anchors is None else
                          {"source": np.round(anchors[:, 0], 4).tolist(),
                           "target": np.round(anchors[:, 1], 4).tolist()}),
        "pre_alignment": (None if T_pre is None else {
            "translation_m": np.round(T_pre[:3, 3], 4).tolist(),
            "yaw_deg": round(float(np.degrees(np.arctan2(T_pre[1, 0], T_pre[0, 0]))), 2),
            "matrix": np.round(T_pre, 6).tolist()}),
        "trajectory": {
            "frames": int(T_frames), "keypoints": int(N),
            "demo_start_centroid": np.round(demo[0].mean(0), 4).tolist(),
            "demo_end_centroid": np.round(demo[-1].mean(0), 4).tolist(),
            "warped_start_centroid": np.round(warped.reshape(demo.shape)[0].mean(0), 4).tolist(),
            "warped_end_centroid": np.round(warped.reshape(demo.shape)[-1].mean(0), 4).tolist(),
        },
        "support_distance_m": {
            "start_frame": round(float(per_frame["support_dist_m"][0]), 4),
            "end_frame": round(float(per_frame["support_dist_m"][-1]), 4),
            "max": round(float(per_frame["support_dist_m"].max()), 4)},
        "nonrigid_displacement_m": {
            "start_frame": round(float(per_frame["nonrigid_disp_m"][0]), 4),
            "end_frame": round(float(per_frame["nonrigid_disp_m"][-1]), 4),
            "max": round(float(per_frame["nonrigid_disp_m"].max()), 4)},
    }
    with open(os.path.join(out_dir, "goal_transfer_debug.json"), "w") as f:
        json.dump(summary, f, indent=2)

    # The clouds and the trajectories, as files you can open.  The OAReg work
    # dir is shared between runs and gets overwritten; copies land here so a run
    # keeps the data it was actually computed from.
    def _save_ply(path, pts, rgb):
        pts = np.asarray(pts, dtype=np.float64)
        if len(pts) == 0:
            return
        with open(path, "w") as fh:
            fh.write("ply\nformat ascii 1.0\nelement vertex %d\n" % len(pts))
            fh.write("property float x\nproperty float y\nproperty float z\n")
            fh.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
            fh.write("end_header\n")
            for x, y, z in pts:
                fh.write(f"{x:.6f} {y:.6f} {z:.6f} {rgb[0]} {rgb[1]} {rgb[2]}\n")

    W = warped.reshape(demo.shape)
    P = pre.reshape(demo.shape)
    for name, pts, rgb in (
        ("source_raw_demo_goal", src_raw, (230, 80, 80)),
        ("source_prealigned", src, (230, 160, 60)),
        ("target_deploy_goal", tgt, (70, 130, 230)),
        ("traj_demo", demo.reshape(-1, 3), (150, 150, 150)),
        ("traj_pre_aligned", P.reshape(-1, 3), (230, 160, 60)),
        ("traj_warped", W.reshape(-1, 3), (60, 220, 90)),
    ):
        if pts is not None:
            _save_ply(os.path.join(out_dir, f"{name}.ply"), pts, rgb)
    if anchors is not None:
        _save_ply(os.path.join(out_dir, "anchors_source.ply"), anchors[:, 0], (255, 0, 0))
        _save_ply(os.path.join(out_dir, "anchors_target.ply"), anchors[:, 1], (0, 0, 255))
    if T_pre is not None:
        np.save(os.path.join(out_dir, "pre_alignment.npy"), T_pre)

    # One figure that shows the asymmetry directly: the warp is trustworthy
    # where the clouds are and guessing everywhere else.
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axs = plt.subplots(1, 3, figsize=(19, 5.5))
        for ax, (i, j, t) in zip(axs[:2], [(0, 1, "top view  x-y"), (0, 2, "side view  x-z")]):
            if tgt is not None:
                ax.scatter(tgt[::5, i], tgt[::5, j], s=1, c="tab:blue", alpha=.3,
                           label=f"target cloud ({len(tgt)})")
            if src_raw is not None:
                ax.scatter(src_raw[::5, i], src_raw[::5, j], s=1, c="tab:red", alpha=.4,
                           label=f"source cloud, demo frame ({len(src_raw)})")
            ax.plot(demo[:, :, i].mean(1), demo[:, :, j].mean(1), c="0.5", lw=2,
                    label="demo trajectory")
            ax.plot(P[:, :, i].mean(1), P[:, :, j].mean(1), c="tab:orange", lw=2,
                    label="after rigid init")
            ax.plot(W[:, :, i].mean(1), W[:, :, j].mean(1), c="tab:green", lw=2.5,
                    label="after full warp")
            ax.scatter(W[0, :, i].mean(), W[0, :, j].mean(), s=70, c="red", zorder=5,
                       label="warped START")
            ax.scatter(W[-1, :, i].mean(), W[-1, :, j].mean(), s=70, c="green", zorder=5,
                       label="warped END")
            if anchors is not None:
                ax.scatter(anchors[:, 1, i], anchors[:, 1, j], marker="x", s=90,
                           c="k", zorder=6, label="clicked target anchors")
            ax.set_title(t); ax.set_aspect("equal"); ax.grid(alpha=.3)
            ax.set_xlabel("xyz"[i] + " [m]"); ax.set_ylabel("xyz"[j] + " [m]")
        axs[0].legend(fontsize=7, loc="best")
        ax = axs[2]
        f = np.arange(T_frames)
        ax.plot(f, per_frame["support_dist_m"] * 100, label="distance to source cloud [cm]")
        ax.plot(f, per_frame["nonrigid_disp_m"] * 100, label="non-rigid displacement [cm]")
        ax.set_xlabel("frame"); ax.grid(alpha=.3); ax.legend(fontsize=8)
        ax.set_title("the warp extrapolates where the clouds are not")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "goal_transfer_debug.png"), dpi=110)
        plt.close(fig)
    except Exception as e:
        print(f"  [GoalDebug] figure skipped: {e}")

    # Demo beside deploy, as pictures.  A .ply needs a viewer and a viewer is
    # exactly what you do not have when you are asking "did it segment the
    # rack or the room"; projecting each cloud back into the images it came
    # from answers that without leaving the run directory.
    try:
        _render_cloud_overlays(out_dir, demo_snapshot_dir, cur_snapshot_dir,
                               src_raw, tgt, anchors)
    except Exception as e:
        print(f"  [GoalDebug] overlays skipped: {e}")

    print(f"  [GoalDebug] support distance: start "
          f"{summary['support_distance_m']['start_frame'] * 100:.1f} cm -> end "
          f"{summary['support_distance_m']['end_frame'] * 100:.1f} cm")
    print(f"  [GoalDebug] non-rigid displacement: start "
          f"{summary['nonrigid_displacement_m']['start_frame'] * 1000:.0f} mm -> end "
          f"{summary['nonrigid_displacement_m']['end_frame'] * 1000:.0f} mm "
          f"(max {summary['nonrigid_displacement_m']['max'] * 1000:.0f} mm)")
    print(f"  [GoalDebug] wrote {out_dir}/goal_transfer_debug.json + goal_warp_probe.npz")
    return summary


def summarize_oareg_candidate(work_dir, warp_fn, label=""):
    """Print the numbers that say whether an OAReg warp is sane.

    Rendered snapshots show what the warp did; they do not say how far it moved
    things, and a deformation field wrecked by depth bleeding looks plausible in
    a picture while displacing points by more than the part's own size.  So:
    cloud sizes and extents (a part cloud inflated by flying pixels shows up as
    an extent much larger than the object), the rigid pre-alignment's scale and
    rotation, the displacement distribution, and chamfer before vs after.  A
    warp that does not reduce chamfer is not registering anything.
    """
    import os

    def _load(name, subdir=None):
        for ext in (".ply", ".npy"):
            f = os.path.join(work_dir, subdir or name, f"{name}{ext}")
            if not os.path.exists(f):
                continue
            if ext == ".npy":
                return np.asarray(np.load(f), dtype=np.float64)
            try:
                import open3d as o3d
                return np.asarray(o3d.io.read_point_cloud(f).points, dtype=np.float64)
            except Exception:
                return None
        return None

    def _stats(tag, P):
        if P is None or len(P) == 0:
            print(f"    {tag}: MISSING")
            return
        ext = P.max(0) - P.min(0)
        print(f"    {tag}: {len(P):5d} pts  centroid {np.round(P.mean(0), 4)}  "
              f"extent {np.round(ext, 4)} m  rms_radius "
              f"{np.sqrt(((P - P.mean(0)) ** 2).sum(1).mean()):.4f} m")

    # warp_points composes the pre-alignment itself, so it must be fed the RAW
    # source.  Feeding it source.ply (already pre-aligned) applies that
    # transform twice and reports a warp that "moves everything a metre" —
    # which is a bug in the report, not in the field.
    src_raw = _load("source_raw", subdir="source")
    src, tgt = _load("source"), _load("target")
    src_in = src_raw if src_raw is not None else src
    print(f"  [PartTransfer] summary {label or os.path.basename(work_dir)}")
    _stats("source (demo part) ", src)
    _stats("target (scene part)", tgt)
    if src_raw is not None:
        _stats("source (raw, pre-align input)", src_raw)

    pre_path = os.path.join(work_dir, "pre_alignment.npy")
    if os.path.exists(pre_path):
        T = np.asarray(np.load(pre_path), dtype=np.float64).reshape(4, 4)
        R = T[:3, :3]
        scale = float(np.cbrt(max(abs(np.linalg.det(R)), 1e-12)))
        ang = np.degrees(np.arccos(np.clip((np.trace(R / max(scale, 1e-12)) - 1) / 2, -1, 1)))
        print(f"    pre-align (rigid init): scale {scale:.3f}  rotation "
              f"{ang:.1f} deg  translation {np.round(T[:3, 3], 4)} m")

    if src_in is None or tgt is None or warp_fn is None:
        return
    try:
        warped = np.asarray(warp_fn(src_in), dtype=np.float64)
    except Exception as e:
        print(f"    warp could not be applied to the source cloud: {e}")
        return
    # Split the warp into what the rigid init did and what the non-rigid field
    # added.  Total displacement is dominated by the pre-alignment (the demo
    # lives in another frame entirely), so judging the field by it says nothing;
    # the residual is the part that can actually go wrong.
    T_pre = None
    if os.path.exists(pre_path):
        T_pre = np.asarray(np.load(pre_path), dtype=np.float64).reshape(4, 4)
    pre_applied = (src_in if T_pre is None
                   else src_in @ T_pre[:3, :3].T + T_pre[:3, 3])
    resid = np.linalg.norm(warped - pre_applied, axis=1)
    diag = float(np.linalg.norm(pre_applied.max(0) - pre_applied.min(0)))
    print(f"    non-rigid residual: median {np.median(resid) * 1000:.1f} mm  p95 "
          f"{np.percentile(resid, 95) * 1000:.1f} mm  max {resid.max() * 1000:.1f} mm"
          f"   (aligned source diagonal {diag * 1000:.0f} mm)")
    over = float((resid > diag).mean())
    if over > 0.01:
        print(f"    WARNING: {over * 100:.1f}% of points are deformed further "
              f"than the part's own size — that is not a shape correction")
    try:
        from scipy.spatial import cKDTree

        tree = cKDTree(tgt)
        d_pre = tree.query(pre_applied)[0]
        d_after = tree.query(warped)[0]
        print(f"    chamfer to target (median NN): after rigid init "
              f"{np.median(d_pre) * 1000:.1f} mm -> after warp "
              f"{np.median(d_after) * 1000:.1f} mm")
        if np.median(d_after) > np.median(d_pre) * 1.05:
            print("    WARNING: the non-rigid field made the fit WORSE than the "
                  "rigid init alone — suspect the part masks or bad depth")
    except Exception:
        pass


def visualize_demo_trajectories(cleaned_traj_path, query_points, viser_server,
                                demo_data_dir=None):
    """Show demo trajectories + keypoints + initial frame pointcloud in viser.

    Draws each keypoint trajectory as a colored line, marks the starting
    keypoint positions as red spheres, and shows the RGBD pointcloud from
    the first frame of the demo recording as scene context.
    """
    if viser_server is None:
        return

    import cv2 as _cv2

    data = np.load(cleaned_traj_path)
    N = len(query_points)

    # ── Initial frame RGBD pointcloud ──
    if demo_data_dir is not None:
        frames_dir = os.path.join(demo_data_dir, "frames")
        frame_dirs = sorted(
            d for d in os.listdir(frames_dir)
            if os.path.isdir(os.path.join(frames_dir, d))
        )
        first_frame = os.path.join(frames_dir, frame_dirs[0])

        cameras_json = os.path.join(demo_data_dir, "cameras.json")
        with open(cameras_json) as f:
            cam_data = json.load(f)

        all_pts = []
        all_colors = []
        for cam_idx, view in enumerate(cam_data["views"]):
            rgb_path = os.path.join(first_frame, f"rgb_{cam_idx}.png")
            depth_path = os.path.join(first_frame, f"depth_{cam_idx}.npy")
            if not os.path.exists(rgb_path) or not os.path.exists(depth_path):
                continue

            rgb = _cv2.cvtColor(_cv2.imread(rgb_path), _cv2.COLOR_BGR2RGB)
            depth = np.load(depth_path).astype(np.float32)
            depth[depth > 2.0] = 0.0

            K = np.array(view["intrinsic"], dtype=np.float64)
            E = np.array(view["extrinsic"], dtype=np.float64)

            valid = depth > 0
            vs, us = np.where(valid)
            if len(vs) == 0:
                continue

            z = depth[vs, us].astype(np.float64)
            fx, fy = K[0, 0], K[1, 1]
            cx, cy = K[0, 2], K[1, 2]
            x_cam = (us.astype(np.float64) - cx) * z / fx
            y_cam = (vs.astype(np.float64) - cy) * z / fy
            pts_cam = np.stack([x_cam, y_cam, z], axis=-1)

            E_inv = np.linalg.inv(E)
            pts_world = (E_inv[:3, :3] @ pts_cam.T).T + E_inv[:3, 3]

            # Downsample for performance (every 4th pixel)
            step = 4
            all_pts.append(pts_world[::step].astype(np.float32))
            all_colors.append(rgb[vs, us][::step].astype(np.uint8))

        if all_pts and SHOW_DEMO_SCENE:
            pts = np.concatenate(all_pts, axis=0)
            colors = np.concatenate(all_colors, axis=0)
            viser_server.scene.add_point_cloud(
                "/demo_traj/scene",
                points=pts, colors=colors,
                point_size=0.002,
            )
            print(f"[Viser] Initial frame pointcloud: {len(pts)} points")

    # ── Trajectory lines ──
    # Color palette (HSV hue spread)
    traj_colors = []
    for i in range(N):
        hue = int(180 * i / max(N, 1))
        bgr = np.array([[[hue, 255, 200]]], dtype=np.uint8)
        rgb = _cv2.cvtColor(bgr, _cv2.COLOR_HSV2RGB)[0, 0]
        traj_colors.append(rgb)

    for i in range(N):
        name = f"kp_{i}"
        key_pos = f"{name}_positions"
        if key_pos not in data:
            continue
        positions = data[key_pos]  # (T, 3)
        if len(positions) < 2:
            continue

        starts = positions[:-1].astype(np.float32)
        ends = positions[1:].astype(np.float32)
        segments = np.stack([starts, ends], axis=1)  # (T-1, 2, 3)
        seg_colors = np.tile(traj_colors[i].astype(np.uint8), (len(segments), 2, 1))

        viser_server.scene.add_line_segments(
            f"/demo_traj/kp_{i}",
            points=segments,
            colors=seg_colors,
            line_width=3.0,
        )

    # Keypoint start positions as red spheres; end positions as green spheres.
    # Comparing the green cluster against the rack geometry in the scene point
    # cloud is the fastest way to spot a demo that converges below the true
    # insertion pose (which would cause the mug to miss the peg).
    end_positions = []
    for i in range(N):
        viser_server.scene.add_point_cloud(
            f"/demo_traj/start_{i}",
            points=query_points[i:i+1].astype(np.float32),
            colors=np.array([[255, 0, 0]], dtype=np.uint8),
            point_size=0.01,
        )

        key_pos = f"kp_{i}_positions"
        if key_pos not in data:
            continue
        positions = data[key_pos]
        if len(positions) == 0:
            continue
        end = positions[-1].astype(np.float32)
        end_positions.append(end)
        viser_server.scene.add_point_cloud(
            f"/demo_traj/end_{i}",
            points=end[None, :],
            colors=np.array([[50, 255, 50]], dtype=np.uint8),
            point_size=0.012,
        )

    # Vertical ruler at the demo-end centroid: makes it obvious whether the
    # demo terminates above/at/below the rack peg when compared to the scene
    # point cloud.
    if end_positions:
        end_centroid = np.mean(np.stack(end_positions, axis=0), axis=0)
        ruler = np.stack([
            np.array([end_centroid[0], end_centroid[1], end_centroid[2] - 0.05],
                     dtype=np.float32),
            np.array([end_centroid[0], end_centroid[1], end_centroid[2] + 0.05],
                     dtype=np.float32),
        ], axis=0)[None, :, :]  # (1, 2, 3)
        viser_server.scene.add_line_segments(
            "/demo_traj/end_ruler",
            points=ruler,
            colors=np.array([[[50, 255, 50], [50, 255, 50]]], dtype=np.uint8),
            line_width=2.0,
        )
        print(f"[Viser] Demo end centroid = {end_centroid.round(4)}  "
              f"(±5 cm green ruler along Z)")

    print(f"[Viser] Showing {N} demo trajectories "
          f"(red = start, green = end).")


def visualize_expected_trajectory(
    bcsdm, n_control, target_query_points, viser_server, output_dir=None,
    dt=0.02, max_steps=5000,
):
    """Simulate BCSDM forward from target keypoints and visualize predicted trajectory.

    Starts from the actual target keypoint positions (from semantic transfer),
    repeatedly calls bcsdm.step() to get rigid body velocity, integrates
    keypoint positions forward, and draws the resulting trajectories.

    This verifies that the BCSDM + demo trajectories + affine/goal_se3
    produce a trajectory that converges to the goal.
    """
    import cv2 as _cv2

    N = n_control
    names = bcsdm.keypoint_names[:N]

    print(f"[Expected] Simulating BCSDM forward (dt={dt}, max_steps={max_steps})...")
    all_positions, converged = rollout_bcsdm(
        bcsdm, N, target_query_points, dt=dt, max_steps=max_steps,
    )  # (T, N, 3)
    T = len(all_positions)
    if converged:
        print(f"[Expected] Converged at step {T - 1} (t={(T - 1) * dt:.2f}s)")
    else:
        print(f"[Expected] Reached max steps ({max_steps}, t={max_steps * dt:.1f}s)")

    # Save
    if output_dir is not None:
        save_path = os.path.join(output_dir, "expected_trajectories.npz")
        save_dict = {}
        for i, name in enumerate(names):
            save_dict[f"{name}_positions"] = all_positions[:, i, :]
        np.savez(save_path, **save_dict)
        print(f"[Expected] Saved → {save_path}")

    # Visualize in viser
    if viser_server is None:
        return

    # Color palette
    colors = []
    for i in range(N):
        hue = int(180 * i / max(N, 1))
        bgr = np.array([[[hue, 255, 255]]], dtype=np.uint8)
        colors.append(_cv2.cvtColor(bgr, _cv2.COLOR_HSV2RGB)[0, 0])

    for i in range(N):
        positions = all_positions[:, i, :]  # (T, 3)
        if len(positions) < 2:
            continue
        starts = positions[:-1].astype(np.float32)
        ends = positions[1:].astype(np.float32)
        segments = np.stack([starts, ends], axis=1)
        seg_c = np.tile(colors[i].astype(np.uint8), (len(segments), 2, 1))
        viser_server.scene.add_line_segments(
            f"/expected_traj/kp_{i}", points=segments, colors=seg_c, line_width=3.0,
        )

        # Start (green) and end (red) markers
        viser_server.scene.add_point_cloud(
            f"/expected_traj/start_{i}",
            points=positions[:1].astype(np.float32),
            colors=np.array([[50, 255, 50]], dtype=np.uint8),
            point_size=0.01,
        )
        viser_server.scene.add_point_cloud(
            f"/expected_traj/end_{i}",
            points=positions[-1:].astype(np.float32),
            colors=np.array([[255, 50, 50]], dtype=np.uint8),
            point_size=0.01,
        )

    print(f"[Expected] Showing {N} predicted trajectories ({T} steps, "
          f"t={T*dt:.2f}s) in viser.")


def visualize_goal_warp(
    cleaned_traj_path, query_points, warp_fn, viser_server,
    oareg_work_dir=None, prefix="/goal_warp", receiver=None, scale_factor=None,
):
    """Overlay the demo trajectory vs the goal-warped trajectory in viser.

    Shows the effect of the OAReg (or any) goal warp directly: each demo
    control-keypoint trajectory is drawn dim/gray and its warped image bright
    green, so the deformation from demo goal -> deploy goal is visible. If
    oareg_work_dir is given, the OAReg source.ply (reddish) and target.ply
    (bluish) clouds are added as scene context.

    Args:
        cleaned_traj_path: path to cleaned_trajectories.npz (kp_i_positions).
        query_points: (N, 3) demo control keypoints (used for count N).
        warp_fn: callable (M,3)->(M,3) applied per keypoint trajectory.
        viser_server: viser ViserServer (no-op if None).
        oareg_work_dir: optional dir with source/source.ply + target/target.ply.
        prefix: viser scene-node prefix.
    """
    if viser_server is None:
        return

    data = np.load(cleaned_traj_path)
    N = len(query_points)

    # ── the CURRENT scene, in its own colours ──
    # This is the scene the warped trajectory has to make sense in, so it is the
    # one drawn.  Flat-tinted clouds were readable when the demo scene was drawn
    # beside it for comparison; with only one scene, real RGB tells you what you
    # are looking at.
    n_scene = add_current_scene_cloud(
        viser_server, receiver, name=f"{prefix}/scene",
        scale_factor=scale_factor)
    if n_scene:
        print(f"[GoalWarp Viz] current scene: {n_scene} points (RGB)")

    # ── OAReg source/target clouds for context ──
    if oareg_work_dir is not None and SHOW_DEMO_SCENE:
        try:
            import open3d as o3d

            for name, color in (("source", (220, 70, 70)), ("target", (70, 110, 220))):
                ply = os.path.join(oareg_work_dir, name, f"{name}.ply")
                if not os.path.exists(ply):
                    continue
                pc = o3d.io.read_point_cloud(ply)
                pts = np.asarray(pc.points, dtype=np.float32)
                if len(pts) == 0:
                    continue
                cols = np.tile(np.array(color, dtype=np.uint8), (len(pts), 1))
                viser_server.scene.add_point_cloud(
                    f"{prefix}/{name}_cloud", points=pts, colors=cols, point_size=0.003,
                )
        except Exception as e:
            print(f"[GoalWarp Viz] cloud overlay skipped: {e}")

    # ── Demo (gray) vs warped (green) trajectories ──
    n_drawn = 0
    for i in range(N):
        key_pos = f"kp_{i}_positions"
        if key_pos not in data:
            continue
        demo_pos = data[key_pos].astype(np.float64)  # (T, 3)
        if len(demo_pos) < 2:
            continue
        warped_pos = np.asarray(warp_fn(demo_pos), dtype=np.float64)

        pairs = [("warped", warped_pos, np.array([60, 230, 90], dtype=np.uint8))]
        if SHOW_DEMO_SCENE:
            pairs.insert(0, ("demo", demo_pos,
                             np.array([150, 150, 150], dtype=np.uint8)))
        for tag, pos, col in pairs:
            seg = np.stack([pos[:-1], pos[1:]], axis=1).astype(np.float32)
            seg_c = np.tile(col, (len(seg), 2, 1))
            viser_server.scene.add_line_segments(
                f"{prefix}/{tag}_kp_{i}", points=seg, colors=seg_c, line_width=3.0,
            )
        # endpoint markers on the warped trajectory
        viser_server.scene.add_point_cloud(
            f"{prefix}/warped_end_{i}", points=warped_pos[-1:].astype(np.float32),
            colors=np.array([[255, 50, 50]], dtype=np.uint8), point_size=0.012,
        )
        n_drawn += 1

    print(f"[GoalWarp Viz] {n_drawn} warped trajectories (green) under {prefix}"
          + (" with the demo overlay (gray)" if SHOW_DEMO_SCENE else
             " — demo side hidden, pass --show-demo-scene for it") + ".")


def visualize_goal_matching_result(
    cleaned_traj_path, query_points, goal_se3,
    demo_data_dir, receiver, viser_server,
    gm_result=None,
):
    """Show side-by-side: demo scene + trajectories vs current scene + transformed trajectories.

    Left group (/gm_demo/): demo RGBD pointcloud + original trajectories + demo obj pcd
    Right group (/gm_cur/): current RGBD pointcloud + SE(3)-transformed trajectories
                             + cur obj pcd + transformed demo obj pcd (alignment check)

    Waits for user confirmation via viser button or terminal Enter.
    Returns True if accepted, False if rejected.
    """
    import cv2 as _cv2

    if viser_server is None:
        print("[Goal Matching] No viser — accept by default.")
        return True

    data = np.load(cleaned_traj_path)
    N = len(query_points)
    R_goal = goal_se3[:3, :3]
    t_goal = goal_se3[:3, 3]

    # ── Color palette for trajectories ──
    traj_colors = []
    for i in range(N):
        hue = int(180 * i / max(N, 1))
        bgr = np.array([[[hue, 255, 200]]], dtype=np.uint8)
        rgb = _cv2.cvtColor(bgr, _cv2.COLOR_HSV2RGB)[0, 0]
        traj_colors.append(rgb)

    # ── Demo: RGBD pointcloud + original trajectories ──
    cameras_json = os.path.join(demo_data_dir, "cameras.json")
    with open(cameras_json) as f:
        cam_data = json.load(f)

    frames_dir = os.path.join(demo_data_dir, "frames")
    frame_dirs = sorted(
        d for d in os.listdir(frames_dir)
        if os.path.isdir(os.path.join(frames_dir, d))
    )
    first_frame = os.path.join(frames_dir, frame_dirs[0])

    all_pts, all_colors = [], []
    for cam_idx, view in enumerate(cam_data["views"]):
        rgb_path = os.path.join(first_frame, f"rgb_{cam_idx}.png")
        depth_path = os.path.join(first_frame, f"depth_{cam_idx}.npy")
        if not os.path.exists(rgb_path) or not os.path.exists(depth_path):
            continue
        rgb = _cv2.cvtColor(_cv2.imread(rgb_path), _cv2.COLOR_BGR2RGB)
        depth = np.load(depth_path).astype(np.float32)
        depth[depth > 2.0] = 0.0
        K = np.array(view["intrinsic"], dtype=np.float64)
        E = np.array(view["extrinsic"], dtype=np.float64)
        valid = depth > 0
        vs, us = np.where(valid)
        if len(vs) == 0:
            continue
        z = depth[vs, us].astype(np.float64)
        x_cam = (us.astype(np.float64) - K[0, 2]) * z / K[0, 0]
        y_cam = (vs.astype(np.float64) - K[1, 2]) * z / K[1, 1]
        pts_cam = np.stack([x_cam, y_cam, z], axis=-1)
        E_inv = np.linalg.inv(E)
        pts_w = (E_inv[:3, :3] @ pts_cam.T).T + E_inv[:3, 3]
        step = 4
        all_pts.append(pts_w[::step].astype(np.float32))
        all_colors.append(rgb[vs, us][::step].astype(np.uint8))

    if all_pts:
        viser_server.scene.add_point_cloud(
            "/gm_demo/scene",
            points=np.concatenate(all_pts),
            colors=np.concatenate(all_colors),
            point_size=0.002,
        )

    # Demo trajectories (original)
    for i in range(N):
        key_pos = f"kp_{i}_positions"
        if key_pos not in data:
            continue
        positions = data[key_pos]
        if len(positions) < 2:
            continue
        starts = positions[:-1].astype(np.float32)
        ends = positions[1:].astype(np.float32)
        segments = np.stack([starts, ends], axis=1)
        seg_c = np.tile(traj_colors[i].astype(np.uint8), (len(segments), 2, 1))
        viser_server.scene.add_line_segments(
            f"/gm_demo/traj_{i}", points=segments, colors=seg_c, line_width=3.0,
        )

    # Demo obj pointcloud
    if gm_result is not None and len(gm_result.get("demo_obj_pcd", [])) > 0:
        viser_server.scene.add_point_cloud(
            "/gm_demo/obj",
            points=gm_result["demo_obj_pcd"].astype(np.float32),
            colors=gm_result["demo_obj_colors"].astype(np.uint8),
            point_size=0.004,
        )
        if len(gm_result.get("demo_seg_pcd", [])) > 0:
            seg_green = np.tile(
                np.array([57, 255, 20], dtype=np.uint8),
                (len(gm_result["demo_seg_pcd"]), 1),
            )
            viser_server.scene.add_point_cloud(
                "/gm_demo/seg",
                points=gm_result["demo_seg_pcd"].astype(np.float32),
                colors=seg_green,
                point_size=0.005,
            )

    # ── Current: RGBD pointcloud + transformed trajectories ──
    recv_data = receiver.get_tracking_data()
    scale_factor = receiver.config.scale_factor
    V = recv_data["rgbs"].shape[0]

    all_pts, all_colors = [], []
    for cam_idx in range(V):
        cur_rgb = recv_data["rgbs"][cam_idx, -1].astype(np.uint8)
        cur_depth = (recv_data["depths"][cam_idx, -1, :, :, 0] / scale_factor).astype(np.float32)
        cur_depth[cur_depth > 2.0] = 0.0
        K = receiver.intrinsics[cam_idx]
        E = receiver.extrinsics[cam_idx]
        valid = cur_depth > 0
        vs, us = np.where(valid)
        if len(vs) == 0:
            continue
        z = cur_depth[vs, us].astype(np.float64)
        x_cam = (us.astype(np.float64) - K[0, 2]) * z / K[0, 0]
        y_cam = (vs.astype(np.float64) - K[1, 2]) * z / K[1, 1]
        pts_cam = np.stack([x_cam, y_cam, z], axis=-1)
        E_inv = np.linalg.inv(E)
        pts_w = (E_inv[:3, :3] @ pts_cam.T).T + E_inv[:3, 3]
        step = 4
        all_pts.append(pts_w[::step].astype(np.float32))
        all_colors.append(cur_rgb[vs, us][::step].astype(np.uint8))

    if all_pts:
        viser_server.scene.add_point_cloud(
            "/gm_cur/scene",
            points=np.concatenate(all_pts),
            colors=np.concatenate(all_colors),
            point_size=0.002,
        )

    # Transformed trajectories
    for i in range(N):
        key_pos = f"kp_{i}_positions"
        if key_pos not in data:
            continue
        positions = data[key_pos]
        if len(positions) < 2:
            continue
        # Apply goal SE(3)
        tf_positions = (R_goal @ positions.T).T + t_goal
        starts = tf_positions[:-1].astype(np.float32)
        ends = tf_positions[1:].astype(np.float32)
        segments = np.stack([starts, ends], axis=1)
        seg_c = np.tile(traj_colors[i].astype(np.uint8), (len(segments), 2, 1))
        viser_server.scene.add_line_segments(
            f"/gm_cur/traj_{i}", points=segments, colors=seg_c, line_width=3.0,
        )

    # Current obj pointcloud + transformed demo obj (alignment check)
    if gm_result is not None:
        if len(gm_result.get("cur_obj_pcd", [])) > 0:
            viser_server.scene.add_point_cloud(
                "/gm_cur/obj",
                points=gm_result["cur_obj_pcd"].astype(np.float32),
                colors=gm_result["cur_obj_colors"].astype(np.uint8),
                point_size=0.004,
            )
        if len(gm_result.get("cur_seg_pcd", [])) > 0:
            seg_green = np.tile(
                np.array([57, 255, 20], dtype=np.uint8),
                (len(gm_result["cur_seg_pcd"]), 1),
            )
            viser_server.scene.add_point_cloud(
                "/gm_cur/seg",
                points=gm_result["cur_seg_pcd"].astype(np.float32),
                colors=seg_green,
                point_size=0.005,
            )
        # Transformed demo obj → overlay on current scene to check alignment
        if len(gm_result.get("demo_obj_pcd", [])) > 0:
            tf_demo_obj = (R_goal @ gm_result["demo_obj_pcd"].T).T + t_goal
            # Use orange tint to distinguish from current obj
            orange = np.tile(
                np.array([255, 140, 0], dtype=np.uint8),
                (len(tf_demo_obj), 1),
            )
            viser_server.scene.add_point_cloud(
                "/gm_cur/demo_obj_tf",
                points=tf_demo_obj.astype(np.float32),
                colors=orange,
                point_size=0.004,
            )

    # ── Visibility-based view toggle ──
    demo_frame = viser_server.scene.add_frame("/gm_demo", show_axes=False)
    cur_frame = viser_server.scene.add_frame("/gm_cur", show_axes=False)

    with viser_server.gui.add_folder("Goal Matching"):
        btn_demo = viser_server.gui.add_button("Show Demo")
        btn_cur = viser_server.gui.add_button("Show Current + Transformed")
        btn_both = viser_server.gui.add_button("Show Both")

    @btn_demo.on_click
    def _(_):
        demo_frame.visible = True
        cur_frame.visible = False

    @btn_cur.on_click
    def _(_):
        demo_frame.visible = False
        cur_frame.visible = True

    @btn_both.on_click
    def _(_):
        demo_frame.visible = True
        cur_frame.visible = True

    # ── Wait for user confirmation ──
    result = [None]
    done_event = threading.Event()

    accept_btn = viser_server.gui.add_button("Accept Goal Matching")
    reject_btn = viser_server.gui.add_button("Reject Goal Matching")

    @accept_btn.on_click
    def _(_):
        result[0] = True
        done_event.set()

    @reject_btn.on_click
    def _(_):
        result[0] = False
        done_event.set()

    print("[Goal Matching] Visualizing in viser. Accept or Reject.")
    done_event.wait()

    # Cleanup
    accept_btn.remove()
    reject_btn.remove()
    btn_demo.remove()
    btn_cur.remove()
    btn_both.remove()
    for prefix in ["/gm_demo", "/gm_cur"]:
        try:
            viser_server.scene.remove_by_name(prefix)
        except Exception:
            pass

    return result[0]


# ──────────────────────────────────────────────────────────────────────────────
# Phase GM: Interactive goal matching (demo first frame → current live view)
# ──────────────────────────────────────────────────────────────────────────────


def run_goal_matching_phase(demo_data_dir, receiver, demo_cam_view=0, cur_cam_view=0,
                            segment_fn=None, sam2_segmentor=None,
                            lam=0.03, robust_c=0.005, multi_init=True):
    """Run interactive goal matching between demo first frame and current live view.

    Loads the first frame of the demo recording and captures a live frame from
    the receiver, then launches the 4-step interactive goal matching UI
    (demo part → demo obj → current part → current obj).

    Args:
        demo_data_dir: Path to demo RGBD recording (with frames/ and cameras.json).
        receiver: RealWorldReceiver with live camera data.
        demo_cam_view: Camera index for demo image (default 0).
        cur_cam_view: Camera index for current scene image (default 0).
        segment_fn: Optional SAM2 segment function (loaded automatically if None).
        lam: Weight for obj chamfer loss relative to seg chamfer loss.
        robust_c: Robust kernel parameter for chamfer distance.
        multi_init: Whether to use multiple rotation initializations.

    Returns:
        dict with 'se3' (4x4 transform) and pointcloud data, or None if cancelled.
    """
    import cv2 as _cv2

    from goalpoint.goal_matching import interactive_goal_matching

    # ── Load demo RGBD (first frame, demo_cam_view) ──
    frames_dir = os.path.join(demo_data_dir, "frames")
    frame_dirs = sorted(
        d for d in os.listdir(frames_dir)
        if os.path.isdir(os.path.join(frames_dir, d))
    )
    first_frame = os.path.join(frames_dir, frame_dirs[0])

    demo_rgb = _cv2.cvtColor(
        _cv2.imread(os.path.join(first_frame, f"rgb_{demo_cam_view}.png")),
        _cv2.COLOR_BGR2RGB,
    )
    demo_depth = np.load(
        os.path.join(first_frame, f"depth_{demo_cam_view}.npy")
    ).astype(np.float32)

    with open(os.path.join(demo_data_dir, "cameras.json")) as f:
        demo_cams = json.load(f)
    demo_K = np.array(demo_cams["views"][demo_cam_view]["intrinsic"], dtype=np.float64)
    demo_E = np.array(demo_cams["views"][demo_cam_view]["extrinsic"], dtype=np.float64)

    # ── Current RGBD from receiver (latest frame, cur_cam_view) ──
    data = receiver.get_tracking_data()
    scale_factor = receiver.config.scale_factor
    cur_rgb = data["rgbs"][cur_cam_view, -1].astype(np.uint8)
    cur_depth = (data["depths"][cur_cam_view, -1, :, :, 0] / scale_factor).astype(np.float32)
    cur_K = receiver.intrinsics[cur_cam_view].copy()
    cur_E = receiver.extrinsics[cur_cam_view].copy()

    print(f"[Goal Matching] Demo frame: {first_frame}/rgb_{demo_cam_view}.png")
    print(f"[Goal Matching] Current frame: live (camera {cur_cam_view})")

    # Build a point-prompt segment_fn from SAM2Segmentor if provided
    if segment_fn is None and sam2_segmentor is not None:
        _predictor = sam2_segmentor.predictor
        _device = sam2_segmentor.device

        def segment_fn(image_rgb, points_np, prefer_smallest=False):
            with torch.inference_mode(), torch.autocast(_device, dtype=torch.bfloat16):
                _predictor.set_image(image_rgb)
                masks, _, _ = _predictor.predict(
                    points_np[:, :2], points_np[:, 2],
                    multimask_output=prefer_smallest,
                )
            if prefer_smallest:
                areas = [m.sum() for m in masks]
                return masks[np.argmin(areas)]
            return masks[0]

    return interactive_goal_matching(
        demo_rgb, demo_depth, demo_K, demo_E,
        cur_rgb, cur_depth, cur_K, cur_E,
        segment_fn=segment_fn,
        lam=lam, robust_c=robust_c, multi_init=multi_init,
    )


# ──────────────────────────────────────────────────────────────────────────────
# Phase G helper: interactive grasp selection in viser
# ──────────────────────────────────────────────────────────────────────────────


def _load_robot_urdf_viser(viser_server, robot_base_to_world=None,
                           robot_type="piper"):
    """Load robot URDF into viser and return (viser_urdf, joint_names).

    Places the robot at its base-to-world transform so the EE FK
    matches the world-frame grasp poses shown in the scene.
    """
    from pathlib import Path
    from viser.extras import ViserUrdf
    import yourdfpy

    if robot_type == "panda":
        urdf_path = (
            Path(__file__).resolve().parent.parent.parent.parent
            / "model" / "franka_emika_panda" / "panda.urdf"
        )
        urdf_model = yourdfpy.URDF.load(str(urdf_path))
    else:
        desc_dir = (
            Path(__file__).resolve().parent.parent.parent
            / "piper_ros" / "src" / "piper_description"
        )
        urdf_path = desc_dir / "urdf" / "piper_description.urdf"
        meshes_dir = desc_dir / "meshes"

        def _handler(fname: str) -> str:
            if fname.startswith("package://piper_description/meshes/"):
                return str(meshes_dir / fname.split("package://piper_description/meshes/")[-1])
            if fname.startswith("package://piper_description/"):
                return str(meshes_dir.parent / fname.split("package://piper_description/")[-1])
            return fname

        urdf_model = yourdfpy.URDF.load(str(urdf_path), filename_handler=_handler)

    joint_names = list(urdf_model.actuated_joint_names)

    # Place robot at base-to-world transform
    if robot_base_to_world is not None and not np.allclose(robot_base_to_world, np.eye(4)):
        import viser.transforms as vtf
        R = robot_base_to_world[:3, :3]
        t = robot_base_to_world[:3, 3]
        wxyz = vtf.SO3.from_matrix(R).wxyz
        viser_server.scene.add_frame(
            "/robot_base", show_axes=False,
            wxyz=wxyz, position=t,
        )
        viser_urdf = ViserUrdf(viser_server, urdf_model, root_node_name="/robot_base/robot")
    else:
        viser_urdf = ViserUrdf(viser_server, urdf_model, root_node_name="/robot")

    return viser_urdf, joint_names


def _update_robot_cfg(viser_urdf, joint_names, q_arm):
    """Update viser robot visualization with arm joint angles."""
    cfg = np.zeros(len(joint_names))
    q_arm = np.asarray(q_arm, dtype=float)
    for i, q in enumerate(q_arm, start=1):
        name = f"joint{i}"
        if name in joint_names:
            cfg[joint_names.index(name)] = q
    viser_urdf.update_cfg(cfg)


def _select_grasp_interactive(feasible_grasps, grasp_data, viser_server=None,
                              robot_base_to_world=None, robot_type="piper",
                              auto_select=False):
    """Let user browse feasible grasps and select one.

    Shows each grasp's gripper wireframe + robot pose in viser with
    Accept/Next/Skip buttons.  Returns the selected grasp dict, or None.

    auto_select: skip the UI and return the best-scored feasible grasp
    (feasible_grasps[0]); used for unattended/headless runs (auto_start).
    """
    from poil.grasp.grasp_selection import _gripper_lines

    n = len(feasible_grasps)
    if n == 0:
        return None

    if auto_select:
        best = feasible_grasps[0]
        flip_str = " (flipped)" if best["flipped"] else ""
        print(f"  [auto] Selected best feasible grasp "
              f"(score={best['score']:.4f}, width={best['width']:.4f}m){flip_str}")
        return best

    # Terminal fallback
    if viser_server is None:
        for i, fg in enumerate(feasible_grasps):
            flip_str = " (flipped)" if fg["flipped"] else ""
            print(f"\n  Grasp {i+1}/{n} (score={fg['score']:.4f}){flip_str}")
            print(f"    Pos: {fg['pos_world']}")
            print(f"    Width: {fg['width']:.4f}m")
            print(f"    q_grasp (deg): {np.degrees(fg['q_grasp']).round(1)}")
            try:
                choice = input("    [a]ccept / [n]ext / [s]kip all: ").strip().lower()
            except (KeyboardInterrupt, EOFError):
                return None
            if choice == "a":
                return fg
            elif choice == "s":
                return None
        print("  No more candidates.")
        return None

    # Viser interactive selection
    current_idx = [0]
    result = [None]  # None = not decided yet
    done_event = threading.Event()

    # Load robot URDF for visualization
    viser_urdf = None
    joint_names = None
    try:
        viser_urdf, joint_names = _load_robot_urdf_viser(
            viser_server, robot_base_to_world, robot_type=robot_type,
        )
    except Exception as e:
        print(f"  Warning: Could not load robot URDF for visualization: {e}")

    # GUI elements
    info_text = viser_server.gui.add_text(
        "Grasp Info", initial_value="", disabled=True
    )
    accept_btn = viser_server.gui.add_button("Accept Grasp")
    next_btn = viser_server.gui.add_button("Next Grasp")
    skip_btn = viser_server.gui.add_button("Skip All Grasps")

    def _show_grasp(idx):
        fg = feasible_grasps[idx]
        flip_str = " (flipped)" if fg["flipped"] else ""
        info_text.value = (
            f"Grasp {idx+1}/{n}  |  score={fg['score']:.4f}{flip_str}\n"
            f"Pos: [{fg['pos_world'][0]:.3f}, {fg['pos_world'][1]:.3f}, {fg['pos_world'][2]:.3f}]\n"
            f"Width: {fg['width']:.4f}m\n"
            f"q_grasp (deg): {np.degrees(fg['q_grasp']).round(1)}"
        )
        # Draw selected grasp wireframe (highlighted) — use graspnet rotation
        R_grasp = grasp_data["rotations"][fg["index"]]
        lines = _gripper_lines(fg["pos_world"], R_grasp, fg["width"], depth=0.02)
        n_seg = lines.shape[0]
        yellow = np.tile([[255, 255, 0]], (n_seg, 2, 1)).astype(np.uint8)
        viser_server.scene.add_line_segments(
            "/grasp_selection/current",
            points=lines, colors=yellow, line_width=5.0,
        )

        # Update robot visualization with grasp IK solution
        if viser_urdf is not None:
            _update_robot_cfg(viser_urdf, joint_names, fg["q_grasp"])

    def _clear_selection():
        try:
            viser_server.scene.remove_by_name("/grasp_selection")
        except Exception:
            pass

    @accept_btn.on_click
    def _on_accept(_):
        result[0] = feasible_grasps[current_idx[0]]
        done_event.set()

    @next_btn.on_click
    def _on_next(_):
        _clear_selection()
        current_idx[0] = (current_idx[0] + 1) % n
        _show_grasp(current_idx[0])

    @skip_btn.on_click
    def _on_skip(_):
        done_event.set()

    # Show first grasp
    _show_grasp(0)
    print(f"  Showing {n} feasible grasps in viser (with robot). Accept/Next/Skip.")

    done_event.wait()

    # Cleanup GUI + robot
    _clear_selection()
    if viser_urdf is not None:
        try:
            viser_server.scene.remove_by_name("/robot_base")
        except Exception:
            pass
        try:
            viser_server.scene.remove_by_name("/robot")
        except Exception:
            pass
    info_text.remove()
    accept_btn.remove()
    next_btn.remove()
    skip_btn.remove()

    return result[0]


def visualize_task_feasibility_interactive(
    feasible_grasps, grasp_data, task_motion, rest_keypoints,
    T_world_to_base, viser_server=None, robot_base_to_world=None,
    robot_type="piper", tcp_offset=0.12, auto_select=False,
    env_points_world=None, item_label="Grasp", ranked_index=None,
    pen_gate=None,
):
    """Interactive viser inspector for the post-grasp task sweep + selection.

    Replaces the Next-button browsing of :func:`_select_grasp_interactive` with
    two sliders:

      * **grasp idx** — pick a feasible grasp. The robot jumps to that grasp's
        ``q_grasp``, the time slider resets to 0, and the keypoints reset to rest.
      * **time idx**  — sweep the rolled-out object motion ``M[t]``: the keypoints
        move to ``M[t] @ rest`` and the robot follows the IK sweep ``q(t)`` that
        carries the object (from ``fg["task_qs"]``). The gripper wireframe rides
        along with the object.

    "Accept Current Grasp" returns whichever grasp the grasp slider is on;
    "Skip All" returns None. ``auto_select`` returns ``feasible_grasps[0]`` with
    no UI (headless).

    The object path (keypoints) is grasp-independent, so the faint centroid path
    is drawn once; only the robot config changes per grasp.
    """
    from poil.grasp.grasp_selection import _gripper_lines

    n = len(feasible_grasps)
    if n == 0:
        return None
    if auto_select or viser_server is None:
        return feasible_grasps[0]

    rest_kp = np.asarray(rest_keypoints, dtype=np.float64)

    # Per-grasp joint sweep/path. In robot-coupled task feasibility each grasp
    # owns its own FK-generated task_motion; object_rollout uses the shared one.
    per = []
    for fg in feasible_grasps:
        qs = fg.get("task_qs")
        if not qs:
            qs = [np.asarray(fg["q_grasp"], dtype=float)]
        motions = fg.get("task_motion", task_motion)
        if motions is None or len(motions) == 0:
            motions = np.eye(4)[None]
        motions = np.asarray(motions, dtype=np.float64)
        kp0 = np.asarray(fg.get("task_rest_kp", rest_kp), dtype=np.float64)
        n_path = min(len(qs), len(motions))
        debug = {
            "median": np.asarray(fg.get("task_debug_median_dist", []), dtype=float),
            "max": np.asarray(fg.get("task_debug_max_dist", []), dtype=float),
            "v": np.asarray(fg.get("task_debug_v_norm", []), dtype=float),
            "omega": np.asarray(fg.get("task_debug_omega_norm", []), dtype=float),
            "tau": np.asarray(fg.get("task_debug_phase_tau", []), dtype=float),
        }
        per.append({
            "fg": fg,
            "qs": qs,
            "motion": motions,
            "rest_kp": kp0,
            "debug": debug,
            "n": n_path,
        })
    global_max = max(p["n"] for p in per) - 1

    # Robot URDF
    viser_urdf = None
    joint_names = None
    try:
        viser_urdf, joint_names = _load_robot_urdf_viser(
            viser_server, robot_base_to_world, robot_type=robot_type,
        )
    except Exception as e:
        print(f"  Warning: Could not load robot URDF for task viz: {e}")

    # Static environment obstacle cloud (what the collision spheres hit). Drawn
    # once — grasp/time independent.
    if env_points_world is not None and len(env_points_world) > 0:
        ep = np.asarray(env_points_world, dtype=np.float32)
        viser_server.scene.add_point_cloud(
            "/task_viz/env", points=ep,
            colors=np.tile([[90, 90, 90]], (len(ep), 1)).astype(np.uint8),
            point_size=0.004, point_shape="circle",
        )

    def _draw_path(motions, kp0):
        centroids = np.array([
            ((M[:3, :3] @ kp0.T).T + M[:3, 3]).mean(axis=0) for M in motions
        ])
        if len(centroids) >= 2:
            seg = np.stack([centroids[:-1], centroids[1:]], axis=1).astype(np.float32)
            viser_server.scene.add_line_segments(
                "/task_viz/path", points=seg,
                colors=np.tile([[120, 120, 255]], (len(seg), 2, 1)).astype(np.uint8),
                line_width=2.0,
            )

    def _draw_metric_lines(debug):
        try:
            viser_server.scene.remove_by_name("/task_viz/metrics")
        except Exception:
            pass
        origin = np.array([0.02, -0.35, 0.05], dtype=np.float64)
        x_scale = 0.35
        y_scale = 0.12
        series = [
            ("median", debug.get("median"), np.array([255, 0, 255], dtype=np.uint8)),
            ("max", debug.get("max"), np.array([255, 90, 90], dtype=np.uint8)),
            ("v", debug.get("v"), np.array([80, 180, 255], dtype=np.uint8)),
            ("tau", debug.get("tau"), np.array([255, 220, 80], dtype=np.uint8)),
        ]
        for name, vals, color in series:
            vals = np.asarray(vals, dtype=float)
            vals = vals[np.isfinite(vals)]
            if len(vals) < 2:
                continue
            vmax = float(np.max(np.abs(vals)))
            if vmax < 1e-9:
                continue
            xs = np.linspace(0.0, x_scale, len(vals))
            ys = vals / vmax * y_scale
            zs = np.zeros_like(xs)
            pts = origin + np.stack([xs, ys, zs], axis=1)
            seg = np.stack([pts[:-1], pts[1:]], axis=1).astype(np.float32)
            viser_server.scene.add_line_segments(
                f"/task_viz/metrics/{name}",
                points=seg,
                colors=np.tile(color.reshape(1, 1, 3), (len(seg), 2, 1)),
                line_width=2.0,
            )

    # GUI
    info_text = viser_server.gui.add_text("Task Feasibility", initial_value="", disabled=True)
    grasp_slider = viser_server.gui.add_slider(
        f"{item_label} idx", min=0, max=n - 1, step=1, initial_value=0)
    time_slider = viser_server.gui.add_slider(
        "Time idx", min=0, max=max(global_max, 0), step=1, initial_value=0)
    # The buttons cannot relabel themselves live (viser button labels are fixed
    # at creation), so the panel above them states, every render, exactly which
    # item Accept would send.  Without that the two sliders are ambiguous: you
    # can spend the time slider inspecting item 0, hit Accept, and ship 0 while
    # believing you shipped the ranked pick — which is a different item whenever
    # the ranking disagrees with where you left the browse slider.
    accept_btn = viser_server.gui.add_button(
        f"Accept the {item_label.lower()} shown above")
    skip_btn = viser_server.gui.add_button(
        "Skip — use the ranked pick" if ranked_index is not None
        else f"Skip All {item_label}s")

    result = [None]
    done_event = threading.Event()
    _busy = [False]

    def _render():
        for name in (
            "/task_viz/path",
            "/task_viz/keypoints",
            "/task_viz/gripper",
            "/task_viz/spheres",
        ):
            try:
                viser_server.scene.remove_by_name(name)
            except Exception:
                pass

        gi = int(grasp_slider.value)
        g = per[gi]
        ti = max(0, min(int(time_slider.value), g["n"] - 1))
        M = g["motion"][ti]
        kp0 = g["rest_kp"]
        _draw_path(g["motion"], kp0)
        _draw_metric_lines(g["debug"])

        if viser_urdf is not None:
            _update_robot_cfg(viser_urdf, joint_names, g["qs"][ti])

        kp_t = (M[:3, :3] @ kp0.T).T + M[:3, 3]
        viser_server.scene.add_point_cloud(
            "/task_viz/keypoints", points=kp_t.astype(np.float32),
            colors=np.tile([[255, 0, 255]], (len(kp_t), 1)).astype(np.uint8),
            point_size=0.012, point_shape="circle",
        )

        fg = g["fg"]
        dbg = g["debug"]
        med_now = dbg["median"][ti] if ti < len(dbg["median"]) else np.nan
        max_now = dbg["max"][ti] if ti < len(dbg["max"]) else np.nan
        v_now = dbg["v"][ti] if ti < len(dbg["v"]) else np.nan
        w_now = dbg["omega"][ti] if ti < len(dbg["omega"]) else np.nan
        tau_now = dbg["tau"][ti] if ti < len(dbg["tau"]) else np.nan
        R_grasp = grasp_data["rotations"][fg["index"]]
        pos_t = (M[:3, :3] @ fg["pos_world"]) + M[:3, 3]
        R_t = M[:3, :3] @ R_grasp
        lines = _gripper_lines(pos_t, R_t, fg["width"], 0.02)
        viser_server.scene.add_line_segments(
            "/task_viz/gripper", points=lines,
            colors=np.tile([[255, 255, 0]], (lines.shape[0], 2, 1)).astype(np.uint8),
            line_width=4.0,
        )

        # Robot collision spheres at this waypoint: red where the sphere is
        # penetrating the environment, translucent gray where clear — so you can
        # see WHEN (time slider) and WHERE (which link) collision appears.
        sph = fg.get("task_spheres")
        pen_now = 0.0
        n_violate = 0
        sphere_ti = None
        if sph:
            import trimesh
            if len(sph) == g["n"]:
                sphere_ti = ti
            else:
                sphere_time_idxs = np.asarray(
                    [fr.get("time_idx", np.nan) for fr in sph], dtype=float)
                if len(sphere_time_idxs) == len(sph) and np.all(np.isfinite(sphere_time_idxs)):
                    sphere_ti = int(np.argmin(np.abs(sphere_time_idxs - ti)))
                else:
                    # Backward-compatible fallback for older results that saved
                    # sparse collision samples without their corresponding
                    # rollout waypoint indices.
                    denom = max(1, g["n"] - 1)
                    sphere_ti = int(round(ti * (len(sph) - 1) / denom))
            sphere_ti = max(0, min(int(sphere_ti), len(sph) - 1))
            fr = sph[sphere_ti]
            pens = np.asarray(fr["pen"], dtype=float)
            pen_now = float(pens.max()) if len(pens) else 0.0
            # RED means "this sphere violates the gate", not "this sphere is
            # close".  The gate rejects a grasp when max_pen > pen_gate, and
            # spheres are recorded at EVERY reached waypoint, so a grasp that
            # got through cannot show red at any timestep.  If it does, the
            # displayed configuration and the one that was scored disagree —
            # that is a bug to chase, not a tolerance to widen.  Orange is the
            # allowed band: inside safety_margin but under the gate.
            _g = float("inf") if pen_gate is None else float(pen_gate)
            n_violate = int((pens > _g).sum())
            meshes = []
            for c, r, p in zip(fr["centers"], fr["radii"], pens):
                m = trimesh.creation.icosphere(subdivisions=1, radius=float(r))
                m.apply_translation(np.asarray(c, dtype=float))
                if p > _g:
                    col = [235, 40, 40, 255]        # violates the gate
                elif p > 0.0:
                    col = [240, 160, 30, 170]       # inside the margin, allowed
                else:
                    col = [150, 150, 150, 90]       # clear
                m.visual.vertex_colors = np.tile(col, (len(m.vertices), 1)).astype(np.uint8)
                meshes.append(m)
            if meshes:
                viser_server.scene.add_mesh_trimesh(
                    "/task_viz/spheres", trimesh.util.concatenate(meshes))

        _ranked = ("" if ranked_index is None else
                   ("  <- THIS IS THE RANKED PICK" if gi == ranked_index else
                    f"  (ranked pick is #{ranked_index})"))
        info_text.value = (
            f"ACCEPT SENDS: #{gi} "
            f"{per[gi]['fg'].get('oareg_candidate', 'default')}{_ranked}\n"
            f"candidate={fg.get('oareg_candidate', 'default')}  "
            f"{item_label.lower()} {gi + 1}/{n}  "
            f"reach {g['n']}/{len(g['motion'])} "
            f"(frac {fg.get('task_reach_fraction', 0.0):.2f})\n"
            f"time {ti}/{g['n'] - 1}  score={fg['score']:.3f}  "
            f"min_manip={fg.get('task_min_manip', 0.0):.4f}\n"
            f"med={med_now*1e3:.1f}mm max={max_now*1e3:.1f}mm  "
            f"|v|={v_now:.3f} |w|={w_now:.3f} tau={tau_now:.2f}\n"
            f"penetration@t={pen_now*1e3:.1f}mm"
            f"{'' if sphere_ti is None else f' (sample {sphere_ti + 1}/{len(sph)})'}  "
            f"max={fg.get('task_max_penetration', 0.0)*1e3:.1f}mm  "
            f"gate={'OFF' if pen_gate is None else f'{pen_gate * 1e3:.1f}mm'}\n"
            + ("gate is OFF — collision only ranks, red is not a bug"
               if pen_gate is None else
               (f"RED {n_violate} sphere(s) OVER THE GATE — this grasp was "
                f"scored as feasible, so seeing red here is a BUG"
                if n_violate else "no sphere over the gate"))
        )

    @grasp_slider.on_update
    def _on_grasp(_):
        if _busy[0]:
            return
        _busy[0] = True
        time_slider.value = 0  # reset time when the grasp changes
        _busy[0] = False
        _render()

    @time_slider.on_update
    def _on_time(_):
        if _busy[0]:
            return
        _render()

    @accept_btn.on_click
    def _on_accept(_):
        gi = int(grasp_slider.value)
        result[0] = per[gi]["fg"]
        note = ("" if ranked_index is None or gi == ranked_index else
                f"  (OVERRIDES the ranked pick #{ranked_index})")
        print(f"  [inspector] accepted #{gi} "
              f"'{per[gi]['fg'].get('oareg_candidate', 'default')}'{note}")
        done_event.set()

    @skip_btn.on_click
    def _on_skip(_):
        print(f"  [inspector] skipped — "
              + ("falling back to the ranked pick"
                 if ranked_index is not None else "nothing selected"))
        done_event.set()

    _render()
    print(f"  Task-feasibility inspector: {n} grasps × up to {global_max + 1} "
          f"waypoints. Drag Grasp/Time sliders; Accept/Skip.")
    done_event.wait()

    # Cleanup
    for name in ("/task_viz", "/robot", "/robot_base"):
        try:
            viser_server.scene.remove_by_name(name)
        except Exception:
            pass
    for el in (info_text, grasp_slider, time_slider, accept_btn, skip_btn):
        try:
            el.remove()
        except Exception:
            pass

    return result[0]


# ──────────────────────────────────────────────────────────────────────────────
# Phase G helper: approach-path visualization (current pose → pregrasp → grasp)
# ──────────────────────────────────────────────────────────────────────────────


def _ee_to_gripper_frame(T_ee_world, tcp_offset, R_grasp_to_ee):
    """Map an EE pose to the (center, R) that ``_gripper_lines`` draws a fork at.

    ``check_ik_feasibility`` builds the EE pose from a graspnet grasp as
    ``R_ee = R_grasp @ R_GRASP_TO_EE`` and ``p_ee = p_grasp - tcp_offset * z_ee``.
    Inverting both gives the fingertip-center position and the graspnet-convention
    rotation (X = approach), which is what ``_gripper_lines`` expects — so a fork
    can be drawn at ANY FK'd arm configuration, not just at grasp candidates.
    """
    R_ee = np.asarray(T_ee_world, dtype=np.float64)[:3, :3]
    center = T_ee_world[:3, 3] + R_ee @ np.array([0.0, 0.0, float(tcp_offset)])
    return center, R_ee @ np.asarray(R_grasp_to_ee, dtype=np.float64).T


def _current_scene_cloud(mv_data=None, receiver=None, stride=4, max_depth=2.0):
    """World-frame RGB cloud of the current observation (snapshot or live)."""
    from poil.perception.pointcloud import unproject_depth

    pts, cols = [], []

    def _add(depth, K, E, rgb):
        depth = np.asarray(depth, dtype=np.float32).copy()
        depth[depth > max_depth] = 0.0
        mask = np.zeros(depth.shape, dtype=bool)
        mask[::stride, ::stride] = True
        p, c = unproject_depth(depth, mask,
                               np.asarray(K, dtype=np.float64),
                               np.asarray(E, dtype=np.float64),
                               rgb=np.asarray(rgb, dtype=np.uint8))
        if len(p):
            pts.append(p)
            cols.append(c if c is not None
                        else np.full((len(p), 3), 160, np.uint8))

    if mv_data is not None:
        for v in mv_data.views:
            _add(v.depth, v.intrinsic, v.extrinsic, np.asarray(v.rgb))
    elif receiver is not None:
        data = receiver.get_tracking_data()
        sf = receiver.config.scale_factor
        for i in range(data["rgbs"].shape[0]):
            _add(data["depths"][i, -1, :, :, 0] / sf,
                 receiver.intrinsics[i], receiver.extrinsics[i],
                 data["rgbs"][i, -1].astype(np.uint8))

    if not pts:
        return np.zeros((0, 3)), np.zeros((0, 3), np.uint8)
    return np.concatenate(pts), np.concatenate(cols)


def visualize_approach_path(
    selected_grasp,
    q_current,
    robot_base_to_world,
    viser_server,
    robot_type="piper",
    tcp_offset=0.12,
    mv_data=None,
    receiver=None,
    n_reach=24,
    n_approach=12,
    scene_stride=4,
    output_dir=None,
    open_margin=0.01,
    max_open=None,
):
    """Overlay the pre-grasp reach + approach on the current point cloud.

    ``run_control.py`` executes a grasp as two joint-space moves — ``q_current →
    q_pregrasp`` (PREGRASP) then ``q_pregrasp → q_grasp`` (APPROACH) — and
    :meth:`PiperController.move_to_joint_mit` LERPs the joint vector between the
    endpoints. The EE path drawn here is that same interpolation run through FK,
    so it is the path the arm actually takes, NOT a straight Cartesian line.

    Only the approach and grasp are drawn; the post-grasp carry path is the
    task-feasibility inspector's job (``visualize_task_feasibility_interactive``).

    Parameters
    ----------
    selected_grasp : dict — needs ``q_pregrasp``, ``q_grasp``, ``width``.
    q_current : ndarray (n_arm,) or None — live joint state (JOINT_STATE). When
        None the reach leg is skipped and the path starts at the pregrasp pose.
    robot_base_to_world : (4, 4) — base→world (identity when the calibration
        origin IS the robot base).
    mv_data / receiver : source for the overlay cloud; ``mv_data`` (the grasp
        snapshot) wins, else a live frame is pulled from ``receiver``.
    output_dir : if given, the pose sequence is written to ``approach_path.npz``.

    Returns
    -------
    dict with ``q_path`` (T, n_arm), ``T_ee_world`` (T, 4, 4), ``tcp_world``
    (T, 3), ``R_gripper_world`` (T, 3, 3) and ``phase`` (T,) labels.
    """
    from poil.grasp.grasp_selection import _gripper_lines

    if robot_type == "panda":
        from poil.grasp.panda_kinematics import PandaKinematics as _Kin
    else:
        from realworld.piper_control import PiperKinematics as _Kin
    kin = _Kin()

    q_pre = np.asarray(selected_grasp["q_pregrasp"], dtype=float)
    q_grp = np.asarray(selected_grasp["q_grasp"], dtype=float)
    width = float(selected_grasp["width"])
    # The controller opens the jaws to width + open_margin before the reach and
    # only closes them in the GRASP state, so the whole drawn path uses that open
    # width.  max_open caps it, exactly as the controller does — without the cap
    # a wide grasp is drawn with the jaws further apart than the robot will
    # actually hold them, which is precisely when the fingers catch the object.
    # Keep these equal to the controller's grasp.open_margin / grasp.max_open.
    open_width = width + float(open_margin)
    if max_open is not None:
        open_width = min(open_width, float(max_open))

    q_now = None if q_current is None else np.asarray(q_current, dtype=float)
    if q_now is not None and len(q_now) != len(q_pre):
        print(f"  [approach viz] joint-state DOF {len(q_now)} != IK DOF "
              f"{len(q_pre)} — skipping the reach leg.")
        q_now = None

    legs = []
    if q_now is not None:
        legs.append(("reach", q_now, q_pre, max(int(n_reach), 1)))
    else:
        print("  [approach viz] no JOINT_STATE — path starts at the pregrasp pose.")
    legs.append(("approach", q_pre, q_grp, max(int(n_approach), 1)))

    q_path, phase = [], []
    for name, qa, qb, n in legs:
        # Drop the leading endpoint on later legs so the join isn't duplicated.
        for a in np.linspace(0.0, 1.0, n + 1)[(1 if q_path else 0):]:
            q_path.append(qa + a * (qb - qa))
            phase.append(name)
    q_path = np.asarray(q_path, dtype=float)

    T_ee_world = np.stack([
        np.asarray(robot_base_to_world, dtype=np.float64) @ kin.ee_pose(q)
        for q in q_path
    ])
    centers, rots = [], []
    for T in T_ee_world:
        c, R = _ee_to_gripper_frame(T, tcp_offset, _Kin.R_GRASP_TO_EE)
        centers.append(c)
        rots.append(R)
    centers = np.asarray(centers)
    rots = np.asarray(rots)

    i_pre = phase.index("approach") - 1 if q_now is not None else 0
    i_grasp = len(q_path) - 1

    # ── Draw ──────────────────────────────────────────────────────────────
    if viser_server is not None:
        import viser.transforms as vtf
        S = viser_server.scene

        pts, cols = _current_scene_cloud(mv_data, receiver, stride=scene_stride)
        if len(pts):
            S.add_point_cloud(
                "/approach_viz/scene", points=pts.astype(np.float32),
                colors=cols.astype(np.uint8), point_size=0.003,
                point_shape="circle")

        def _forks(name, idxs, c0, c1, line_width):
            if not len(idxs):
                return
            segs, seg_cols = [], []
            for j, i in enumerate(idxs):
                t = j / max(len(idxs) - 1, 1)
                col = (np.array(c0) * (1.0 - t) + np.array(c1) * t)
                L = _gripper_lines(centers[i], rots[i], open_width, 0.02)
                segs.append(L)
                seg_cols.append(np.tile(col.astype(np.uint8), (L.shape[0], 2, 1)))
            S.add_line_segments(
                name, points=np.concatenate(segs).astype(np.float32),
                colors=np.concatenate(seg_cols).astype(np.uint8),
                line_width=line_width)

        reach_idx = [i for i, p in enumerate(phase) if p == "reach"]
        app_idx = [i for i, p in enumerate(phase) if p == "approach"]
        # reach: blue → teal, approach: amber → red, key poses drawn bold on top
        _forks("/approach_viz/reach_forks", reach_idx, (80, 150, 255), (80, 230, 180), 1.5)
        _forks("/approach_viz/approach_forks", app_idx, (255, 200, 60), (255, 60, 60), 1.5)
        if q_now is not None:
            _forks("/approach_viz/current", [0], (255, 255, 255), (255, 255, 255), 5.0)
        _forks("/approach_viz/pregrasp", [i_pre], (0, 255, 255), (0, 255, 255), 4.0)
        _forks("/approach_viz/grasp", [i_grasp], (255, 0, 255), (255, 0, 255), 5.0)

        if len(centers) >= 2:
            seg = np.stack([centers[:-1], centers[1:]], axis=1).astype(np.float32)
            line_col = np.array([
                (255, 200, 60) if phase[i + 1] == "approach" else (120, 190, 255)
                for i in range(len(centers) - 1)
            ], dtype=np.uint8)
            S.add_line_segments(
                "/approach_viz/tcp_path", points=seg,
                colors=np.repeat(line_col[:, None, :], 2, axis=1), line_width=3.0)

        for tag, i in (("current", 0 if q_now is not None else None),
                       ("pregrasp", i_pre), ("grasp", i_grasp)):
            if i is None:
                continue
            S.add_frame(f"/approach_viz/frame_{tag}",
                        wxyz=vtf.SO3.from_matrix(T_ee_world[i][:3, :3]).wxyz,
                        position=T_ee_world[i][:3, 3].astype(np.float32),
                        axes_length=0.05, axes_radius=0.003)

    # ── Report ────────────────────────────────────────────────────────────
    def _fmt(i, tag):
        p, R = centers[i], rots[i]
        a = R[:, 0]  # graspnet X = approach direction
        return (f"    {tag:<9} tcp=({p[0]:+.3f}, {p[1]:+.3f}, {p[2]:+.3f})  "
                f"approach=({a[0]:+.2f}, {a[1]:+.2f}, {a[2]:+.2f})  "
                f"q={np.degrees(q_path[i]).round(1)}")

    print(f"\n  [approach viz] gripper poses in world frame "
          f"(fingertip center, jaws at {open_width * 1e3:.0f}mm):")
    if q_now is not None:
        print(_fmt(0, "current"))
    print(_fmt(i_pre, "pregrasp"))
    print(_fmt(i_grasp, "grasp"))
    print(f"    {len(q_path)} poses total "
          f"({phase.count('reach')} reach + {phase.count('approach')} approach), "
          f"tcp travel={np.linalg.norm(np.diff(centers, axis=0), axis=1).sum():.3f}m")

    result = {
        "q_path": q_path,
        "T_ee_world": T_ee_world,
        "tcp_world": centers,
        "R_gripper_world": rots,
        "phase": np.array(phase),
        "width": width,
        "open_width": open_width,
        "tcp_offset": float(tcp_offset),
        "i_pregrasp": int(i_pre),
        "i_grasp": int(i_grasp),
    }
    if output_dir:
        path = os.path.join(output_dir, "approach_path.npz")
        np.savez(path, **result)
        print(f"    Saved approach path → {path}")
    return result


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(
        description="Unified pipeline: YAML config → extract_and_fit → grasp → transfer → BCSDM"
    )
    parser.add_argument(
        "--config", type=str, required=True,
        help="Path to pipeline config YAML (e.g., configs/pipeline/red_mug.yaml)",
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="Override output directory (default: auto-generate)",
    )
    parser.add_argument(
        "--part-detection-mode", type=str, default=None,
        choices=["per_view", "concat"],
        help="Override semantic_transfer.part_detection_mode: 'per_view' detects "
             "parts independently per view; 'concat' concatenates cropped object "
             "views and detects parts once (default: from config).",
    )
    parser.add_argument(
        "--goal-matching", action="store_true",
        help="Enable interactive goal matching phase (SE(3) registration between demo and current scene)",
    )
    parser.add_argument(
        "--goal-cam-view", type=int, default=0,
        help="Camera view index for goal matching (default: 0)",
    )
    parser.add_argument(
        "--auto-start", action="store_true",
        help="Skip the viser 'Start Tracking' button and begin immediately "
             "(matches run_sim_pipeline.py behavior).",
    )
    parser.add_argument(
        "--auto-exit", action="store_true",
        help="Exit immediately after control loop finishes instead of waiting for viser IDLE button.",
    )
    parser.add_argument(
        "--run-best-rejected", action="store_true",
        help="When NO grasp is IK-feasible, execute the rejected grasp that "
             "carried the object furthest before IK broke instead of aborting "
             "(ties → least penetration, then score). The carry path is known "
             "unreachable past that waypoint, so the arm will stall there. "
             "Same as grasp.run_best_rejected: true in the config.",
    )
    parser.add_argument(
        "--show-demo-scene", action="store_true",
        help="Also draw the demo scene and demo trajectories in viser. Off by "
             "default: the demo lives in the same coordinates as the deploy "
             "scene, so both drawn at once puts two tables and two mugs on top "
             "of each other.",
    )
    parser.add_argument(
        "--gt-tracking", action="store_true",
        help="Debug: bypass MVTracker, move query points rigidly with the "
             "ground-truth object pose published by run_env on the OBJECT_POSE "
             "channel (needs run_env, which publishes the 'mug' body pose).",
    )
    parser.add_argument(
        "--gt-tracking-body", type=str, default="mug",
        help="Body name whose GT pose run_env publishes (informational; run_env "
             "publishes 'mug').",
    )
    parser.add_argument(
        "--skip-grasp", action="store_true",
        help="The object is ALREADY in the gripper: skip phases E-G (grasp "
             "request, part filtering, IK, selection, execution) and go "
             "straight to tracking + BCSDM control.  For iterating on the "
             "transfer and the goal warp without re-grasping every time.  The "
             "current view is stamped as the tracker's warm-up frame, which is "
             "what GRASP_COMMAND would otherwise have done.",
    )
    parser.add_argument(
        "--fresh-goal", action="store_true",
        help="Also clear the goal-transfer cache (goal_matching.oareg_cache_dir), "
             "forcing you to re-click the goal region.  Separate from --no-cache "
             "on purpose: that cache lives OUTSIDE the run directory so a good "
             "set of clicks survives across runs, and silently deleting it would "
             "throw away work.  Use this when the SCENE moved.",
    )
    parser.add_argument(
        "--no-cache", action="store_true",
        help="Regenerate everything from scratch: delete this run's derived "
             "caches (extract_and_fit/, transfer/, selected_grasp.npz, "
             "goal_matching_se3.npy) under the output dir before running, so a "
             "changed scene/demo isn't served stale results. Source demo data is "
             "untouched.",
    )
    args = parser.parse_args()

    global SHOW_DEMO_SCENE
    SHOW_DEMO_SCENE = bool(args.show_demo_scene)

    # ── Load pipeline config ─────────────────────────────────────────────
    pcfg = load_pipeline_config(args.config)
    if args.part_detection_mode is not None:
        pcfg.semantic_transfer.part_detection_mode = args.part_detection_mode
    print(f"[Config] Loaded: {args.config}")
    print(f"  Part detection: {pcfg.semantic_transfer.part_detection_mode}")
    print(f"  Demo: {pcfg.demo.data_dir} | '{pcfg.demo.object_phrase}' / '{pcfg.demo.part_phrase}'")
    print(f"  Target: '{pcfg.target.object_phrase}' / '{pcfg.target.part_phrase}' / grasp='{pcfg.target.grasp_part_phrase}'")

    # Output directory
    if args.output is not None:
        output_dir = args.output
    elif pcfg.output_dir is not None:
        output_dir = pcfg.output_dir
    else:
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        output_dir = os.path.join("results", f"pipeline_{timestamp}")
    os.makedirs(output_dir, exist_ok=True)
    print(f"[Output] {output_dir}")

    # ── --no-cache: wipe this run's derived caches so everything regenerates ──
    # (extract_and_fit keypoints/trajectories, semantic-transfer affine+snapshot,
    #  the selected grasp, and the goal-matching SE(3)). Every downstream
    #  os.path.exists() check then misses and recomputes. Source demo data lives
    #  elsewhere (pcfg.demo.data_dir) and is never touched.
    if args.no_cache:
        for sub in ("extract_and_fit", "transfer"):
            p = os.path.join(output_dir, sub)
            if os.path.isdir(p):
                shutil.rmtree(p)
                print(f"[no-cache] removed {p}/")
        for f in ("selected_grasp.npz", "goal_matching_se3.npy"):
            p = os.path.join(output_dir, f)
            if os.path.exists(p):
                os.remove(p)
                print(f"[no-cache] removed {p}")

    if args.fresh_goal:
        gd = getattr(pcfg.goal_matching, "oareg_cache_dir", None) or os.path.join(
            output_dir, "goal_transfer", "oareg")
        if os.path.isdir(gd):
            shutil.rmtree(gd)
            print(f"[fresh-goal] removed {gd}/ — you will be asked to re-click "
                  f"the goal region")
        else:
            print(f"[fresh-goal] no goal cache at {gd}")

    run_pipeline_flow(
        pcfg=pcfg,
        output_dir=output_dir,
        goal_matching=args.goal_matching,
        goal_cam_view=args.goal_cam_view,
        auto_start=args.auto_start,
        auto_exit=args.auto_exit,
        run_best_rejected=args.run_best_rejected,
        skip_grasp=args.skip_grasp,
        gt_tracking=args.gt_tracking,
        gt_tracking_body=args.gt_tracking_body,
    )


def run_pipeline_flow(pcfg, output_dir, goal_matching=False, goal_cam_view=0,
                      auto_start=False, auto_exit=False, gt_object_pose_fn=None,
                      gt_tracking=False, gt_tracking_body="mug",
                      run_best_rejected=False, skip_grasp=False):
    """Core pipeline logic — reusable from both CLI and sim integration.

    Args:
        pcfg: PipelineConfig instance.
        output_dir: Output directory (must exist).
        goal_matching: Enable interactive goal matching phase.
        goal_cam_view: Camera view index for goal matching.
        auto_start: Skip "Start Tracking" button, begin immediately.
        skip_grasp: The object is already in the gripper — skip phases E-G
            (grasp request, filtering, IK, selection, execution) and go
            straight to tracking + control.
        run_best_rejected: When no grasp is IK-feasible, execute the rejected
            grasp that carried the object furthest before IK broke instead of
            aborting (OR-ed with grasp.run_best_rejected from the config).
        gt_object_pose_fn: Optional callable returning a 4x4 world←object
            transform. When provided, Phase H uses GTTrackerInterface (MuJoCo
            GT) instead of MVTracker — debug-only.
    """
    # ── Phase 0 ∥ Phase A-partial: Parallel offline prep + receiver startup
    print(f"\n{'=' * 60}")
    print("PHASE 0 + A: Offline prep (extract_and_fit) ∥ Receiver startup")
    print(f"{'=' * 60}")

    cam_config = load_config(pcfg.camera_config)
    if pcfg.lcm_url is not None:
        cam_config.lcm_url = pcfg.lcm_url
    if hasattr(pcfg, "transport") and pcfg.transport is not None:
        cam_config.transport = pcfg.transport

    # Start receiver in background — no GPU needed.  A camera config that names
    # a `zed_sensor` is read straight off the sensor's own sockets; the bridge
    # is then only needed by other consumers of CAMERA_i_RGBD.
    try:
        from realworld_panda.core.zed_receiver import build_receiver
        receiver = build_receiver(cam_config, pcfg.camera_config)
    except ImportError:
        receiver = RealWorldReceiver(cam_config)
    receiver.start()

    # --gt-tracking (distributed): build gt_object_pose_fn from run_env's
    # OBJECT_POSE channel (pos[3] + wxyz quat[4], float64). Bypasses MVTracker —
    # query points then ride the ground-truth object pose. (Unified mode passes
    # gt_object_pose_fn directly with live MuJoCo access; this is the ZMQ path.)
    if gt_tracking and gt_object_pose_fn is None:
        _gt_pose = {"T": np.eye(4)}
        _gt_lock = threading.Lock()

        def _on_object_pose(channel, raw):
            a = np.frombuffer(raw, dtype=np.float64)
            if a.size < 7:
                return
            px, py, pz, qw, qx, qy, qz = a[:7]
            T = np.eye(4)
            T[:3, :3] = np.array([
                [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qw * qz), 2 * (qx * qz + qw * qy)],
                [2 * (qx * qy + qw * qz), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qw * qx)],
                [2 * (qx * qz - qw * qy), 2 * (qy * qz + qw * qx), 1 - 2 * (qx * qx + qy * qy)],
            ])
            T[:3, 3] = [px, py, pz]
            with _gt_lock:
                _gt_pose["T"] = T

        receiver._transport.subscribe("OBJECT_POSE", _on_object_pose)

        def gt_object_pose_fn():
            with _gt_lock:
                return _gt_pose["T"].copy()

        print(f"[GT Tracking] distributed: query points follow OBJECT_POSE "
              f"(body '{gt_tracking_body}') from run_env — MVTracker bypassed.")

    # Subscribe to JOINT_STATE so we can use current robot q as IK seed
    from poil.transport.messages.joint_state_t import joint_state_t
    _latest_joint_angles = [None]  # mutable container for closure
    _joint_lock = threading.Lock()

    _n_arm_dofs = 7 if getattr(pcfg, "robot_type", "piper") == "panda" else 6

    def _on_joint_state(channel, data):
        try:
            msg = joint_state_t.decode(data)
            with _joint_lock:
                _latest_joint_angles[0] = np.array(msg.joint_angles[:_n_arm_dofs])
        except Exception:
            pass

    receiver._transport.subscribe("JOINT_STATE", _on_joint_state)

    # Extract demo snapshot (CPU-only, can run while receiver connects)
    demo_snapshot_dir = os.path.join(output_dir, "demo_snapshot")
    extract_demo_snapshot(pcfg.demo.data_dir, demo_snapshot_dir)

    # ── Phase 0+B: Unified model lifecycle ──────────────────────────────
    # Rex-Omni + SAM2 are loaded ONCE, shared between Phase 0 (keypoints)
    # and Phase B (semantic transfer + grasp + support). Freed before MVTracker.
    # MVTracker is loaded ONCE in Phase 0, reused in Phase H (online tracking).

    eaf_output_dir = os.path.join(output_dir, "extract_and_fit")
    os.makedirs(eaf_output_dir, exist_ok=True)

    # Check if keypoints need extraction (determines if we need Rex-Omni+SAM2 early)
    qp_path = os.path.join(eaf_output_dir, "query_points.npy")
    need_keypoints = not os.path.exists(qp_path)

    # Check if transfer is cached
    transfer_base = os.path.join(output_dir, "transfer")
    cached_affine = os.path.join(transfer_base, "transfer", "4_matching", "affine_matrix.json")
    cached_snapshot = os.path.join(transfer_base, "snapshot")
    need_transfer = not (os.path.exists(cached_affine) and os.path.exists(cached_snapshot))

    # Load Rex-Omni + SAM2 ONCE if needed for keypoints or transfer
    seg_grounder = None
    seg_segmentor = None
    if need_keypoints or need_transfer or not pcfg.debug:
        from poil.perception.grounding import SemanticGrounder
        from poil.perception.segmentor import SAM2Segmentor
        seg_grounder = SemanticGrounder()
        seg_segmentor = SAM2Segmentor(device=pcfg.device)
        print("[Models] Loaded Rex-Omni + SAM2 (shared for Phase 0 + B)")

    # Phase 0: keypoints + tracking + GVF
    session_recorder = None
    demo_query_points, cleaned_traj_path, mvtracker = run_extract_and_fit_if_needed(
        pcfg, eaf_output_dir, grounder=seg_grounder, segmentor=seg_segmentor,
    )

    # Now wait for receiver to be ready (likely already done during Phase 0)
    print("[Receiver] Waiting for camera info (intrinsics from sender)...")
    while not receiver.has_camera_info():
        time.sleep(0.1)
    print("[Receiver] Camera info received (live intrinsics + extrinsics).")

    print("[Receiver] Waiting for full camera window...")
    while not receiver.has_full_window():
        time.sleep(0.1)
    print("[Receiver] Full window available.")

    # Start viser GUI on desktop for pipeline control buttons
    viser_server = None
    try:
        import viser
        viser_server = viser.ViserServer(host="0.0.0.0", port=pcfg.port)
        print(f"[Viser] Pipeline GUI at http://localhost:{pcfg.port}")
    except ImportError:
        print("[Viser] viser not installed, using terminal input for confirmations")

    try:
        # ── Phase 0.5: Visualize demo trajectories ────────────────────────
        print(f"\n{'=' * 60}")
        print("PHASE 0.5: Visualize demo trajectories")
        print(f"{'=' * 60}")
        visualize_demo_trajectories(
            cleaned_traj_path, demo_query_points, viser_server,
            demo_data_dir=pcfg.demo.data_dir,
        )

        # ── Phase GM: Goal transfer (optional, before transfer)
        # Adapts the demo goal to the current scene. Two modes:
        #   "rigid": interactive SE(3) registration → goal_se3 (4,4).
        #   "oareg": non-rigid TPS warp fitted from OAReg-Corr artifacts →
        #            goal_warp_fn callable. Both feed prepare_bcsdm_*.
        # Separate from semantic transfer, which handles the *target* object.
        goal_se3 = None
        goal_warp_fn = None
        gm_cfg = pcfg.goal_matching
        if (goal_matching or gm_cfg.enabled) and gm_cfg.mode == "oareg":
            print(f"\n{'=' * 60}")
            print("PHASE GM: OAReg non-rigid goal transfer (TPS warp)")
            print(f"{'=' * 60}")

            if gm_cfg.oareg_inline:
                # Build source/target clouds live from the demo + current
                # snapshots (tracker world frame), then subprocess the pytorch3d
                # steps. Frames match by construction — no alignment transform.
                from poil.perception.oareg_inline import run_inline_oareg_goal_transfer

                gt_work_dir = (
                    gm_cfg.oareg_cache_dir
                    or os.path.join(output_dir, "goal_transfer", "oareg")
                )
                # Reuse cached clouds/deformation -> skip re-clicking + re-deform.
                gt_have_cache = gm_cfg.oareg_reuse and os.path.exists(
                    os.path.join(gt_work_dir, "source", "source.ply")
                )

                # Only need a fresh live snapshot if we will re-segment.
                if gt_have_cache:
                    gt_snapshot_dir = os.path.join(gt_work_dir, "cur_snapshot")
                else:
                    gt_snapshot_dir = os.path.join(output_dir, "goal_transfer", "cur_snapshot")
                    capture_snapshot(receiver, gt_snapshot_dir)

                warp = run_inline_oareg_goal_transfer(
                    demo_snapshot_dir=demo_snapshot_dir,
                    cur_snapshot_dir=gt_snapshot_dir,
                    segmentor=seg_segmentor,
                    work_dir=gt_work_dir,
                    oareg_root=gm_cfg.oareg_root,
                    graspqp_python=gm_cfg.oareg_graspqp_python,
                    ref_view=gm_cfg.oareg_ref_view,
                    ref_view_source=getattr(gm_cfg, "oareg_ref_view_demo", None),
                    ref_view_target=getattr(gm_cfg, "oareg_ref_view_cur", None),
                    max_control=gm_cfg.oareg_max_control,
                    regularization=gm_cfg.oareg_regularization,
                    reuse=gm_cfg.oareg_reuse,
                    cross_view=gm_cfg.oareg_cross_view,
                    pre_align=gm_cfg.oareg_pre_align,
                    pre_align_mode=getattr(gm_cfg, "oareg_pre_align_mode",
                                           "yaw_icp"),
                    # Same table, same cut.  The height is a property of the
                    # cell, so it is stated once (semantic_transfer.table_cut_z)
                    # and every stage that segments this scene uses it.
                    target_table_cut_z=getattr(pcfg.semantic_transfer,
                                               "table_cut_z", None),
                )
                if warp is not None:
                    goal_warp_fn = warp.warp_points
                    print("[Goal Transfer] Inline OAReg TPS warp ready.")
                    visualize_goal_warp(
                        cleaned_traj_path, demo_query_points, goal_warp_fn,
                        viser_server, oareg_work_dir=gt_work_dir,
                        receiver=receiver,
                    )
                    try:
                        dump_goal_transfer_debug(
                            gt_work_dir,
                            os.path.join(output_dir, "goal_transfer", "debug"),
                            cleaned_traj_path, demo_query_points, goal_warp_fn,
                            demo_snapshot_dir=demo_snapshot_dir,
                            cur_snapshot_dir=gt_snapshot_dir)
                    except Exception as e:
                        print(f"  [GoalDebug] failed: {e}")
                else:
                    print("[Goal Transfer] Inline OAReg cancelled/failed — "
                          "proceeding without goal adaptation.")
            else:
                from poil.perception.oareg_warp import load_oareg_warp

                warp = load_oareg_warp(
                    gm_cfg.oareg_dir,
                    max_control=gm_cfg.oareg_max_control,
                    regularization=gm_cfg.oareg_regularization,
                )
                goal_warp_fn = warp.warp_points
                print(f"[Goal Transfer] OAReg TPS warp loaded from {gm_cfg.oareg_dir}")
                visualize_goal_warp(
                    cleaned_traj_path, demo_query_points, goal_warp_fn,
                    viser_server, oareg_work_dir=gm_cfg.oareg_dir,
                )
        elif (goal_matching or gm_cfg.enabled) and gm_cfg.mode == "rigid":
            print(f"\n{'=' * 60}")
            print("PHASE GM: Interactive goal matching (demo goal → current goal)")
            print(f"{'=' * 60}")

            # Check for cached goal matching result
            gm_save_path = os.path.join(output_dir, "goal_matching_se3.npy")
            if os.path.exists(gm_save_path):
                goal_se3 = np.load(gm_save_path)
                print(f"[Goal Matching] Loaded cached SE(3) from {gm_save_path}")
            else:
                gm_result = run_goal_matching_phase(
                    pcfg.demo.data_dir, receiver,
                    demo_cam_view=gm_cfg.demo_cam_view,
                    cur_cam_view=gm_cfg.cur_cam_view,
                    sam2_segmentor=seg_segmentor,
                    lam=gm_cfg.lam,
                    robust_c=gm_cfg.robust_c,
                    multi_init=gm_cfg.multi_init,
                )

                # Clean up demo trajectory visualization before showing GM result
                if viser_server is not None:
                    try:
                        viser_server.scene.remove_by_name("/demo_traj")
                    except Exception:
                        pass

                if gm_result is not None:
                    goal_se3 = gm_result['se3']

                    # Visualize and wait for user confirmation
                    accepted = visualize_goal_matching_result(
                        cleaned_traj_path, demo_query_points, goal_se3,
                        pcfg.demo.data_dir, receiver, viser_server,
                        gm_result=gm_result,
                    )

                    if accepted:
                        np.save(gm_save_path, goal_se3)
                        print(f"[Goal Matching] Accepted. SE(3) saved → {gm_save_path}")
                    else:
                        goal_se3 = None
                        print("[Goal Matching] Rejected — goal_se3 discarded.")
                else:
                    print("[Goal Matching] Cancelled.")

        # ── Phase B: Unified segmentation (transfer + grasp + support) ───
        # Rex-Omni + SAM2 already loaded above — reused here.
        # Models are freed after Phase B, before MVTracker is used online.
        print(f"\n{'=' * 60}")
        print("PHASE B: Unified segmentation (transfer + grasp + support)")
        print(f"{'=' * 60}")

        # These will be populated by Phase B for downstream use
        object_masks = None       # List[(H,W) bool] per view
        grasp_part_masks = None   # List[(H,W) bool] per view
        mv_data = None            # MultiViewData from snapshot
        support_qp = None         # (M,3) float32 support keypoints
        demo_part_pts = None      # (N,3) merged demo part cloud (OAReg source)
        target_part_pts = None    # (N,3) merged target part cloud (OAReg target)

        if not need_transfer:
            print(f"[Phase B] Found cached affine_matrix: {cached_affine}")
            with open(cached_affine) as f:
                affine_data = json.load(f)
            affine_matrix = np.array(affine_data["affine_matrix"])
            transfer_output = os.path.join(transfer_base, "transfer")
            target_snapshot_dir = cached_snapshot
            n_corr = len(affine_data.get("correspondences", []))
            avg_sim = affine_data.get("avg_similarity", 0.0)
            print(f"[Result] {n_corr} correspondences, avg similarity: {avg_sim:.4f}")
            # Cached path: need to run segmentation for grasp + support
            # (models already loaded above — no reload!)
        else:
            result = run_semantic_transfer(
                receiver=receiver,
                pcfg=pcfg,
                demo_snapshot_dir=demo_snapshot_dir,
                base_output_dir=transfer_base,
                device=pcfg.device,
                grounder=seg_grounder,
                segmentor=seg_segmentor,
            )

            if result is None:
                print("[Pipeline] Semantic transfer failed. Exiting.")
                return

            (affine_matrix, transfer_output, target_snapshot_dir, pipeline,
             target_per_view, mv_data, demo_part_pts, target_part_pts) = result

            # Extract object masks from semantic transfer results
            object_masks = [
                pv.get("object_mask", np.zeros(
                    np.asarray(mv_data.views[i].rgb).shape[:2], dtype=bool,
                ))
                for i, pv in enumerate(target_per_view)
            ]
            print(f"[Phase B] Extracted object masks from transfer: "
                  f"{[int(m.sum()) for m in object_masks]} pixels")

            # Segment grasp part using already-loaded models (no reload!).
            # If grasp_part_phrase is empty, skip the per-view Rex-Omni grounding
            # entirely and use the object mask as the part mask — AnyGrasp will
            # then pick grasps from anywhere on the object.
            if not pcfg.debug:
                if pcfg.target.grasp_part_phrase:
                    print(f"\n[Phase B] Segmenting grasp part "
                          f"'{pcfg.target.grasp_part_phrase}' with existing models...")
                    grasp_part_masks = segment_grasp_part_with_models(
                        grounder=pipeline.grounder,
                        segmentor=pipeline.segmentor,
                        mv_data=mv_data,
                        object_masks=object_masks,
                        grasp_part_phrase=pcfg.target.grasp_part_phrase,
                    )
                else:
                    print("\n[Phase B] grasp_part_phrase empty — reusing object "
                          "masks as grasp-part masks (AnyGrasp filters by whole object).")
                    grasp_part_masks = [m.copy() for m in object_masks]

            # Generate support keypoints using existing object masks (no reload!)
            if getattr(pcfg.demo, "enable_support_keypoints", False):
                # Compute target control keypoints for distance filtering
                N = len(demo_query_points)
                ones = np.ones((N, 1), dtype=np.float64)
                demo_h = np.hstack([demo_query_points.astype(np.float64), ones])
                target_qp = (demo_h @ affine_matrix.T).astype(np.float32)
                n_support = getattr(pcfg.demo, "n_support_keypoints", 20)

                support_types = getattr(pcfg.demo, "support_keypoint_types", [])
                all_support = []

                if "object_mask" in support_types:
                    print(f"\n[Phase B] Generating support keypoints from object masks...")
                    mask_support = generate_support_from_masks(
                        target_control_qp=target_qp,
                        object_masks=object_masks,
                        mv_data=mv_data,
                        n_points=n_support,
                    )
                    if mask_support is not None:
                        all_support.append(mask_support)
                        print(f"  object_mask: {len(mask_support)} points")

                if "scene_grid" in support_types:
                    grid_support = _target_support_from_grid(
                        target_qp, target_snapshot_dir, n_support,
                    )
                    if grid_support is not None:
                        all_support.append(grid_support)
                        print(f"  scene_grid: {len(grid_support)} points")

                if all_support:
                    support_qp = np.concatenate(all_support, axis=0).astype(np.float32)
                    print(f"  Total: {len(support_qp)} support keypoints")

            # Free DINOv2 from pipeline (but keep grounder/segmentor reference)
            if hasattr(pipeline, 'extractor'):
                del pipeline.extractor
            del pipeline
            torch.cuda.empty_cache()
            gc.collect()
            print("[Phase B] Freed DINOv2 (Rex-Omni + SAM2 still in use)")

        # Handle cached path: need segmentation models for grasp + support
        if (object_masks is None or grasp_part_masks is None) and not pcfg.debug:
            print("\n[Phase B] Running grasp/support segmentation (cached transfer)...")
            from poil.perception.pointcloud import load_multiview_data

            if mv_data is None:
                mv_data = load_multiview_data(target_snapshot_dir)

            # Get object masks if not yet available
            if object_masks is None:
                object_masks = []
                for view in mv_data.views:
                    rgb_pil = view.rgb
                    H, W = np.asarray(rgb_pil).shape[:2]
                    obj_preds = seg_grounder.ground_phrases(rgb_pil, [pcfg.target.object_phrase])
                    obj_boxes = [
                        det["coords"]
                        for det in obj_preds.get(pcfg.target.object_phrase, [])
                        if det.get("type") == "box"
                    ]
                    if not obj_boxes:
                        object_masks.append(np.zeros((H, W), dtype=bool))
                        continue
                    seg_segmentor.set_image(rgb_pil)
                    obj_mask, _ = seg_segmentor.segment_box(obj_boxes[0])
                    object_masks.append(obj_mask.astype(bool))

            # Segment grasp part (skip Rex-Omni call when phrase is empty —
            # reuse object masks as grasp-part masks).
            if grasp_part_masks is None:
                if pcfg.target.grasp_part_phrase:
                    grasp_part_masks = segment_grasp_part_with_models(
                        grounder=seg_grounder,
                        segmentor=seg_segmentor,
                        mv_data=mv_data,
                        object_masks=object_masks,
                        grasp_part_phrase=pcfg.target.grasp_part_phrase,
                    )
                else:
                    print("[Phase B] grasp_part_phrase empty — reusing object "
                          "masks as grasp-part masks.")
                    grasp_part_masks = [m.copy() for m in object_masks]

            # Generate support keypoints if needed
            if support_qp is None and getattr(pcfg.demo, "enable_support_keypoints", False):
                N = len(demo_query_points)
                ones = np.ones((N, 1), dtype=np.float64)
                demo_h = np.hstack([demo_query_points.astype(np.float64), ones])
                target_qp = (demo_h @ affine_matrix.T).astype(np.float32)
                n_support = getattr(pcfg.demo, "n_support_keypoints", 20)

                support_types = getattr(pcfg.demo, "support_keypoint_types", [])
                all_support = []

                if "object_mask" in support_types:
                    mask_support = generate_support_from_masks(
                        target_control_qp=target_qp,
                        object_masks=object_masks,
                        mv_data=mv_data,
                        n_points=n_support,
                    )
                    if mask_support is not None:
                        all_support.append(mask_support)

                if "scene_grid" in support_types:
                    grid_support = _target_support_from_grid(
                        target_qp, target_snapshot_dir, n_support,
                    )
                    if grid_support is not None:
                        all_support.append(grid_support)

                if all_support:
                    support_qp = np.concatenate(all_support, axis=0).astype(np.float32)
                    print(f"  Generated {len(support_qp)} support keypoints")

        # NOW free Rex-Omni + SAM2 — all segmentation tasks are done
        if seg_grounder is not None or seg_segmentor is not None:
            del seg_grounder, seg_segmentor
            torch.cuda.empty_cache()
            gc.collect()
            print("[Phase B] Freed Rex-Omni + SAM2")

        # Save masks for debugging
        if object_masks is not None and not pcfg.debug:
            import cv2
            mask_dir = os.path.join(output_dir, "grasp_masks")
            os.makedirs(mask_dir, exist_ok=True)
            for i, om in enumerate(object_masks):
                cv2.imwrite(
                    os.path.join(mask_dir, f"object_mask_{i}.png"),
                    (om.astype(np.uint8) * 255),
                )
            if grasp_part_masks is not None:
                for i, pm in enumerate(grasp_part_masks):
                    cv2.imwrite(
                        os.path.join(mask_dir, f"part_mask_{i}.png"),
                        (pm.astype(np.uint8) * 255),
                    )
            print(f"  Saved masks to {mask_dir}")

        # ── Phase B.5: OAReg non-rigid PART transfer (optional) ───────────
        # Replaces the rigid sim3/affine map (demo kps -> target) with OAReg's
        # explicit deformed source field between the demo and target PART clouds
        # (MCC+LLR, no clicks; affine pre-aligns). Heavy graspqp SIREN
        # subprocess — runs once here and is threaded into every BCSDM build
        # below via transfer_warp_fn.  This path intentionally does NOT fit TPS;
        # TPS is reserved for goal-transfer deformation.
        transfer_warp_fn = None
        transfer_warp_candidates = [SimpleNamespace(name="rigid", warp_fn=None)]
        st_cfg = pcfg.semantic_transfer
        if getattr(st_cfg, "use_oareg", False):
            print(f"\n{'=' * 60}")
            print("PHASE B.5: OAReg non-rigid part transfer (deformed field)")
            print(f"{'=' * 60}")
            gm = pcfg.goal_matching
            oroot = st_cfg.oareg_root or gm.oareg_root
            gpy = st_cfg.oareg_graspqp_python or gm.oareg_graspqp_python
            work = st_cfg.oareg_cache_dir or os.path.join(output_dir, "part_oareg")
            pre_T = np.eye(4)
            pre_T[:3, :4] = affine_matrix
            try:
                warps = []
                if demo_part_pts is not None and target_part_pts is not None:
                    from poil.perception.oareg_inline import run_oareg_from_clouds
                    if getattr(st_cfg, "oareg_multi_init", False):
                        prealigns = make_oareg_prealign_candidates(
                            demo_part_pts, target_part_pts, affine_matrix,
                            signs_mode=getattr(st_cfg, "oareg_multi_init_signs",
                                               "pca_rot4"),
                            source_sym_threshold=getattr(
                                st_cfg, "oareg_source_sym_threshold", 0.12),
                        )
                        prealigns = _filter_prealign_candidates_by_angle(
                            prealigns,
                            getattr(st_cfg,
                                    "oareg_max_init_angle_from_rigid_deg", None),
                        )
                        print(f"[PartTransfer] OAReg multi-init: "
                              f"{len(prealigns)} pre-align candidates")
                    else:
                        prealigns = [("rigid", pre_T)]
                    use_candidate_subdirs = getattr(st_cfg, "oareg_multi_init", False)
                    for cand_name, cand_T in prealigns:
                        cand_work = os.path.join(work, cand_name) \
                            if use_candidate_subdirs else work
                        print(f"  [PartTransfer] OAReg candidate '{cand_name}' "
                              f"cache={cand_work}")
                        warp = run_oareg_from_clouds(
                            source_pts=demo_part_pts, target_pts=target_part_pts,
                            work_dir=cand_work, oareg_root=oroot,
                            graspqp_python=gpy,
                            pre_align_T=cand_T,
                            max_control=st_cfg.oareg_max_control,
                            regularization=st_cfg.oareg_regularization,
                            reuse=st_cfg.oareg_reuse,
                            fps_n=getattr(st_cfg, "oareg_fps_n", 0),
                            siren_weights=_oareg_siren_weights(st_cfg),
                        )
                        warps.append(SimpleNamespace(
                            name=cand_name, warp_fn=warp.warp_points,
                            work_dir=cand_work,
                        ))
                else:
                    # Cached-affine path (no fresh clouds): no point clouds are
                    # available to create new PCA inits, but previously-created
                    # multi-init subdirs can still be loaded and compared.
                    from poil.perception.oareg_warp import load_oareg_deformed_field
                    cache_dirs = []
                    if getattr(st_cfg, "oareg_multi_init", False):
                        discovered = []
                        signs_mode = getattr(
                            st_cfg, "oareg_multi_init_signs", "pca_rot4")
                        try:
                            for entry in os.scandir(work):
                                if not entry.is_dir():
                                    continue
                                name = entry.name
                                if name == "viz" or name.startswith("."):
                                    continue
                                corr = os.path.join(
                                    entry.path, "correspondence",
                                    "correspondence.npy")
                                if os.path.exists(corr):
                                    if _candidate_name_allowed_for_oareg_mode(
                                            name, signs_mode):
                                        discovered.append(name)
                                    else:
                                        print(f"  [PartTransfer] skip cached "
                                              f"{name}: stale candidate for "
                                              f"oareg_multi_init_signs="
                                              f"{signs_mode}")
                        except FileNotFoundError:
                            discovered = []
                        # Keep the rigid/sim3 OAReg result as the baseline
                        # candidate, then load any symmetry/PCA alternatives
                        # found on disk (e.g. srcsym_axis1).  Older code only
                        # listed pca_* names, so source-symmetry caches were
                        # silently ignored when Phase B was reused.
                        names = sorted(
                            discovered,
                            key=lambda n: (0 if n == "rigid" else 1, n),
                        )
                        for name in names:
                            cand_work = os.path.join(work, name)
                            corr = os.path.join(
                                cand_work, "correspondence", "correspondence.npy")
                            if os.path.exists(corr):
                                cache_dirs.append((name, cand_work))
                    root_corr = os.path.join(
                        work, "correspondence", "correspondence.npy")
                    if os.path.exists(root_corr):
                        cache_dirs.append(("cached", work))

                    if not cache_dirs:
                        print("[PartTransfer] No fresh part clouds and no OAReg "
                              "cache — skipping OAReg, using affine. "
                              "Delete the cached transfer or force Phase B to "
                              "rerun once to create multi-init candidates.")
                    elif getattr(st_cfg, "oareg_multi_init", False):
                        print(f"[PartTransfer] Loading {len(cache_dirs)} cached "
                              "OAReg candidate(s)")

                    max_init_angle = getattr(
                        st_cfg, "oareg_max_init_angle_from_rigid_deg", None)
                    if (max_init_angle is not None and max_init_angle > 0
                            and len(cache_dirs) > 1):
                        prealign_by_name = {}
                        for cand_name, cand_work in cache_dirs:
                            pre_path = os.path.join(cand_work, "pre_alignment.npy")
                            if os.path.exists(pre_path):
                                prealign_by_name[cand_name] = np.load(pre_path)
                        rigid_T = prealign_by_name.get("rigid")
                        if rigid_T is not None:
                            kept = []
                            for cand_name, cand_work in cache_dirs:
                                T = prealign_by_name.get(cand_name)
                                if T is None:
                                    kept.append((cand_name, cand_work))
                                    continue
                                angle = _prealign_angle_from_rigid_deg(T, rigid_T)
                                if cand_name != "rigid" and angle > max_init_angle:
                                    print(f"  [PartTransfer] skip cached {cand_name}: "
                                          f"pre-align is {angle:.1f}deg from rigid "
                                          f"(> {max_init_angle:.1f}deg)")
                                    continue
                                kept.append((cand_name, cand_work))
                            cache_dirs = kept

                    for cand_name, cand_work in cache_dirs:
                        print(f"  [PartTransfer] Load cached OAReg candidate "
                              f"'{cand_name}' cache={cand_work}")
                        warp = load_oareg_deformed_field(cand_work)
                        warps.append(SimpleNamespace(
                            name=cand_name, warp_fn=warp.warp_points,
                            work_dir=cand_work,
                        ))
                if warps:
                    transfer_warp_candidates = warps
                    transfer_warp_fn = warps[0].warp_fn
                    print("[PartTransfer] OAReg deformed field ready — replaces "
                          "affine for demo→target keypoints (no TPS).")
                    for cand in warps:
                        try:
                            summarize_oareg_candidate(
                                cand.work_dir, cand.warp_fn, label=cand.name)
                        except Exception as e:
                            print(f"  [PartTransfer] summary failed for "
                                  f"{cand.name}: {e}")
                    try:
                        add_current_scene_cloud(viser_server, receiver,
                                                name="/target_traj/scene")
                        visualize_target_trajectories(
                            cleaned_traj_path, demo_query_points, viser_server,
                            part_warp_fn=transfer_warp_fn,
                            goal_warp_fn=goal_warp_fn,
                            affine_matrix=affine_matrix,
                            goal_warp_rigid=pcfg.goal_matching.rigidify_warp)
                    except Exception as e:
                        print(f"  [TargetTraj] could not draw: {e}")
                    try:
                        try:
                            from scripts.visualize_oareg_correspondences import (
                                render_oareg_correspondence_viz,
                            )
                        except ModuleNotFoundError:
                            viz_path = Path(__file__).resolve().parents[2] / \
                                "scripts" / "visualize_oareg_correspondences.py"
                            spec = importlib.util.spec_from_file_location(
                                "oareg_correspondence_viz", viz_path,
                            )
                            viz_mod = importlib.util.module_from_spec(spec)
                            spec.loader.exec_module(viz_mod)
                            render_oareg_correspondence_viz = \
                                viz_mod.render_oareg_correspondence_viz
                        viz_out, score_out = render_oareg_correspondence_viz(
                            work,
                            output_dir=os.path.join(work, "viz"),
                            threshold=getattr(
                                st_cfg, "oareg_source_sym_threshold", 0.12),
                        )
                        print(f"[PartTransfer] Saved OAReg correspondence viz: "
                              f"{viz_out}")
                        print(f"[PartTransfer] Saved source symmetry scores: "
                              f"{score_out}")
                    except Exception as viz_e:
                        print(f"[PartTransfer] OAReg correspondence viz skipped "
                              f"({viz_e})")
            except Exception as e:
                print(f"[PartTransfer] OAReg failed ({e}) — using affine instead.")
                transfer_warp_fn = None
                transfer_warp_candidates = [SimpleNamespace(
                    name="rigid", warp_fn=None)]

        # Where the robot's base sits in the tracker's world.  Loaded here, not
        # inside the grasp block: the control loop needs it too, and so does the
        # --skip-grasp path, which does not run that block at all.
        if pcfg.robot_base_to_world is not None:
            robot_base_to_world = np.load(
                pcfg.robot_base_to_world).astype(np.float64)
        else:
            robot_base_to_world = np.eye(4)
        T_world_to_base = np.linalg.inv(robot_base_to_world)

        if skip_grasp:
            # The object is ALREADY in the gripper.  Everything from here on —
            # tracking, the warp, BCSDM — only needs the object to be held, not
            # to have been picked up by this process, and the grasp phases are
            # the slow, interactive, hardware-touching part.  Skipping them is
            # what makes it practical to iterate on the transfer and the goal
            # warp, which is where the failures have actually been.
            print(f"\n{'=' * 60}")
            print("PHASES E-G: SKIPPED (--skip-grasp; object assumed held)")
            print(f"{'=' * 60}")
            # Still prime the tracker.  Normally this is stamped just before
            # GRASP_COMMAND, to catch the scene while it is still static; here
            # the equivalent moment is now, before the carry starts.
            if not receiver.mark_warmup_frame():
                print("  [warn] no warm-up frame — the tracker will prime on a "
                      "live flush, i.e. on frames that already show the object "
                      "displaced")
            else:
                print("  Marked the current view as the tracker's warm-up frame.")

            # Symmetry + reachability still have to be decided.  Skipping the
            # grasp does not make them go away: a symmetric part gives OAReg two
            # plausible handle alignments that send the mug to mirror-image
            # places, and the arm can only follow one of them from where it is
            # already holding.  Same sweep, one "grasp" — the current TCP pose.
            if not getattr(pcfg.grasp, "task_feasibility", False):
                print("  [Task feasibility] SKIPPED: grasp.task_feasibility is "
                      "false — the symmetric warp candidate is taken as "
                      f"generated ('{transfer_warp_candidates[0].name}'), not "
                      "checked against what the arm can carry.")
            elif len(transfer_warp_candidates) == 0:
                print("  [Task feasibility] SKIPPED: no warp candidates at all "
                      "(the OAReg part transfer produced none).")
            else:
                with _joint_lock:
                    q_held = _latest_joint_angles[0]
                if q_held is None:
                    print("  [Task feasibility] no JOINT_STATE yet — cannot "
                          "sweep from the held pose; keeping candidate "
                          f"'{transfer_warp_candidates[0].name}'")
                else:
                    print(f"\n  [Task feasibility] {len(transfer_warp_candidates)} "
                          f"OAReg candidate(s), swept from the held pose")
                    # Same obstacle set the grasp path scores against.  Without
                    # it every candidate reports pen=0.0 and the sweep's third
                    # tie-break is dead — which matters most exactly here: two
                    # mirror-image handle alignments are often BOTH reachable
                    # from the held pose, and then whether one of them drives
                    # the mug through the rack or the table is the discriminator
                    # left.  Built from the held pose so the arm's own points
                    # are filtered the same way.
                    _held_collision = build_collision_context(
                        pcfg, mv_data, object_masks, T_world_to_base, q_held,
                        label="held-pose collision tree")
                    # Collect the swept joint path when the inspector will be
                    # shown — that IS what the time slider animates, and it is
                    # the only way to SEE whether the arm can carry a candidate
                    # rather than trusting a reach fraction.
                    _held_viz = bool(getattr(pcfg.grasp, "task_viz", False)
                                     and viser_server is not None)
                    if not _held_viz:
                        print("  [Task feasibility] inspector OFF ("
                              + ("grasp.task_viz is false"
                                 if not getattr(pcfg.grasp, "task_viz", False)
                                 else "no viser server")
                              + ") — ranking only, no sliders.")
                    _held_best, _held_rows, _T_held = select_candidate_from_held_pose(
                        transfer_warp_candidates, q_held, robot_base_to_world,
                        T_world_to_base, pcfg, affine_matrix,
                        demo_query_points, cleaned_traj_path, goal_se3,
                        goal_warp_fn, collision=_held_collision,
                        task_ik_kwargs=_held_task_ik_kwargs(pcfg),
                        collect=_held_viz)
                    if _held_viz and any(r["error"] is None for r in _held_rows):
                        _picked = _inspect_held_candidates(
                            _held_rows, _T_held, q_held, pcfg, viser_server,
                            robot_base_to_world, T_world_to_base,
                            env_points_world=_env_points_world(
                                _held_collision, T_world_to_base),
                            ranked=_held_best)
                        if _picked is not None:
                            _held_best = _picked
                    if _held_best is None:
                        print("  [Task feasibility] every candidate failed to "
                              "roll out — keeping "
                              f"'{transfer_warp_candidates[0].name}'")
                    else:
                        if _held_best["reach"] < getattr(
                                pcfg.grasp, "task_min_reach_fraction", 1.0):
                            print(f"  [Task feasibility] WARNING: best candidate "
                                  f"'{_held_best['name']}' only reaches "
                                  f"{_held_best['reach']:.2f} of the path from "
                                  f"this pose — the carry will stop early.")
                        _gate = getattr(pcfg.grasp, "collision_max_pen_gate", None)
                        _pen = _held_best.get("max_pen", 0.0)
                        if _gate is not None and _pen > _gate:
                            # Warn, do not reject: with the object already held
                            # there is no alternative to fall back to — dropping
                            # the only survivor would leave nothing to carry.
                            print(f"  [Task feasibility] WARNING: best candidate "
                                  f"'{_held_best['name']}' pushes "
                                  f"{_pen * 1000:.1f} mm into the scene "
                                  f"(gate {_gate * 1000:.1f} mm) — the carry "
                                  f"path collides.")
                        transfer_warp_fn = _held_best["warp_fn"]
                        print(f"  [Task feasibility] selected "
                              f"'{_held_best['name']}'")
            if output_dir is not None:
                try:
                    def _sample_q():
                        with _joint_lock:
                            q = _latest_joint_angles[0]
                        return None if q is None else np.asarray(q, dtype=float)

                    def _sample_ee():
                        with _joint_lock:
                            q = _latest_joint_angles[0]
                        if q is None:
                            return None
                        return np.asarray(_compute_gripper_pose_world(
                            q, robot_base_to_world,
                            robot_type=getattr(pcfg, "robot_type", "piper"),
                            tcp_offset=pcfg.grasp.tcp_offset)).reshape(16)

                    session_recorder = SessionFrameRecorder(
                        receiver, os.path.join(output_dir, "session"),
                        samplers={"q": _sample_q, "ee_pose": _sample_ee})
                    # No grasp fields: there was no grasp this run, and writing
                    # a stale one from a cache would make the recording lie
                    # about what the arm did.
                    session_recorder.save_context(
                        target_keypoints=target_qp,
                        scale_factor=np.asarray(
                            [getattr(cam_config, "scale_factor", 1.0)]),
                    )
                    session_recorder.start()
                except Exception as e:
                    print(f"[Session] recorder not started: {e}")
                    session_recorder = None
        elif not pcfg.debug:
            # ── Check for cached grasp ────────────────────────────────────
            cached_grasp_path = os.path.join(output_dir, "selected_grasp.npz")
            if os.path.exists(cached_grasp_path):
                print(f"\n{'=' * 60}")
                print("PHASES E-G: Using cached grasp")
                print(f"{'=' * 60}")

                cached = np.load(cached_grasp_path, allow_pickle=True)

                # Same approach preview as the fresh-selection path.
                try:
                    if pcfg.robot_base_to_world is not None:
                        _b2w = np.load(pcfg.robot_base_to_world).astype(np.float64)
                    else:
                        _b2w = np.eye(4)
                    with _joint_lock:
                        q_now = _latest_joint_angles[0]
                    visualize_approach_path(
                        {"q_pregrasp": cached["q_pregrasp"],
                         "q_grasp": cached["q_grasp"],
                         "width": float(cached["width"])},
                        q_now, _b2w, viser_server,
                        robot_type=getattr(pcfg, "robot_type", "piper"),
                        tcp_offset=pcfg.grasp.tcp_offset,
                        mv_data=mv_data, receiver=receiver,
                        output_dir=output_dir,
                        open_margin=pcfg.grasp.approach_open_margin,
                        max_open=pcfg.grasp.approach_max_open,
                    )
                except Exception as e:
                    print(f"  [approach viz] failed: {type(e).__name__}: {e}")

                from poil.transport.messages.grasp_command_t import grasp_command_t
                msg = grasp_command_t()
                msg.timestamp_us = int(time.time() * 1e6)
                msg.position = cached["position"].tolist()
                msg.rotation = cached["rotation"].tolist()
                msg.width = float(cached["width"])
                msg.score = float(cached["score"])
                msg.n_arm_joints = len(cached["q_pregrasp"])
                msg.joint_angles_pregrasp = cached["q_pregrasp"].tolist()
                msg.joint_angles_grasp = cached["q_grasp"].tolist()
                # Stash the current (still-static) view to prime the tracker's
                # first window before the arm disturbs the object.  Checked,
                # because a silent failure here is invisible until the tracker
                # is already 100+ mm out and there is nothing in the log saying
                # why.
                if not receiver.mark_warmup_frame():
                    print("  [warn] no warm-up frame — the tracker will prime "
                          "on post-grasp frames")
                receiver._transport.publish("GRASP_COMMAND", msg.encode())
                print(f"  Published cached GRASP_COMMAND (score={msg.score:.4f})")
                print(f"  Loaded from {cached_grasp_path}")

                # Wait for GRASP_DONE
                from poil.transport.messages.grasp_done_t import grasp_done_t
                grasp_done_event = threading.Event()

                def _on_grasp_done_cached(channel, data):
                    try:
                        msg = grasp_done_t.decode(data)
                        print(f"  [GRASP_DONE] Received! success={msg.success}")
                        grasp_done_event.set()
                    except Exception:
                        pass

                receiver._transport.subscribe("GRASP_DONE", _on_grasp_done_cached)

                if viser_server is not None and not auto_start:
                    manual_confirm = threading.Event()
                    confirm_btn = viser_server.gui.add_button("Confirm Grasp Done")

                    @confirm_btn.on_click
                    def _on_manual(_):
                        manual_confirm.set()

                    while not grasp_done_event.is_set() and not manual_confirm.is_set():
                        time.sleep(0.2)
                    confirm_btn.remove()
                else:
                    # auto_start: just wait for GRASP_DONE from the controller,
                    # no button. Matches run_sim_pipeline.py behavior.
                    deadline = time.time() + 120.0
                    while not grasp_done_event.is_set() and time.time() < deadline:
                        time.sleep(0.1)
                    if not grasp_done_event.is_set():
                        print("  GRASP_DONE not received within 120s — continuing anyway.")

                if viser_server is not None:
                    try:
                        viser_server.scene.remove_by_name("/approach_viz")
                    except Exception:
                        pass

                print("  Grasp phase complete (cached).")

            else:
                # ── Full grasp pipeline (not cached) ──────────────────────

                # ── Phase E: Request grasps from AnyGrasp server ─────────
                print(f"\n{'=' * 60}")
                print("PHASE E: Request grasps from server")
                print(f"{'=' * 60}")

                if mv_data is None:
                    from poil.perception.pointcloud import load_multiview_data
                    mv_data = load_multiview_data(target_snapshot_dir)

                try:
                    # What AnyGrasp is shown.  "scene" hands it the whole
                    # table — its training distribution, and the only way its
                    # collision check has anything to collide with — and the
                    # grasp is picked near the object afterwards, by the same
                    # part-proximity filter that already runs below.  The
                    # server's world(z-up) -> camera(z-forward) conversion is
                    # applied to whatever cloud it receives, so nothing about
                    # the frame changes here.
                    _cloud_mode = getattr(pcfg.grasp, "cloud_mode", "object")
                    if _cloud_mode == "scene":
                        print(f"  Cloud mode: SCENE "
                              f"(bounds={pcfg.grasp.scene_bounds})")
                        grasp_cloud_masks = build_scene_masks(
                            mv_data, bounds=pcfg.grasp.scene_bounds,
                            object_masks=object_masks)
                    else:
                        grasp_cloud_masks = object_masks
                    grasp_data = request_grasps(
                        mv_data=mv_data,
                        object_masks=grasp_cloud_masks,
                        max_gripper_width=pcfg.grasp.max_gripper_width,
                        gripper_height=pcfg.grasp.gripper_height,
                        top_down_grasp=pcfg.grasp.top_down_grasp,
                        transport=receiver._transport,
                        timeout=pcfg.grasp.server_timeout,
                    )
                except TimeoutError as e:
                    print(f"\nERROR: {e}")
                    return

                n_grasps = grasp_data["num_grasps"]
                print(f"  Received {n_grasps} grasps from server")

                # Push the grasps along their own approach axis, once, here —
                # before IK, collision scoring, the viz and GRASP_COMMAND, so
                # every one of them sees the same target.  z_ee is the axis the
                # fingers travel along: R_ee = R_grasp @ R_GRASP_TO_EE.
                depth = float(getattr(pcfg.grasp, "depth_offset", 0.0) or 0.0)
                if depth and n_grasps > 0:
                    if getattr(pcfg, "robot_type", "piper") == "panda":
                        from poil.grasp.panda_kinematics import PandaKinematics as _K
                    else:
                        from realworld.piper_control import PiperKinematics as _K
                    R_all = np.asarray(grasp_data["rotations"], dtype=np.float64)
                    z_ee = np.einsum("nij,jk->nik", R_all,
                                     _K.R_GRASP_TO_EE)[:, :, 2]
                    grasp_data["translations"] = (
                        np.asarray(grasp_data["translations"], dtype=np.float64)
                        + depth * z_ee)
                    print(f"  Grasp depth offset: {depth * 1000:+.0f} mm along "
                          f"each grasp's approach axis")

                if n_grasps == 0:
                    print("\nERROR: Server returned no grasps.")
                    return

                # ── Phase F: Filter grasps by part proximity ─────────────
                print(f"\n{'=' * 60}")
                print("PHASE F: Filter grasps by part proximity")
                print(f"{'=' * 60}")

                part_cloud = build_part_cloud(mv_data, grasp_part_masks)

                keep_indices, best_idx = filter_grasps_by_part(
                    grasp_data,
                    part_cloud,
                    distance_threshold=pcfg.grasp.part_distance_threshold,
                    antipodal_weight=pcfg.grasp.antipodal_weight,
                )

                if len(keep_indices) == 0:
                    print("  No grasps passed filter.")
                    return

                # ── Phase F.5: IK feasibility check ──────────────────────
                print(f"\n{'=' * 60}")
                print("PHASE F.5: IK feasibility check")
                print(f"{'=' * 60}")

                with _joint_lock:
                    q_robot = _latest_joint_angles[0]
                if q_robot is not None:
                    print(f"  Using robot q as IK seed: {np.degrees(q_robot).round(1)}")
                else:
                    print("  No JOINT_STATE received — using midrange as IK seed")

                ik_debug_path = os.path.join(output_dir, "ik_debug.npz")
                np.savez(
                    ik_debug_path,
                    translations=grasp_data["translations"],
                    rotations=grasp_data["rotations"],
                    widths=grasp_data["widths"],
                    scores=grasp_data["scores"],
                    num_grasps=grasp_data["num_grasps"],
                    keep_indices=np.array(keep_indices),
                    T_world_to_base=T_world_to_base,
                    tcp_offset=pcfg.grasp.tcp_offset,
                    pregrasp_offset=pcfg.grasp.pregrasp_offset,
                    ik_polish=pcfg.grasp.ik_polish,
                    q_init=q_robot if q_robot is not None else np.array([]),
                )
                print(f"  Saved IK debug data → {ik_debug_path}")

                # Post-grasp task feasibility: synthetically roll out BCSDM on
                # the target keypoints (grasp-independent) to get the object's
                # world-frame motion, so check_ik_feasibility can require each
                # grasp to actually carry the object along the whole task path.
                task_motion = None
                task_rest_kp = None
                task_rollout_fn = None
                if getattr(pcfg.grasp, "task_feasibility", False):
                    t_task_prep0 = time.perf_counter()
                    task_mode = getattr(
                        pcfg.grasp, "task_feasibility_mode", "object_rollout")
                    print("  [Task feasibility] Rolling out BCSDM for post-grasp "
                          f"reachability ({task_mode})...")
                    try:
                        def _make_bcsdm_for_task():
                            bcsdm_cfg_task = SimpleNamespace(**vars(pcfg.bcsdm))
                            bcsdm_cfg_task.use_ransac = getattr(
                                pcfg.grasp, "task_use_ransac", False)
                            b, n, tqp = build_bcsdm_controller(
                                affine_matrix=affine_matrix,
                                demo_query_points=demo_query_points,
                                cleaned_traj_path=cleaned_traj_path,
                                bcsdm_cfg=bcsdm_cfg_task,
                                goal_se3=goal_se3,
                                goal_warp_fn=goal_warp_fn,
                                transfer_warp_fn=transfer_warp_fn,
                                goal_warp_rigid=pcfg.goal_matching.rigidify_warp,
                            )
                            return b, n, tqp

                        _bcsdm_pre, _n_ctrl, _tqp = _make_bcsdm_for_task()
                        task_rest_kp = _tqp[:_n_ctrl]  # control keypoints at rest
                        if task_mode == "robot_coupled":
                            def _factory():
                                return _bcsdm_pre
                            task_rollout_fn = make_robot_coupled_task_rollout(
                                _factory, _n_ctrl, _tqp,
                                dt=pcfg.grasp.task_rollout_dt,
                                max_steps=pcfg.grasp.task_rollout_max_steps,
                                stride=pcfg.grasp.task_stride,
                                damping=pcfg.grasp.task_robot_damping,
                                max_joint_vel=pcfg.grasp.task_robot_max_joint_vel,
                                collision_samples=pcfg.grasp.task_collision_samples,
                                bounded_dls=getattr(
                                    pcfg.grasp, "task_robot_bounded_dls", False),
                                orientation_weight=getattr(
                                    pcfg.grasp, "task_robot_orientation_weight", 1.0),
                                terminal_orientation_weight=getattr(
                                    pcfg.grasp, "task_robot_terminal_orientation_weight", None),
                                terminal_activation_distance=getattr(
                                    pcfg.grasp, "task_robot_terminal_activation_distance", 0.06),
                                qdot_smoothness_weight=getattr(
                                    pcfg.grasp, "task_robot_qdot_smoothness_weight", 0.0),
                                max_joint_accel=getattr(
                                    pcfg.grasp, "task_robot_max_joint_accel", None),
                            )
                            # Placeholder so check_ik_feasibility enables the
                            # task branch; each grasp returns its own task_motion.
                            task_motion = np.repeat(
                                np.eye(4)[None],
                                pcfg.grasp.task_rollout_max_steps + 1,
                                axis=0,
                            )[::max(1, pcfg.grasp.task_stride)]
                            print(f"    Robot-coupled path: max "
                                  f"{pcfg.grasp.task_rollout_max_steps} steps, "
                                  f"{len(task_motion)} sampled waypoints/grasp, "
                                  f"dt={pcfg.grasp.task_rollout_dt:.3f}, "
                                  f"qdot_max={pcfg.grasp.task_robot_max_joint_vel:.2f}rad/s, "
                                  f"min-reach={pcfg.grasp.task_min_reach_fraction:.2f}")
                        else:
                            _roll, _conv = rollout_bcsdm(
                                _bcsdm_pre, _n_ctrl, _tqp,
                                dt=pcfg.grasp.task_rollout_dt,
                                max_steps=pcfg.grasp.task_rollout_max_steps,
                            )
                            task_motion = object_motion_from_rollout(
                                _roll, stride=pcfg.grasp.task_stride,
                            )
                            print(f"    Object path: {len(_roll)} steps "
                                  f"({'converged' if _conv else 'max steps'}), "
                                  f"{len(task_motion)} IK waypoints/grasp, "
                                  f"min-reach={pcfg.grasp.task_min_reach_fraction:.2f}")
                    except Exception as e:
                        print(f"    [warn] task feasibility rollout failed: {e} — "
                              f"skipping task check.")
                        task_motion = None
                        task_rest_kp = None
                        task_rollout_fn = None
                    print(f"    [timing] task feasibility prep: "
                          f"{time.perf_counter() - t_task_prep0:.2f}s")

                # Tighter orientation for the task sweep: the object is held
                # rigidly, so a waypoint only counts if the arm keeps its
                # orientation too (the default ik() would trade it away).
                task_ik_kwargs = {
                    "rot_tol": float(np.radians(pcfg.grasp.task_rot_tol_deg)),
                    "pos_weight": pcfg.grasp.task_pos_weight,
                }
                if getattr(pcfg.grasp, "task_nullspace_weight", 0.0) > 0.0:
                    task_ik_kwargs["nullspace_weight"] = (
                        pcfg.grasp.task_nullspace_weight)
                if getattr(pcfg.grasp, "task_joint_limit_padding_deg", 0.0) > 0.0:
                    task_ik_kwargs["joint_limit_padding"] = float(np.radians(
                        pcfg.grasp.task_joint_limit_padding_deg))
                if getattr(pcfg.grasp, "task_freeze_limit_joints", False):
                    task_ik_kwargs["freeze_active_limit_joints"] = True
                if getattr(pcfg.grasp, "task_limit_avoid_weight", 0.0) > 0.0:
                    task_ik_kwargs["limit_avoid_weight"] = (
                        pcfg.grasp.task_limit_avoid_weight)
                    task_ik_kwargs["limit_avoid_margin"] = float(np.radians(
                        pcfg.grasp.task_limit_avoid_margin_deg))

                # Environment-collision metric for the post-grasp path: build a
                # KDTree of the scene (minus the grasped object) in base frame.
                # Only meaningful when the task sweep runs (task_motion is set).
                collision = None
                if task_motion is not None:
                    collision = build_collision_context(
                        pcfg, mv_data, object_masks, T_world_to_base, q_robot)

                # Environment obstacle points in WORLD frame for the task-viz
                # inspector (the tree stores them in base frame).
                env_points_world = None
                if collision is not None:
                    try:
                        _bp = np.asarray(collision["tree"].data)
                        _Tb2w = np.linalg.inv(T_world_to_base)
                        env_points_world = (_Tb2w[:3, :3] @ _bp.T).T + _Tb2w[:3, 3]
                    except Exception:
                        env_points_world = None

                t_ik0 = time.perf_counter()
                feasible_grasps, rejected_grasps = check_ik_feasibility(
                    grasp_data, keep_indices, T_world_to_base,
                    tcp_offset=pcfg.grasp.tcp_offset,
                    pregrasp_offset=pcfg.grasp.pregrasp_offset,
                    ik_polish=pcfg.grasp.ik_polish,
                    q_init=q_robot,
                    robot_type=getattr(pcfg, "robot_type", "piper"),
                    task_motion=task_motion,
                    task_min_reach=pcfg.grasp.task_min_reach_fraction,
                    store_task_path=getattr(pcfg.grasp, "task_viz", False),
                    task_ik_kwargs=task_ik_kwargs,
                    collision=collision,
                    collision_max_pen_gate=pcfg.grasp.collision_max_pen_gate,
                    task_rollout_fn=task_rollout_fn,
                    return_rejected=True,
                )
                print(f"  [timing] IK/task feasibility total: "
                      f"{time.perf_counter() - t_ik0:.2f}s")

                def _task_candidate_score(feas, rej):
                    pool = feas if feas else rej
                    if not pool:
                        return (-1, -np.inf, -np.inf, -np.inf)
                    best = sorted(
                        pool,
                        key=lambda g: (
                            -g.get("task_reach_fraction", 0.0),
                            g.get("task_final_median_dist", np.inf),
                            g.get("task_max_penetration", 0.0),
                            -g.get("score", 0.0),
                        ),
                    )[0]
                    return (
                        1 if feas else 0,
                        best.get("task_reach_fraction", 0.0),
                        -best.get("task_final_median_dist", np.inf),
                        -best.get("task_max_penetration", 0.0),
                    )

                def _annotate_task_candidate(items, cand_name, cand_motion,
                                             cand_rest_kp, cand_rollout_fn):
                    for item in items:
                        item["oareg_candidate"] = cand_name
                        item["task_motion"] = cand_motion
                        item["task_rest_kp"] = cand_rest_kp
                        item["task_rollout_fn"] = cand_rollout_fn
                    return items

                _annotate_task_candidate(
                    feasible_grasps, transfer_warp_candidates[0].name,
                    task_motion, task_rest_kp, task_rollout_fn)
                _annotate_task_candidate(
                    rejected_grasps, transfer_warp_candidates[0].name,
                    task_motion, task_rest_kp, task_rollout_fn)

                # For symmetric parts, OAReg may converge to multiple plausible
                # local handle alignments. Evaluate each candidate through the
                # same task-feasibility gate.  In object_rollout mode this gives
                # one object path per mapping; in robot_coupled mode each grasp
                # still owns its own robot-projected rollout.
                if getattr(pcfg.grasp, "task_feasibility", False) \
                        and len(transfer_warp_candidates) > 1:
                    cand_results = [{
                        "name": transfer_warp_candidates[0].name,
                        "warp_fn": transfer_warp_candidates[0].warp_fn,
                        "feasible": feasible_grasps,
                        "rejected": rejected_grasps,
                        "task_motion": task_motion,
                        "task_rest_kp": task_rest_kp,
                        "task_rollout_fn": task_rollout_fn,
                        "score": _task_candidate_score(
                            feasible_grasps, rejected_grasps),
                    }]
                    print("  [PartTransfer] Evaluating OAReg candidates through "
                          f"{getattr(pcfg.grasp, 'task_feasibility_mode', 'object_rollout')} "
                          "task feasibility...")
                    for cand in transfer_warp_candidates[1:]:
                        print(f"  [PartTransfer] Candidate '{cand.name}'")
                        cand_task_motion = None
                        cand_task_rest_kp = None
                        cand_task_rollout_fn = None
                        try:
                            bcsdm_cfg_task = SimpleNamespace(**vars(pcfg.bcsdm))
                            bcsdm_cfg_task.use_ransac = getattr(
                                pcfg.grasp, "task_use_ransac", False)
                            _bcsdm_pre, _n_ctrl, _tqp = build_bcsdm_controller(
                                affine_matrix=affine_matrix,
                                demo_query_points=demo_query_points,
                                cleaned_traj_path=cleaned_traj_path,
                                bcsdm_cfg=bcsdm_cfg_task,
                                goal_se3=goal_se3,
                                goal_warp_fn=goal_warp_fn,
                                transfer_warp_fn=cand.warp_fn,
                                goal_warp_rigid=pcfg.goal_matching.rigidify_warp,
                            )
                            cand_task_rest_kp = _tqp[:_n_ctrl]

                            if getattr(pcfg.grasp, "task_feasibility_mode",
                                       "object_rollout") == "robot_coupled":
                                def _factory(_b=_bcsdm_pre):
                                    return _b

                                cand_task_rollout_fn = make_robot_coupled_task_rollout(
                                    _factory, _n_ctrl, _tqp,
                                    dt=pcfg.grasp.task_rollout_dt,
                                    max_steps=pcfg.grasp.task_rollout_max_steps,
                                    stride=pcfg.grasp.task_stride,
                                    damping=pcfg.grasp.task_robot_damping,
                                    max_joint_vel=pcfg.grasp.task_robot_max_joint_vel,
                                    collision_samples=pcfg.grasp.task_collision_samples,
                                    bounded_dls=getattr(
                                        pcfg.grasp, "task_robot_bounded_dls", False),
                                    orientation_weight=getattr(
                                        pcfg.grasp, "task_robot_orientation_weight", 1.0),
                                    terminal_orientation_weight=getattr(
                                        pcfg.grasp, "task_robot_terminal_orientation_weight", None),
                                    terminal_activation_distance=getattr(
                                        pcfg.grasp, "task_robot_terminal_activation_distance", 0.06),
                                    qdot_smoothness_weight=getattr(
                                        pcfg.grasp, "task_robot_qdot_smoothness_weight", 0.0),
                                    max_joint_accel=getattr(
                                        pcfg.grasp, "task_robot_max_joint_accel", None),
                                )
                                cand_task_motion = np.repeat(
                                    np.eye(4)[None],
                                    pcfg.grasp.task_rollout_max_steps + 1,
                                    axis=0,
                                )[::max(1, pcfg.grasp.task_stride)]
                            else:
                                _roll, _conv = rollout_bcsdm(
                                    _bcsdm_pre, _n_ctrl, _tqp,
                                    dt=pcfg.grasp.task_rollout_dt,
                                    max_steps=pcfg.grasp.task_rollout_max_steps,
                                )
                                cand_task_motion = object_motion_from_rollout(
                                    _roll, stride=pcfg.grasp.task_stride,
                                )
                                print(f"    Object path: {len(_roll)} steps "
                                      f"({'converged' if _conv else 'max steps'}), "
                                      f"{len(cand_task_motion)} IK waypoints/grasp")
                            t_cand0 = time.perf_counter()
                            cand_feas, cand_rej = check_ik_feasibility(
                                grasp_data, keep_indices, T_world_to_base,
                                tcp_offset=pcfg.grasp.tcp_offset,
                                pregrasp_offset=pcfg.grasp.pregrasp_offset,
                                ik_polish=pcfg.grasp.ik_polish,
                                q_init=q_robot,
                                robot_type=getattr(pcfg, "robot_type", "piper"),
                                task_motion=cand_task_motion,
                                task_min_reach=(
                                    pcfg.grasp.task_min_reach_fraction),
                                store_task_path=getattr(
                                    pcfg.grasp, "task_viz", False),
                                task_ik_kwargs=task_ik_kwargs,
                                collision=collision,
                                collision_max_pen_gate=(
                                    pcfg.grasp.collision_max_pen_gate),
                                task_rollout_fn=cand_task_rollout_fn,
                                return_rejected=True,
                            )
                            _annotate_task_candidate(
                                cand_feas, cand.name, cand_task_motion,
                                cand_task_rest_kp, cand_task_rollout_fn)
                            _annotate_task_candidate(
                                cand_rej, cand.name, cand_task_motion,
                                cand_task_rest_kp, cand_task_rollout_fn)
                            cand_score = _task_candidate_score(
                                cand_feas, cand_rej)
                            print(f"    [PartTransfer] '{cand.name}': "
                                  f"{len(cand_feas)} feasible, "
                                  f"{len(cand_rej)} rejected "
                                  f"({time.perf_counter() - t_cand0:.2f}s)")
                            cand_results.append({
                                "name": cand.name,
                                "warp_fn": cand.warp_fn,
                                "feasible": cand_feas,
                                "rejected": cand_rej,
                                "task_motion": cand_task_motion,
                                "task_rest_kp": cand_task_rest_kp,
                                "task_rollout_fn": cand_task_rollout_fn,
                                "score": cand_score,
                            })
                        except Exception as e:
                            print(f"    [warn] candidate '{cand.name}' failed: {e}")

                    selected = max(cand_results, key=lambda r: r["score"])
                    transfer_warp_fn = selected["warp_fn"]
                    all_feasible = []
                    all_rejected = []
                    for r in cand_results:
                        all_feasible.extend(r["feasible"])
                        all_rejected.extend(r["rejected"])
                    feasible_grasps = all_feasible
                    rejected_grasps = all_rejected
                    task_motion = selected["task_motion"]
                    task_rest_kp = selected["task_rest_kp"]
                    task_rollout_fn = selected["task_rollout_fn"]
                    print(f"  [PartTransfer] Selected OAReg candidate "
                          f"'{selected['name']}' score={selected['score']}")
                    print(f"  [PartTransfer] Viser pool includes all OAReg "
                          f"candidates: {len(feasible_grasps)} feasible, "
                          f"{len(rejected_grasps)} rejected total")

                # Set when the fallback below already got an explicit go-ahead,
                # so Phase G doesn't ask for the same confirmation twice.
                fallback_auto_select = False

                if not feasible_grasps:
                    print("  No IK-feasible grasps found.")
                    # Don't die: let the user inspect WHY in viser. Show the
                    # rejected attempts that got furthest along the task path
                    # (the robot freezes at the waypoint where IK broke).
                    rej = sorted(rejected_grasps,
                                 key=lambda g: g.get("task_reach_fraction", 0.0),
                                 reverse=True)
                    if rej:
                        b = rej[0]
                        n_task = len(task_motion) if task_motion is not None else 0
                        print(f"  Best rejected: grasp #{b['index']} "
                              f"reason={b.get('reject_reason', '?')} reach="
                              f"{b.get('task_reach_fraction', 0.0):.2f} "
                              f"({b.get('task_n_reached', 0)}/{n_task} waypoints)")
                        # Reach distribution across all rejected attempts, so the
                        # per-grasp variation is visible without dragging viser.
                        # Uniform values here ⇒ a grasp-independent trajectory
                        # wall; a spread ⇒ grasp-dependent reachability.
                        reaches = np.array([g.get("task_n_reached", 0) for g in rej])
                        reasons = {}
                        for g in rej:
                            reasons[g.get("reject_reason", "?")] = \
                                reasons.get(g.get("reject_reason", "?"), 0) + 1
                        vals, cnts = np.unique(reaches, return_counts=True)
                        hist = "  ".join(f"{v}:{c}" for v, c in zip(vals, cnts))
                        print(f"  Reject reasons: {reasons}")
                        print(f"  task_n_reached across {len(rej)} rejects "
                              f"(min={reaches.min()} max={reaches.max()} "
                              f"mean={reaches.mean():.1f}) -> waypoint:count  {hist}")
                    rej_viz = [g for g in rej if g.get("task_qs")]

                    # ── Fallback: run the furthest-reaching rejected grasp ────
                    # A reject is still *executable* if it has both IK solutions,
                    # which task_reach / collision rejects do (pregrasp_ik and
                    # grasp_ik never got that far). Ranked by how much of the
                    # carry path it covered before IK broke; ties go to the least
                    # penetration, then the AnyGrasp score.
                    run_fallback = (run_best_rejected
                                    or getattr(pcfg.grasp, "run_best_rejected", False))
                    runnable = [g for g in rej
                                if g.get("q_pregrasp") is not None
                                and g.get("q_grasp") is not None]
                    runnable.sort(key=lambda g: (-g.get("task_reach_fraction", 0.0),
                                                 g.get("task_max_penetration", 0.0),
                                                 -g.get("score", 0.0)))
                    picked = None
                    picked_confirmed = False
                    if run_fallback and not runnable:
                        print("  [fallback] run_best_rejected is on, but no reject "
                              "has both IK solutions (all pregrasp_ik / grasp_ik) "
                              "— nothing executable.")
                    elif run_fallback:
                        if auto_start or viser_server is None or not rej_viz:
                            picked = runnable[0]
                            picked_confirmed = auto_start
                        else:
                            print(f"  [fallback] run_best_rejected: Accept a grasp in "
                                  f"the inspector to RUN it (best-reaching first), or "
                                  f"Skip to abort. {len(rej_viz)} inspectable.")
                            picked = visualize_task_feasibility_interactive(
                                rej_viz, grasp_data, task_motion, task_rest_kp,
                                T_world_to_base, viser_server=viser_server,
                                robot_base_to_world=robot_base_to_world,
                                robot_type=getattr(pcfg, "robot_type", "piper"),
                                tcp_offset=pcfg.grasp.tcp_offset, auto_select=False,
                                env_points_world=env_points_world,
                                pen_gate=pcfg.grasp.collision_max_pen_gate,
                            )
                            if picked is not None and (picked.get("q_pregrasp") is None
                                                       or picked.get("q_grasp") is None):
                                print("  [fallback] that grasp has no IK solution to "
                                      "execute — aborting.")
                                picked = None
                            picked_confirmed = picked is not None
                            if picked is None:
                                print("  [fallback] skipped — nothing will be run.")

                    if picked is not None:
                        n_task = len(task_motion) if task_motion is not None else 0
                        n_reach = picked.get("task_n_reached", 0)
                        print("\n  " + "!" * 60)
                        print(f"  [fallback] RUNNING A REJECTED GRASP: #{picked['index']} "
                              f"reason={picked.get('reject_reason', '?')}")
                        print(f"  It carries the object to waypoint {n_reach}/{n_task} "
                              f"(reach {picked.get('task_reach_fraction', 0.0):.2f}, "
                              f"max pen {picked.get('task_max_penetration', 0.0) * 1e3:.1f}mm). "
                              f"The path is UNREACHABLE past there — expect the arm to "
                              f"stall at that waypoint rather than finish the task.")
                        print("  " + "!" * 60 + "\n")
                        # Hand it to the normal path: the cost re-ranking below is
                        # a no-op on a single grasp, and Phase G publishes it.
                        feasible_grasps = [picked]
                        fallback_auto_select = picked_confirmed
                    else:
                        if auto_start:
                            # Unattended: don't block on a GUI nobody is watching.
                            print("  [auto] skipping interactive inspection (auto_start).")
                        elif viser_server is not None and task_motion is not None and rej_viz:
                            print(f"  [debug] Inspecting {len(rej_viz)} rejected grasps in "
                                  f"viser (task sweep freezes where IK breaks). "
                                  f"'Skip All' or Ctrl-C to exit.")
                            visualize_task_feasibility_interactive(
                                rej_viz, grasp_data, task_motion, task_rest_kp,
                                T_world_to_base, viser_server=viser_server,
                                robot_base_to_world=robot_base_to_world,
                                robot_type=getattr(pcfg, "robot_type", "piper"),
                                tcp_offset=pcfg.grasp.tcp_offset, auto_select=False,
                                env_points_world=env_points_world,
                                pen_gate=pcfg.grasp.collision_max_pen_gate,
                            )
                        elif viser_server is not None:
                            print("  [debug] Keeping viser alive for inspection. "
                                  "Ctrl-C to exit.")
                            try:
                                while True:
                                    time.sleep(1.0)
                            except KeyboardInterrupt:
                                pass
                        if not run_fallback:
                            print("  (pass --run-best-rejected to execute the "
                                  "furthest-reaching rejected grasp instead of "
                                  "aborting here.)")
                        return

                # Re-rank the IK-feasible grasps by the configured grasp cost so
                # the auto-selected feasible_grasps[0] is the best one. IK
                # feasibility already guarantees reachability, so the cost only
                # decides *which* reachable grasp to take:
                #   "score"            — AnyGrasp score (default, no re-rank)
                #   "antipodal"        — blend score + force-closure antipodal
                #   "home_orientation" — least gripper rotation from the home pose
                #                        (minimal wrist reorientation → more limit
                #                        margin, "go there moving the least")
                cost_mode = pcfg.grasp.selection_cost
                robot_type = getattr(pcfg, "robot_type", "piper")
                if cost_mode == "antipodal" and len(feasible_grasps) > 1:
                    w_anti = pcfg.grasp.antipodal_weight
                    fidx = [fg["index"] for fg in feasible_grasps]
                    anti = antipodal_scores(grasp_data, fidx, part_cloud)
                    sc = np.array([fg["score"] for fg in feasible_grasps])
                    blended = (1.0 - w_anti) * _norm01(sc) + w_anti * anti
                    order = np.argsort(-blended)
                    feasible_grasps = [feasible_grasps[i] for i in order]
                    print(f"  Grasp cost (antipodal w={w_anti:.2f}): top "
                          f"score={feasible_grasps[0]['score']:.3f} "
                          f"antipodal={anti[order[0]]:.3f}")
                elif cost_mode in ("home_orientation", "home_jointspace") \
                        and len(feasible_grasps) > 1:
                    if robot_type != "panda":
                        print(f"  [warn] selection_cost={cost_mode} needs panda "
                              f"(robot_type={robot_type}); keeping score order.")
                    else:
                        from poil.grasp.panda_kinematics import PandaKinematics
                        kin = PandaKinematics()
                        if cost_mode == "home_jointspace":
                            # Execution swings home -> q_grasp in JOINT space, so
                            # the joint-distance to home is the actual travel (and
                            # staying near home keeps every joint off its limit).
                            qh = kin.Q_HOME
                            cost = np.array([
                                float(np.linalg.norm(np.asarray(fg["q_grasp"], float) - qh))
                                for fg in feasible_grasps])
                            order = np.argsort(cost)
                            feasible_grasps = [feasible_grasps[i] for i in order]
                            print(f"  Grasp cost (home_jointspace): top "
                                  f"{cost[order[0]]:.2f} rad from home "
                                  f"(feasible range {cost.min():.2f}-{cost.max():.2f})")
                        else:  # home_orientation
                            R_home = kin.ee_pose(kin.Q_HOME)[:3, :3]

                            def _home_angle(fg):
                                R = kin.ee_pose(np.asarray(fg["q_grasp"], float))[:3, :3]
                                cos = (np.trace(R_home.T @ R) - 1.0) / 2.0
                                return float(np.arccos(np.clip(cos, -1.0, 1.0)))

                            cost = np.array([_home_angle(fg) for fg in feasible_grasps])
                            order = np.argsort(cost)
                            feasible_grasps = [feasible_grasps[i] for i in order]
                            print(f"  Grasp cost (home_orientation): top gripper "
                                  f"{np.degrees(cost[order[0]]):.1f}° from home "
                                  f"(feasible range "
                                  f"{np.degrees(cost.min()):.0f}-{np.degrees(cost.max()):.0f}°)")
                elif cost_mode == "task" and len(feasible_grasps) > 1:
                    if task_motion is None:
                        print("  [warn] selection_cost=task needs "
                              "task_feasibility=True; keeping score order.")
                    else:
                        # All survivors already follow >= task_min_reach of the
                        # path; rank by how much of it they reach, then by the
                        # worst manipulability along it (farther from singularity
                        # = more robust to tracking/pose error at deploy time).
                        feasible_grasps.sort(
                            key=lambda fg: (fg.get("task_reach_fraction", 0.0),
                                            fg.get("task_min_manip", 0.0)),
                            reverse=True,
                        )
                        top = feasible_grasps[0]
                        print(f"  Grasp cost (task): top reach="
                              f"{top.get('task_reach_fraction', 0.0):.2f} "
                              f"min_manip={top.get('task_min_manip', 0.0):.4f}")
                elif cost_mode == "collision" and len(feasible_grasps) > 1:
                    if collision is None:
                        print("  [warn] selection_cost=collision needs "
                              "collision_check=True + task_feasibility=True; "
                              "keeping score order.")
                    else:
                        # Prefer the grasp whose post-grasp path stays clearest of
                        # the environment: least arc-length-weighted penetration,
                        # tie-broken by higher AnyGrasp score.
                        feasible_grasps.sort(
                            key=lambda fg: (fg.get("task_collision_cost", 0.0),
                                            -fg.get("score", 0.0)),
                        )
                        top = feasible_grasps[0]
                        print(f"  Grasp cost (collision): top cost="
                              f"{top.get('task_collision_cost', 0.0):.4f} "
                              f"max_pen={top.get('task_max_penetration', 0.0)*1e3:.1f}mm "
                              f"in-collision={top.get('task_collision_frac', 0.0)*100:.0f}% "
                              f"of path")

                # ── Phase G: Grasp selection + execution ─────────────────
                print(f"\n{'=' * 60}")
                print("PHASE G: Grasp selection & execution")
                print(f"{'=' * 60}")

                feasible_indices = [fg["index"] for fg in feasible_grasps]
                if viser_server is not None:
                    visualize_grasps(
                        mv_data, object_masks, part_cloud,
                        grasp_data, feasible_indices, feasible_grasps[0]["index"],
                        viser_server=viser_server,
                    )

                # When the task check ran, browse+select with the interactive
                # grasp-idx / time-idx sweep inspector; otherwise the plain
                # Next-button selector.
                if task_motion is not None and task_rest_kp is not None \
                        and getattr(pcfg.grasp, "task_viz", False):
                    selected_grasp = visualize_task_feasibility_interactive(
                        feasible_grasps, grasp_data, task_motion, task_rest_kp,
                        T_world_to_base, viser_server=viser_server,
                        robot_base_to_world=robot_base_to_world,
                        robot_type=getattr(pcfg, "robot_type", "piper"),
                        tcp_offset=pcfg.grasp.tcp_offset,
                        auto_select=auto_start or fallback_auto_select,
                        env_points_world=env_points_world,
                        pen_gate=pcfg.grasp.collision_max_pen_gate,
                    )
                else:
                    selected_grasp = _select_grasp_interactive(
                        feasible_grasps, grasp_data, viser_server,
                        robot_base_to_world=robot_base_to_world,
                        robot_type=getattr(pcfg, "robot_type", "piper"),
                        auto_select=auto_start or fallback_auto_select,
                    )

                if selected_grasp is None:
                    print("  Grasp selection cancelled.")
                    return

                # Approach preview: current gripper pose + the reach/approach
                # pose sequence as forks, over the snapshot cloud.
                try:
                    with _joint_lock:
                        q_now = _latest_joint_angles[0]
                    visualize_approach_path(
                        selected_grasp, q_now, robot_base_to_world,
                        viser_server,
                        robot_type=getattr(pcfg, "robot_type", "piper"),
                        tcp_offset=pcfg.grasp.tcp_offset,
                        mv_data=mv_data, receiver=receiver,
                        output_dir=output_dir,
                        open_margin=pcfg.grasp.approach_open_margin,
                        max_open=pcfg.grasp.approach_max_open,
                    )
                except Exception as e:
                    print(f"  [approach viz] failed: {type(e).__name__}: {e}")

            # Publish GRASP_COMMAND once
                # Save selected grasp for re-use
                np.savez(
                    cached_grasp_path,
                    position=selected_grasp["pos_world"],
                    rotation=grasp_data["rotations"][selected_grasp["index"]].flatten(),
                    width=selected_grasp["width"],
                    score=selected_grasp["score"],
                    q_pregrasp=selected_grasp["q_pregrasp"],
                    q_grasp=selected_grasp["q_grasp"],
                )
                print(f"  Saved grasp → {cached_grasp_path}")

                # ── Grasp-debug dump ──────────────────────────────────────
                # The two questions a failed grasp raises are "what cloud did
                # AnyGrasp actually see" and "was the executed grasp anywhere
                # near the object" — and neither is answerable from the logs,
                # which only report counts.  The server's --viser view shows the
                # cloud live but saves nothing, and by the time a sweep pose has
                # failed the server has moved on.  This writes both, plus every
                # candidate and which gate each one died at, so a pose can be
                # inspected after the fact.
                try:
                    # build_part_cloud returns a PointCloud3D, not an array —
                    # the XYZ live on .points.  (The first cut of this dump
                    # called len() on the object; the try/except swallowed the
                    # TypeError, so the sweep ran fine and simply wrote nothing.)
                    _dbg_full = np.asarray(
                        build_part_cloud(mv_data, grasp_cloud_masks).points,
                        dtype=np.float32)
                    _dbg_n = len(_dbg_full)
                    # cloud_mode: scene sends the whole workspace, which is a
                    # few hundred thousand points per pose.  Cap what gets
                    # written: this file is for looking at, and the renderer
                    # subsamples anyway.  Deterministic so two poses are
                    # comparable.
                    _dbg_cloud = _dbg_full
                    if _dbg_n > 200000:
                        _rs = np.random.default_rng(0).choice(
                            _dbg_n, 200000, replace=False)
                        _dbg_cloud = _dbg_full[_rs]
                    _dbg_path = os.path.join(output_dir, "grasp_debug.npz")
                    np.savez_compressed(
                        _dbg_path,
                        cloud_to_server=_dbg_cloud.astype(np.float32),
                        part_cloud=np.asarray(part_cloud.points, dtype=np.float32),
                        cloud_mode=np.array(_cloud_mode),
                        cloud_n_total=np.array(_dbg_n),
                        translations=np.asarray(grasp_data["translations"]),
                        rotations=np.asarray(grasp_data["rotations"]),
                        widths=np.asarray(grasp_data["widths"]),
                        scores=np.asarray(grasp_data["scores"]),
                        keep_indices=np.asarray(keep_indices, dtype=np.int64),
                        feasible_indices=np.asarray(
                            [g["index"] for g in feasible_grasps], dtype=np.int64),
                        selected_index=np.array(selected_grasp["index"]),
                        selected_pos_world=np.asarray(selected_grasp["pos_world"]),
                        T_world_to_base=np.asarray(T_world_to_base),
                        tcp_offset=np.array(pcfg.grasp.tcp_offset),
                    )
                    # Distance to the PART, not to the whole-scene centroid: with
                    # cloud_mode: scene that centroid is the middle of the table.
                    _pc = np.asarray(part_cloud.points, dtype=np.float64)
                    _d = np.linalg.norm(
                        np.asarray(grasp_data["translations"])
                        - _pc.mean(axis=0), axis=1)
                    _sel = int(selected_grasp["index"])
                    print(f"  Saved grasp debug → {_dbg_path}  "
                          f"(cloud {_dbg_n} pts"
                          + (f", saved {len(_dbg_cloud)}" if len(_dbg_cloud) < _dbg_n else "")
                          + f", mode={_cloud_mode}, {len(_d)} candidates)")
                    print(f"    candidate distance to PART centroid: "
                          f"min {_d.min() * 1000:.0f} / median "
                          f"{np.median(_d) * 1000:.0f} / max {_d.max() * 1000:.0f} mm"
                          f"   SELECTED #{_sel} at {_d[_sel] * 1000:.0f} mm")
                except Exception as e:
                    print(f"  [grasp debug] dump failed: {type(e).__name__}: {e}")

                from poil.transport.messages.grasp_command_t import grasp_command_t
                msg = grasp_command_t()
                msg.timestamp_us = int(time.time() * 1e6)
                msg.position = selected_grasp["pos_world"].tolist()
                msg.rotation = grasp_data["rotations"][selected_grasp["index"]].flatten().tolist()
                msg.width = float(selected_grasp["width"])
                msg.score = float(selected_grasp["score"])
                msg.n_arm_joints = len(selected_grasp["q_pregrasp"])
                msg.joint_angles_pregrasp = selected_grasp["q_pregrasp"].tolist()
                msg.joint_angles_grasp = selected_grasp["q_grasp"].tolist()
                # Stash the current (still-static) view to prime the tracker's
                # first window before the arm disturbs the object.
                if not receiver.mark_warmup_frame():
                    print("  [warn] no warm-up frame — the tracker will prime "
                          "on post-grasp frames")

                # Start recording BEFORE the arm moves: the reach and the
                # gripper close are part of the result, and they happen before
                # the control loop (which records itself) exists.
                if output_dir is not None:
                    try:
                        def _sample_q():
                            with _joint_lock:
                                q = _latest_joint_angles[0]
                            return None if q is None else np.asarray(q)

                        from poil.pipeline.receiver_utils import (
                            _compute_gripper_pose_world,
                        )

                        def _sample_ee():
                            with _joint_lock:
                                q = _latest_joint_angles[0]
                            if q is None:
                                return None
                            T = _compute_gripper_pose_world(
                                q, robot_base_to_world,
                                robot_type=getattr(pcfg, "robot_type", "piper"),
                                tcp_offset=pcfg.grasp.tcp_offset)
                            return np.asarray(T).reshape(16)

                        session_recorder = SessionFrameRecorder(
                            receiver, os.path.join(output_dir, "session"),
                            samplers={"q": _sample_q, "ee_pose": _sample_ee})
                        session_recorder.save_context(
                            target_keypoints=target_qp,
                            grasp_position=selected_grasp["pos_world"],
                            grasp_rotation=grasp_data["rotations"][selected_grasp["index"]],
                            grasp_width=np.asarray([selected_grasp["width"]]),
                            q_pregrasp=selected_grasp["q_pregrasp"],
                            q_grasp=selected_grasp["q_grasp"],
                            scale_factor=np.asarray([getattr(cam_config, "scale_factor", 1.0)]),
                        )
                        session_recorder.start()
                    except Exception as e:
                        print(f"[Session] recorder not started: {e}")
                        session_recorder = None

                receiver._transport.publish("GRASP_COMMAND", msg.encode())
                print(f"  Published GRASP_COMMAND (score={selected_grasp['score']:.4f})")

                # Wait for GRASP_DONE from robot
                print("  Waiting for robot to execute grasp...")
                from poil.transport.messages.grasp_done_t import grasp_done_t
                grasp_done_event = threading.Event()

                def _on_grasp_done(channel, data):
                    try:
                        msg = grasp_done_t.decode(data)
                        print(f"  [GRASP_DONE] Received! success={msg.success}")
                        grasp_done_event.set()
                    except Exception as e:
                        print(f"  [GRASP_DONE] Decode error: {e}")

                receiver._transport.subscribe("GRASP_DONE", _on_grasp_done)

                if viser_server is not None and not auto_start:
                    manual_confirm = threading.Event()
                    confirm_btn = viser_server.gui.add_button("Confirm Grasp Done")

                    @confirm_btn.on_click
                    def _on_manual(_):
                        manual_confirm.set()

                    while not grasp_done_event.is_set() and not manual_confirm.is_set():
                        time.sleep(0.2)
                    confirm_btn.remove()
                else:
                    # auto_start: just wait for GRASP_DONE from the controller.
                    deadline = time.time() + 120.0
                    while not grasp_done_event.is_set() and time.time() < deadline:
                        time.sleep(0.1)
                    if not grasp_done_event.is_set():
                        print("  GRASP_DONE not received within 120s — continuing anyway.")

                # Clean up grasp visualization
                if viser_server is not None:
                    for name in ["/world", "/object", "/part", "/grasps", "/scene",
                                 "/grasp_selection", "/robot", "/robot_base",
                                 "/approach_viz"]:
                        try:
                            viser_server.scene.remove_by_name(name)
                        except Exception:
                            pass

                print("  Grasp phase complete.")
        else:
            print(f"\n{'=' * 60}")
            print("PHASES C-G: Skipped (debug mode — no grasp)")
            print(f"{'=' * 60}")

        # ── Phase H: Prepare BCSDM controller + tracker ─────────────────
        # MVTracker is reused from Phase 0 if available (just reset state).
        # Otherwise loaded fresh (e.g. when Phase 0 tracking was cached).
        print(f"\n{'=' * 60}")
        print("PHASE H: Prepare MVTracker + BCSDM controller")
        print(f"{'=' * 60}")

        if gt_object_pose_fn is not None:
            tracker = GTTrackerInterface(
                receiver=receiver,
                get_object_pose_fn=gt_object_pose_fn,
                inference_interval=pcfg.inference_interval,
            )
        else:
            tracker = TrackerInterface(
                receiver=receiver,
                checkpoint_path=pcfg.checkpoint if mvtracker is None else None,
                device=pcfg.device,
                inference_interval=pcfg.inference_interval,
                mvtracker=mvtracker,
                depth_z_min=pcfg.depth_z_min,
                center_scene=pcfg.tracker_center_scene,
                scene_offset=pcfg.tracker_scene_offset,
                rotation_bank_deg=pcfg.tracker_rotation_bank_deg,
            )

        bcsdm, n_control, target_qp = prepare_bcsdm_and_tracker_from_affine(
            affine_matrix=affine_matrix,
            demo_query_points=demo_query_points,
            cleaned_traj_path=cleaned_traj_path,
            tracker=tracker,
            config=cam_config,
            bcsdm_cfg=pcfg.bcsdm,
            demo_cfg=pcfg.demo,
            target_snapshot_dir=target_snapshot_dir,
            target_object_phrase=pcfg.target.object_phrase,
            precomputed_support_qp=support_qp,
            goal_se3=goal_se3,
            goal_warp_fn=goal_warp_fn,
            transfer_warp_fn=transfer_warp_fn,
            goal_warp_rigid=pcfg.goal_matching.rigidify_warp,
        )

        # ── Phase H.5: Visualize expected target trajectory ────────────
        print(f"\n{'=' * 60}")
        print("PHASE H.5: Visualize expected trajectory")
        print(f"{'=' * 60}")
        visualize_expected_trajectory(
            bcsdm=bcsdm,
            n_control=n_control,
            target_query_points=target_qp,
            viser_server=viser_server,
            output_dir=output_dir,
        )

        # ── Phase I: Tracking + control loop ─────────────────────────────
        print(f"\n{'=' * 60}")
        print("PHASE I: Tracking + control loop")
        print(f"{'=' * 60}")

        if pcfg.debug:
            # Debug mode: no robot, no LCM commands, velocity visualization
            run_debug_control_loop(
                tracker=tracker,
                bcsdm=bcsdm,
                n_control=n_control,
                config=cam_config,
                log_interval=pcfg.log_interval,
                viser_port=pcfg.port,
                viser_server=viser_server,
                auto_start=auto_start,
            )
        else:
            # Load robot base-to-world transform
            if pcfg.robot_base_to_world is not None:
                robot_base_to_world = np.load(pcfg.robot_base_to_world).astype(np.float64)
                print(f"[Robot] Loaded base-to-world from {pcfg.robot_base_to_world}")
            else:
                robot_base_to_world = np.eye(4)
                print("[Robot] Using identity base-to-world transform")

            run_control_loop(
                tracker=tracker,
                bcsdm=bcsdm,
                n_control=n_control,
                config=cam_config,
                robot_base_to_world=robot_base_to_world,
                log_interval=pcfg.log_interval,
                viser_port=pcfg.port,
                viser_server=viser_server,
                enable_predict=pcfg.enable_predict,
                auto_start=auto_start,
                robot_type=getattr(pcfg, "robot_type", "piper"),
                tcp_offset=getattr(pcfg.grasp, "tcp_offset", 0.0),
                overlay_video_path=(
                    os.path.join(output_dir, "tracked_overlay.mp4")
                    if output_dir is not None else None
                ),
                execution_log_path=(
                    os.path.join(output_dir, "execution_tracking_log.npz")
                    if output_dir is not None else None
                ),
            )

        if session_recorder is not None:
            session_recorder.stop()

        # ── Post-control: Transit to IDLE button ─────────────────────────
        if viser_server is not None and not pcfg.debug and not auto_exit:
            from poil.transport.messages.control_state_t import control_state_t

            print(f"\n{'=' * 60}")
            print("Control loop finished. Use viser button to transit robot to IDLE.")
            print(f"{'=' * 60}")

            idle_event = threading.Event()
            idle_btn = viser_server.gui.add_button("Transit to IDLE")

            @idle_btn.on_click
            def _on_idle_btn(_):
                msg = control_state_t()
                msg.timestamp_us = int(time.time() * 1e6)
                msg.command = "IDLE"
                receiver._transport.publish("CONTROL_STATE", msg.encode())
                print("[Pipeline] Sent CONTROL_STATE=IDLE to robot.")
                idle_event.set()

            idle_event.wait()
            idle_btn.remove()

    finally:
        # ── Phase J: Cleanup ─────────────────────────────────────────────
        print(f"\n{'=' * 60}")
        print("PHASE J: Cleanup")
        print(f"{'=' * 60}")
        receiver.stop()
        if viser_server is not None:
            viser_server.stop()
        print(f"[Done] Results saved to {output_dir}")


if __name__ == "__main__":
    main()

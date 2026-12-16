"""
Multi-view RGBD data loading and 3D point cloud construction with DINOv2 features.

Pipeline:
  1. Load multi-view data (RGB images, depth maps, camera parameters)
  2. Unproject masked depth pixels to 3D world coordinates
  3. Assign DINOv2 patch features to each 3D point
  4. Merge point clouds across views
"""

import json
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from PIL import Image

from poil.perception.dinov2_extractor import DINOv2Features


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class CameraView:
    """A single RGBD view with camera calibration."""
    view_idx: int
    rgb: Image.Image          # PIL RGB
    depth: np.ndarray         # (H, W) float32, meters
    intrinsic: np.ndarray     # (3, 3)
    extrinsic: np.ndarray     # (4, 4) world-to-camera


@dataclass
class MultiViewData:
    """Collection of RGBD views for one object."""
    views: List[CameraView]
    data_dir: str


@dataclass
class PointCloud3D:
    """3D point cloud with optional features and colors."""
    points: np.ndarray                      # (N, 3) world XYZ
    features: Optional[torch.Tensor] = None # (N, D) DINOv2 features
    colors: Optional[np.ndarray] = None     # (N, 3) RGB [0, 255]
    source_view: Optional[np.ndarray] = None  # (N,) view index
    region_name: Optional[str] = None


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_multiview_data(data_dir: str) -> MultiViewData:
    """
    Load multi-view RGBD data from a directory.

    Expected layout:
        data_dir/
        ├── rgb_0.png, rgb_1.png, ...
        ├── depth_0.npy, depth_1.npy, ...
        └── cameras.json

    cameras.json format:
        {
          "views": [
            {
              "intrinsic": [[fx, 0, cx], [0, fy, cy], [0, 0, 1]],
              "extrinsic": [[r00,r01,r02,tx], ...]  // 4x4 world-to-camera
            },
            ...
          ]
        }
    """
    cameras_path = os.path.join(data_dir, "cameras.json")
    with open(cameras_path, "r") as f:
        cam_data = json.load(f)

    views = []
    for i, view_info in enumerate(cam_data["views"]):
        rgb_path = os.path.join(data_dir, f"rgb_{i}.png")
        depth_path = os.path.join(data_dir, f"depth_{i}.npy")

        if not os.path.exists(rgb_path):
            print(f"  Warning: {rgb_path} not found, skipping view {i}")
            continue

        rgb = Image.open(rgb_path).convert("RGB")
        depth = np.load(depth_path).astype(np.float32)

        intrinsic = np.array(view_info["intrinsic"], dtype=np.float64)
        extrinsic = np.array(view_info["extrinsic"], dtype=np.float64)

        views.append(CameraView(
            view_idx=i,
            rgb=rgb,
            depth=depth,
            intrinsic=intrinsic,
            extrinsic=extrinsic,
        ))

    print(f"  Loaded {len(views)} views from {data_dir}")
    return MultiViewData(views=views, data_dir=data_dir)


# ---------------------------------------------------------------------------
# Unprojection
# ---------------------------------------------------------------------------

def unproject_depth(
    depth: np.ndarray,
    mask: np.ndarray,
    intrinsic: np.ndarray,
    extrinsic: np.ndarray,
    rgb: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """
    Unproject masked depth pixels to 3D world coordinates.

    Parameters
    ----------
    depth : (H, W) float32, meters
    mask : (H, W) bool — pixels to unproject
    intrinsic : (3, 3) camera intrinsic matrix
    extrinsic : (4, 4) world-to-camera extrinsic matrix
    rgb : (H, W, 3) uint8, optional

    Returns
    -------
    points_world : (N, 3)
    colors : (N, 3) or None
    """
    valid = mask.astype(bool) & (depth > 0)
    vs, us = np.where(valid)
    if len(vs) == 0:
        return np.zeros((0, 3), dtype=np.float64), None

    z = depth[vs, us].astype(np.float64)
    fx, fy = intrinsic[0, 0], intrinsic[1, 1]
    cx, cy = intrinsic[0, 2], intrinsic[1, 2]

    # Pixel to camera coordinates
    x_cam = (us.astype(np.float64) - cx) * z / fx
    y_cam = (vs.astype(np.float64) - cy) * z / fy
    pts_cam = np.stack([x_cam, y_cam, z], axis=-1)  # (N, 3)

    # Camera to world: X_world = E^{-1} @ [X_cam; 1]
    E_inv = np.linalg.inv(extrinsic)
    R_inv = E_inv[:3, :3]
    t_inv = E_inv[:3, 3]
    points_world = (R_inv @ pts_cam.T).T + t_inv  # (N, 3)

    colors = None
    if rgb is not None:
        colors = rgb[vs, us].astype(np.uint8)

    return points_world, colors


# ---------------------------------------------------------------------------
# DINOv2 feature assignment (pixel → patch)
# ---------------------------------------------------------------------------

def assign_dino_features(
    mask: np.ndarray,
    dino_features: DINOv2Features,
    crop_bbox: List[float],
    resize_to: int = 840,
) -> Optional[torch.Tensor]:
    """
    Assign DINOv2 patch features to masked pixels.

    For each pixel in mask, maps it to the DINOv2 patch grid and looks up
    the corresponding patch token feature.

    Parameters
    ----------
    mask : (H, W) bool — pixels that have valid depth & part membership
    dino_features : DINOv2Features from full-crop extraction
    crop_bbox : [x0, y0, x1, y1] the padded bbox used for the DINOv2 crop
    resize_to : int — the resize dimension used for DINOv2 (default 840)

    Returns
    -------
    features : (N, D) tensor where N = number of True pixels in mask
    """
    gh, gw = dino_features.patch_grid_shape
    x0, y0, x1, y1 = crop_bbox
    crop_w, crop_h = x1 - x0, y1 - y0
    patch_size = resize_to // gh  # typically 14

    vs, us = np.where(mask)
    if len(vs) == 0:
        return None

    # Map pixel (u, v) to crop-relative coordinates
    u_crop = (us - x0) / crop_w  # [0, 1] in crop space
    v_crop = (vs - y0) / crop_h

    # Map to patch grid indices
    patch_col = np.clip((u_crop * gw).astype(int), 0, gw - 1)
    patch_row = np.clip((v_crop * gh).astype(int), 0, gh - 1)
    patch_flat = patch_row * gw + patch_col  # (N,)

    # Map flat grid index to fg-only patch_tokens index
    if dino_features.fg_mask is not None:
        fg_flat = dino_features.fg_mask.reshape(-1).astype(bool)
        fg_indices = np.where(fg_flat)[0]

        # For each pixel's patch, find its index in the fg-only array
        # Use searchsorted for efficiency
        local_idx = np.searchsorted(fg_indices, patch_flat)
        local_idx = np.clip(local_idx, 0, len(fg_indices) - 1)
        valid = fg_indices[local_idx] == patch_flat

        # For background patches, find nearest foreground patch
        if not np.all(valid):
            bg_mask = ~valid
            bg_rows = patch_row[bg_mask]
            bg_cols = patch_col[bg_mask]

            # Build fg patch positions for kd-tree
            fg_rows = fg_indices // gw
            fg_cols = fg_indices % gw
            fg_positions = np.stack([fg_rows, fg_cols], axis=-1).astype(np.float64)

            bg_positions = np.stack([bg_rows, bg_cols], axis=-1).astype(np.float64)

            from scipy.spatial import KDTree
            tree = KDTree(fg_positions)
            _, nearest_fg = tree.query(bg_positions)
            local_idx[bg_mask] = nearest_fg

        features = dino_features.patch_tokens[local_idx]
    else:
        features = dino_features.patch_tokens[patch_flat]

    return features


# ---------------------------------------------------------------------------
# Build point cloud from a single view
# ---------------------------------------------------------------------------

# Relative depth jump that marks a discontinuity.  0.2 rather than the old
# 0.05: on this cell's ZED, measured 2026-08-25, the tight threshold removed
# NOTHING from the target clouds (the current depth model declines to guess at
# a boundary instead of smearing across it, so there are no flying pixels left
# to catch) while cutting up to 48% of a view from the sim-rendered DEMO, where
# the "discontinuity" it fires on is the true silhouette of a thin handle.
DEPTH_EDGE_REL_THRESHOLD = 0.20


def paste_crop_mask(mask, crop_bbox, shape):
    """Put a crop-space mask back on the full image grid.

    Grounding runs on a crop, so the masks it returns are in the crop's
    coordinates while depth is not.  Every consumer has to undo that, and when
    one of them forgot the failure was a shape mismatch several frames away
    from the cause — so it lives here, once.  A mask that is already full-size
    is returned untouched, which makes this safe to call unconditionally.
    """
    m = np.asarray(mask).astype(bool)
    H, W = shape
    if m.shape == (H, W):
        return m
    cx0, cy0 = int(crop_bbox[0]), int(crop_bbox[1])
    full = np.zeros((H, W), dtype=bool)
    h_end, w_end = min(cy0 + m.shape[0], H), min(cx0 + m.shape[1], W)
    full[cy0:h_end, cx0:w_end] = m[: h_end - cy0, : w_end - cx0]
    return full


def condition_mask(mask, depth, erosion_px=0,
                   depth_edge_rel_threshold=DEPTH_EDGE_REL_THRESHOLD):
    """Shrink a mask to the pixels whose depth can be trusted.

    The single place that decides this, because there is more than one caller
    that unprojects a mask and they must not drift apart: when they did, the
    part clouds got the conditioning and the support-keypoint clouds silently
    did not, so the same demo produced clean parts and anchors sitting on the
    background behind the object.

    Two filters for two failures.  Erosion is for a mask that overshoots the
    object's silhouette onto whatever is behind it — a RENDERED frame's problem,
    since its depth is exact and only the mask can be wrong.  The edge filter is
    for flying pixels, where the depth itself is interpolated across a
    discontinuity — a MEASURED frame's problem, and not this ZED's any more.
    """
    m = np.asarray(mask).astype(bool)
    if erosion_px > 0:
        m = erode_mask(m, erosion_px=int(erosion_px)).astype(bool)
    return m & filter_depth_edges(depth, rel_threshold=depth_edge_rel_threshold)


def build_view_pointcloud(
    view: CameraView,
    part_mask: np.ndarray,
    dino_features: Optional[DINOv2Features] = None,
    crop_bbox: Optional[List[float]] = None,
    region_name: Optional[str] = None,
    depth_edge_rel_threshold: float = DEPTH_EDGE_REL_THRESHOLD,
    erosion_px: int = 0,
) -> PointCloud3D:
    """
    Build a 3D point cloud for a single view's part mask.

    Parameters
    ----------
    view : CameraView
    part_mask : (H, W) bool — part pixels to include
    dino_features : DINOv2Features, optional — for feature assignment
    crop_bbox : [x0, y0, x1, y1], optional — DINOv2 crop bbox
    region_name : str, optional

    Returns
    -------
    PointCloud3D
    """
    rgb_np = np.asarray(view.rgb)

    # Reject flying pixels at depth discontinuities without shrinking the
    # mask interior. Replaces the old blanket morphological erosion, which
    # was thick enough to split thin structures (e.g. mug handle) into
    # disconnected clusters that downstream filtering would then drop.
    # Erosion and the edge filter answer different failures, so which one is
    # wanted depends on where the frame came from.  A RENDERED depth map has no
    # flying pixels — every pixel is exact — but the mask can overshoot the
    # silhouette by a pixel, and those pixels take the background's depth: on
    # this demo one handle view spans 398 mm because of it.  Erosion removes
    # exactly that.  A REAL frame fails the other way: this ZED returns no
    # depth at a boundary rather than a smeared one, so there is nothing for
    # the edge filter to catch and erosion only eats interior.
    clean_mask = condition_mask(
        part_mask, view.depth, erosion_px=erosion_px,
        depth_edge_rel_threshold=depth_edge_rel_threshold)

    points, colors = unproject_depth(
        depth=view.depth,
        mask=clean_mask,
        intrinsic=view.intrinsic,
        extrinsic=view.extrinsic,
        rgb=rgb_np,
    )

    features = None
    if dino_features is not None and crop_bbox is not None and len(points) > 0:
        # Mask of valid pixels (part_mask AND edge_keep AND depth > 0)
        valid_mask = clean_mask & (view.depth > 0)
        features = assign_dino_features(
            mask=valid_mask,
            dino_features=dino_features,
            crop_bbox=crop_bbox,
        )

    source_view = np.full(len(points), view.view_idx, dtype=np.int32)

    return PointCloud3D(
        points=points,
        features=features,
        colors=colors,
        source_view=source_view,
        region_name=region_name,
    )


# ---------------------------------------------------------------------------
# Merge point clouds
# ---------------------------------------------------------------------------

def merge_pointclouds(clouds: List[PointCloud3D]) -> PointCloud3D:
    """
    Concatenate multiple point clouds into one.

    Parameters
    ----------
    clouds : list of PointCloud3D

    Returns
    -------
    merged : PointCloud3D
    """
    if not clouds:
        return PointCloud3D(points=np.zeros((0, 3)))

    # Filter out empty clouds
    clouds = [c for c in clouds if len(c.points) > 0]
    if not clouds:
        return PointCloud3D(points=np.zeros((0, 3)))

    points = np.concatenate([c.points for c in clouds], axis=0)

    # Features
    has_features = all(c.features is not None for c in clouds)
    features = None
    if has_features:
        features = torch.cat([c.features for c in clouds], dim=0)

    # Colors
    has_colors = all(c.colors is not None for c in clouds)
    colors = None
    if has_colors:
        colors = np.concatenate([c.colors for c in clouds], axis=0)

    # Source views
    has_views = all(c.source_view is not None for c in clouds)
    source_view = None
    if has_views:
        source_view = np.concatenate([c.source_view for c in clouds], axis=0)

    region_name = clouds[0].region_name

    return PointCloud3D(
        points=points,
        features=features,
        colors=colors,
        source_view=source_view,
        region_name=region_name,
    )


# ---------------------------------------------------------------------------
# Mask erosion (removes noisy edge depth)
# ---------------------------------------------------------------------------

def erode_mask(mask: np.ndarray, erosion_px: int = 3) -> np.ndarray:
    """
    Erode a binary mask to remove edge pixels where depth is unreliable.

    Parameters
    ----------
    mask : (H, W) bool or uint8
    erosion_px : int — erosion kernel radius in pixels

    Returns
    -------
    eroded : (H, W) bool
    """
    if erosion_px <= 0:
        return mask.astype(bool)

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * erosion_px + 1, 2 * erosion_px + 1)
    )
    eroded = cv2.erode(mask.astype(np.uint8), kernel, iterations=1)
    return eroded.astype(bool)


def filter_depth_edges(depth: np.ndarray,
                       rel_threshold: float = DEPTH_EDGE_REL_THRESHOLD) -> np.ndarray:
    """
    Drop pixels at depth discontinuities ("flying pixels") without eroding
    the interior of a mask. For each pixel, if any 4-neighbor differs in
    depth by more than ``rel_threshold * depth``, the pixel is rejected.

    Preserves thin structures (mug handles, cable-like parts) that
    morphological erosion would cut in half.

    Parameters
    ----------
    depth : (H, W) float — depth map in meters; 0 treated as invalid
    rel_threshold : float — relative depth jump that marks an edge

    Returns
    -------
    keep : (H, W) bool — True where the pixel is a reliable interior point
    """
    valid = depth > 0
    keep = valid.copy()
    for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
        shifted = np.roll(depth, (dy, dx), axis=(0, 1))
        shifted_valid = np.roll(valid, (dy, dx), axis=(0, 1))
        diff = np.abs(depth - shifted)
        threshold = rel_threshold * depth
        keep &= ~(valid & shifted_valid & (diff > threshold))
    return keep


# ---------------------------------------------------------------------------
# Statistical outlier removal
# ---------------------------------------------------------------------------

def statistical_outlier_removal(
    cloud: PointCloud3D,
    k_neighbors: int = 20,
    std_ratio: float = 2.0,
) -> PointCloud3D:
    """
    Remove spatial outliers using mean distance to k nearest neighbors.

    Points whose mean kNN distance exceeds (global_mean + std_ratio * global_std)
    are removed.

    Parameters
    ----------
    cloud : PointCloud3D
    k_neighbors : int — number of neighbors to consider
    std_ratio : float — threshold multiplier on standard deviation

    Returns
    -------
    filtered : PointCloud3D
    """
    if len(cloud.points) <= k_neighbors:
        return cloud

    from scipy.spatial import KDTree

    tree = KDTree(cloud.points)
    # k+1 because the first neighbor is the point itself
    dists, _ = tree.query(cloud.points, k=k_neighbors + 1)
    mean_dists = dists[:, 1:].mean(axis=1)  # skip self-distance

    global_mean = mean_dists.mean()
    global_std = mean_dists.std()
    threshold = global_mean + std_ratio * global_std

    inlier_mask = mean_dists < threshold
    n_removed = (~inlier_mask).sum()

    if n_removed > 0:
        print(f"    Outlier removal: removed {n_removed}/{len(cloud.points)} points "
              f"(threshold={threshold:.5f}m)")

    points = cloud.points[inlier_mask]
    features = cloud.features[inlier_mask] if cloud.features is not None else None
    colors = cloud.colors[inlier_mask] if cloud.colors is not None else None
    source_view = cloud.source_view[inlier_mask] if cloud.source_view is not None else None

    return PointCloud3D(
        points=points,
        features=features,
        colors=colors,
        source_view=source_view,
        region_name=cloud.region_name,
    )


# ---------------------------------------------------------------------------
# Largest cluster filtering (DBSCAN)
# ---------------------------------------------------------------------------

def largest_cluster_filter(
    cloud: PointCloud3D,
    eps: float = 0.02,
    min_samples: int = 10,
    min_cluster_ratio: float = 1.0,
) -> PointCloud3D:
    """
    DBSCAN-based cluster filtering.

    Parameters
    ----------
    cloud : PointCloud3D
    eps : float — DBSCAN neighborhood radius (meters)
    min_samples : int — minimum points to form a cluster
    min_cluster_ratio : float in (0, 1]
        If 1.0, keep only the single largest cluster (original behavior).
        If < 1.0, keep every cluster whose size is at least
        ``min_cluster_ratio * largest_cluster_size``. Use this for parts
        that can legitimately split into multiple pieces due to depth
        holes (e.g. a mug handle seen through a gap), while still
        dropping small spurious clusters.

    Returns
    -------
    filtered : PointCloud3D
    """
    if len(cloud.points) < min_samples:
        return cloud

    from sklearn.cluster import DBSCAN

    labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(cloud.points)
    unique_labels = set(labels) - {-1}
    if not unique_labels:
        return cloud

    sizes = {l: int((labels == l).sum()) for l in unique_labels}
    largest_size = max(sizes.values())
    if min_cluster_ratio >= 1.0:
        keep_labels = {max(sizes, key=sizes.get)}
    else:
        threshold = largest_size * min_cluster_ratio
        keep_labels = {l for l, s in sizes.items() if s >= threshold}

    mask = np.isin(labels, list(keep_labels))
    n_removed = (~mask).sum()

    if n_removed > 0:
        kept_sizes = sorted((sizes[l] for l in keep_labels), reverse=True)
        print(f"    Cluster filter: kept {mask.sum()}/{len(cloud.points)} points "
              f"across {len(keep_labels)}/{len(sizes)} clusters "
              f"(kept sizes: {kept_sizes}, removed {n_removed})")

    return PointCloud3D(
        points=cloud.points[mask],
        features=cloud.features[mask] if cloud.features is not None else None,
        colors=cloud.colors[mask] if cloud.colors is not None else None,
        source_view=cloud.source_view[mask] if cloud.source_view is not None else None,
        region_name=cloud.region_name,
    )


# ---------------------------------------------------------------------------
# Optional voxel downsampling
# ---------------------------------------------------------------------------

def voxel_downsample(
    cloud: PointCloud3D,
    voxel_size: float,
) -> PointCloud3D:
    """
    Voxel grid downsampling — keep one point per voxel.

    For each voxel, keeps the point closest to the voxel center.
    """
    if len(cloud.points) == 0 or voxel_size <= 0:
        return cloud

    # Quantize to voxel grid
    voxel_coords = np.floor(cloud.points / voxel_size).astype(np.int64)

    # Find unique voxels and representative points
    _, unique_indices, inverse = np.unique(
        voxel_coords, axis=0, return_index=True, return_inverse=True
    )

    # For each voxel, pick the point closest to voxel center
    n_voxels = len(unique_indices)
    selected = np.zeros(n_voxels, dtype=np.int64)
    for vi in range(n_voxels):
        members = np.where(inverse == vi)[0]
        center = cloud.points[members].mean(axis=0)
        dists = np.sum((cloud.points[members] - center) ** 2, axis=1)
        selected[vi] = members[np.argmin(dists)]

    points = cloud.points[selected]
    features = cloud.features[selected] if cloud.features is not None else None
    colors = cloud.colors[selected] if cloud.colors is not None else None
    source_view = cloud.source_view[selected] if cloud.source_view is not None else None

    return PointCloud3D(
        points=points,
        features=features,
        colors=colors,
        source_view=source_view,
        region_name=cloud.region_name,
    )

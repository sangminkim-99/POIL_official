"""Inline OAReg goal transfer, run as Phase GM during a pipeline run.

Everything runs in-process (mvtrack2control) except the pytorch3d deformation
core (OAReg steps 3-4: test_OAR.py + find_correspondence.py), which is shelled
out to a separate conda env (graspqp). Because the source/target clouds are
built from the demo and live snapshots in the *tracker world frame*, the fitted
TPS warp maps demo-trajectory -> live-deploy directly — no extra frame-alignment
transform is needed (unlike the offline scenario scenes).

Flow:
  1. Interactive SAM2 picker with LIVE mask preview on a reference view per side
     (demo = source, live = target). Click foreground/background; the mask
     refreshes after each click; 'r' resets, 'u' undoes, Enter confirms.
  2. Propagate the reference view's foreground clicks to the other views (via
     depth unprojection + reprojection) and auto-segment them with SAM2.
  3. Fuse the masked per-view clouds into source.ply / target.ply (world frame).
  4. Pair the reference foreground anchors by click order -> user_correspondence.npy.
  5. Subprocess into the graspqp python: test_OAR.py then find_correspondence.py.
  6. Fit the TPS warp via goalpoint.oareg_warp.load_oareg_warp.
"""

from __future__ import annotations

import os
import subprocess
from typing import List, Optional, Tuple

import cv2
import numpy as np
import torch


# ──────────────────────────────────────────────────────────────────────────────
# Geometry helpers (tracker world-frame convention: extrinsic is world->camera)
# ──────────────────────────────────────────────────────────────────────────────


def _unproject_pixels_to_world(
    pixels: np.ndarray,
    depth: np.ndarray,
    intrinsic: np.ndarray,
    extrinsic: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Lift specific (u, v) pixels into the world frame using a depth map.

    For pixels lacking valid depth, snap to the nearest valid-depth pixel.
    Returns (P_world (N,3), valid (N,) bool).
    """
    H, W = depth.shape[:2]
    fx, fy = intrinsic[0, 0], intrinsic[1, 1]
    cx, cy = intrinsic[0, 2], intrinsic[1, 2]

    vs_valid, us_valid = np.where(depth > 0)
    out = np.zeros((len(pixels), 3), dtype=np.float64)
    valid = np.zeros(len(pixels), dtype=bool)

    for i, (u, v) in enumerate(pixels):
        iu = int(np.clip(round(u), 0, W - 1))
        iv = int(np.clip(round(v), 0, H - 1))
        z = float(depth[iv, iu])
        if z <= 0:
            if len(us_valid) == 0:
                continue
            d2 = (us_valid - iu) ** 2 + (vs_valid - iv) ** 2
            j = int(np.argmin(d2))
            iu, iv = int(us_valid[j]), int(vs_valid[j])
            z = float(depth[iv, iu])
        x_cam = (iu - cx) * z / fx
        y_cam = (iv - cy) * z / fy
        pts_cam = np.array([x_cam, y_cam, z], dtype=np.float64)
        E_inv = np.linalg.inv(extrinsic)
        out[i] = E_inv[:3, :3] @ pts_cam + E_inv[:3, 3]
        valid[i] = True

    return out, valid


def _project_world_to_pixel(
    pts_world: np.ndarray,
    intrinsic: np.ndarray,
    extrinsic: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Project world points into a view. Returns (uv (N,2), in_front (N,) bool)."""
    R = extrinsic[:3, :3]
    t = extrinsic[:3, 3]
    pts_cam = (R @ pts_world.T).T + t  # (N, 3)
    z = pts_cam[:, 2]
    in_front = z > 1e-6
    z_safe = np.where(in_front, z, 1.0)
    fx, fy = intrinsic[0, 0], intrinsic[1, 1]
    cx, cy = intrinsic[0, 2], intrinsic[1, 2]
    u = fx * pts_cam[:, 0] / z_safe + cx
    v = fy * pts_cam[:, 1] / z_safe + cy
    return np.stack([u, v], axis=1), in_front


# ──────────────────────────────────────────────────────────────────────────────
# Interactive SAM2 picker with live preview
# ──────────────────────────────────────────────────────────────────────────────


def interactive_sam2_picker(
    rgb_uint8: np.ndarray,
    predictor,
    device: str,
    window: str,
    depth: Optional[np.ndarray] = None,
    depth_max: float = 3.0,
) -> Optional[Tuple[np.ndarray, List[Tuple[float, float]], List[int]]]:
    """cv2 picker that previews the SAM2 mask live after every click.

    Left click = foreground, right click = background. The mask refreshes
    automatically. Keys: 'p' re-preview, 'u' undo, 'r' reset, Enter confirm,
    'q'/ESC cancel.  Clicks work on either panel.

    When ``depth`` is given the window shows the depth map beside the image and
    shades the pixels that have NO depth, and the status line reports how much
    of the current mask actually has depth.  That number is the one that
    matters: the mask is not what gets registered, the points under it are, and
    a mask sitting over a depth hole silently produces a handful of stray
    background points instead of the object (seen for real: a rack pole whose
    target cloud came out as 11 points a metre off the table).

    Returns (mask (H,W) bool, points [(x,y), ...], labels [1|0, ...]) on
    confirm, or None if cancelled.
    """
    with torch.inference_mode(), torch.autocast(device, dtype=torch.bfloat16):
        predictor.set_image(rgb_uint8)

    bgr = cv2.cvtColor(rgb_uint8, cv2.COLOR_RGB2BGR)
    H, W = bgr.shape[:2]

    depth_valid = None
    depth_vis = None
    if depth is not None:
        d = np.nan_to_num(np.asarray(depth, dtype=np.float32),
                          nan=0.0, posinf=0.0, neginf=0.0)
        if d.shape[:2] == (H, W):
            depth_valid = (d > 0) & (d <= depth_max)
            lo = float(d[depth_valid].min()) if depth_valid.any() else 0.0
            hi = float(np.percentile(d[depth_valid], 99)) if depth_valid.any() else 1.0
            norm = np.clip((d - lo) / max(hi - lo, 1e-6), 0, 1)
            depth_vis = cv2.applyColorMap((norm * 255).astype(np.uint8),
                                          cv2.COLORMAP_TURBO)
            depth_vis[~depth_valid] = 0          # no depth = black, not "near"

    points: List[Tuple[float, float]] = []
    labels: List[int] = []
    cur_mask: Optional[np.ndarray] = None
    state = {"dirty": True}

    def predict_mask() -> Optional[np.ndarray]:
        if not any(l == 1 for l in labels):
            return None
        pc = np.asarray(points, dtype=np.float32)
        pl = np.asarray(labels, dtype=np.int32)
        with torch.inference_mode(), torch.autocast(device, dtype=torch.bfloat16):
            masks, _, _ = predictor.predict(
                point_coords=pc, point_labels=pl, multimask_output=False,
            )
        return masks[0].astype(bool)

    def redraw():
        canvas = bgr.copy()
        if depth_valid is not None:
            # Shade where there is nothing to unproject, so a click into a hole
            # is visible before it costs a run.
            hole = np.zeros_like(canvas)
            hole[~depth_valid] = (0, 0, 255)
            canvas = cv2.addWeighted(canvas, 1.0, hole, 0.35, 0.0)
        if cur_mask is not None:
            tint = np.zeros_like(canvas)
            tint[cur_mask] = (0, 255, 0)
            canvas = cv2.addWeighted(canvas, 1.0, tint, 0.4, 0.0)
            m_u8 = cur_mask.astype(np.uint8) * 255
            contours, _ = cv2.findContours(m_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(canvas, contours, -1, (0, 255, 255), 1)
        for i, ((x, y), lab) in enumerate(zip(points, labels)):
            color = (0, 255, 0) if lab == 1 else (0, 0, 255)
            cv2.circle(canvas, (int(x), int(y)), 5, color, -1)
            cv2.circle(canvas, (int(x), int(y)), 6, (255, 255, 255), 1)
            if lab == 1:
                n_fg = sum(1 for l in labels[: i + 1] if l == 1)
                cv2.putText(canvas, f"#{n_fg}", (int(x) + 8, int(y) - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        n_pos = sum(1 for v in labels if v == 1)
        n_neg = sum(1 for v in labels if v == 0)
        msg = (f"+{n_pos} -{n_neg}  L=fg R=bg [u]undo [r]reset "
               f"[Enter]confirm [q]cancel")
        cv2.putText(canvas, msg, (10, 22), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (0, 255, 255), 2)

        depth_msg, depth_col = "", (0, 255, 255)
        if depth_valid is not None and cur_mask is not None:
            n_mask = int(cur_mask.sum())
            n_ok = int((cur_mask & depth_valid).sum())
            frac = 0.0 if n_mask == 0 else n_ok / n_mask
            depth_msg = f"mask {n_mask} px | with depth {n_ok} ({frac * 100:.0f}%)"
            depth_col = ((0, 0, 255) if n_ok < 100 else
                         (0, 165, 255) if frac < 0.5 else (0, 255, 0))
            cv2.putText(canvas, depth_msg, (10, 46), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, depth_col, 2)
            if n_ok < 100:
                cv2.putText(canvas, "TOO FEW DEPTH PIXELS — pick elsewhere",
                            (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                            (0, 0, 255), 2)

        if depth_vis is not None:
            right = depth_vis.copy()
            if cur_mask is not None:
                m_u8 = cur_mask.astype(np.uint8) * 255
                cs, _ = cv2.findContours(m_u8, cv2.RETR_EXTERNAL,
                                         cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(right, cs, -1, (255, 255, 255), 1)
            for (x, y), lab in zip(points, labels):
                cv2.circle(right, (int(x), int(y)), 4,
                           (255, 255, 255) if lab == 1 else (0, 0, 255), -1)
            cv2.putText(right, "depth (black = none)", (10, 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
            canvas = np.hstack([canvas, right])
        cv2.imshow(window, canvas)

    def on_mouse(event, x, y, flags, _):
        # The depth panel is the same image in the same pixel grid, so a click
        # there means the same pixel — pick on whichever panel you can see the
        # object in.
        if x >= W:
            x -= W
        if event == cv2.EVENT_LBUTTONDOWN:
            points.append((float(x), float(y)))
            labels.append(1)
            state["dirty"] = True
        elif event == cv2.EVENT_RBUTTONDOWN:
            points.append((float(x), float(y)))
            labels.append(0)
            state["dirty"] = True

    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window, W * (2 if depth_vis is not None else 1), H)
    try:
        cv2.setWindowProperty(window, cv2.WND_PROP_TOPMOST, 1)
    except cv2.error:
        pass
    cv2.imshow(window, bgr)
    cv2.waitKey(50)
    cv2.setMouseCallback(window, on_mouse)
    redraw()

    print(f"[{window}] Left=fg Right=bg | 'u'=undo 'r'=reset Enter=confirm q/ESC=cancel")
    while True:
        if state["dirty"]:
            cur_mask = predict_mask()
            state["dirty"] = False
            redraw()
        k = cv2.waitKey(20) & 0xFF
        if k in (ord("q"), 27):
            cv2.destroyWindow(window)
            return None
        if k == ord("u") and points:
            points.pop(); labels.pop()
            state["dirty"] = True
        elif k == ord("r"):
            points.clear(); labels.clear()
            cur_mask = None
            redraw()
        elif k == ord("p"):
            state["dirty"] = True
        elif k in (13, 10):
            if cur_mask is None:
                print("  Need at least one foreground click before confirming.")
                continue
            break

    cv2.destroyWindow(window)
    return cur_mask, list(points), list(labels)


# ──────────────────────────────────────────────────────────────────────────────
# Per-side segmentation + fusion
# ──────────────────────────────────────────────────────────────────────────────


def _edge_clean_mask(mask, depth, erode_px: int = 1, max_grad: float = 0.015):
    """Drop depth-edge 'flying pixels' from a mask before unprojection.

    At a silhouette the depth jumps fg->bg; masked pixels sitting on that jump
    unproject to points strung *behind* the surface (edge bleeding) which
    corrupts the fused cloud (and OAReg correspondence). Remove them by (1) a
    small morphological erosion of the mask and (2) a depth-gradient gate:
    masked pixels whose local |d depth / d pixel| exceeds ``max_grad`` (m/px)
    straddle a discontinuity and are dropped. Interior smooth-surface pixels,
    whose gradient is tiny, survive.
    """
    m = np.asarray(mask, dtype=bool) & (depth > 0)
    if erode_px > 0:
        k = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * erode_px + 1, 2 * erode_px + 1))
        m = cv2.erode(m.astype(np.uint8), k, iterations=1).astype(bool)
    gy, gx = np.gradient(depth.astype(np.float32))
    gmag = np.hypot(gx, gy)
    return m & (gmag < max_grad)


def _segment_and_fuse_side(
    mv_data,
    predictor,
    device: str,
    ref_view: int,
    side: str,
    voxel: float = 0.004,
    depth_max: float = 2.0,
    cross_view: bool = True,
    table_cut_z: Optional[float] = None,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Segment the goal object on the reference view, propagate to the others,
    fuse masked clouds into a world-frame point cloud.

    Returns (points (M,3) float64, colors (M,3) uint8, anchors (K,3) float64)
    where anchors are the reference foreground click points in world coords
    (paired across sides by click order). None if cancelled.
    """
    from poil.perception.pointcloud import unproject_depth

    views = mv_data.views
    if ref_view >= len(views):
        ref_view = 0
    ref = views[ref_view]
    ref_rgb = np.asarray(ref.rgb).astype(np.uint8)

    picked = interactive_sam2_picker(
        ref_rgb, predictor, device, window=f"OAReg {side} (ref view {ref_view})",
        depth=np.asarray(ref.depth, dtype=np.float32), depth_max=depth_max,
    )
    if picked is None:
        return None
    ref_mask, ref_points, ref_labels = picked

    # Reference foreground click anchors -> world coords (correspondence anchors)
    fg_pixels = np.array(
        [p for p, l in zip(ref_points, ref_labels) if l == 1], dtype=np.float64
    )
    ref_depth = ref.depth.astype(np.float32)
    ref_depth = np.nan_to_num(ref_depth, nan=0.0, posinf=0.0, neginf=0.0)
    ref_depth[ref_depth > depth_max] = 0.0
    anchors_world, anchors_valid = _unproject_pixels_to_world(
        fg_pixels, ref_depth, ref.intrinsic, ref.extrinsic,
    )
    anchors_world = anchors_world[anchors_valid]

    # Build a robust 3D point set from the ref mask for cross-view propagation.
    # Edge pixels in SAM2 masks usually have unreliable depth (sensor noise at
    # depth discontinuities + mixed fg/bg pixels), so erode the mask by a few
    # pixels before unprojection.
    eroded_ref_mask = cv2.erode(
        ref_mask.astype(np.uint8),
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)),
        iterations=1,
    ).astype(bool)
    vs_ref, us_ref = np.where(eroded_ref_mask & (ref_depth > 0))
    if len(vs_ref) >= 10:
        fxr, fyr = ref.intrinsic[0, 0], ref.intrinsic[1, 1]
        cxr, cyr = ref.intrinsic[0, 2], ref.intrinsic[1, 2]
        zr = ref_depth[vs_ref, us_ref].astype(np.float64)
        pts_cam = np.stack(
            [(us_ref - cxr) * zr / fxr, (vs_ref - cyr) * zr / fyr, zr], axis=-1
        )
        E_inv = np.linalg.inv(ref.extrinsic)
        ref_mask_pts_world = (E_inv[:3, :3] @ pts_cam.T).T + E_inv[:3, 3]
    else:
        ref_mask_pts_world = anchors_world  # fallback: use click anchors only

    # Accumulate masked clouds across views. When cross_view is off, use ONLY the
    # reference view (no ref-mask->other-view propagation, which can drift and
    # grab mismatched regions); the cloud is single-view but clean.
    all_pts, all_cols = [], []
    for i, view in enumerate(views):
        if not cross_view and i != ref_view:
            continue
        depth = view.depth.astype(np.float32)
        depth = np.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0)
        depth[depth > depth_max] = 0.0
        rgb_np = np.asarray(view.rgb).astype(np.uint8)

        if i == ref_view:
            mask = ref_mask
        else:
            # Propagate by projecting the eroded ref-mask 3D points into this
            # view, taking a percentile-based 2D bbox (robust to surviving edge
            # outliers), and prompting SAM2 with the bbox + the projected
            # centroid as a foreground point.
            uv, in_front = _project_world_to_pixel(
                ref_mask_pts_world, view.intrinsic, view.extrinsic,
            )
            H, W = depth.shape[:2]
            inside = (
                in_front
                & (uv[:, 0] >= 0) & (uv[:, 0] < W)
                & (uv[:, 1] >= 0) & (uv[:, 1] < H)
            )
            if inside.sum() < 10:
                continue
            uv_inside = uv[inside]
            # Percentile bbox (1st–99th) — robust to edge-pixel reprojection
            # outliers that depth-erosion didn't catch. Then pad a few px so we
            # don't crop SAM2's mask at the object boundary.
            u_lo, v_lo = np.percentile(uv_inside, 1, axis=0)
            u_hi, v_hi = np.percentile(uv_inside, 99, axis=0)
            margin = 6
            box = np.array(
                [max(u_lo - margin, 0), max(v_lo - margin, 0),
                 min(u_hi + margin, W - 1), min(v_hi + margin, H - 1)],
                dtype=np.float32,
            )
            centroid = uv_inside.mean(axis=0).astype(np.float32)[None, :]
            with torch.inference_mode(), torch.autocast(device, dtype=torch.bfloat16):
                predictor.set_image(rgb_np)
                masks, _, _ = predictor.predict(
                    box=box,
                    point_coords=centroid,
                    point_labels=np.ones(1, dtype=np.int32),
                    multimask_output=False,
                )
            mask = masks[0].astype(bool)

        # Strip depth-edge flying pixels before fusing (raw mask boundaries
        # bleed behind the surface and corrupt the OAReg correspondence).
        clean_mask = _edge_clean_mask(mask, depth)
        pts, cols = unproject_depth(
            depth=depth, mask=clean_mask,
            intrinsic=view.intrinsic, extrinsic=view.extrinsic, rgb=rgb_np,
        )
        if len(pts) > 0:
            all_pts.append(pts)
            all_cols.append(cols)

    if not all_pts:
        return None

    pts = np.concatenate(all_pts, axis=0)
    cols = np.concatenate(all_cols, axis=0)

    # Table cut, same reasoning as for the part clouds: this sensor drags a thin
    # object's depth backwards, and a rack pole is thin, so its own points land
    # at or under the tabletop.  They are dense and locally consistent, so no
    # outlier statistic removes them — but below the table there is no rack.
    if table_cut_z is not None:
        keep = pts[:, 2] > float(table_cut_z)
        if keep.sum() >= 50:
            n0 = len(pts)
            pts, cols = pts[keep], cols[keep]
            if n0 != len(pts):
                print(f"[OARegInline] {side}: table cut {n0} -> {len(pts)} pts "
                      f"(dropped below z={float(table_cut_z):.3f} m)")
        else:
            print(f"[OARegInline] {side}: table cut SKIPPED — would leave "
                  f"{int(keep.sum())} points; is table_cut_z right?")

    # Statistical outlier removal: the strays that survive segmentation (a few
    # points on the tabletop beside the rack) pull the registration towards a
    # surface that is not the goal.
    pts, cols = _remove_outliers(pts, cols)

    # Voxel downsample for a cleaner, lighter cloud (TPS + SIREN scale poorly).
    # Skipped for small clouds: on a thin part the voxel grid is the difference
    # between "a rod" and "a few points on a rod", and TPS does not need the
    # relief from a hundred points.
    if len(pts) > 400:
        pts, cols = _voxel_downsample(pts, cols, voxel)
    else:
        print(f"[OARegInline] {side}: {len(pts)} points — skipping the "
              f"{voxel * 1000:.0f} mm voxel downsample (thin part)")
    print(f"[OARegInline] {side}: fused {len(pts)} points, {len(anchors_world)} anchors")
    return pts, cols, anchors_world


def _remove_outliers(pts: np.ndarray, cols: np.ndarray,
                     nb_neighbors: int = 20, std_ratio: float = 2.0):
    """Statistical outlier removal; returns the arrays unchanged on failure."""
    try:
        import open3d as o3d
    except ImportError:
        return pts, cols
    if len(pts) < nb_neighbors + 1:
        return pts, cols
    pc = o3d.geometry.PointCloud()
    pc.points = o3d.utility.Vector3dVector(np.asarray(pts, dtype=np.float64))
    _, idx = pc.remove_statistical_outlier(nb_neighbors=nb_neighbors,
                                           std_ratio=std_ratio)
    if len(idx) < 50:
        return pts, cols
    return pts[idx], cols[idx]


def _voxel_downsample(pts: np.ndarray, cols: np.ndarray, voxel: float):
    import open3d as o3d

    pc = o3d.geometry.PointCloud()
    pc.points = o3d.utility.Vector3dVector(pts.astype(np.float64))
    pc.colors = o3d.utility.Vector3dVector(cols.astype(np.float64) / 255.0)
    pc = pc.voxel_down_sample(voxel)
    out_pts = np.asarray(pc.points)
    out_cols = (np.asarray(pc.colors) * 255.0).astype(np.uint8)
    return out_pts, out_cols


def _save_ply(path: str, pts: np.ndarray, cols: np.ndarray):
    import open3d as o3d

    os.makedirs(os.path.dirname(path), exist_ok=True)
    pc = o3d.geometry.PointCloud()
    pc.points = o3d.utility.Vector3dVector(pts.astype(np.float64))
    pc.colors = o3d.utility.Vector3dVector(cols.astype(np.float64) / 255.0)
    o3d.io.write_point_cloud(path, pc)


# ──────────────────────────────────────────────────────────────────────────────
# Orchestration
# ──────────────────────────────────────────────────────────────────────────────


def _run_oareg_deform_and_corr(
    work_dir: str,
    oareg_root: str,
    graspqp_python: str,
    src_path: str,
    tgt_path: str,
    def_path: str,
    corr_out: str,
    run_deform: bool,
    run_corr: bool,
    siren_weights: Optional[dict] = None,
):
    """Stage 2/3 of OAReg: SIREN deformation + dense correspondence subprocess.

    Shared by the interactive goal-transfer path and the clouds-only part-
    transfer path. Both run in the graspqp env (pytorch3d).
    """
    if run_deform:
        print("[OAReg] Running deformation (test_OAR.py) in graspqp env...")
        cmd = [graspqp_python, "test_OAR.py", "--data-dir", os.path.abspath(work_dir)]
        if siren_weights:
            for key, flag in (
                ("llr_weight", "--llr-weight"), ("llr_neighbors", "--llr-neighbors"),
                ("mcc_weight", "--mcc-weight"), ("corr_weight", "--corr-weight"),
                ("corr_epsilon", "--corr-epsilon"), ("sigma2", "--sigma2"),
                ("n_steps", "--n-steps"),
            ):
                if key in siren_weights and siren_weights[key] is not None:
                    cmd += [flag, str(siren_weights[key])]
        subprocess.run(cmd, cwd=os.path.join(oareg_root, "src"), check=True)
    else:
        print("[OAReg] Reusing cached deformed.ply (skipping test_OAR).")

    if run_corr:
        print("[OAReg] Running find_correspondence.py in graspqp env...")
        subprocess.run(
            [graspqp_python, os.path.join(oareg_root, "src", "find_correspondence.py"),
             "--source", src_path, "--target", tgt_path,
             "--deformed", def_path, "--output", corr_out],
            check=True,
        )
    else:
        print("[OAReg] Reusing cached correspondence.npy.")


def run_oareg_from_clouds(
    source_pts: np.ndarray,
    target_pts: np.ndarray,
    work_dir: str,
    oareg_root: str,
    graspqp_python: str,
    source_cols: Optional[np.ndarray] = None,
    target_cols: Optional[np.ndarray] = None,
    pre_align_T: Optional[np.ndarray] = None,
    max_control: int = 400,
    regularization: float = 1e-3,
    reuse: bool = True,
    siren_weights: Optional[dict] = None,
    fps_n: int = 0,
):
    """Run non-rigid OAReg between two point clouds (no clicks).

    Unlike ``run_inline_oareg_goal_transfer`` (which segments + fuses clouds from
    snapshots and needs SAM2 foreground clicks for correspondence anchors), this
    takes the two clouds directly — e.g. the demo part cloud and the target part
    cloud already produced by semantic transfer — and runs the OAReg deformation
    with NO user correspondences (MCC + LLR only; ``test_OAR.py`` skips the corr
    loss when ``user_correspondence.npy`` is empty).

    ``pre_align_T`` (4x4, e.g. the sim3/affine from semantic transfer as
    ``[[A|t];[0 0 0 1]]``) rigidly pre-aligns the source onto the target before
    the SIREN step, so the network only has to fit the residual non-rigid part.
    It is saved as ``pre_alignment.npy`` and folded into the returned warp, which
    therefore maps RAW source coords -> target coords.

    ``fps_n`` farthest-point-samples both clouds to that many points first
    (0 = pass them through).  OAReg's MCC + LLR losses are sums over points, so
    a cloud that is dense in one region and sparse elsewhere pulls the field
    towards the dense part exactly the way the sim3 moments do.  This sensor
    produces that: depth over the top arc of a mug handle and almost none over
    its sides.

    But the right count here is NOT the 15 that suits the sim3 fit.  That fit
    solves 7 degrees of freedom, so 15 well-spread points over-determine it.
    This one fits a deformation field with up to ``max_control`` control points,
    and at 15 inputs that field is free to fold the part onto a handful of
    points while reporting a small loss.  OAReg's own defaults say the same
    thing out loud: its local-linear-rigidity term uses ``LLR_n_neighbors=30``,
    so a 15-point cloud cannot even form one neighbourhood.  Sample for even
    coverage, not for scarcity.

    Returns an ``OARegDeformedFieldWarp`` based on OAReg's explicit
    ``save_deformed/deformed.ply`` output.  No TPS is fitted on this path.
    """
    from poil.perception.oareg_warp import load_oareg_deformed_field

    src_dir = os.path.join(work_dir, "source")
    tgt_dir = os.path.join(work_dir, "target")
    images_dir = os.path.join(work_dir, "images")
    deformed_dir = os.path.join(work_dir, "save_deformed")
    corr_dir = os.path.join(work_dir, "correspondence")
    for d in (src_dir, tgt_dir, images_dir, deformed_dir, corr_dir):
        os.makedirs(d, exist_ok=True)

    src_path = os.path.join(src_dir, "source.ply")
    tgt_path = os.path.join(tgt_dir, "target.ply")
    def_path = os.path.join(deformed_dir, "deformed.ply")
    corr_out = os.path.join(corr_dir, "correspondence.npy")
    anchor_path = os.path.join(images_dir, "user_correspondence.npy")

    have_cache = reuse and os.path.exists(def_path) and os.path.exists(corr_out) \
        and os.path.exists(src_path) and os.path.exists(tgt_path)

    if not have_cache:
        src = np.asarray(source_pts, dtype=np.float64).reshape(-1, 3)
        tgt = np.asarray(target_pts, dtype=np.float64).reshape(-1, 3)
        s_cols = (source_cols if source_cols is not None
                  else np.full((len(src), 3), 180, dtype=np.uint8))
        t_cols = (target_cols if target_cols is not None
                  else np.full((len(tgt), 3), 180, dtype=np.uint8))

        if fps_n and fps_n > 0:
            from poil.perception.matcher_3d import spatial_fps_3d
            n0_s, n0_t = len(src), len(tgt)
            si = spatial_fps_3d(src, int(fps_n))
            ti = spatial_fps_3d(tgt, int(fps_n))
            src, s_cols = src[si], s_cols[si]
            tgt, t_cols = tgt[ti], t_cols[ti]
            print(f"[OAReg] FPS to {len(src)}/{len(tgt)} points "
                  f"(of {n0_s}/{n0_t}) — even coverage, so the field is not "
                  f"pulled to whichever region the sensor measured densely")

        # Pre-align source -> target (rigid/affine) before SIREN, then record it
        # so the warp maps raw-source -> target.
        if pre_align_T is not None:
            T = np.asarray(pre_align_T, dtype=np.float64)
            src_aligned = (src @ T[:3, :3].T) + T[:3, 3]
            _save_ply(os.path.join(src_dir, "source_raw.ply"), src, s_cols)
            _save_ply(src_path, src_aligned, s_cols)
            np.save(os.path.join(work_dir, "pre_alignment.npy"), T)
        else:
            _save_ply(src_path, src, s_cols)
        _save_ply(tgt_path, tgt, t_cols)

        # Empty (0,2,3) anchors -> test_OAR loads the file but skips the corr loss.
        np.save(anchor_path, np.zeros((0, 2, 3), dtype=np.float32))

    _run_oareg_deform_and_corr(
        work_dir, oareg_root, graspqp_python, src_path, tgt_path, def_path,
        corr_out, run_deform=not have_cache, run_corr=not have_cache,
        siren_weights=siren_weights,
    )

    return load_oareg_deformed_field(work_dir)


# Below this a "cloud" is not a shape, it is a handful of stray pixels.  Set for
# the failure it exists to catch — a mask sitting on invalid depth, which yields
# ~10 points — not for a healthy cloud: a 5 mm rod at 1 m is 3-4 px wide, and
# after edge filtering and voxel downsampling a legitimate single-view rod comes
# out at 50-100 points.  A threshold of 100 rejected exactly that.
MIN_CLOUD_POINTS = 30


def run_inline_oareg_goal_transfer(
    demo_snapshot_dir: str,
    cur_snapshot_dir: str,
    segmentor,
    work_dir: str,
    oareg_root: str,
    graspqp_python: str,
    ref_view: int = 0,
    ref_view_source: int | None = None,
    ref_view_target: int | None = None,
    max_control: int = 400,
    regularization: float = 1e-3,
    reuse: bool = True,
    siren_weights: dict | None = None,
    pre_align: bool = True,
    pre_align_mode: str = "yaw_icp",
    target_table_cut_z: Optional[float] = None,
    cross_view: bool = True,
):
    """Run inline OAReg goal transfer; return a fitted TPSWarp or None.

    Cache-aware with cascading skips (when ``reuse`` is True): an existing
    artifact is reused only if everything it depends on is also reused.
      - source.ply + target.ply + user_correspondence.npy present
            -> skip interactive segmentation (no re-clicking).
      - deformed.ply present (and clouds reused)
            -> skip the SIREN deformation (test_OAR.py, the slow GPU step).
      - correspondence.npy present (and deformation reused)
            -> skip find_correspondence.py.
    Point ``work_dir`` at a stable path (goal_matching.oareg_cache_dir) to reuse
    across runs; otherwise it lives under the per-run output dir.

    Args:
        demo_snapshot_dir: dir with rgb_*.png/depth_*.npy/cameras.json (source).
        cur_snapshot_dir: same layout for the live deploy scene (target).
        segmentor: a SAM2Segmentor (uses .predictor + .device).
        work_dir: scratch/cache dir; OAReg artifacts written under it.
        oareg_root: path to third_party/OAReg-Corr.
        graspqp_python: python interpreter with pytorch3d (OAReg steps 3-4).
        ref_view: reference camera index for interactive picking.
        ref_view_source / ref_view_target: per-side overrides (None = ref_view).
            The two sides are different rigs — a sim demo with three cameras and
            a cell with two — so "camera 1" is not the same viewpoint on both,
            and a demo whose action was mirrored can need the opposite one.  One
            shared index cannot serve both; these can.
        reuse: reuse existing artifacts under work_dir instead of recomputing.
        siren_weights: optional dict forwarded as CLI flags to test_OAR.py.
            Supported keys: llr_weight, llr_neighbors, mcc_weight, corr_weight,
            corr_epsilon, sigma2, n_steps. Use to tune the SIREN deformation's
            rigidity (raise llr_weight, lower mcc_weight) or smoothness.
        pre_align: when True and >=1 anchor pair exists, fit a closed-form
            rigid SE(3) on the anchors and apply it to source.ply before SIREN
            sees it. This absorbs gross translation/rotation (e.g. realworld vs
            sim frame mismatch) so SIREN only has to learn the residual non-
            rigid deformation. The SE(3) is saved to <work_dir>/pre_alignment.npy
            and TPSWarp.pre_transform composes it back on warp_points().
    """
    from poil.perception.oareg_warp import load_oareg_warp

    src_dir = os.path.join(work_dir, "source")
    tgt_dir = os.path.join(work_dir, "target")
    images_dir = os.path.join(work_dir, "images")
    deformed_dir = os.path.join(work_dir, "save_deformed")
    corr_dir = os.path.join(work_dir, "correspondence")
    for d in (src_dir, tgt_dir, images_dir, deformed_dir, corr_dir):
        os.makedirs(d, exist_ok=True)

    src_path = os.path.join(src_dir, "source.ply")
    tgt_path = os.path.join(tgt_dir, "target.ply")
    anchor_path = os.path.join(images_dir, "user_correspondence.npy")
    def_path = os.path.join(deformed_dir, "deformed.ply")
    corr_out = os.path.join(corr_dir, "correspondence.npy")

    have_clouds = (
        os.path.exists(src_path)
        and os.path.exists(tgt_path)
        and os.path.exists(anchor_path)
    )
    if have_clouds:
        # A cache is only usable if what it cached is usable.  A degenerate
        # cloud saved by an earlier failed run is otherwise reused silently and
        # fails again identically — which is exactly what happened here after
        # the run whose target segmentation landed on invalid depth.
        try:
            import open3d as o3d

            for tag, path in (("source", src_path), ("target", tgt_path)):
                n = len(np.asarray(o3d.io.read_point_cloud(path).points))
                if n < MIN_CLOUD_POINTS:
                    print(f"[OARegInline] cached {tag} cloud has only {n} points "
                          f"(need {MIN_CLOUD_POINTS}) — ignoring the cache and "
                          f"re-segmenting.")
                    have_clouds = False
                    break
        except Exception as e:
            print(f"[OARegInline] could not validate the cache ({e}) — "
                  f"re-segmenting.")
            have_clouds = False
    have_deformed = os.path.exists(def_path)
    have_corr = os.path.exists(corr_out)

    # ── Stage 1: segment + fuse (skip if cached clouds + anchors) ──
    if reuse and have_clouds:
        print(f"[OARegInline] Reusing cached source/target clouds + anchors "
              f"from {work_dir} (skipping segmentation).")
        ran_segment = False
    else:
        from poil.perception.pointcloud import load_multiview_data

        predictor = segmentor.predictor
        device = segmentor.device

        demo_mv = load_multiview_data(demo_snapshot_dir)
        cur_mv = load_multiview_data(cur_snapshot_dir)

        rv_src = ref_view if ref_view_source is None else ref_view_source
        rv_tgt = ref_view if ref_view_target is None else ref_view_target
        src = _segment_and_fuse_side(demo_mv, predictor, device, rv_src, "source",
                                     cross_view=cross_view)
        if src is None:
            print("[OARegInline] Source segmentation cancelled.")
            return None
        tgt = _segment_and_fuse_side(cur_mv, predictor, device, rv_tgt, "target",
                                     table_cut_z=target_table_cut_z,
                                     cross_view=cross_view)
        if tgt is None:
            print("[OARegInline] Target segmentation cancelled.")
            return None

        src_pts, src_cols, src_anchors = src
        tgt_pts, tgt_cols, tgt_anchors = tgt

        if len(src_anchors) != len(tgt_anchors):
            print(f"[OARegInline] Anchor count mismatch: source={len(src_anchors)} "
                  f"target={len(tgt_anchors)}. Click the SAME number of foreground "
                  f"points on each side. Aborting.")
            return None
        if len(src_anchors) == 0:
            print("[OARegInline] No foreground anchors — aborting.")
            return None

        _save_ply(src_path, src_pts, src_cols)
        _save_ply(tgt_path, tgt_pts, tgt_cols)

        # A segmentation that lands on invalid depth still produces a cloud —
        # of whatever few background pixels did have depth, metres away from
        # what was clicked.  Downstream that becomes a registration fitted to
        # noise (and, eventually, an obscure "n_neighbors > n_samples" crash
        # inside SIREN), so it is caught here where the cause is still visible.
        for tag, pts in (("source", src_pts), ("target", tgt_pts)):
            n = 0 if pts is None else len(pts)
            if n < MIN_CLOUD_POINTS:
                raise RuntimeError(
                    f"OAReg {tag} cloud has only {n} points (need "
                    f"{MIN_CLOUD_POINTS}). The clicked region almost certainly "
                    f"has no valid depth in the picking view — check that view's "
                    f"depth image, and any depth filtering upstream: a thin "
                    f"object is mostly edge, so an edge filter can erase it "
                    f"while the scene as a whole still looks fine.")

        # (N_corr, 2, 3): [:,0]=source, [:,1]=target, paired by click order.
        corr = np.stack([src_anchors, tgt_anchors], axis=1).astype(np.float32)
        np.save(anchor_path, corr)
        print(f"[OARegInline] Saved {len(corr)} correspondence anchor pairs.")
        ran_segment = True

    # ── Stage 1.5: Pre-alignment (closed-form rigid SE(3) from anchors) ──
    # If anchors exist and pre_align is on, fit a rigid Procrustes mapping the
    # source anchors onto the target anchors, then apply it to source.ply BEFORE
    # SIREN sees it. This absorbs gross translation / rotation (e.g. realworld
    # demo frame vs sim deploy frame). SIREN then only learns the residual
    # non-rigid deformation, which is what TPS is good at. The transform is
    # composed back into TPSWarp.pre_transform at load time.
    pre_path = os.path.join(work_dir, "pre_alignment.npy")
    src_raw_path = os.path.join(src_dir, "source_raw.ply")
    ran_pre_align = False
    # If we just re-segmented, the cached pre_alignment.npy + source_raw.ply
    # belong to the OLD source PCD; their indices no longer line up with the
    # new correspondences. Wipe them so pre-align re-runs from the new anchors.
    if ran_segment:
        for stale in (pre_path, src_raw_path):
            if os.path.exists(stale):
                os.remove(stale)
                print(f"[OARegInline] re-segmented → cleared stale {stale}")
    # Fire pre-align if: (a) caller asked for it, (b) anchors exist, and either
    # (c1) we just re-segmented, or (c2) cached PCDs exist but pre_alignment.npy
    # is missing (i.e. a prior cached run didn't pre-align and we want to now).
    pre_already_done = os.path.exists(pre_path)
    if pre_align and not pre_already_done and os.path.exists(anchor_path):
        from poil.perception.oareg_warp import fit_anchor_se3
        import open3d as o3d
        anc = np.load(anchor_path)
        if anc.ndim == 3 and anc.shape[0] >= 1:
            src_a = anc[:, 0].astype(np.float64)
            tgt_a = anc[:, 1].astype(np.float64)
            if pre_align_mode == "yaw_icp":
                # Anchors only seed the translation; the yaw and the refinement
                # come from the whole clouds.  Two clicked anchors leave
                # rotation about their own axis undetermined, and clicks are
                # noisy in depth — but both parts stand on the same table, so
                # the pose that is actually free is yaw plus translation, and
                # thousands of points constrain that well.
                from poil.perception.oareg_warp import fit_yaw_icp
                import open3d as o3d
                src_cloud = np.asarray(
                    o3d.io.read_point_cloud(src_path).points, dtype=np.float64)
                tgt_cloud = np.asarray(
                    o3d.io.read_point_cloud(tgt_path).points, dtype=np.float64)
                seed = np.eye(4)
                seed[:3, 3] = tgt_a.mean(0) - src_a.mean(0)
                T = fit_yaw_icp(src_cloud, tgt_cloud, init_T=seed)
            else:
                T = fit_anchor_se3(src_a, tgt_a)
            tnorm = float(np.linalg.norm(T[:3, 3]))
            if tnorm > 1e-6 or not np.allclose(T[:3, :3], np.eye(3)):
                # Keep the raw source on disk for reference / re-runs without pre-align.
                if not os.path.exists(src_raw_path):
                    import shutil
                    shutil.copy(src_path, src_raw_path)
                pc = o3d.io.read_point_cloud(src_raw_path)
                pts = np.asarray(pc.points)
                pts_aligned = pts @ T[:3, :3].T + T[:3, 3]
                pc.points = o3d.utility.Vector3dVector(pts_aligned)
                o3d.io.write_point_cloud(src_path, pc)
                # Update the anchors so SIREN's CORR loss sees aligned src anchors.
                anc_aligned = anc.copy()
                anc_aligned[:, 0] = (src_a @ T[:3, :3].T + T[:3, 3]).astype(np.float32)
                np.save(anchor_path, anc_aligned)
                np.save(pre_path, T)
                ran_pre_align = True
                mode_desc = ("whole-cloud yaw+translation ICP "
                             f"(anchors seeded translation only)"
                             if pre_align_mode == "yaw_icp"
                             else f"{len(anc)}-anchor Procrustes")
                print(f"[OARegInline] Pre-aligned source to target via {mode_desc} "
                      f"(|t|={tnorm*1000:.1f}mm). Raw saved to "
                      f"{src_raw_path}; SE(3) -> {pre_path}.")
            else:
                print(f"[OARegInline] Pre-align: anchors yield near-identity transform — skipping.")
    elif not pre_align and os.path.exists(pre_path):
        # Caller asked to disable; remove stale pre_alignment.npy so the warp
        # at load time doesn't unexpectedly compose an old transform.
        os.remove(pre_path)
        print(f"[OARegInline] Pre-align disabled: removed stale {pre_path}.")

    # ── Stage 2: SIREN deformation (skip if cached deformed.ply + clouds reused) ──
    need_deform = ran_segment or ran_pre_align or not (reuse and have_deformed)
    if need_deform:
        print("[OARegInline] Running OAReg deformation (test_OAR.py) in graspqp env...")
        cmd = [graspqp_python, "test_OAR.py", "--data-dir", os.path.abspath(work_dir)]
        if siren_weights:
            for key, flag in (
                ("llr_weight",     "--llr-weight"),
                ("llr_neighbors",  "--llr-neighbors"),
                ("mcc_weight",     "--mcc-weight"),
                ("corr_weight",    "--corr-weight"),
                ("corr_epsilon",   "--corr-epsilon"),
                ("sigma2",         "--sigma2"),
                ("n_steps",        "--n-steps"),
            ):
                if key in siren_weights and siren_weights[key] is not None:
                    cmd += [flag, str(siren_weights[key])]
        subprocess.run(cmd, cwd=os.path.join(oareg_root, "src"), check=True)
    else:
        print(f"[OARegInline] Reusing cached deformed.ply (skipping test_OAR).")

    # ── Stage 3: dense correspondences (skip if cached + deformation reused) ──
    need_corr = need_deform or not (reuse and have_corr)
    if need_corr:
        print("[OARegInline] Running find_correspondence.py in graspqp env...")
        subprocess.run(
            [
                graspqp_python, os.path.join(oareg_root, "src", "find_correspondence.py"),
                "--source", src_path, "--target", tgt_path,
                "--deformed", def_path, "--output", corr_out,
            ],
            check=True,
        )
    else:
        print("[OARegInline] Reusing cached correspondence.npy.")

    # ── Fit TPS warp from the produced/reused artifacts ──
    return load_oareg_warp(
        work_dir, max_control=max_control, regularization=regularization,
    )

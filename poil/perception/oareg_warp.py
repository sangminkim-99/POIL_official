"""Non-rigid goal-transfer warp fitted from OAReg-Corr artifacts.

OAReg-Corr (third_party/OAReg-Corr) produces, for a source→target scene pair:
  - source/source.ply   : fused source point cloud (XYZ + RGB)
  - target/target.ply    : fused target point cloud (XYZ + RGB)
  - correspondence/correspondence.npy : (M, 2) int index pairs, where
        source.ply[pairs[:, 0]] corresponds to target.ply[pairs[:, 1]].

This module fits a thin-plate-spline (TPS) warp R^3 -> R^3 from the matched
source points onto the matched target points, exposing a `warp_points` callable.
The pipeline applies it to demo-trajectory positions to adapt a demonstration
captured in the source (demo) scene onto the target (deploy) scene's goal
geometry — replacing the rigid `goal_se3` path with a non-rigid deformation.

Pure NumPy + SciPy + Open3D; no torch. Runs in the mvtrack2control env.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np


def _load_ply_xyz(path: str) -> np.ndarray:
    """Load XYZ points (N, 3) float64 from a PLY file via Open3D."""
    import open3d as o3d

    pcd = o3d.io.read_point_cloud(path)
    pts = np.asarray(pcd.points, dtype=np.float64)
    if len(pts) == 0:
        raise ValueError(f"No points loaded from {path}")
    return pts


def _rotation_align_vectors(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Minimum-angle rotation mapping unit vector u -> v (Rodrigues).

    Closed-form, geodesic-shortest rotation on SO(3). When u and v are
    antiparallel (cos ≈ -1), there is no unique minimum-angle rotation: we
    pick a 180° rotation about an arbitrary axis perpendicular to u.
    """
    u = u / max(np.linalg.norm(u), 1e-12)
    v = v / max(np.linalg.norm(v), 1e-12)
    w = np.cross(u, v)
    s = np.linalg.norm(w)
    c = float(np.dot(u, v))
    if s < 1e-9:
        if c > 0:
            return np.eye(3)
        # antiparallel: 180° rotation about any axis perpendicular to u.
        axis = np.array([1.0, 0.0, 0.0]) if abs(u[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        axis = axis - u * np.dot(u, axis)
        axis = axis / np.linalg.norm(axis)
        K = np.array([
            [0, -axis[2], axis[1]],
            [axis[2], 0, -axis[0]],
            [-axis[1], axis[0], 0],
        ])
        return np.eye(3) + 2.0 * K @ K  # Rodrigues at angle = pi
    K = np.array([
        [0, -w[2], w[1]],
        [w[2], 0, -w[0]],
        [-w[1], w[0], 0],
    ])
    return np.eye(3) + K + K @ K * ((1.0 - c) / (s * s))


def _yaw_translation_from_pairs(src, tgt, weights=None):
    """Closed-form best yaw + translation mapping ``src`` onto paired ``tgt``.

    Restricting rotation to world z reduces Procrustes to the 2-D case in xy,
    which has an exact solution — no iteration, no local minima within a step.
    """
    src = np.asarray(src, dtype=np.float64)
    tgt = np.asarray(tgt, dtype=np.float64)
    w = (np.ones(len(src)) if weights is None
         else np.asarray(weights, dtype=np.float64))
    w = w / max(w.sum(), 1e-12)
    mu_s = (src * w[:, None]).sum(0)
    mu_t = (tgt * w[:, None]).sum(0)
    a, b = src - mu_s, tgt - mu_t
    num = float((w * (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])).sum())
    den = float((w * (a[:, 0] * b[:, 0] + a[:, 1] * b[:, 1])).sum())
    theta = np.arctan2(num, den)
    c, s_ = np.cos(theta), np.sin(theta)
    R = np.array([[c, -s_, 0.0], [s_, c, 0.0], [0.0, 0.0, 1.0]])
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = mu_t - R @ mu_s
    return T, float(theta)


def fit_yaw_icp(src_pts, tgt_pts, init_T=None, n_yaw_starts=12, iters=30,
                trim=0.7, tol=1e-6, verbose=True):
    """Rigid pre-alignment restricted to **yaw + translation**, fitted to the
    whole part clouds rather than a couple of clicked anchors.

    Why this shape:

    * **4 DOF, not 6.**  Both parts stand on the same table, so roll and pitch
      are not free in practice; letting a fitter choose them is how a rack ends
      up tipped over to buy a slightly better residual.
    * **Whole cloud, not anchors.**  Two clicked anchors leave rotation about
      the line joining them completely undetermined (`fit_anchor_se3` answers
      that by refusing to rotate at all), and clicks are noisy in depth.  The
      clouds have thousands of points and constrain yaw properly.
    * **Rough is enough.**  This only has to land in the right basin — the
      dense non-rigid stage that follows is what actually registers the shapes.

    Robustness comes from trimming: only the closest ``trim`` fraction of
    correspondences is used each iteration, so the part of one cloud the other
    never saw (occlusion, a handle facing away) does not drag the fit.  Yaw is
    multi-started because a mug and a rack are near-symmetric enough that a
    single start can settle 90 or 180 degrees out.

    Returns a 4x4 transform taking source into target.
    """
    from scipy.spatial import cKDTree

    src_pts = np.asarray(src_pts, dtype=np.float64)
    tgt_pts = np.asarray(tgt_pts, dtype=np.float64)
    if len(src_pts) < 3 or len(tgt_pts) < 3:
        return np.eye(4) if init_T is None else np.asarray(init_T, dtype=np.float64)

    tree = cKDTree(tgt_pts)
    base = np.eye(4) if init_T is None else np.asarray(init_T, dtype=np.float64).copy()
    # Seed translation from the centroids even when a caller passed nothing:
    # ICP started far away converges to whatever is nearest, not to the object.
    if init_T is None:
        base[:3, 3] = tgt_pts.mean(0) - src_pts.mean(0)

    best = (np.inf, base)
    for k in range(max(1, int(n_yaw_starts))):
        theta0 = 2.0 * np.pi * k / max(1, int(n_yaw_starts))
        c, s_ = np.cos(theta0), np.sin(theta0)
        Rz = np.array([[c, -s_, 0.0], [s_, c, 0.0], [0.0, 0.0, 1.0]])
        T = base.copy()
        # Rotate about the source centroid so a yaw start does not also translate.
        mu = src_pts.mean(0)
        T[:3, :3] = Rz @ base[:3, :3]
        T[:3, 3] = base[:3, 3] + (base[:3, :3] @ mu) - (T[:3, :3] @ mu)

        prev = np.inf
        for _ in range(int(iters)):
            moved = src_pts @ T[:3, :3].T + T[:3, 3]
            d, idx = tree.query(moved)
            if trim < 1.0:
                keep = d <= np.quantile(d, trim)
                if keep.sum() < 3:
                    break
            else:
                keep = np.ones(len(d), dtype=bool)
            step, _ = _yaw_translation_from_pairs(moved[keep], tgt_pts[idx[keep]])
            T = step @ T
            err = float(np.median(d[keep]))
            if abs(prev - err) < tol:
                break
            prev = err
        moved = src_pts @ T[:3, :3].T + T[:3, 3]
        err = float(np.median(tree.query(moved)[0]))
        if err < best[0]:
            best = (err, T)

    err, T = best
    if verbose:
        yaw = np.degrees(np.arctan2(T[1, 0], T[0, 0]))
        print(f"[yaw-ICP] yaw {yaw:+.1f} deg, translation "
              f"{np.round(T[:3, 3], 4)} m, median NN {err * 1000:.1f} mm "
              f"({n_yaw_starts} starts, trim {trim:.0%})")
    return T


def fit_anchor_se3(
    src: np.ndarray,
    tgt: np.ndarray,
    n2_mode: str = "translation",
) -> np.ndarray:
    """Closed-form SE(3) (R, t) from N paired 3D anchors -> 4x4 transform.

    Strategy depends on N:
    - N=0: identity.
    - N=1: translation only (R = I).
    - N=2: under-determined for full rotation. Two modes:
        * ``n2_mode='translation'`` (default, safer): translation-only (R = I),
          aligning anchor midpoints. Stable for trajectories that extend
          perpendicular to the anchor axis — the perpendicular directions are
          not constrained by 2 anchors, so any non-identity R would rotate
          those out-of-plane offsets arbitrarily.
        * ``n2_mode='rotation'``: **minimum-angle rotation** mapping the source
          inter-anchor axis onto the target axis (Rodrigues' shortest geodesic
          on SO(3)). Mathematically the min-norm rotation, but fragile when
          trajectory points sit far from the anchor axis (rotation amplifies
          perpendicular offsets).
    - N>=3 non-collinear: full Kabsch rigid Procrustes minimizing
      ||R src + t - tgt||^2.

    Reflections are forbidden (det(R) = +1) in all cases.
    """
    src = np.asarray(src, dtype=np.float64)
    tgt = np.asarray(tgt, dtype=np.float64)
    n = len(src)
    T = np.eye(4)
    if n == 0:
        return T
    if n == 1:
        T[:3, 3] = tgt[0] - src[0]
        return T

    cs = src.mean(0)
    ct = tgt.mean(0)

    if n == 2:
        if n2_mode == "rotation":
            u = src[1] - src[0]
            v = tgt[1] - tgt[0]
            R = _rotation_align_vectors(u, v)
        else:
            # 'translation' (default): leave R as identity.
            R = np.eye(3)
    else:
        # Kabsch: full rigid Procrustes on the centered anchor sets.
        H = (src - cs).T @ (tgt - ct)
        U, _S, Vt = np.linalg.svd(H)
        d = np.sign(np.linalg.det(Vt.T @ U.T))
        D = np.diag([1.0, 1.0, d])
        R = Vt.T @ D @ U.T

    t = ct - R @ cs
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def _tps_kernel(r2: np.ndarray) -> np.ndarray:
    """Thin-plate-spline radial kernel in 3D: U(r) = r = sqrt(r^2).

    For 3D TPS the biharmonic Green's function is U(r) = |r| (linear), unlike
    the r^2 log r form used in 2D. We add a small floor for numerical safety.
    """
    return np.sqrt(np.maximum(r2, 0.0))


@dataclass
class TPSWarp:
    """A fitted 3D thin-plate-spline mapping control points -> targets.

    Attributes:
        control: (K, 3) source control points the TPS was fit on.
        weights: (K, 3) non-affine TPS coefficients.
        affine:  (4, 3) affine part [a0; ax; ay; az] (homogeneous-in, 3-out).
        regularization: smoothing lambda used during the fit.
        pre_transform: optional (4, 4) rigid SE(3) applied BEFORE the TPS.
            Use when source was pre-aligned to target via Procrustes on the
            user anchors so SIREN only had to learn the residual non-rigid
            part; this transform recovers the full source->target mapping.
    """

    control: np.ndarray
    weights: np.ndarray
    affine: np.ndarray
    regularization: float = 0.0
    pre_transform: np.ndarray | None = None

    def warp_points(self, pts: np.ndarray) -> np.ndarray:
        """Apply the warp to (N, 3) points; returns (N, 3)."""
        pts = np.asarray(pts, dtype=np.float64)
        single = pts.ndim == 1
        if single:
            pts = pts[None, :]

        # If a pre-alignment was used, push pts into the SIREN-fit frame first.
        if self.pre_transform is not None:
            R = self.pre_transform[:3, :3]
            t = self.pre_transform[:3, 3]
            pts = pts @ R.T + t

        # Pairwise squared distances to control points -> kernel matrix (N, K)
        d2 = (
            np.sum(pts**2, axis=1)[:, None]
            + np.sum(self.control**2, axis=1)[None, :]
            - 2.0 * pts @ self.control.T
        )
        U = _tps_kernel(d2)  # (N, K)

        # Affine part: [1, x, y, z] @ affine  -> (N, 3)
        ones = np.ones((pts.shape[0], 1), dtype=np.float64)
        P = np.hstack([ones, pts])  # (N, 4)
        out = P @ self.affine + U @ self.weights  # (N, 3)

        return out[0] if single else out


@dataclass
class OARegDeformedFieldWarp:
    """Nearest-neighbor/kNN warp from OAReg's explicit deformed source cloud.

    This is for grasp-invariance PART transfer. OAReg already writes an explicit
    deformation result:

        source/source.ply            pre-aligned source cloud
        source/source_raw.ply        raw source cloud, if pre_alignment.npy exists
        save_deformed/deformed.ply   OAReg-deformed source cloud in target frame

    For a raw demo point, we first apply pre_alignment.npy when present to enter
    the OAReg source.ply frame, then interpolate source->deformed displacements
    from nearby source.ply vertices. No TPS is fitted here.
    """

    source: np.ndarray
    deformed: np.ndarray
    pre_transform: np.ndarray | None = None
    k: int = 8
    eps: float = 1e-8

    def warp_points(self, pts: np.ndarray) -> np.ndarray:
        pts = np.asarray(pts, dtype=np.float64)
        single = pts.ndim == 1
        if single:
            pts = pts[None, :]

        q = pts
        if self.pre_transform is not None:
            R = self.pre_transform[:3, :3]
            t = self.pre_transform[:3, 3]
            q = q @ R.T + t

        try:
            from scipy.spatial import cKDTree
            tree = cKDTree(self.source)
            k = int(max(1, min(self.k, len(self.source))))
            d, idx = tree.query(q, k=k)
        except Exception:
            d2 = (
                np.sum(q**2, axis=1)[:, None]
                + np.sum(self.source**2, axis=1)[None, :]
                - 2.0 * q @ self.source.T
            )
            k = int(max(1, min(self.k, len(self.source))))
            idx = np.argpartition(d2, kth=k - 1, axis=1)[:, :k]
            d = np.sqrt(np.take_along_axis(d2, idx, axis=1))

        if np.ndim(idx) == 1:
            idx = idx[:, None]
            d = d[:, None]
        disp = self.deformed - self.source
        w = 1.0 / np.maximum(d, self.eps) ** 2
        w = w / np.maximum(w.sum(axis=1, keepdims=True), self.eps)
        out = q + np.sum(w[..., None] * disp[idx], axis=1)
        return out[0] if single else out


def fit_tps(
    src_ctrl: np.ndarray,
    tgt_ctrl: np.ndarray,
    regularization: float = 0.0,
) -> TPSWarp:
    """Fit a 3D TPS warp mapping src_ctrl -> tgt_ctrl.

    Args:
        src_ctrl: (K, 3) source control points.
        tgt_ctrl: (K, 3) target control points (paired with src_ctrl).
        regularization: smoothing lambda added to the kernel diagonal. 0 =
            exact interpolation; >0 trades fidelity for smoothness (useful when
            correspondences are noisy).

    Returns:
        A fitted TPSWarp.
    """
    src_ctrl = np.asarray(src_ctrl, dtype=np.float64)
    tgt_ctrl = np.asarray(tgt_ctrl, dtype=np.float64)
    if src_ctrl.shape != tgt_ctrl.shape or src_ctrl.ndim != 2 or src_ctrl.shape[1] != 3:
        raise ValueError(
            f"src/tgt control points must be matching (K, 3); got "
            f"{src_ctrl.shape} and {tgt_ctrl.shape}"
        )

    K = src_ctrl.shape[0]
    if K < 4:
        raise ValueError(f"TPS needs at least 4 control points; got {K}")

    # Kernel matrix on control points (K, K)
    d2 = (
        np.sum(src_ctrl**2, axis=1)[:, None]
        + np.sum(src_ctrl**2, axis=1)[None, :]
        - 2.0 * src_ctrl @ src_ctrl.T
    )
    Kmat = _tps_kernel(d2)
    if regularization > 0.0:
        Kmat = Kmat + regularization * np.eye(K)

    # Polynomial (affine) block P = [1, x, y, z]  (K, 4)
    P = np.hstack([np.ones((K, 1)), src_ctrl])

    # Solve the TPS linear system:
    #   [ K   P ] [ W ]   [ Y ]
    #   [ P^T 0 ] [ A ] = [ 0 ]
    L = np.zeros((K + 4, K + 4), dtype=np.float64)
    L[:K, :K] = Kmat
    L[:K, K:] = P
    L[K:, :K] = P.T

    Y = np.zeros((K + 4, 3), dtype=np.float64)
    Y[:K, :] = tgt_ctrl

    sol = np.linalg.solve(L, Y)
    weights = sol[:K, :]  # (K, 3)
    affine = sol[K:, :]   # (4, 3)

    return TPSWarp(
        control=src_ctrl,
        weights=weights,
        affine=affine,
        regularization=regularization,
    )


def load_oareg_warp(
    oareg_data_dir: str,
    max_control: int = 400,
    regularization: float = 1e-3,
    seed: int = 0,
) -> TPSWarp:
    """Load OAReg-Corr artifacts and fit a TPS goal-transfer warp.

    Expects the standard OAReg data layout under `oareg_data_dir`:
        source/source.ply
        target/target.ply
        correspondence/correspondence.npy   (M, 2) int index pairs

    Args:
        oareg_data_dir: Path to the OAReg `data/` dir (or a per-scenario dir
            with the same internal layout).
        max_control: Cap on the number of correspondence pairs used as TPS
            control points (downsampled by farthest-point-ish stride for speed
            and conditioning). TPS solve is O(K^3); 400 keeps it instant.
        regularization: TPS smoothing lambda (correspondences are noisy, so a
            small >0 value is recommended over exact interpolation).
        seed: RNG seed for the control-point subsample.

    Returns:
        A fitted TPSWarp mapping source-scene coords -> target-scene coords.
    """
    src_path = os.path.join(oareg_data_dir, "source", "source.ply")
    tgt_path = os.path.join(oareg_data_dir, "target", "target.ply")
    corr_path = os.path.join(oareg_data_dir, "correspondence", "correspondence.npy")

    for p in (src_path, tgt_path, corr_path):
        if not os.path.exists(p):
            raise FileNotFoundError(
                f"OAReg artifact missing: {p}\n"
                f"Run scripts/run_oareg_corr.sh for this scenario first."
            )

    src_pts = _load_ply_xyz(src_path)
    tgt_pts = _load_ply_xyz(tgt_path)
    pairs = np.load(corr_path).astype(np.int64)  # (M, 2)

    if pairs.ndim != 2 or pairs.shape[1] != 2:
        raise ValueError(f"correspondence.npy must be (M, 2); got {pairs.shape}")

    s_idx, t_idx = pairs[:, 0], pairs[:, 1]
    if s_idx.max() >= len(src_pts) or t_idx.max() >= len(tgt_pts):
        raise ValueError(
            "correspondence indices out of range for the loaded point clouds — "
            "source/target PLYs and correspondence.npy are out of sync."
        )

    src_ctrl = src_pts[s_idx]  # (M, 3)
    tgt_ctrl = tgt_pts[t_idx]  # (M, 3)

    # Subsample control points if there are too many (TPS solve is O(K^3)).
    M = len(src_ctrl)
    if M > max_control:
        rng = np.random.default_rng(seed)
        sel = rng.choice(M, size=max_control, replace=False)
        sel.sort()
        src_ctrl = src_ctrl[sel]
        tgt_ctrl = tgt_ctrl[sel]

    warp = fit_tps(src_ctrl, tgt_ctrl, regularization=regularization)

    # Load pre-alignment SE(3) if a prior stage produced one. The TPS was fit
    # in the pre-aligned frame, so applying T_pre before TPS recovers the full
    # original-source -> target mapping.
    pre_path = os.path.join(oareg_data_dir, "pre_alignment.npy")
    if os.path.exists(pre_path):
        warp.pre_transform = np.load(pre_path).astype(np.float64)
        print(f"[OARegWarp] Loaded pre-alignment SE(3) from {pre_path} "
              f"(|t|={np.linalg.norm(warp.pre_transform[:3, 3])*1000:.1f}mm).")

    # Report fit residual on the control points for diagnostics.
    fitted = warp.warp_points(src_ctrl)
    resid = np.linalg.norm(fitted - tgt_ctrl, axis=1)
    print(
        f"[OARegWarp] Fitted TPS from {len(src_ctrl)}/{M} correspondences "
        f"(reg={regularization}). Control residual: "
        f"mean={resid.mean():.4f} m, max={resid.max():.4f} m"
    )

    return warp


def load_oareg_deformed_field(
    oareg_data_dir: str,
    k: int = 8,
) -> OARegDeformedFieldWarp:
    """Load OAReg's explicit deformed source cloud as a kNN displacement field.

    This intentionally does NOT fit TPS. Use this for grasp-invariance part
    transfer, where OAReg-Corr's SIREN/deformed.ply is the deformation field.
    Goal-transfer code may still call :func:`load_oareg_warp` when it wants TPS.
    """
    src_path = os.path.join(oareg_data_dir, "source", "source.ply")
    def_path = os.path.join(oareg_data_dir, "save_deformed", "deformed.ply")
    for p in (src_path, def_path):
        if not os.path.exists(p):
            raise FileNotFoundError(f"OAReg artifact missing: {p}")
    source = _load_ply_xyz(src_path)
    deformed = _load_ply_xyz(def_path)
    if len(source) != len(deformed):
        raise ValueError(
            f"source.ply and deformed.ply must have same vertex count; "
            f"got {len(source)} vs {len(deformed)}"
        )
    pre_transform = None
    pre_path = os.path.join(oareg_data_dir, "pre_alignment.npy")
    if os.path.exists(pre_path):
        pre_transform = np.load(pre_path).astype(np.float64)
        print(f"[OARegField] Loaded pre-alignment SE(3) from {pre_path} "
              f"(|t|={np.linalg.norm(pre_transform[:3, 3])*1000:.1f}mm).")
    disp = deformed - source
    print(
        f"[OARegField] Loaded explicit OAReg deformation field from "
        f"{oareg_data_dir}: n={len(source)}, "
        f"|disp| mean={np.linalg.norm(disp, axis=1).mean()*1000:.1f}mm, "
        f"max={np.linalg.norm(disp, axis=1).max()*1000:.1f}mm, k={k}"
    )
    return OARegDeformedFieldWarp(
        source=source,
        deformed=deformed,
        pre_transform=pre_transform,
        k=k,
    )

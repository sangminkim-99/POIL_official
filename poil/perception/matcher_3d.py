"""
3D keypoint matching and rigid+anisotropic-scale transform optimization.

Mirrors semantic_transfer/matcher.py but operates in 3D:
  - Spatial FPS in 3D Euclidean space
  - SO(3) rotation sampling (principal + diagonal + Fibonacci)
  - Brute-force rigid transform initialization
  - Gradient-based optimization over (R, scale, t) — 9 DOF rather than a
    full 12-DOF affine (no shear). R via 6D rep (Zhou et al. 2019),
    scale per-axis in log space, t unconstrained.
  - Output is still a 3x4 matrix A = [R @ diag(s) | t] for downstream use.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .pointcloud import PointCloud3D


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class Keypoint3D:
    """A single 3D keypoint with position and DINOv2 feature."""
    position: np.ndarray      # (3,) world XYZ
    feature: torch.Tensor     # (D,)
    region_name: str


@dataclass
class AffineKeypointMatch3D:
    """A correspondence from 3D affine-based matching."""
    demo_kp: Keypoint3D
    target_xyz: np.ndarray    # (3,) transformed position
    similarity: float

    def __repr__(self) -> str:
        dp = self.demo_kp.position
        tp = self.target_xyz
        return (
            f"AffineMatch3D({self.demo_kp.region_name}"
            f"({dp[0]:.3f},{dp[1]:.3f},{dp[2]:.3f}) -> "
            f"({tp[0]:.3f},{tp[1]:.3f},{tp[2]:.3f}), "
            f"sim={self.similarity:.3f})"
        )


@dataclass
class BruteforceDebug:
    """Debug data from brute-force initialization."""
    demo_anchors: np.ndarray       # (Na, 3)
    target_anchors: np.ndarray     # (Nb, 3)
    rotations: np.ndarray          # (n_rots, 3, 3)
    scale: float
    costs: np.ndarray              # (n_rots, Na, Nb)
    demo_keypoint_pos: np.ndarray  # (N, 3) all demo keypoints
    target_cloud_pos: np.ndarray   # (M, 3) all target points


@dataclass
class AffineResult3D:
    """Result of 3D affine transform optimization."""
    affine_matrix: np.ndarray       # (3, 4)
    matches: List[AffineKeypointMatch3D]
    init_candidates: List[Tuple[np.ndarray, float]] = field(default_factory=list)
    bruteforce_debug: Optional[BruteforceDebug] = None

    def map_point(self, xyz: np.ndarray) -> np.ndarray:
        """Apply 3D affine: A @ [x, y, z, 1]^T."""
        homo = np.array([xyz[0], xyz[1], xyz[2], 1.0], dtype=np.float64)
        return self.affine_matrix.astype(np.float64) @ homo

    def map_points(self, points: np.ndarray) -> np.ndarray:
        """Apply 3D affine to (M, 3) array. Returns (M, 3)."""
        M = points.shape[0]
        homo = np.hstack([points, np.ones((M, 1))]).astype(np.float64)
        return homo @ self.affine_matrix.astype(np.float64).T


# ---------------------------------------------------------------------------
# Farthest Point Sampling in 3D
# ---------------------------------------------------------------------------

def spatial_fps_3d(
    positions: np.ndarray,
    n_samples: int,
) -> np.ndarray:
    """
    Greedy FPS in 3D Euclidean space.

    Parameters
    ----------
    positions : (K, 3) array
    n_samples : int

    Returns
    -------
    selected : (n_samples,) index array
    """
    K = positions.shape[0]
    if n_samples >= K:
        return np.arange(K)

    selected = [0]
    min_dists = np.sum((positions - positions[0]) ** 2, axis=1)

    for _ in range(1, n_samples):
        idx = int(np.argmax(min_dists))
        selected.append(idx)
        dists = np.sum((positions - positions[idx]) ** 2, axis=1)
        min_dists = np.minimum(min_dists, dists)

    return np.array(selected)


# ---------------------------------------------------------------------------
# Keypoint extraction from point clouds
# ---------------------------------------------------------------------------

def extract_keypoints_3d(
    cloud: PointCloud3D,
    n_keypoints: int = 64,
    region_name: Optional[str] = None,
) -> List[Keypoint3D]:
    """
    Extract up to n_keypoints from a point cloud using spatial FPS.

    Parameters
    ----------
    cloud : PointCloud3D — features optional
    n_keypoints : int
    region_name : str, optional — override cloud.region_name

    Returns
    -------
    keypoints : list of Keypoint3D
    """
    # Selection is spatial FPS; the features are only carried along for
    # feature-based matching downstream.  A cloud without them used to return
    # NOTHING here, which turned "DINOv2 was not loaded" into "the part has no
    # keypoints" several stages later, where it reads as a segmentation
    # failure.  Carry an empty feature instead and let whoever actually needs
    # one say so.
    if len(cloud.points) == 0:
        return []
    has_feat = cloud.features is not None

    name = region_name or cloud.region_name or "unknown"
    n = len(cloud.points)

    if n > n_keypoints:
        selected = spatial_fps_3d(cloud.points, n_keypoints)
    else:
        selected = np.arange(n)

    keypoints = []
    for idx in selected:
        keypoints.append(Keypoint3D(
            position=cloud.points[idx].copy(),
            feature=(cloud.features[idx] if has_feat else torch.zeros(0)),
            region_name=name,
        ))
    return keypoints


# ---------------------------------------------------------------------------
# SO(3) rotation sampling
# ---------------------------------------------------------------------------

def _sample_so3_rotations(n_rotations: int = 48) -> np.ndarray:
    """
    Sample diverse SO(3) rotation matrices.

    Strategy:
    - 12 principal-axis rotations (90-degree increments around X, Y, Z)
    - 12 diagonal-axis rotations (120-degree increments around [1,1,0] etc.)
    - Remaining via Fibonacci sphere sampling of rotation axes + angle

    Returns
    -------
    rotations : (n_rotations, 3, 3) array
    """
    rotations = []

    # --- Principal axis rotations: 4 angles x 3 axes = 12 ---
    for angle in [0, np.pi/2, np.pi, 3*np.pi/2]:
        c, s = np.cos(angle), np.sin(angle)
        # Around X
        rotations.append(np.array([[1, 0, 0], [0, c, -s], [0, s, c]]))
        # Around Y
        rotations.append(np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]))
        # Around Z
        rotations.append(np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]))

    # --- Diagonal axis rotations: [1,1,0], [1,0,1], [0,1,1], [1,1,1] x 3 angles = 12 ---
    diag_axes = [
        np.array([1, 1, 0]),
        np.array([1, 0, 1]),
        np.array([0, 1, 1]),
        np.array([1, 1, 1]),
    ]
    for axis in diag_axes:
        axis = axis / np.linalg.norm(axis)
        for angle in [2*np.pi/3, 4*np.pi/3, np.pi]:
            rotations.append(_axis_angle_to_rotmat(axis, angle))

    # --- Fibonacci sphere for remaining ---
    n_remaining = max(0, n_rotations - len(rotations))
    if n_remaining > 0:
        golden_ratio = (1 + np.sqrt(5)) / 2
        for i in range(n_remaining):
            theta = np.arccos(1 - 2 * (i + 0.5) / n_remaining)
            phi = 2 * np.pi * i / golden_ratio
            axis = np.array([
                np.sin(theta) * np.cos(phi),
                np.sin(theta) * np.sin(phi),
                np.cos(theta),
            ])
            angle = np.pi * (i + 1) / n_remaining  # spread angles
            rotations.append(_axis_angle_to_rotmat(axis, angle))

    # Truncate or keep all
    rotations = rotations[:n_rotations]
    return np.array(rotations)


def _axis_angle_to_rotmat(axis: np.ndarray, angle: float) -> np.ndarray:
    """Convert axis-angle to 3x3 rotation matrix (Rodrigues)."""
    axis = axis / (np.linalg.norm(axis) + 1e-12)
    K = np.array([
        [0, -axis[2], axis[1]],
        [axis[2], 0, -axis[0]],
        [-axis[1], axis[0], 0],
    ])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K


def _rot6d_to_matrix(r6: torch.Tensor) -> torch.Tensor:
    """6D rotation rep (Zhou et al. 2019) -> 3x3 rotation via Gram-Schmidt.

    r6: (..., 6). Output: (..., 3, 3) with columns as orthonormal basis.
    """
    a1 = r6[..., :3]
    a2 = r6[..., 3:]
    b1 = F.normalize(a1, dim=-1)
    b2 = F.normalize(a2 - (a2 * b1).sum(dim=-1, keepdim=True) * b1, dim=-1)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack([b1, b2, b3], dim=-1)


def _matrix_to_rot6d(R: torch.Tensor) -> torch.Tensor:
    """First two columns of R flattened. Inverse of _rot6d_to_matrix for proper R."""
    return torch.cat([R[..., :, 0], R[..., :, 1]], dim=-1)


def _sample_z_rotations(n_rotations: int = 72) -> np.ndarray:
    """Sample rotation matrices around Z axis only (upright objects).

    Returns (n_rotations, 3, 3) array of Rz matrices evenly spaced in [0, 2pi).
    """
    angles = np.linspace(0, 2 * np.pi, n_rotations, endpoint=False)
    rotations = []
    for angle in angles:
        c, s = np.cos(angle), np.sin(angle)
        rotations.append(np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]))
    return np.array(rotations)


# ---------------------------------------------------------------------------
# 3D Affine Matcher
# ---------------------------------------------------------------------------

class AffineMatcher3D:
    """
    Find a 3x4 affine transform mapping demo keypoints to the target
    feature field, using brute-force initialization + gradient optimization.

    Parameters
    ----------
    n_keypoints : int
        Max keypoints per part cloud.
    min_similarity : float
        Discard matches below this threshold.
    """

    def __init__(
        self,
        n_keypoints: int = 64,
        min_similarity: float = 0.3,
    ):
        self.n_keypoints = n_keypoints
        self.min_similarity = min_similarity

    def match_affine_3d(
        self,
        demo_kps: List[Keypoint3D],
        target_cloud: PointCloud3D,
        n_iters: int = 2000,
        lr: float = 0.003,
        n_starts: int = 5,
        n_anchors: int = 8,
        n_rotations: int = 72,
        spatial_penalty_weight: float = 1.0,
        feature_weight: float = 0.0,
        cascaded_chamfer_threshold: float = 0.15,
        demo_object_cloud: Optional[PointCloud3D] = None,
        target_object_cloud: Optional[PointCloud3D] = None,
        object_weight: float = 0.0,
        object_n_samples: int = 256,
    ) -> AffineResult3D:
        """
        Find the best 3x4 affine transform from demo to target.

        Uses a cascaded approach:
          Stage 1: Z-only rotation (for same-category, upright objects).
          Stage 2: Full SO(3) rotation (fallback if Stage 1 chamfer > threshold).

        Parameters
        ----------
        demo_kps : list of Keypoint3D
        target_cloud : PointCloud3D with features
        n_iters : int — gradient descent iterations per start
        lr : float — Adam learning rate
        n_starts : int — number of multi-start initializations
        n_anchors : int — FPS anchors for brute-force init
        n_rotations : int — SO(3) rotation samples (Stage 2)
        spatial_penalty_weight : float — weight for chamfer distance penalty
        feature_weight : float — weight for DINOv2 feature loss (0 = geometry-only)
        cascaded_chamfer_threshold : float — normalized chamfer threshold.
            If Stage 1 (z-only) achieves chamfer below this, skip Stage 2.

        Returns
        -------
        AffineResult3D
        """
        if not demo_kps or target_cloud.features is None or len(target_cloud.points) == 0:
            return AffineResult3D(
                affine_matrix=np.eye(3, 4, dtype=np.float32),
                matches=[],
            )

        # Pre-sample object clouds once (FPS) so the optimization loop
        # does cheap chamfer over a fixed-size point set.
        demo_object_pos = self._sample_object_pos(demo_object_cloud, object_n_samples)
        target_object_pos = self._sample_object_pos(target_object_cloud, object_n_samples)

        # Stage 1: Z-only rotation
        print("\n    [Stage 1] Z-only rotation alignment...")
        z_rots = _sample_z_rotations(n_rotations)
        result_z = self._run_affine_optimization(
            demo_kps, target_cloud,
            n_iters=n_iters, lr=lr, n_starts=n_starts, n_anchors=n_anchors,
            rotations_override=z_rots,
            spatial_penalty_weight=spatial_penalty_weight,
            feature_weight=feature_weight,
            demo_object_pos=demo_object_pos,
            target_object_pos=target_object_pos,
            object_weight=object_weight,
        )
        chamfer_z = result_z["best_chamfer"]
        print(f"    [Stage 1] Best chamfer: {chamfer_z:.4f} "
              f"(threshold: {cascaded_chamfer_threshold})")

        if chamfer_z <= cascaded_chamfer_threshold:
            print(f"    [Stage 1] Z-only sufficient — skipping full SO(3).")
            return result_z["result"]

        # Stage 2: Full SO(3) rotation (fallback)
        print(f"\n    [Stage 2] Full SO(3) rotation alignment (z-only chamfer too high)...")
        result_full = self._run_affine_optimization(
            demo_kps, target_cloud,
            n_iters=n_iters, lr=lr, n_starts=n_starts, n_anchors=n_anchors,
            rotations_override=None, n_rotations=n_rotations,
            spatial_penalty_weight=spatial_penalty_weight,
            feature_weight=feature_weight,
            demo_object_pos=demo_object_pos,
            target_object_pos=target_object_pos,
            object_weight=object_weight,
        )
        chamfer_full = result_full["best_chamfer"]
        print(f"    [Stage 2] Best chamfer: {chamfer_full:.4f}")

        # Pick the better result
        if chamfer_z <= chamfer_full:
            print(f"    [Cascade] Z-only was better — using Stage 1 result.")
            return result_z["result"]
        else:
            print(f"    [Cascade] Full SO(3) was better — using Stage 2 result.")
            return result_full["result"]

    def match_sim3_3d(
        self,
        demo_kps: List[Keypoint3D],
        target_cloud: PointCloud3D,
        demo_part_cloud: Optional[PointCloud3D] = None,
        refine_icp: bool = False,
        icp_max_corr: float = 0.05,
        icp_iters: int = 60,
        fit_fps_n: int = 15,
    ) -> AffineResult3D:
        """Correspondence-free SIM(3) registration of the demo part -> target part.

        A shape-preserving alternative to match_affine_3d's gradient optimizer,
        whose free per-axis scale + chamfer loss can anisotropically DISTORT the
        part (observed scales 1.29/0.87 on what should be a rigid same-object
        move). Here the transform is a similarity — rotation + translation + ONE
        isotropic scale — so it cannot distort.

        Closed-form ONE-SHOT (no iteration): align centroids + principal axes
        (covariance SVD) + an isotropic scale (RMS-radius ratio). PCA leaves the
        axis assignment ambiguous, so all 24 proper (det=+1) axis sign/permutation
        candidates are scored by demo->target chamfer and the best is kept — this
        resolves both sign and (near-symmetric) axis-order ambiguity in one pass.

        ``refine_icp`` optionally polishes with open3d ICP, but note ICP is a LOCAL
        step: if the PCA candidate is in the wrong basin it can't recover, so the
        one-shot result is what actually determines correctness — check it first.

        ``fit_fps_n`` farthest-point-samples both clouds to that many points
        BEFORE the moments are taken (0 uses every point).  All three moments —
        centroid, principal axes, RMS radius — are density-weighted, so a cloud
        that is dense in one region and sparse elsewhere drags all three there.
        That is not hypothetical: on this cell the sensor returns depth over the
        top arc of a mug handle and almost none over its sides, and fitting the
        raw clouds put the demo handle floating clear ABOVE the target with
        scale 0.999, i.e. the demo squashed onto the observed arc.  Sampling for
        spatial coverage instead of point count gives scale ~1.45 and lands the
        two arcs on each other.

        15 measured against alternatives on that data (target->demo residual,
        the direction that asks whether every OBSERVED target point is
        explained): raw 5.4 mm, FPS 10/15/20 4.8/4.4/4.8 mm, FPS 40 6.3 mm,
        voxel 4 mm 6.6 mm.  Above ~40 the original density reasserts itself.
        Two independent equalizers (FPS and voxel) agree on the scale and only
        the raw fit disagrees, which is what makes it bias rather than noise.

        A caveat worth keeping: this fixes the DENSITY imbalance, not the
        missing coverage.  While the handle's middle is unobserved, the scale
        cannot be confirmed — FPS favours extremes, so it can overshoot.

        No feature correspondences needed: for the same/similar part in a new pose
        the two clouds are near-congruent, so geometry alone recovers the pose.
        Residual non-rigid shape difference is left to a downstream OAReg warp.

        Returns AffineResult3D whose affine_matrix (3,4) is the SIM(3).
        """
        from itertools import permutations, product
        from scipy.spatial import cKDTree

        demo_pts = (
            np.asarray(demo_part_cloud.points, dtype=np.float64)
            if demo_part_cloud is not None and len(demo_part_cloud.points) > 0
            else np.array([kp.position for kp in demo_kps], dtype=np.float64)
        )
        tgt_pts = np.asarray(target_cloud.points, dtype=np.float64)

        # Sample for spatial COVERAGE, not point count, before taking moments.
        # The full clouds are kept for the ICP polish and for reporting.
        if fit_fps_n and fit_fps_n > 0:
            demo_fit = demo_pts[spatial_fps_3d(demo_pts, int(fit_fps_n))]
            tgt_fit = tgt_pts[spatial_fps_3d(tgt_pts, int(fit_fps_n))]
            print(f"    [sim3] fitting on {len(demo_fit)}/{len(tgt_fit)} "
                  f"FPS points (of {len(demo_pts)}/{len(tgt_pts)})")
        else:
            demo_fit, tgt_fit = demo_pts, tgt_pts

        # ---- Closed-form PCA similarity (one shot) ----
        cd, ct = demo_fit.mean(axis=0), tgt_fit.mean(axis=0)
        Dd, Dt = demo_fit - cd, tgt_fit - ct
        Ud = np.linalg.svd(Dd.T @ Dd)[0]   # demo principal axes (columns, desc.)
        Ut = np.linalg.svd(Dt.T @ Dt)[0]   # target principal axes
        # RMS-radius ratio — use MEAN (not sum) so the isotropic scale is
        # independent of the two clouds' point counts. With .sum() the scale is
        # off by sqrt(N_t / N_d): rotation (unit PCA axes) stays correct while
        # scale is wrong whenever demo and target have different #points.
        s0 = float(np.sqrt((Dt ** 2).mean() / max((Dd ** 2).mean(), 1e-12)))

        # 24 proper (det=+1) signed permutations = the axis sign/order ambiguity.
        P24 = []
        for perm in permutations(range(3)):
            for sgn in product((1.0, -1.0), repeat=3):
                P = np.zeros((3, 3))
                for i, j in enumerate(perm):
                    P[i, j] = sgn[i]
                if abs(np.linalg.det(P) - 1.0) < 1e-6:
                    P24.append(P)

        # Score the axis candidates on the same sampled clouds the moments came
        # from: scoring against the raw target would re-introduce, through the
        # chamfer, exactly the density weighting the sampling just removed.
        tree = cKDTree(tgt_fit)
        best = None
        for P in P24:
            R = Ut @ P @ Ud.T
            mapped = (s0 * (Dd @ R.T)) + ct
            chamfer = float(tree.query(mapped)[0].mean())
            if best is None or chamfer < best[0]:
                best = (chamfer, R)
        init_chamfer, R0 = best
        T = np.eye(4)
        T[:3, :3] = s0 * R0
        T[:3, 3] = ct - s0 * R0 @ cd

        # ---- Optional ICP polish (local; won't fix a wrong PCA basin) ----
        if refine_icp:
            import open3d as o3d
            src = o3d.geometry.PointCloud()
            src.points = o3d.utility.Vector3dVector(demo_pts)
            dst = o3d.geometry.PointCloud()
            dst.points = o3d.utility.Vector3dVector(tgt_pts)
            reg = o3d.pipelines.registration.registration_icp(
                src, dst, icp_max_corr, T,
                o3d.pipelines.registration.TransformationEstimationPointToPoint(with_scaling=True),
                o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=icp_iters),
            )
            T = np.asarray(reg.transformation, dtype=np.float64)
            print(f"    [SIM3] +ICP fitness={reg.fitness:.3f} rmse={reg.inlier_rmse:.4f}")

        affine = T[:3, :4].astype(np.float32)
        scale = float(np.cbrt(max(np.linalg.det(T[:3, :3]), 1e-12)))
        # Report on the FULL clouds as well as the sampled fit.  target->demo is
        # the direction that says whether every OBSERVED target point is
        # explained by the demo shape; demo->target is the one a density-biased
        # fit can cheat by squashing the demo onto whatever region was measured,
        # so it is shown but should not be read as the quality of the fit.
        full_tree = cKDTree(tgt_pts)
        mapped_full = (T[:3, :3] @ demo_pts.T).T + T[:3, 3]
        fwd = float(full_tree.query(mapped_full)[0].mean())
        cov = float(cKDTree(mapped_full).query(tgt_pts)[0].mean())
        print(f"    [SIM3] one-shot chamfer={init_chamfer:.4f}  scale={scale:.3f}  "
              f"(refine_icp={refine_icp})")
        print(f"    [SIM3] full clouds: target->demo={cov * 1000:.1f} mm  "
              f"demo->target={fwd * 1000:.1f} mm")

        # ---- correspondences for downstream (map demo kps -> nearest target) ----
        # Against the FULL target: the sampled tree exists to keep the fit
        # unbiased, but a similarity quoted against 15 points would be noise.
        A = affine.astype(np.float64)
        matches = []
        for kp in demo_kps:
            m = A @ np.array([kp.position[0], kp.position[1], kp.position[2], 1.0])
            d, _ = full_tree.query(m)
            matches.append(AffineKeypointMatch3D(
                demo_kp=kp, target_xyz=m.astype(np.float32),
                similarity=float(1.0 / (1.0 + d)),
            ))
        return AffineResult3D(affine_matrix=affine, matches=matches)

    def _sample_object_pos(self, object_cloud: Optional[PointCloud3D],
                           n_samples: int) -> Optional[np.ndarray]:
        """FPS-sample down a (potentially huge) object pcd to ``n_samples``
        points so the per-step chamfer in the optimization loop stays
        cheap. Returns ``None`` if the cloud is empty / unavailable."""
        if object_cloud is None or len(object_cloud.points) == 0:
            return None
        pts = object_cloud.points
        if len(pts) <= n_samples:
            return pts.astype(np.float32)
        idx = spatial_fps_3d(pts, n_samples)
        return pts[idx].astype(np.float32)

    def _run_affine_optimization(
        self,
        demo_kps: List[Keypoint3D],
        target_cloud: PointCloud3D,
        n_iters: int = 2000,
        lr: float = 0.003,
        n_starts: int = 5,
        n_anchors: int = 8,
        rotations_override: Optional[np.ndarray] = None,
        n_rotations: int = 72,
        spatial_penalty_weight: float = 1.0,
        feature_weight: float = 0.0,
        demo_object_pos: Optional[np.ndarray] = None,
        target_object_pos: Optional[np.ndarray] = None,
        object_weight: float = 0.0,
    ) -> dict:
        """Run affine optimization with given rotation set.

        Returns dict with 'result' (AffineResult3D) and 'best_chamfer' (float).
        """
        device = demo_kps[0].feature.device

        demo_pos = torch.tensor(
            np.array([kp.position for kp in demo_kps]), dtype=torch.float32, device=device,
        )
        target_pos = torch.tensor(
            target_cloud.points, dtype=torch.float32, device=device,
        )
        demo_feats = F.normalize(
            torch.stack([kp.feature for kp in demo_kps]), p=2, dim=-1,
        )
        target_feats = F.normalize(
            target_cloud.features.to(device), p=2, dim=-1,
        )

        # Temperature annealing based on target extent
        with torch.no_grad():
            t_extent = target_pos.max(dim=0).values - target_pos.min(dim=0).values
            t_diag = float(t_extent.norm().item())
            temp_start = max(t_diag * 0.3, 0.01)
            temp_end = max(t_diag * 0.02, 0.001)

        N = demo_pos.shape[0]
        ones = torch.ones(N, 1, device=device)
        demo_homo = torch.cat([demo_pos, ones], dim=1)  # (N, 4)

        # PCA of demo keypoints — anisotropic scale acts along these axes
        # rather than world XYZ. With per-part keypoints, this aligns S
        # with the part's principal directions (e.g. handle arc).
        with torch.no_grad():
            centered = demo_pos - demo_pos.mean(dim=0, keepdim=True)
            _, _, Vh = torch.linalg.svd(centered, full_matrices=False)
            R_pca = Vh.T.contiguous()  # (3, 3) — columns are principal axes (descending)
            if torch.det(R_pca) < 0:
                R_pca = R_pca.clone()
                R_pca[:, -1] = -R_pca[:, -1]

        # Object-cloud chamfer setup. Like ``goalpoint.goal_matching``,
        # we add a low-weight object chamfer term so the affine doesn't
        # land on the wrong side of the body just to fit the (small)
        # part chamfer. Both objects are FPS-sampled to a fixed size
        # before reaching here so the per-step chamfer is cheap.
        use_object = (
            object_weight > 0.0
            and demo_object_pos is not None
            and target_object_pos is not None
        )
        if use_object:
            demo_obj_t = torch.tensor(demo_object_pos, dtype=torch.float32, device=device)
            target_obj_t = torch.tensor(target_object_pos, dtype=torch.float32, device=device)
            ones_obj = torch.ones(demo_obj_t.shape[0], 1, device=device)
            demo_obj_homo = torch.cat([demo_obj_t, ones_obj], dim=1)  # (No, 4)
            with torch.no_grad():
                obj_extent = target_obj_t.max(dim=0).values - target_obj_t.min(dim=0).values
                obj_diag = float(obj_extent.norm().item())
            print(f"    Object chamfer: weight={object_weight}, "
                  f"demo_pts={demo_obj_t.shape[0]}, target_pts={target_obj_t.shape[0]}, "
                  f"obj_diag={obj_diag:.3f}")
        else:
            obj_diag = 1.0  # unused

        # Brute-force initialization
        inits, init_costs, bf_debug = self._generate_bruteforce_inits_3d(
            demo_pos, target_pos, demo_feats, target_feats,
            n_select=n_starts, n_anchors=n_anchors,
            rotations_override=rotations_override,
            n_rotations=n_rotations,
            spatial_penalty_weight=spatial_penalty_weight,
            feature_weight=feature_weight,
        )

        init_candidates_data = [
            (inits[i].cpu().numpy(), init_costs[i])
            for i in range(len(inits))
        ]

        use_features = feature_weight > 0.0
        if use_features:
            print(f"    Temperature annealing: {temp_start:.4f} -> {temp_end:.4f}")
        print(f"    Mode: {'feature+geometry' if use_features else 'geometry-only'} "
              f"(feature_weight={feature_weight})")

        # Multi-start optimization over (r6, log_scale, t) — 9 DOF, no shear.
        best_loss = float("inf")
        best_chamfer = float("inf")
        best_rst = None  # (r6, log_scale, t)

        for init_idx, init_affine in enumerate(inits):
            # Decompose brute-force init (A = s*R, isotropic) into (R, s, t).
            A_init = init_affine[:, :3]
            t_init = init_affine[:, 3].clone()
            scale_init = torch.norm(A_init, dim=0).clamp(min=1e-8)  # (3,)
            R_init = A_init / scale_init.unsqueeze(0)
            # Correct reflection so det(R) = +1 (brute-force should already satisfy).
            if torch.det(R_init) < 0:
                R_init = R_init.clone()
                R_init[:, 2] = -R_init[:, 2]
            r6 = _matrix_to_rot6d(R_init).clone().requires_grad_(True)
            log_scale = torch.log(scale_init).clone().requires_grad_(True)
            t = t_init.clone().requires_grad_(True)

            optimizer = torch.optim.Adam([r6, log_scale, t], lr=lr)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=n_iters, eta_min=lr / 10.0,
            )

            for it in range(n_iters):
                optimizer.zero_grad()

                R = _rot6d_to_matrix(r6)          # (3, 3)
                S = torch.exp(log_scale)          # (3,) — scales along demo PCA axes
                # A = R @ R_pca @ diag(S) @ R_pca.T : scale per demo principal axis
                A = (R @ R_pca) * S.unsqueeze(0) @ R_pca.T  # (3, 3)
                affine_params = torch.cat([A, t.unsqueeze(-1)], dim=-1)  # (3, 4)

                transformed = demo_homo @ affine_params.T  # (N, 3)
                dists = torch.cdist(transformed, target_pos)  # (N, M)

                # Spatial penalty (bidirectional chamfer, d2t-weighted)
                demo_to_target = (dists.min(dim=1).values / (t_diag + 1e-8)).mean()
                target_to_demo = (dists.min(dim=0).values / (t_diag + 1e-8)).mean()
                spatial_penalty = 0.5 * demo_to_target + 0.5 * target_to_demo

                loss = spatial_penalty_weight * spatial_penalty

                # Object-cloud chamfer (low-weight regularizer). Same
                # affine applied to the demo object pcd; bidirectional
                # chamfer to the target object pcd, normalized by the
                # object's own bbox diagonal so it's in [0, ~1] range
                # and the weight stays dimensionless.
                if use_object:
                    transformed_obj = demo_obj_homo @ affine_params.T  # (No, 3)
                    obj_dists = torch.cdist(transformed_obj, target_obj_t)
                    od2t = (obj_dists.min(dim=1).values / (obj_diag + 1e-8)).mean()
                    ot2d = (obj_dists.min(dim=0).values / (obj_diag + 1e-8)).mean()
                    object_penalty = 0.5 * od2t + 0.5 * ot2d
                    loss = loss + object_weight * object_penalty

                # Feature loss (optional — skip expensive softmax+matmul when weight=0)
                if use_features:
                    progress = it / max(n_iters - 1, 1)
                    temperature = temp_end + 0.5 * (temp_start - temp_end) * (
                        1.0 + np.cos(progress * np.pi)
                    )
                    weights = F.softmax(-dists / temperature, dim=1)  # (N, M)
                    interp_feats = F.normalize(weights @ target_feats, p=2, dim=-1)
                    feat_loss = -(demo_feats * interp_feats).sum(dim=-1).mean()
                    loss = loss + feature_weight * feat_loss

                loss.backward()
                torch.nn.utils.clip_grad_norm_([r6, log_scale, t], max_norm=1.0)
                optimizer.step()
                scheduler.step()

                if it % 200 == 0:
                    cur_lr = optimizer.param_groups[0]['lr']
                    log_parts = [
                        f"    Start {init_idx+1}/{len(inits)}  "
                        f"Iter {it}/{n_iters}  "
                        f"Loss: {loss.item():.4f}  "
                        f"Chamfer: {spatial_penalty.item():.4f} "
                        f"(d2t={demo_to_target.item():.4f}, t2d={target_to_demo.item():.4f})",
                    ]
                    if use_object:
                        log_parts.append(f"  Obj: {object_penalty.item():.4f}")
                    if use_features:
                        log_parts.append(f"  Feat: {feat_loss.item():.4f}")
                    log_parts.append(f"  LR: {cur_lr:.5f}")
                    print("".join(log_parts))

            final_loss = loss.item()
            final_chamfer = spatial_penalty.item()
            if final_loss < best_loss:
                best_loss = final_loss
                best_chamfer = final_chamfer
                best_rst = (
                    r6.detach().clone(),
                    log_scale.detach().clone(),
                    t.detach().clone(),
                )

        print(f"    Best loss: {best_loss:.4f}, chamfer: {best_chamfer:.4f}")

        # Reconstruct best 3x4 affine from (r6, log_scale, t).
        with torch.no_grad():
            r6_b, log_scale_b, t_b = best_rst
            R_b = _rot6d_to_matrix(r6_b)
            S_b = torch.exp(log_scale_b)
            A_b = (R_b @ R_pca) * S_b.unsqueeze(0) @ R_pca.T
            best_params = torch.cat([A_b, t_b.unsqueeze(-1)], dim=-1)  # (3, 4)
            print(
                f"    Best scale (along demo PCA axes): "
                f"[{S_b[0].item():.3f}, {S_b[1].item():.3f}, {S_b[2].item():.3f}]"
            )

        affine_matrix = best_params.cpu().numpy()

        with torch.no_grad():
            transformed = demo_homo @ best_params.T
            dists = torch.cdist(transformed, target_pos)
            weights = F.softmax(-dists / temp_end, dim=1)
            interp_feats = F.normalize(weights @ target_feats, p=2, dim=-1)
            sims = (demo_feats * interp_feats).sum(dim=-1).cpu().numpy()
            transformed_np = transformed.cpu().numpy()

        matches = []
        for i in range(len(demo_kps)):
            matches.append(AffineKeypointMatch3D(
                demo_kp=demo_kps[i],
                target_xyz=transformed_np[i],
                similarity=float(sims[i]),
            ))
        matches.sort(key=lambda m: m.similarity, reverse=True)

        result = AffineResult3D(
            affine_matrix=affine_matrix,
            matches=matches,
            init_candidates=init_candidates_data,
            bruteforce_debug=bf_debug,
        )
        return {"result": result, "best_chamfer": best_chamfer}

    @staticmethod
    def _generate_bruteforce_inits_3d(
        demo_pos: torch.Tensor,
        target_pos: torch.Tensor,
        demo_feats: torch.Tensor,
        target_feats: torch.Tensor,
        n_select: int = 5,
        n_anchors: int = 8,
        n_rotations: int = 48,
        rotations_override: Optional[np.ndarray] = None,
        spatial_penalty_weight: float = 1.0,
        feature_weight: float = 0.0,
    ) -> Tuple[List[torch.Tensor], List[float], BruteforceDebug]:
        """
        Brute-force rigid transform initialization in 3D.

        Enumerates (demo_anchor, target_anchor, rotation) triples,
        evaluates cost, and returns the top n_select.
        """
        device = demo_pos.device
        N, D = demo_feats.shape
        M = target_pos.shape[0]

        # FPS anchor selection
        Na = min(n_anchors, N)
        Nb = min(n_anchors, M)

        if N > Na:
            da_idx = spatial_fps_3d(demo_pos.cpu().numpy(), Na)
        else:
            da_idx = np.arange(N)

        if M > Nb:
            tb_idx = spatial_fps_3d(target_pos.cpu().numpy(), Nb)
        else:
            tb_idx = np.arange(M)

        demo_anchors = demo_pos[da_idx]      # (Na, 3)
        target_anchors = target_pos[tb_idx]  # (Nb, 3)

        # Scale from bounding box diagonal ratio
        demo_extent = demo_pos.max(dim=0).values - demo_pos.min(dim=0).values
        target_extent = target_pos.max(dim=0).values - target_pos.min(dim=0).values
        scale = float((target_extent.norm() / (demo_extent.norm() + 1e-8)).item())
        scale = max(0.2, min(scale, 5.0))

        # Sample rotations (z-only or full SO(3))
        if rotations_override is not None:
            rotations_np = rotations_override
        else:
            rotations_np = _sample_so3_rotations(n_rotations)
        rotations = torch.tensor(rotations_np, dtype=torch.float32, device=device)
        n_rots = rotations.shape[0]

        # Scale the rotations: A = s * R
        scaled_rots = scale * rotations  # (n_rots, 3, 3)

        # Build all candidate affine matrices
        # T(x) = A @ (x - demo_anchor) + target_anchor
        # = A @ x + (target_anchor - A @ demo_anchor)
        # = A @ x + t  where t = target_anchor - A @ demo_anchor
        R_da = torch.einsum('rij,nj->rni', scaled_rots, demo_anchors)  # (n_rots, Na, 3)
        # trans[r, a, b] = target_anchors[b] - R_da[r, a]
        trans = target_anchors[None, None, :, :] - R_da[:, :, None, :]  # (n_rots, Na, Nb, 3)

        K = n_rots * Na * Nb
        A_flat = scaled_rots[:, None, None, :, :].expand(
            n_rots, Na, Nb, 3, 3,
        ).contiguous().reshape(K, 3, 3)
        t_flat = trans.reshape(K, 3)

        # Combine into (K, 3, 4) affine matrices
        affine_all = torch.cat([A_flat, t_flat.unsqueeze(-1)], dim=-1)  # (K, 3, 4)

        # Evaluate cost (batched, hard-NN)
        ones = torch.ones(N, 1, device=device)
        demo_homo = torch.cat([demo_pos, ones], dim=1)  # (N, 4)

        t_diag = float((target_pos.max(dim=0).values - target_pos.min(dim=0).values).norm().item()) + 1e-8

        chunk_size = 256
        all_costs = []

        with torch.no_grad():
            for start in range(0, K, chunk_size):
                end = min(start + chunk_size, K)
                chunk_A = affine_all[start:end]  # (C, 3, 4)
                C = end - start

                warped = torch.einsum('cij,nj->cni', chunk_A, demo_homo)  # (C, N, 3)
                warped_flat = warped.reshape(C * N, 3)
                dists = torch.cdist(warped_flat, target_pos)  # (C*N, M)

                # Bidirectional chamfer (d2t-weighted)
                demo_to_target = (dists.min(dim=1).values.reshape(C, N) / t_diag).mean(dim=-1)
                target_to_demo = (dists.reshape(C, N, M).min(dim=1).values / t_diag).mean(dim=-1)
                spatial_penalty = 0.7 * demo_to_target + 0.3 * target_to_demo

                cost = spatial_penalty_weight * spatial_penalty

                if feature_weight > 0.0:
                    nn_idx = dists.argmin(dim=1)  # (C*N,)
                    nn_feats = target_feats[nn_idx].reshape(C, N, D)
                    cos_sim = (demo_feats.unsqueeze(0) * nn_feats).sum(dim=-1)  # (C, N)
                    cost = cost - feature_weight * cos_sim.mean(dim=-1)

                all_costs.append(cost)

        all_costs = torch.cat(all_costs)  # (K,)

        # Select top-n_select
        topk_vals, topk_idx = all_costs.topk(n_select, largest=False)
        result = [affine_all[idx].clone() for idx in topk_idx]
        costs_list = topk_vals.tolist()

        print(
            f"    Brute-force init: {K} candidates "
            f"({Na}x{Nb}x{n_rots} rot), scale={scale:.2f}, "
            f"top-{n_select} costs: {[f'{v:.3f}' for v in costs_list]}"
        )

        # Build debug data: costs reshaped as (n_rots, Na, Nb)
        costs_3d = all_costs.cpu().numpy().reshape(n_rots, Na, Nb)
        debug = BruteforceDebug(
            demo_anchors=demo_anchors.cpu().numpy(),
            target_anchors=target_anchors.cpu().numpy(),
            rotations=rotations_np,
            scale=scale,
            costs=costs_3d,
            demo_keypoint_pos=demo_pos.cpu().numpy(),
            target_cloud_pos=target_pos.cpu().numpy(),
        )

        return result, costs_list, debug

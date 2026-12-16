"""
Multi-view 3D-consistent object grounding via photometric test-time augmentation.

Problem: Rex-Omni is deterministic (greedy) and can grounding to different objects
across different views of the same scene, since the most-salient "mug-like"
object differs per viewpoint. The pipeline then operates on inconsistent 3D
points and the affine transform fails silently.

Solution: For each view, generate K photometric perturbations (brightness,
contrast, hue, noise) of the RGB image. Each perturbation passes through
Rex-Omni separately, yielding a candidate bbox. Each candidate's mask centroid
is unprojected to 3D using the view's depth + camera pose. Cluster all
candidates (across views + perturbations) in 3D. The cluster contributed to by
the most distinct views wins; for each view, the representative candidate from
the winning cluster is returned.

Photometric (not spatial) perturbations are used so the bbox coordinates need
no inverse-transform — they live in the original image's pixel space already.

Honest failure modes:
  * If Rex-Omni's bias toward a wrong distractor is robust to brightness/contrast
    changes in multiple views (e.g., scene 012), TTA does not produce diversity
    and the wrong cluster still wins.
  * If only one view can see the target mug clearly, the winning cluster has
    n_views == 1 → reported as `low_confidence`; downstream is expected to
    treat such a result as failed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageEnhance

from poil.perception.grounding import GroundingPhrase, SemanticGrounder
from poil.perception.segmentor import SAM2Segmentor

from .pointcloud import CameraView


# ---------------------------------------------------------------------------
# Photometric TTA
# ---------------------------------------------------------------------------

def photometric_perturbations(
    img: Image.Image,
    *,
    noise_std: float = 10.0,
    noise_seed: int = 42,
) -> Dict[str, Image.Image]:
    """Return {name: image} for a fixed family of photometric variants.

    All variants preserve pixel coordinates exactly; bboxes detected on any
    variant can be used as-is on the original image.
    """
    out: Dict[str, Image.Image] = {"identity": img}

    # Brightness ±20%
    out["bright_up"] = ImageEnhance.Brightness(img).enhance(1.2)
    out["bright_dn"] = ImageEnhance.Brightness(img).enhance(0.8)

    # Contrast ±20%
    out["contrast_up"] = ImageEnhance.Contrast(img).enhance(1.2)
    out["contrast_dn"] = ImageEnhance.Contrast(img).enhance(0.8)

    # Color saturation jitter
    out["color_up"] = ImageEnhance.Color(img).enhance(1.3)
    out["color_dn"] = ImageEnhance.Color(img).enhance(0.7)

    # Gaussian noise (fixed seed for reproducibility within a scene)
    arr = np.asarray(img).astype(np.float32)
    rng = np.random.default_rng(noise_seed)
    noisy = np.clip(arr + rng.normal(0.0, noise_std, arr.shape), 0, 255)
    out["noise"] = Image.fromarray(noisy.astype(np.uint8))

    return out


# ---------------------------------------------------------------------------
# Mask-centroid -> world-frame 3D point
# ---------------------------------------------------------------------------

def unproject_bbox_center_to_world(
    bbox: List[float],
    depth: np.ndarray,
    intrinsic: np.ndarray,
    extrinsic_w2c: np.ndarray,
    window: int = 5,
) -> Optional[np.ndarray]:
    """SAM2-free bbox→world: take the depth median in a `window`×`window` patch
    around the bbox center, then unproject. Returns None if every depth in
    the patch is invalid (≤ 0)."""
    x0, y0, x1, y1 = bbox
    cx_px = 0.5 * (x0 + x1)
    cy_px = 0.5 * (y0 + y1)
    H, W = depth.shape[:2]
    half = max(window // 2, 0)
    x_lo = max(int(round(cx_px)) - half, 0)
    x_hi = min(int(round(cx_px)) + half + 1, W)
    y_lo = max(int(round(cy_px)) - half, 0)
    y_hi = min(int(round(cy_px)) + half + 1, H)
    if x_hi <= x_lo or y_hi <= y_lo:
        return None
    patch = depth[y_lo:y_hi, x_lo:x_hi]
    valid = patch > 0
    if not valid.any():
        return None
    z = float(np.median(patch[valid]))
    fx, fy = intrinsic[0, 0], intrinsic[1, 1]
    cx_K, cy_K = intrinsic[0, 2], intrinsic[1, 2]
    X = (cx_px - cx_K) * z / fx
    Y = (cy_px - cy_K) * z / fy
    p_cam = np.array([X, Y, z, 1.0], dtype=np.float64)
    return (np.linalg.inv(extrinsic_w2c) @ p_cam)[:3]


def unproject_mask_to_world(
    mask: np.ndarray,
    depth: np.ndarray,
    intrinsic: np.ndarray,
    extrinsic_w2c: np.ndarray,
) -> Optional[np.ndarray]:
    """Unproject the mask's pixel centroid using median depth inside the mask.

    Returns a (3,) world-frame point, or None if the mask covers no valid
    depth pixels.
    """
    ys, xs = np.where(mask)
    if ys.size == 0:
        return None
    d = depth[ys, xs]
    valid = d > 0
    if not valid.any():
        return None
    z = float(np.median(d[valid]))

    fx, fy = intrinsic[0, 0], intrinsic[1, 1]
    cx_K, cy_K = intrinsic[0, 2], intrinsic[1, 2]

    cx_px = float(xs.mean())
    cy_px = float(ys.mean())

    X = (cx_px - cx_K) * z / fx
    Y = (cy_px - cy_K) * z / fy

    p_cam = np.array([X, Y, z, 1.0], dtype=np.float64)
    p_world = np.linalg.inv(extrinsic_w2c) @ p_cam
    return p_world[:3]


# ---------------------------------------------------------------------------
# Candidate container
# ---------------------------------------------------------------------------

@dataclass
class GroundingCandidate:
    view_idx: int
    perturbation: str
    beam_idx: int                 # which beam from DBS produced this box
    box: List[float]              # [x0, y0, x1, y1] in ORIGINAL image coords
    mask: np.ndarray              # bool (H, W) on ORIGINAL image
    mask_score: float
    point_3d: np.ndarray          # (3,) world coords
    cluster_id: int = -1          # filled in after clustering

    @property
    def source_tag(self) -> str:
        """Compact label for visualization. With DBS-only mode (no photometric
        TTA), every candidate's perturbation is 'identity', so we hide it
        and just label by beam index."""
        if self.perturbation == "identity":
            return f"beam {self.beam_idx}"
        # Non-identity perturbation (photometric TTA active): include the
        # perturbation name so they can be distinguished.
        if self.beam_idx == 0:
            return self.perturbation
        return f"{self.perturbation} b{self.beam_idx}"

    def bbox_str(self) -> str:
        """Compact bbox-coord string (rounded ints) for on-image annotation."""
        x0, y0, x1, y1 = self.box
        return f"{int(round(x0))},{int(round(y0))}-{int(round(x1))},{int(round(y1))}"


# ---------------------------------------------------------------------------
# DBSCAN-like 3D clustering (no sklearn dep — single-link agglomerative is fine
# for the small number of candidates we have here).
# ---------------------------------------------------------------------------

def cluster_points_eps(points: np.ndarray, eps: float) -> np.ndarray:
    """Single-link clustering on Euclidean distance with radius `eps`.

    Returns an array of cluster ids (0-indexed). Points within `eps` of any
    cluster member are merged into that cluster (no min_samples requirement).
    """
    n = len(points)
    if n == 0:
        return np.empty(0, dtype=np.int64)
    parent = np.arange(n)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[ri] = rj

    eps2 = eps * eps
    for i in range(n):
        for j in range(i + 1, n):
            if np.sum((points[i] - points[j]) ** 2) <= eps2:
                union(i, j)

    roots = np.array([find(i) for i in range(n)])
    # Compact to 0..K-1
    _, labels = np.unique(roots, return_inverse=True)
    return labels


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

@dataclass
class MultiViewVoteResult:
    chosen_per_view: List[Optional[GroundingCandidate]]
    all_candidates: List[GroundingCandidate]
    cluster_labels: np.ndarray
    cluster_stats: List[Dict]           # one per cluster, sorted by score desc
    winning_cluster_id: Optional[int]
    info: Dict
    # Set by `rerank_clusters_by_part`. Each entry mirrors the order of
    # `cluster_stats` and reports whether the cluster passed the part
    # detection check (None if no rerank was performed).
    part_rerank: Optional[List[Dict]] = None
    rerank_composites: Optional[Dict[int, Image.Image]] = None
    # Set by `multiview_concat_ground_object`. The annotated composite image
    # that was fed to Rex-Omni for the object query (with detected bboxes
    # drawn). Useful for sanity-checking the panel layout and grounding.
    composite_input: Optional[Image.Image] = None


def spatial_diversity_rerank(
    boxes: List[List[float]],
    base_scores: Optional[List[float]] = None,
    points_3d: Optional[np.ndarray] = None,
    diversity_lambda: float = 1.0,
    diversity_sigma: Optional[float] = None,
    return_debug: bool = False,
):
    """Spatial analog of Vijayakumar et al.'s diverse-beam-search penalty.

    For each candidate i, subtract a *Gaussian-weighted* count of strictly
    higher-ranked candidates that lie within roughly ``diversity_sigma`` of i.
    The penalty is

        adjusted_score(i) = base_score(i)
            − diversity_lambda × Σ_{j: rank(j) < rank(i)}  exp(−d(i, j)² / (2σ²))

    where ``rank`` is taken on ``base_scores`` (descending). After the
    penalty, candidates are re-sorted by adjusted score and a list of
    indices in the new order is returned.

    Args
    ----
    boxes : list of [x0, y0, x1, y1] in image coords. Used to compute 2D
        center distances when ``points_3d`` is None.
    base_scores : per-candidate raw score (higher is better). If None, rank
        is taken from candidate order in the input list (i.e. the order
        Rex-Omni / DBS emitted them).
    points_3d : optional (N, 3) array. If given, distances are computed in
        3D world space (meters) instead of 2D pixels.
    diversity_lambda : penalty strength λ (analogous to HF's
        ``diversity_penalty``). 0 disables the penalty.
    diversity_sigma : Gaussian bandwidth. In pixels for the 2D case
        (default ≈ half a typical bbox edge → 40 px) or in meters for the
        3D case (default ≈ half a mug width → 0.05 m). The penalty drops to
        ~0.6 at d=σ and ~0.13 at d=2σ.

    Returns
    -------
    Permutation of indices [0, N) sorted by adjusted score (descending).
    """
    n = len(boxes)
    if n == 0:
        return []
    if base_scores is None:
        # Higher-ranked = earlier in the list. Use 1, 1−ε, 1−2ε, ... so the
        # original order is preserved when the penalty is zero.
        base_scores = [1.0 - 1e-6 * i for i in range(n)]
    base_arr = np.asarray(base_scores, dtype=np.float64)

    # Centers (2D) or 3D points
    if points_3d is None:
        centers = np.array([[(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]
                            for b in boxes], dtype=np.float64)
        sigma = 40.0 if diversity_sigma is None else float(diversity_sigma)
    else:
        centers = np.asarray(points_3d, dtype=np.float64)
        sigma = 0.05 if diversity_sigma is None else float(diversity_sigma)

    # Rank by base score (descending). rank_of[i] = position of i in the
    # descending order; lower number = higher rank.
    order = np.argsort(-base_arr, kind="stable")
    rank_of = np.empty(n, dtype=np.int64)
    rank_of[order] = np.arange(n)

    # Pairwise distances
    diffs = centers[:, None, :] - centers[None, :, :]
    d2 = (diffs ** 2).sum(axis=-1)                        # (N, N)
    kernel = np.exp(-d2 / (2.0 * sigma ** 2))             # (N, N), in [0, 1]
    np.fill_diagonal(kernel, 0.0)

    # For each i, penalty = sum over j strictly higher-ranked of kernel(d_ij)
    higher_ranked = rank_of[None, :] < rank_of[:, None]   # (N, N); j higher than i
    penalty = (kernel * higher_ranked).sum(axis=1)

    adjusted = base_arr - diversity_lambda * penalty
    new_order = np.argsort(-adjusted, kind="stable").tolist()
    if not return_debug:
        return new_order
    debug = {
        "space": "3d" if points_3d is not None else "2d",
        "sigma": float(sigma),
        "lambda": float(diversity_lambda),
        "centers": centers.tolist(),
        "base_scores": base_arr.tolist(),
        "penalties": penalty.tolist(),
        "adjusted_scores": adjusted.tolist(),
        "rank_before": rank_of.tolist(),
        "rank_after": [int(new_order.index(i)) for i in range(n)],
        # nearest-higher-rank neighbor distance for each candidate (None for rank 0)
        "nearest_higher_dist": [
            float(np.min(np.sqrt(d2[i][higher_ranked[i]])))
            if higher_ranked[i].any() else None
            for i in range(n)
        ],
    }
    return new_order, debug


def format_spatial_debug(debug: Dict, header: str = "") -> str:
    """Pretty-print the diagnostic dict from `spatial_diversity_rerank`.

    Layout (one row per candidate, sorted by rank_before):
        idx  rank→  base    penalty   adjusted   d_to_higher
    """
    if not debug:
        return ""
    n = len(debug["base_scores"])
    space = debug["space"]
    σ = debug["sigma"]
    λ = debug["lambda"]
    unit = "px" if space == "2d" else "m"
    lines = []
    if header:
        lines.append(header)
    lines.append(f"  spatial-diversity  space={space}  σ={σ:.3g}{unit}  λ={λ:.2g}")
    lines.append(f"  {'idx':>3}  {'rb→ra':>6}  {'base':>7}  "
                 f"{'penalty':>8}  {'adjusted':>9}  d_to_higher")
    order_disp = sorted(range(n), key=lambda i: debug["rank_before"][i])
    for i in order_disp:
        d = debug["nearest_higher_dist"][i]
        d_str = f"{d:>9.3g}{unit}" if d is not None else f"{'--':>10}"
        lines.append(
            f"  {i:>3}  "
            f"{debug['rank_before'][i]:>2}→{debug['rank_after'][i]:<2}  "
            f"{debug['base_scores'][i]:>7.3f}  "
            f"{debug['penalties'][i]:>8.3f}  "
            f"{debug['adjusted_scores'][i]:>9.3f}  "
            f"{d_str}"
        )
    return "\n".join(lines)


def multiview_ground_object(
    views: List[CameraView],
    object_phrase: GroundingPhrase,
    grounder: SemanticGrounder,
    segmentor: Optional[SAM2Segmentor],
    *,
    cluster_eps_m: float = 0.05,
    min_winning_views: int = 2,
    perturbations: Optional[Dict[str, Image.Image]] = None,
    use_photometric_tta: bool = False,
    no_sam2: bool = False,
    # ─── spatial diversity (extension of token-level DBS) ──────────────
    # If `diversity_lambda > 0`, after Rex-Omni returns K beam-decoded
    # bboxes per call, we re-rank them with a Gaussian penalty on
    # spatial distance to higher-ranked beams (analogous to the token-
    # equality penalty in Vijayakumar et al. 2018, but on geometry).
    # `diversity_space` picks whether the distance is measured in 2D
    # image pixels (cheap) or 3D world coords (requires depth-unprojected
    # bbox centers; more meaningful for multi-view voting).
    # `diversity_top_k` truncates to the top-K after re-rank.
    diversity_lambda: float = 0.0,
    diversity_sigma: Optional[float] = None,
    diversity_space: str = "2d",          # "2d" | "3d"
    diversity_top_k: Optional[int] = None,
    verbose: bool = True,
) -> MultiViewVoteResult:
    """
    Returns one bbox per view via {photometric-TTA, diverse-beam-search} + 3D
    voting. Each grounder call may return K beam-search alternatives per
    phrase (when grounder is constructed with num_beams > 1); we treat each
    beam as a separate candidate (different beam_idx).

    Args:
        use_photometric_tta: if False (default) only identity is used as the
            single "perturbation"; diversity then comes entirely from DBS.
            If True, the full photometric family is applied (~8x more grounder
            calls per view).
        perturbations: explicit perturbation dict overrides use_photometric_tta.
    """
    candidates: List[GroundingCandidate] = []

    for view in views:
        if perturbations is not None:
            perts = perturbations
        elif use_photometric_tta:
            perts = photometric_perturbations(view.rgb)
        else:
            perts = {"identity": view.rgb}
        # SAM2 setup once per view; we segment against ORIGINAL rgb.
        # In no_sam2 mode we skip SAM2 entirely and use bbox-center depth lift.
        if not no_sam2:
            assert segmentor is not None, "segmentor required when no_sam2=False"
            segmentor.set_image(view.rgb)

        for pname, pimg in perts.items():
            try:
                gr = grounder.ground_image(pimg, [object_phrase], label="")
            except Exception as e:
                if verbose:
                    print(f"    [v{view.view_idx} {pname}] grounding error: {e}")
                continue
            # Use detection dicts so we can read source_beam metadata. A
            # single beam may emit multiple <box> tags; we keep them all as
            # separate candidates but mark them with the actual decoder
            # beam index so downstream code can group by (perturbation,
            # beam) rather than per-parsed-box.
            detections = gr.get_detections_for_phrase(object_phrase.phrase)
            if not detections:
                continue

            # ─ Spatial-diversity rerank in 2D (cheap, BEFORE SAM2) ─
            # Lower beam_idx = higher confidence; we use a rank-derived base
            # score so spatial_diversity_rerank's defaults are sensible.
            if diversity_lambda > 0.0 and diversity_space == "2d":
                boxes_only = [d["coords"] for d in detections]
                beams = [int(d.get("source_beam", 0)) for d in detections]
                base = [-b for b in beams]  # earlier beam → higher base score
                if verbose:
                    order, dbg = spatial_diversity_rerank(
                        boxes_only, base_scores=base,
                        diversity_lambda=diversity_lambda,
                        diversity_sigma=diversity_sigma,
                        return_debug=True,
                    )
                    print(format_spatial_debug(
                        dbg,
                        header=f"  [v{view.view_idx} {pname}] spatial-2d "
                               f"rerank ({len(detections)} → "
                               f"{diversity_top_k or len(detections)})"))
                else:
                    order = spatial_diversity_rerank(
                        boxes_only, base_scores=base,
                        diversity_lambda=diversity_lambda,
                        diversity_sigma=diversity_sigma,
                    )
                if diversity_top_k is not None:
                    order = order[:diversity_top_k]
                detections = [detections[i] for i in order]

            # Run SAM2 + unproject for the (possibly filtered) detections.
            # In no_sam2 mode, replace with bbox-center depth lift and use a
            # placeholder rectangular mask + uniform mask_score=1.0.
            local_candidates: List[GroundingCandidate] = []
            H_img, W_img = view.depth.shape[:2]
            for det in detections:
                box = det["coords"]
                beam_idx = int(det.get("source_beam", 0))
                if no_sam2:
                    pt = unproject_bbox_center_to_world(
                        box, view.depth, view.intrinsic, view.extrinsic
                    )
                    if pt is None:
                        if verbose:
                            print(f"    [v{view.view_idx} {pname}#b{beam_idx}] "
                                  f"no valid depth at bbox center; dropped")
                        continue
                    x0, y0, x1, y1 = (int(round(c)) for c in box)
                    x0 = max(0, min(W_img - 1, x0))
                    x1 = max(0, min(W_img, x1))
                    y0 = max(0, min(H_img - 1, y0))
                    y1 = max(0, min(H_img, y1))
                    mask = np.zeros((H_img, W_img), dtype=bool)
                    if x1 > x0 and y1 > y0:
                        mask[y0:y1, x0:x1] = True
                    score = 1.0
                else:
                    try:
                        mask, score = segmentor.segment_box(box)
                    except Exception as e:
                        if verbose:
                            print(f"    [v{view.view_idx} {pname}#b{beam_idx}] "
                                  f"SAM2 error: {e}")
                        continue
                    pt = unproject_mask_to_world(
                        mask, view.depth, view.intrinsic, view.extrinsic
                    )
                    if pt is None:
                        continue
                local_candidates.append(GroundingCandidate(
                    view_idx=view.view_idx,
                    perturbation=pname,
                    beam_idx=beam_idx,
                    box=[float(x) for x in box],
                    mask=mask,
                    mask_score=float(score),
                    point_3d=pt,
                ))

            # ─ Spatial-diversity rerank in 3D (AFTER SAM2 + unproject) ─
            # Base score = SAM2 mask score (model's segmentation confidence).
            if (diversity_lambda > 0.0 and diversity_space == "3d"
                    and local_candidates):
                pts3 = np.stack([c.point_3d for c in local_candidates], axis=0)
                base = [c.mask_score for c in local_candidates]
                if verbose:
                    order, dbg = spatial_diversity_rerank(
                        [c.box for c in local_candidates],
                        base_scores=base, points_3d=pts3,
                        diversity_lambda=diversity_lambda,
                        diversity_sigma=diversity_sigma,
                        return_debug=True,
                    )
                    print(format_spatial_debug(
                        dbg,
                        header=f"  [v{view.view_idx} {pname}] spatial-3d "
                               f"rerank ({len(local_candidates)} → "
                               f"{diversity_top_k or len(local_candidates)})"))
                else:
                    order = spatial_diversity_rerank(
                        [c.box for c in local_candidates],
                        base_scores=base, points_3d=pts3,
                        diversity_lambda=diversity_lambda,
                        diversity_sigma=diversity_sigma,
                    )
                if diversity_top_k is not None:
                    order = order[:diversity_top_k]
                local_candidates = [local_candidates[i] for i in order]

            candidates.extend(local_candidates)

    if verbose:
        print(f"  [multiview-vote] {len(candidates)} candidates from "
              f"{len(views)} views x {len(perts)} perturbations")

    return _cluster_and_pick_winner(
        candidates=candidates,
        n_views=len(views),
        cluster_eps_m=cluster_eps_m,
        min_winning_views=min_winning_views,
        info_extra={
            "n_perturbations": len(perts), "method": "per_view",
            "diversity_lambda": float(diversity_lambda),
            "diversity_sigma": diversity_sigma,
            "diversity_space": diversity_space,
            "diversity_top_k": diversity_top_k,
        },
        verbose=verbose,
    )


def _cluster_and_pick_winner(
    candidates: List[GroundingCandidate],
    n_views: int,
    cluster_eps_m: float,
    min_winning_views: int,
    *,
    info_extra: Optional[Dict] = None,
    verbose: bool = True,
) -> MultiViewVoteResult:
    """Cluster a list of 3D candidates, score clusters, pick the best, and
    derive one bbox per view from the winning cluster. Shared by
    ``multiview_ground_object`` and ``multiview_concat_ground_object``.
    """
    info_extra = dict(info_extra) if info_extra else {}

    if not candidates:
        return MultiViewVoteResult(
            chosen_per_view=[None] * n_views,
            all_candidates=[],
            cluster_labels=np.empty(0, dtype=np.int64),
            cluster_stats=[],
            winning_cluster_id=None,
            info={**info_extra, "reason": "no_candidates"},
        )

    pts = np.stack([c.point_3d for c in candidates], axis=0)
    labels = cluster_points_eps(pts, eps=cluster_eps_m)
    for c, l in zip(candidates, labels):
        c.cluster_id = int(l)

    cluster_stats = []
    for cid in sorted(set(labels.tolist())):
        members = [c for c, l in zip(candidates, labels) if l == cid]
        n_vs = len(set(m.view_idx for m in members))
        centroid = np.mean([m.point_3d for m in members], axis=0)
        score = n_vs + 0.01 * len(members)
        cluster_stats.append({
            "cluster_id": int(cid),
            "n_views": int(n_vs),
            "n_candidates": int(len(members)),
            "score": float(score),
            "centroid_xyz": centroid.tolist(),
            "sources": sorted(set(m.source_tag for m in members)),
            "view_breakdown": {
                v: int(sum(1 for m in members if m.view_idx == v))
                for v in sorted(set(m.view_idx for m in members))
            },
        })
    cluster_stats.sort(key=lambda c: c["score"], reverse=True)

    winning = cluster_stats[0] if cluster_stats else None
    winning_id = int(winning["cluster_id"]) if winning else None
    confidence_ok = winning is not None and winning["n_views"] >= min_winning_views

    if verbose:
        print(f"  [cluster-vote] clusters (top {min(3, len(cluster_stats))}):")
        for cs in cluster_stats[:3]:
            cx, cy, cz = cs["centroid_xyz"]
            print(f"    c{cs['cluster_id']:2d}  n_views={cs['n_views']}  "
                  f"n_cands={cs['n_candidates']:2d}  "
                  f"centroid=({cx:+.3f}, {cy:+.3f}, {cz:+.3f})  "
                  f"score={cs['score']:.3f}")
        if winning is not None:
            tag = "OK" if confidence_ok else "LOW-CONF"
            print(f"  [cluster-vote] winner=c{winning_id}  ({tag})")

    chosen: List[Optional[GroundingCandidate]] = [None] * n_views
    if confidence_ok:
        winners = [c for c in candidates if c.cluster_id == winning_id]
        for w in sorted(
            winners,
            key=lambda c: (0 if c.perturbation == "identity" else 1, -c.mask_score),
        ):
            v = w.view_idx
            if chosen[v] is None:
                chosen[v] = w

    return MultiViewVoteResult(
        chosen_per_view=chosen,
        all_candidates=candidates,
        cluster_labels=labels,
        cluster_stats=cluster_stats,
        winning_cluster_id=winning_id if confidence_ok else None,
        info={
            **info_extra,
            "n_views": n_views,
            "min_winning_views": min_winning_views,
            "low_confidence": (not confidence_ok),
        },
    )


def multiview_concat_ground_object(
    views: List[CameraView],
    object_phrase: GroundingPhrase,
    grounder: SemanticGrounder,
    segmentor: SAM2Segmentor,
    *,
    cluster_eps_m: float = 0.05,
    min_winning_views: int = 2,
    panel_gap: int = 4,
    verbose: bool = True,
) -> MultiViewVoteResult:
    """One grounding call on a horizontal concatenation of all view RGB
    images. Each returned bbox is assigned to a view based on which panel its
    center-x falls in, then translated back to per-view image coordinates.
    SAM2 + unproject + 3D voting then proceed as in ``multiview_ground_object``.

    Pros vs per-view: 1 grounding call instead of N (≈N× cheaper); model sees
    cross-view context in a single prompt.
    Cons: Rex-Omni's K beams may all land in the same panel — leaving the
    other panels with zero candidates and the winning cluster supported by
    fewer views.
    """
    # Concat views horizontally (preserving original per-panel resolution)
    panel_imgs = [v.rgb for v in views]
    composite_w = sum(im.width for im in panel_imgs) + panel_gap * (len(panel_imgs) - 1)
    composite_h = max(im.height for im in panel_imgs)
    composite = Image.new("RGB", (composite_w, composite_h), (180, 180, 180))
    offsets: List[Tuple[int, int, int]] = []  # (x_off, panel_w, panel_h)
    cur_x = 0
    for im in panel_imgs:
        composite.paste(im, (cur_x, 0))
        offsets.append((cur_x, im.width, im.height))
        cur_x += im.width + panel_gap

    # ONE grounder call on the composite
    try:
        gr = grounder.ground_image(composite, [object_phrase], label="composite-obj")
        detections = gr.get_detections_for_phrase(object_phrase.phrase)
    except Exception as e:
        if verbose:
            print(f"  [composite-ground] grounding error: {e}")
        detections = []

    if verbose:
        print(f"  [composite-ground] {len(detections)} bboxes on composite "
              f"({composite_w}x{composite_h})")

    # Assign each composite-frame bbox to the view containing its center-x
    per_view_dets: Dict[int, List[Dict]] = {v.view_idx: [] for v in views}
    for det in detections:
        x0, y0, x1, y1 = det["coords"]
        cx = (x0 + x1) / 2.0
        for vi, (ox, pw, ph) in enumerate(offsets):
            if ox <= cx < ox + pw:
                bx0 = max(0.0, x0 - ox)
                by0 = max(0.0, y0)
                bx1 = min(float(pw), x1 - ox)
                by1 = min(float(ph), y1)
                if bx1 > bx0 and by1 > by0:
                    per_view_dets[views[vi].view_idx].append({
                        "box": [bx0, by0, bx1, by1],
                        "source_beam": int(det.get("source_beam", 0)),
                    })
                break

    if verbose:
        print(
            "  [composite-ground] per-view candidate counts: "
            + ", ".join(
                f"v{vi}={len(per_view_dets[vi])}"
                for vi in sorted(per_view_dets.keys())
            )
        )

    # SAM2 + unproject per view (segmentation always on the ORIGINAL view RGB)
    candidates: List[GroundingCandidate] = []
    for view in views:
        view_dets = per_view_dets[view.view_idx]
        if not view_dets:
            continue
        segmentor.set_image(view.rgb)
        for det in view_dets:
            box = det["box"]
            try:
                mask, score = segmentor.segment_box(box)
            except Exception as e:
                if verbose:
                    print(f"    [v{view.view_idx}#b{det['source_beam']}] "
                          f"SAM2 error: {e}")
                continue
            pt = unproject_mask_to_world(
                mask, view.depth, view.intrinsic, view.extrinsic
            )
            if pt is None:
                continue
            candidates.append(GroundingCandidate(
                view_idx=view.view_idx,
                perturbation="composite",
                beam_idx=int(det["source_beam"]),
                box=[float(x) for x in box],
                mask=mask,
                mask_score=float(score),
                point_3d=pt,
            ))

    # Build an annotated copy of the composite for inspection: draw a thin
    # frame per panel + each detected bbox colored by which panel it was
    # assigned to.
    from PIL import ImageDraw as _ImageDraw
    annotated = composite.copy()
    _d = _ImageDraw.Draw(annotated)
    panel_colors = [(220, 20, 60), (30, 144, 255), (60, 179, 113)]
    for vi, (ox, pw, ph) in enumerate(offsets):
        col = panel_colors[vi % len(panel_colors)]
        _d.rectangle([ox, 0, ox + pw - 1, ph - 1], outline=col, width=2)
        _d.text((ox + 6, 4), f"view {views[vi].view_idx}", fill=col)
    for det in detections:
        x0, y0, x1, y1 = det["coords"]
        cx = (x0 + x1) / 2.0
        col = (255, 200, 0)
        for vi, (ox, pw, _ph) in enumerate(offsets):
            if ox <= cx < ox + pw:
                col = panel_colors[vi % len(panel_colors)]
                break
        _d.rectangle([x0, y0, x1, y1], outline=col, width=3)

    result = _cluster_and_pick_winner(
        candidates=candidates,
        n_views=len(views),
        cluster_eps_m=cluster_eps_m,
        min_winning_views=min_winning_views,
        info_extra={
            "method": "composite",
            "composite_size": [composite_w, composite_h],
            "panel_offsets": [list(o) for o in offsets],
            "composite_n_detections": len(detections),
        },
        verbose=verbose,
    )
    result.composite_input = annotated
    return result


# ---------------------------------------------------------------------------
# Part-detection reranker
# ---------------------------------------------------------------------------

def _padded_crop(img: Image.Image, bbox: List[float], pad_ratio: float = 0.20,
                 target_size: int = 384) -> Image.Image:
    """Crop ``img`` to ``bbox`` with relative padding, then resize so the
    longer side equals ``target_size``."""
    x0, y0, x1, y1 = bbox
    w = max(1.0, x1 - x0)
    h = max(1.0, y1 - y0)
    px, py = w * pad_ratio, h * pad_ratio
    pad_box = (
        max(0.0, x0 - px),
        max(0.0, y0 - py),
        min(float(img.width), x1 + px),
        min(float(img.height), y1 + py),
    )
    crop = img.crop(pad_box)
    cw, ch = crop.size
    if max(cw, ch) <= 0:
        return crop
    scale = target_size / max(cw, ch)
    return crop.resize((max(1, int(cw * scale)), max(1, int(ch * scale))),
                       Image.LANCZOS)


def _concat_horizontal(images: List[Image.Image],
                       gap_px: int = 4,
                       bg: Tuple[int, int, int] = (220, 220, 220)) -> Image.Image:
    """Concatenate images horizontally with a small gap. Variable heights are
    centered vertically; output height = max input height."""
    if not images:
        return Image.new("RGB", (1, 1), bg)
    h = max(im.height for im in images)
    w = sum(im.width for im in images) + gap_px * (len(images) - 1)
    out = Image.new("RGB", (w, h), bg)
    x = 0
    for im in images:
        out.paste(im, (x, (h - im.height) // 2))
        x += im.width + gap_px
    return out


class _GreedyDecodeContext:
    """Temporarily force a Rex-Omni wrapper into greedy (top-1) decoding.

    DBS injects diversity that's useful when *looking for* an object but
    catastrophic when *verifying* one — beams hallucinate detections on
    objects that don't actually contain the part. The part-detection
    reranker swaps to greedy so a "no part visible" composite produces
    zero boxes, not 5-6 forced bboxes.
    """

    def __init__(self, wrapper):
        self.wrapper = wrapper
        self.saved = None

    def __enter__(self):
        w = self.wrapper
        self.saved = {
            "num_beams": w.num_beams,
            "num_beam_groups": w.num_beam_groups,
            "diversity_penalty": w.diversity_penalty,
            "num_return_sequences": w.num_return_sequences,
            "temperature": w.temperature,
        }
        w.num_beams = 1
        w.num_beam_groups = 1
        w.diversity_penalty = 0.0
        w.num_return_sequences = 1
        w.temperature = 0.0
        return w

    def __exit__(self, exc_type, exc_val, exc_tb):
        for k, v in self.saved.items():
            setattr(self.wrapper, k, v)
        return False


def rerank_clusters_by_part(
    result: MultiViewVoteResult,
    views: List[CameraView],
    grounder: SemanticGrounder,
    part_phrase: GroundingPhrase,
    *,
    crop_pad_ratio: float = 0.20,
    composite_panel_size: int = 384,
    min_part_detections: int = 1,
    use_greedy_for_rerank: bool = True,
    verbose: bool = True,
) -> MultiViewVoteResult:
    """
    Filter clusters by part presence. For each cluster:

      1. pick one representative bbox per contributing view (highest mask_score)
      2. crop that view's RGB to the bbox (with padding) and resize
      3. concat the per-view crops horizontally into a single composite image
      4. ground ``part_phrase`` once on the composite; count detections

    Clusters with at least ``min_part_detections`` part boxes survive. Among
    survivors, the highest original vote score wins. The returned
    ``chosen_per_view`` is re-derived from the new winning cluster (other
    views become ``None``).

    If no cluster has the part, ``chosen_per_view`` is all ``None`` and
    ``winning_cluster_id`` is set to ``None`` (downstream should treat the
    scene as a part-detection failure).
    """
    rerank_details: List[Dict] = []
    composites: Dict[int, Image.Image] = {}
    survivors: List[Tuple[int, float]] = []  # (cluster_id, original_score)

    # Map view_idx -> CameraView for quick lookup
    view_by_idx = {v.view_idx: v for v in views}

    # The reranker calls grounder.ground_image; wrap that in greedy mode so
    # part detections are not artificially inflated by DBS beams.
    if use_greedy_for_rerank:
        decode_ctx = _GreedyDecodeContext(grounder.wrapper)
    else:
        from contextlib import nullcontext
        decode_ctx = nullcontext()

    for cs in result.cluster_stats:
        cid = int(cs["cluster_id"])
        members = [c for c in result.all_candidates if c.cluster_id == cid]
        # Representative per view: highest mask_score
        per_view_rep: Dict[int, GroundingCandidate] = {}
        for c in members:
            cur = per_view_rep.get(c.view_idx)
            if cur is None or c.mask_score > cur.mask_score:
                per_view_rep[c.view_idx] = c

        # Build composite
        crops = []
        for vi in sorted(per_view_rep.keys()):
            view = view_by_idx.get(vi)
            if view is None:
                continue
            crop = _padded_crop(view.rgb, per_view_rep[vi].box,
                                pad_ratio=crop_pad_ratio,
                                target_size=composite_panel_size)
            crops.append(crop)
        if not crops:
            rerank_details.append({
                "cluster_id": cid,
                "passed": False,
                "n_part_detections": 0,
                "reason": "no_views",
            })
            continue
        composite = _concat_horizontal(crops)

        # Ground part phrase (greedy by default — see _GreedyDecodeContext)
        try:
            with decode_ctx:
                part_gr = grounder.ground_image(composite, [part_phrase], label="")
            part_boxes = part_gr.get_boxes_for_phrase(part_phrase.phrase)
        except Exception as e:
            part_boxes = []
            if verbose:
                print(f"    [part-rerank] c{cid} grounding error: {e}")

        # Draw detected part bboxes on the composite so we can see WHERE the
        # model claimed the handle is — useful for diagnosing false positives.
        annotated = composite.copy()
        from PIL import ImageDraw as _ImageDraw  # local import for clarity
        _d = _ImageDraw.Draw(annotated)
        for pb in part_boxes:
            _d.rectangle(pb, outline=(0, 255, 0), width=3)
        composites[cid] = annotated

        passed = len(part_boxes) >= min_part_detections
        rerank_details.append({
            "cluster_id": cid,
            "passed": bool(passed),
            "n_part_detections": int(len(part_boxes)),
            "composite_size": [composite.width, composite.height],
            "part_boxes": [list(map(float, b)) for b in part_boxes],
        })
        if passed:
            survivors.append((cid, float(cs["score"])))

        if verbose:
            tag = "PASS" if passed else "fail"
            print(f"    [part-rerank] c{cid:<2d}  n_views={cs['n_views']}  "
                  f"part_boxes={len(part_boxes)}  -> {tag}")

    if not survivors:
        if verbose:
            print(f"  [part-rerank] no cluster has the part -> rejecting scene")
        return MultiViewVoteResult(
            chosen_per_view=[None] * len(result.chosen_per_view),
            all_candidates=result.all_candidates,
            cluster_labels=result.cluster_labels,
            cluster_stats=result.cluster_stats,
            winning_cluster_id=None,
            info={**result.info, "part_rerank_outcome": "no_survivors"},
            part_rerank=rerank_details,
            rerank_composites=composites,
            composite_input=result.composite_input,
        )

    survivors.sort(key=lambda t: t[1], reverse=True)
    new_winner = survivors[0][0]

    # Re-derive chosen_per_view from new winning cluster
    new_chosen: List[Optional[GroundingCandidate]] = [None] * len(result.chosen_per_view)
    winners = [c for c in result.all_candidates if c.cluster_id == new_winner]
    for w in sorted(winners, key=lambda c: -c.mask_score):
        if new_chosen[w.view_idx] is None:
            new_chosen[w.view_idx] = w

    if verbose:
        n_sel = sum(1 for c in new_chosen if c is not None)
        print(f"  [part-rerank] winner=c{new_winner}  (selected views: {n_sel}/{len(new_chosen)})")

    return MultiViewVoteResult(
        chosen_per_view=new_chosen,
        all_candidates=result.all_candidates,
        cluster_labels=result.cluster_labels,
        cluster_stats=result.cluster_stats,
        winning_cluster_id=new_winner,
        info={**result.info, "part_rerank_outcome": "success",
              "part_rerank_n_survivors": len(survivors)},
        part_rerank=rerank_details,
        rerank_composites=composites,
        composite_input=result.composite_input,
    )

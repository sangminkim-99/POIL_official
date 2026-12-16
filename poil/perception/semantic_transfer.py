"""
3D Semantic Transfer Pipeline.

Orchestrates multi-view RGBD processing:
  1. Load multi-view data for demo and target objects
  2. Per-view: object detection (Rex-Omni) + segmentation (SAM2)
  3. Per-view: crop to object -> part detection + segmentation
  4. Per-view: DINOv2 feature extraction
  5. Depth unprojection -> 3D point clouds with features
  6. Merge multi-view point clouds
  7. Spatial FPS -> 3D keypoints
  8. 3D affine transform optimization
  9. Visualization
"""

import json
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from poil.perception.dinov2_extractor import DINOv2Extractor, DINOv2Features
from poil.perception.grounding import (
    GroundingConfig,
    GroundingPhrase,
    GroundingResult,
    SemanticGrounder,
)
from poil.perception.segmentor import SAM2Segmentor
from poil.perception.visualizer import BBoxDrawer

from .matcher_3d import (
    AffineMatcher3D,
    AffineResult3D,
    Keypoint3D,
    extract_keypoints_3d,
)
from .pointcloud import (
    CameraView,
    MultiViewData,
    PointCloud3D,
    build_view_pointcloud,
    largest_cluster_filter,
    paste_crop_mask,
    load_multiview_data,
    merge_pointclouds,
    statistical_outlier_removal,
    voxel_downsample,
)
from .visualizer_3d import Visualizer3D, _equalize_axes


class SemanticTransferPipeline3D:
    """
    3D semantic transfer pipeline: multi-view RGBD -> 3D affine transform.

    Parameters
    ----------
    rex_model_path : str
    rex_backend : str
    sam2_model : str
    dinov2_model : str
    n_keypoints : int
    affine_n_starts : int
    n_rotations : int
    min_similarity : float
    device : str or None
    """

    def __init__(
        self,
        rex_model_path: str = "IDEA-Research/Rex-Omni",
        rex_backend: str = "transformers",
        sam2_model: str = "sam2.1_hiera_small",
        dinov2_model: str = "dinov2_vitl14",
        n_keypoints: int = 64,
        affine_n_starts: int = 5,
        n_rotations: int = 72,
        min_similarity: float = 0.3,
        device: Optional[str] = None,
        grounder: "SemanticGrounder | None" = None,
        segmentor: "SAM2Segmentor | None" = None,
        transfer_mode: str = "part",
        part_min_object_overlap: float = 0.5,
        part_view_consensus_radius: float = 0.05,
        target_table_cut_z: Optional[float] = None,
        depth_edge_rel_threshold: float = 0.20,
        match_fps_n: int = 15,
        demo_erosion_px: int = 1,
        target_erosion_px: int = 0,
        outlier_removal: bool = True,
        cluster_filter: bool = True,
        load_extractor: bool = True,
    ):
        print("=" * 60)
        print("Initialising 3D Semantic Transfer Pipeline")
        print("=" * 60)

        self.grounder = grounder if grounder is not None else SemanticGrounder(
            model_path=rex_model_path, backend=rex_backend,
        )
        self.segmentor = segmentor if segmentor is not None else SAM2Segmentor(
            model_name=sam2_model, device=device,
        )
        # DINOv2 is only needed for feature-based matching.  A caller that
        # just wants this class's GROUNDING (concat detection, part-vs-object
        # intersection) — Phase 0's keypoint extraction does — can skip a
        # gigabyte of weights it will never read.
        self.extractor = (DINOv2Extractor(model_name=dinov2_model, device=device)
                          if load_extractor else None)
        self.matcher = AffineMatcher3D(
            n_keypoints=n_keypoints, min_similarity=min_similarity
        )
        self.n_keypoints = n_keypoints
        self.affine_n_starts = affine_n_starts
        self.n_rotations = n_rotations
        if transfer_mode not in {"part", "whole"}:
            raise ValueError(
                f"transfer_mode must be 'part' or 'whole', got {transfer_mode!r}"
            )
        self.transfer_mode = transfer_mode
        # Part-detection robustness knobs.
        # - part_min_object_overlap: reject a part mask if less than this
        #   fraction of its area lies inside the object mask (stray MLLM box).
        # - part_view_consensus_radius: max distance (m) a per-view part
        #   centroid may sit from the across-view median before that view is
        #   treated as a mis-detection and dropped (majority-location vote).
        self.part_min_object_overlap = part_min_object_overlap
        self.part_view_consensus_radius = part_view_consensus_radius
        # World z below which TARGET points are discarded (None = off).  Applied
        # here, where the clouds are built, rather than to a copy made later:
        # the keypoint sampling, the sim3 fit and the saved 3_keypoints /
        # 4_matching artifacts all read these clouds, so a cut applied
        # downstream leaves every one of them looking at the tabletop.
        # Target only — the demo is rendered, not measured.
        self.target_table_cut_z = target_table_cut_z
        self.depth_edge_rel_threshold = float(depth_edge_rel_threshold)
        self.match_fps_n = int(match_fps_n)
        # Mask erosion, per side, because the two sides fail differently: the
        # demo is rendered (exact depth, mask can overshoot the silhouette) and
        # the target is measured (no depth at a boundary at all).  See
        # build_view_pointcloud.
        self.demo_erosion_px = int(demo_erosion_px)
        self.target_erosion_px = int(target_erosion_px)
        # Denoising, separable because the two do different jobs: the
        # statistical pass drops sparse strays, the cluster pass drops a
        # compact blob that survived it.  Both were sized against a
        # tabletop smear this sensor no longer produces.
        self.outlier_removal = bool(outlier_removal)
        self.cluster_filter = bool(cluster_filter)
        self.viz = Visualizer3D()
        self.bbox_drawer = BBoxDrawer()

        print("Pipeline ready.\n")

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    def run(
        self,
        demo_data_dir: str,
        target_data_dir: str,
        config: GroundingConfig,
        output_dir: Optional[str] = None,
        voxel_size: float = 0.0,
        affine_n_iters: int = 2000,
        feature_weight: float = 0.0,
        concat_views: bool = False,
        concat_labels: bool = False,
        concat_crop_pad_ratio: float = 0.5,
        object_weight: float = 0.0,
        matching_method: str = "affine",
    ) -> Dict:
        """Run the full 3D transfer pipeline.

        Parameters
        ----------
        concat_views : bool
            If True, use ours_concat mode: object segmentation per-view,
            then concatenate cropped views and run part detection once.
        concat_labels : bool
            If True, draw "front"/"back" text labels on concat image before
            sending to MLLM. Default False.
        object_weight : float
            Low weight (e.g. 0.1) on a bidirectional chamfer between
            the *whole-object* point clouds (under the same affine).
            Acts as a regularizer that keeps the affine on the right
            side of the body when the part chamfer alone is ambiguous.
            0 = disabled (matches goalpoint.goal_matching's --lam).
        """
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)

        # =============================================================
        # Step 1: Load multi-view data
        # =============================================================
        print("\n" + "=" * 60)
        print("STEP 1: Loading multi-view RGBD data")
        print("=" * 60)

        demo_mv = load_multiview_data(demo_data_dir)
        target_mv = load_multiview_data(target_data_dir)

        # =============================================================
        # Steps 2-4: Per-view processing (detection, segmentation, features)
        # =============================================================
        print("\n" + "=" * 60)
        if concat_views:
            print("STEPS 2-4: Concat-view mode (object per-view, parts on concat)")
        else:
            print("STEPS 2-4: Per-view detection, segmentation, feature extraction")
        print("=" * 60)

        if concat_views:
            demo_per_view = self._process_views_concat(
                demo_mv, config.demo_object_phrase, config.demo_phrases,
                "demo", draw_labels=concat_labels,
                crop_pad_ratio=concat_crop_pad_ratio,
            )
            target_per_view = self._process_views_concat(
                target_mv, config.target_object_phrase, config.target_phrases,
                "target", draw_labels=concat_labels,
                crop_pad_ratio=concat_crop_pad_ratio,
            )
        else:
            demo_per_view = self._process_views(
                demo_mv, config.demo_object_phrase, config.demo_phrases, "demo",
            )
            target_per_view = self._process_views(
                target_mv, config.target_object_phrase, config.target_phrases, "target",
            )

        if output_dir:
            self._save_per_view(output_dir, demo_per_view, "demo", demo_mv)
            self._save_per_view(output_dir, target_per_view, "target", target_mv)
            if concat_views and hasattr(self, "_concat_debug"):
                self._save_concat_debug(output_dir)

        # =============================================================
        # Step 5: Build 3D point clouds with features
        # =============================================================
        print("\n" + "=" * 60)
        print("STEP 5: Building 3D point clouds")
        print("=" * 60)

        demo_clouds = self._build_clouds(
            demo_mv, demo_per_view, config.demo_phrases,
            erosion_px=self.demo_erosion_px)
        target_clouds = self._build_clouds(
            target_mv, target_per_view, config.target_phrases,
            erosion_px=self.target_erosion_px,
        )

        # Merge across views per part (majority-location vote first, so a
        # single mis-detecting view cannot drag the part cloud off-target).
        demo_merged = {}
        for part_name, clouds in demo_clouds.items():
            clouds = self._view_consensus_filter(
                clouds, self.part_view_consensus_radius, part_name,
            )
            merged = merge_pointclouds(clouds)
            if self.outlier_removal:
                merged = statistical_outlier_removal(
                    merged, k_neighbors=20, std_ratio=2.0)
            if voxel_size > 0:
                merged = voxel_downsample(merged, voxel_size)
            demo_merged[part_name] = merged
            print(f"  Demo '{part_name}': {len(merged.points)} points")

        target_merged = {}
        for part_name, clouds in target_clouds.items():
            clouds = self._view_consensus_filter(
                clouds, self.part_view_consensus_radius, part_name,
            )
            merged = merge_pointclouds(clouds)
            merged = self._table_cut(merged, f"target '{part_name}'")
            if self.outlier_removal:
                merged = statistical_outlier_removal(
                    merged, k_neighbors=20, std_ratio=2.0)
            if voxel_size > 0:
                merged = voxel_downsample(merged, voxel_size)
            target_merged[part_name] = merged
            print(f"  Target '{part_name}': {len(merged.points)} points")

        # Full-object clouds (no features) for debug visualization.
        # Also collect per-view (pre-merge, pre-filter) clouds for diagnostics.
        demo_object_cloud, demo_object_per_view = self._build_object_cloud(
            demo_mv, demo_per_view, voxel_size, return_per_view=True,
            erosion_px=self.demo_erosion_px,
        )
        target_object_cloud, target_object_per_view = self._build_object_cloud(
            target_mv, target_per_view, voxel_size, return_per_view=True,
            erosion_px=self.target_erosion_px,
        )
        if demo_object_cloud is not None:
            print(f"  Demo object:   {len(demo_object_cloud.points)} points")
        if target_object_cloud is not None:
            # Same cut for the whole-object cloud: it feeds transfer_mode=object
            # and every debug render, so leaving it uncut would show a tabletop
            # under a "clean" part cloud and invite the same bug report twice.
            target_object_cloud = self._table_cut(target_object_cloud,
                                                  "target object")
            print(f"  Target object: {len(target_object_cloud.points)} points")

        if output_dir:
            self._save_pointclouds(
                output_dir, demo_merged, target_merged,
                demo_object_cloud=demo_object_cloud,
                target_object_cloud=target_object_cloud,
                demo_part_per_view=demo_clouds,
                target_part_per_view=target_clouds,
                demo_object_per_view=demo_object_per_view,
                target_object_per_view=target_object_per_view,
            )

        # =============================================================
        # Step 6: Extract 3D keypoints via spatial FPS
        # =============================================================
        print("\n" + "=" * 60)
        print("STEP 6: Extracting 3D keypoints (spatial FPS)")
        print("=" * 60)

        if self.transfer_mode == "whole":
            # Baseline: ignore part decomposition, sample over whole object
            print(f"  [transfer_mode=whole] sampling kps from whole-object clouds")
            demo_kps = extract_keypoints_3d(
                demo_object_cloud, self.n_keypoints, "object"
            )
            target_kps = extract_keypoints_3d(
                target_object_cloud, self.n_keypoints, "object"
            )
            target_field = target_object_cloud
            print(f"  Demo 'object': {len(demo_kps)} keypoints")
            print(f"  Target 'object': {len(target_kps)} keypoints")
        else:
            # Ours: per-part FPS, target = merge of part clouds (handle->handle etc.)
            print(f"  [transfer_mode=part] sampling kps per part")
            demo_kps = []
            for part_name, cloud in demo_merged.items():
                kps = extract_keypoints_3d(cloud, self.n_keypoints, part_name)
                demo_kps.extend(kps)
                print(f"  Demo '{part_name}': {len(kps)} keypoints")

            target_kps = []
            for part_name, cloud in target_merged.items():
                kps = extract_keypoints_3d(cloud, self.n_keypoints, part_name)
                target_kps.extend(kps)
                print(f"  Target '{part_name}': {len(kps)} keypoints")

            # Merge all target part clouds for the affine field
            all_target_clouds = list(target_merged.values())
            target_field = merge_pointclouds(all_target_clouds)
        print(f"  Target field: {len(target_field.points)} total points")

        if output_dir:
            self._save_keypoints(
                output_dir, demo_kps, target_kps, demo_merged, target_merged
            )

        # =============================================================
        # Step 7: 3D Affine Transform Optimization
        # =============================================================
        print("\n" + "=" * 60)
        print("STEP 7: 3D Affine transform optimization")
        print("=" * 60)

        if matching_method == "sim3":
            # Correspondence-free SIM(3) (PCA one-shot) — shape-preserving, no
            # anisotropic distortion. See AffineMatcher3D.match_sim3_3d.
            # Use the DENSE demo part cloud (not the sparse keypoints) so the
            # isotropic scale = a real extent ratio (sparse kps make it
            # underdetermined -> inflated scale).
            demo_field = (merge_pointclouds(list(demo_merged.values()))
                          if demo_merged else None)
            n_demo = len(demo_field.points) if demo_field is not None else len(demo_kps)
            print(f"  Matching method: sim3 (PCA one-shot, isotropic); "
                  f"demo field {n_demo} pts")
            affine_result = self.matcher.match_sim3_3d(
                demo_kps=demo_kps,
                target_cloud=target_field,
                demo_part_cloud=demo_field,
                fit_fps_n=self.match_fps_n,
            )
        else:
            affine_result = self.matcher.match_affine_3d(
                demo_kps=demo_kps,
                target_cloud=target_field,
                n_iters=affine_n_iters,
                n_starts=self.affine_n_starts,
                n_rotations=self.n_rotations,
                feature_weight=feature_weight,
                demo_object_cloud=demo_object_cloud,
                target_object_cloud=target_object_cloud,
                object_weight=object_weight,
            )

        print(f"  Affine matrix:")
        for row in affine_result.affine_matrix:
            print(f"    [{', '.join(f'{v:.4f}' for v in row)}]")

        if affine_result.matches:
            avg_sim = np.mean([m.similarity for m in affine_result.matches])
            print(
                f"  {len(affine_result.matches)} matches, avg similarity: {avg_sim:.4f}"
            )

        # =============================================================
        # Step 8: Visualization & Output
        # =============================================================
        print("\n" + "=" * 60)
        print("STEP 8: Visualization")
        print("=" * 60)

        if output_dir:
            self._save_matching(
                output_dir,
                affine_result,
                demo_kps,
                target_kps,
                demo_merged,
                target_merged,
                demo_object_cloud=demo_object_cloud,
                target_object_cloud=target_object_cloud,
            )

        return {
            "demo_clouds": demo_merged,
            "target_clouds": target_merged,
            "demo_object_cloud": demo_object_cloud,
            "target_object_cloud": target_object_cloud,
            "demo_keypoints": demo_kps,
            "target_keypoints": target_kps,
            "target_field": target_field,
            "affine_result": affine_result,
            "demo_per_view": demo_per_view,
            "target_per_view": target_per_view,
        }

    # ------------------------------------------------------------------
    # Per-view processing
    # ------------------------------------------------------------------

    def _process_views(
        self,
        mv_data: MultiViewData,
        object_phrase: GroundingPhrase,
        part_phrases: List[GroundingPhrase],
        label: str,
    ) -> List[Dict]:
        """
        Process each view: object detection -> segmentation -> crop -> part detection
        -> part segmentation -> DINOv2 features.

        Returns a list of dicts (one per view) with keys:
            object_box, object_mask, crop_bbox, crop_img, crop_mask,
            part_masks, dino_features
        """
        results = []

        for view in mv_data.views:
            print(f"\n  [{label}] View {view.view_idx}")

            # Object detection
            obj_gr = self.grounder.ground_image(
                view.rgb, [object_phrase], label=f"{label}-v{view.view_idx}-obj"
            )
            obj_box = obj_gr.get_best_box(object_phrase.phrase)

            if obj_box is None:
                print(f"    WARNING: no object detected, skipping view {view.view_idx}")
                results.append(None)
                continue

            # Object segmentation
            self.segmentor.set_image(view.rgb)
            obj_mask, obj_score = self.segmentor.segment_box(obj_box)
            print(f"    Object mask: score={obj_score:.3f}, fg={obj_mask.sum()}")

            # Crop to object
            crop_img, crop_mask, crop_bbox = self._crop_to_bbox(
                view.rgb,
                obj_box,
                obj_mask,
                pad_ratio=0.5,
            )

            # Part detection on crop (upscale small crops for better detection)
            part_det_img = crop_img
            det_scale = 1.0
            min_det_side = 512
            cw, ch = crop_img.size
            if max(cw, ch) < min_det_side:
                det_scale = min_det_side / max(cw, ch)
                new_w, new_h = int(cw * det_scale), int(ch * det_scale)
                part_det_img = crop_img.resize(
                    (new_w, new_h),
                    Image.LANCZOS,
                )
                print(
                    f"    Upscaled crop {cw}x{ch} → {new_w}x{new_h} for part detection"
                )

            part_gr = self.grounder.ground_image(
                part_det_img, part_phrases, label=f"{label}-v{view.view_idx}-parts"
            )

            # Scale boxes back to original crop coordinates if upscaled
            if det_scale != 1.0:
                inv = 1.0 / det_scale
                for phrase, dets in part_gr.predictions.items():
                    for det in dets:
                        if det.get("type") == "box":
                            x0, y0, x1, y1 = det["coords"]
                            det["coords"] = [x0 * inv, y0 * inv, x1 * inv, y1 * inv]

            # Part segmentation on crop (original resolution)
            part_masks = self.segmentor.segment_grounding_result(
                crop_img,
                part_gr.predictions,
            )

            # Intersect with object mask (+ reject parts outside the object)
            part_masks = self._intersect_masks_with_object(
                part_masks, crop_mask, self.part_min_object_overlap,
            )

            # DINOv2 features on full object crop (skipped when the extractor
            # was not loaded — the concat path already guards this way, and the
            # two paths must agree or the choice depends on which one runs)
            dino_feat = None
            if self.extractor is not None:
                full_bbox = [0.0, 0.0,
                             float(crop_img.size[0]), float(crop_img.size[1])]
                dino_feat = self.extractor.extract_region_features_masked(
                    crop_img,
                    full_bbox,
                    crop_mask,
                )
                print(f"    DINOv2: {dino_feat.patch_tokens.shape[0]} fg patches")

            # Select part features from full-crop
            part_feats = self._select_part_features(dino_feat, part_masks, part_phrases)

            results.append(
                {
                    "view_idx": view.view_idx,
                    "object_box": obj_box,
                    "object_mask": obj_mask,
                    "crop_bbox": crop_bbox,
                    "crop_img": crop_img,
                    "crop_mask": crop_mask,
                    "part_masks": part_masks,
                    "dino_features": dino_feat,
                    "part_features": part_feats,
                    "object_grounding": obj_gr,
                    "part_grounding": part_gr,
                }
            )

        return results

    def _process_views_concat(
        self,
        mv_data: MultiViewData,
        object_phrase: GroundingPhrase,
        part_phrases: List[GroundingPhrase],
        label: str,
        draw_labels: bool = False,
        crop_pad_ratio: float = 0.5,
    ) -> List[Dict]:
        """
        Concat-view processing:
        1. Object detection + segmentation per-view (same as _process_views)
        2. Concatenate segmented crops into one wide image
        3. Run Rex-Omni part detection ONCE on the concat image
        4. Split detected boxes back to individual views
        5. SAM2 part segmentation per-view
        6. DINOv2 features per-view
        """
        # Step 1: Object detection + segmentation per view
        per_view_obj = []
        for view in mv_data.views:
            print(f"\n  [{label}] View {view.view_idx} — object detection")
            obj_gr = self.grounder.ground_image(
                view.rgb, [object_phrase], label=f"{label}-v{view.view_idx}-obj"
            )
            obj_box = obj_gr.get_best_box(object_phrase.phrase)
            if obj_box is None:
                print(f"    WARNING: no object detected, skipping view {view.view_idx}")
                per_view_obj.append(None)
                continue

            self.segmentor.set_image(view.rgb)
            obj_mask, obj_score = self.segmentor.segment_box(obj_box)
            print(f"    Object mask: score={obj_score:.3f}, fg={obj_mask.sum()}")

            crop_img, crop_mask, crop_bbox = self._crop_to_bbox(
                view.rgb, obj_box, obj_mask, pad_ratio=crop_pad_ratio,
            )
            per_view_obj.append({
                "view": view,
                "object_box": obj_box,
                "object_mask": obj_mask,
                "crop_img": crop_img,
                "crop_mask": crop_mask,
                "crop_bbox": crop_bbox,
                "object_grounding": obj_gr,
            })

        # Step 2: Concatenate valid crops horizontally
        valid_indices = [i for i, v in enumerate(per_view_obj) if v is not None]
        if not valid_indices:
            return [None] * len(mv_data.views)

        crops = [per_view_obj[i]["crop_img"] for i in valid_indices]

        # Resize all crops to same height for clean concat
        target_h = max(c.size[1] for c in crops)
        min_det_side = 512
        if target_h < min_det_side:
            target_h = min_det_side

        resized_crops = []
        crop_scales = []
        crop_widths = []
        for crop in crops:
            cw, ch = crop.size
            scale = target_h / ch
            new_w = int(cw * scale)
            resized = crop.resize((new_w, target_h), Image.LANCZOS)
            resized_crops.append(resized)
            crop_scales.append(scale)
            crop_widths.append(new_w)

        # Concat with view labels
        view_labels = ["front", "back"] if len(valid_indices) == 2 else \
                      [f"view {i+1}" for i in range(len(valid_indices))]

        total_w = sum(crop_widths)
        concat_img = Image.new("RGB", (total_w, target_h))
        x_offset = 0
        x_offsets = []
        for rc, cw in zip(resized_crops, crop_widths):
            concat_img.paste(rc, (x_offset, 0))
            x_offsets.append(x_offset)
            x_offset += cw

        # Optionally draw view labels on concat image (helps MLLM understand viewpoint)
        if draw_labels:
            from PIL import ImageDraw, ImageFont
            draw = ImageDraw.Draw(concat_img)
            try:
                font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 24)
            except (OSError, IOError):
                font = ImageFont.load_default()
            for j, (x_off, vlabel) in enumerate(zip(x_offsets, view_labels)):
                draw.text((x_off + 8, 8), vlabel, fill=(0, 0, 0), font=font)

        print(f"\n  [{label}] Concat image: {total_w}x{target_h} "
              f"({len(valid_indices)} views, labels={view_labels})")

        # Step 3: Part detection on concat image
        part_gr = self.grounder.ground_image(
            concat_img, part_phrases, label=f"{label}-concat-parts"
        )

        # Save concat debug info per label
        if not hasattr(self, "_concat_debug"):
            self._concat_debug = {}
        self._concat_debug[label] = {
            "concat_img": concat_img,
            "x_offsets": x_offsets,
            "crop_widths": crop_widths,
            "crop_scales": crop_scales,
            "valid_indices": valid_indices,
            "part_grounding": part_gr,
        }

        # Step 4: Split detected boxes back to individual views
        per_view_part_preds = {i: {p.phrase: [] for p in part_phrases} for i in valid_indices}

        for phrase, dets in part_gr.predictions.items():
            for det in dets:
                if det.get("type") != "box":
                    continue
                x0, y0, x1, y1 = det["coords"]
                box_cx = (x0 + x1) / 2

                # Find which view this box belongs to
                for j, (vi, x_off, cw, scale) in enumerate(
                    zip(valid_indices, x_offsets, crop_widths, crop_scales)
                ):
                    if x_off <= box_cx < x_off + cw:
                        # Map back to original crop coordinates
                        inv_scale = 1.0 / scale
                        local_box = [
                            (x0 - x_off) * inv_scale,
                            y0 * inv_scale,
                            (x1 - x_off) * inv_scale,
                            y1 * inv_scale,
                        ]
                        per_view_part_preds[vi][phrase].append({
                            "type": "box",
                            "coords": local_box,
                            "score": det.get("score", 0.5),
                        })
                        print(f"    Part '{phrase}' → view {vi} "
                              f"box=[{local_box[0]:.0f},{local_box[1]:.0f},"
                              f"{local_box[2]:.0f},{local_box[3]:.0f}]")
                        break

        # Step 5-6: SAM2 part segmentation + DINOv2 per view
        results = [None] * len(mv_data.views)
        for vi in valid_indices:
            vobj = per_view_obj[vi]
            crop_img = vobj["crop_img"]
            crop_mask = vobj["crop_mask"]

            # SAM2 part segmentation
            part_preds = per_view_part_preds[vi]
            part_masks = self.segmentor.segment_grounding_result(
                crop_img, part_preds,
            )
            part_masks = self._intersect_masks_with_object(
                part_masks, crop_mask, self.part_min_object_overlap,
            )

            # DINOv2 features (skipped when the extractor was not loaded)
            if self.extractor is not None:
                full_bbox = [0.0, 0.0, float(crop_img.size[0]), float(crop_img.size[1])]
                dino_feat = self.extractor.extract_region_features_masked(
                    crop_img, full_bbox, crop_mask,
                )
                print(f"    [{label}] View {vi}: DINOv2 "
                      f"{dino_feat.patch_tokens.shape[0]} fg patches")
                part_feats = self._select_part_features(dino_feat, part_masks,
                                                        part_phrases)
            else:
                dino_feat, part_feats = None, None

            # Build a per-view GroundingResult with local (crop-space) boxes
            per_view_gr = GroundingResult(
                image=crop_img,
                predictions=per_view_part_preds[vi],
                phrases=[p.phrase for p in part_phrases],
            )

            results[vi] = {
                "view_idx": vi,
                "object_box": vobj["object_box"],
                "object_mask": vobj["object_mask"],
                "crop_bbox": vobj["crop_bbox"],
                "crop_img": crop_img,
                "crop_mask": crop_mask,
                "part_masks": part_masks,
                "dino_features": dino_feat,
                "part_features": part_feats,
                "object_grounding": vobj["object_grounding"],
                "part_grounding": per_view_gr,  # local crop-space boxes
            }

        return results

    # ------------------------------------------------------------------
    # Build 3D point clouds from per-view results
    # ------------------------------------------------------------------

    def _build_object_cloud(
        self,
        mv_data: MultiViewData,
        per_view_results: List[Optional[Dict]],
        voxel_size: float,
        return_per_view: bool = False,
        erosion_px: int = 0,
    ) -> Optional[PointCloud3D]:
        """Build a merged, cleaned point cloud for the whole object.

        Reuses per-view DINOv2 features (via ``crop_bbox``) when present so
        the resulting cloud carries features — required by
        ``extract_keypoints_3d`` for whole-mode matching.
        Returns None if no views produced an object mask.
        """
        clouds: List[PointCloud3D] = []
        per_view_clouds: List[Optional[PointCloud3D]] = []
        for view, vr in zip(mv_data.views, per_view_results):
            if vr is None:
                per_view_clouds.append(None)
                continue
            obj_mask = vr.get("object_mask")
            if obj_mask is None:
                per_view_clouds.append(None)
                continue
            cloud = build_view_pointcloud(
                view=view,
                part_mask=obj_mask.astype(bool),
                dino_features=vr.get("dino_features"),
                crop_bbox=vr.get("crop_bbox"),
                region_name=f"object_v{view.view_idx}",
                depth_edge_rel_threshold=self.depth_edge_rel_threshold,
                erosion_px=erosion_px,
            )
            clouds.append(cloud)
            per_view_clouds.append(cloud)

        if not clouds:
            return (None, per_view_clouds) if return_per_view else None

        merged = merge_pointclouds(clouds)
        if self.outlier_removal:
            merged = statistical_outlier_removal(merged, k_neighbors=20,
                                                 std_ratio=2.0)
        if self.cluster_filter:
            merged = largest_cluster_filter(merged)
        if voxel_size > 0:
            merged = voxel_downsample(merged, voxel_size)
        if return_per_view:
            return merged, per_view_clouds
        return merged

    def _table_cut(self, cloud, tag=""):
        """Drop target points below ``target_table_cut_z`` (no-op when unset).

        The sensor measures a thin part too far back, so the part's own points
        land at or under the tabletop; they are dense and locally consistent,
        which is exactly why outlier statistics keep them.  Height is the
        discriminator that works.
        """
        if self.target_table_cut_z is None or cloud is None:
            return cloud
        pts = np.asarray(cloud.points)
        if len(pts) == 0:
            return cloud
        keep = pts[:, 2] > float(self.target_table_cut_z)
        n_cut = int((~keep).sum())
        if n_cut == 0:
            return cloud
        if int(keep.sum()) < 30:
            print(f"    [table cut {tag}] SKIPPED — would leave "
                  f"{int(keep.sum())} points; is target_table_cut_z right?")
            return cloud
        print(f"    [table cut {tag}] {len(pts)} -> {int(keep.sum())} pts "
              f"(dropped {n_cut} below z={float(self.target_table_cut_z):.3f} m)")
        # Every per-point array has to be indexed with the points, or the
        # features and view ids stop describing the point they sit next to.
        return PointCloud3D(
            points=pts[keep],
            features=(cloud.features[keep] if cloud.features is not None else None),
            colors=(cloud.colors[keep] if cloud.colors is not None else None),
            source_view=(cloud.source_view[keep]
                         if cloud.source_view is not None else None),
            region_name=cloud.region_name,
        )

    def _build_clouds(
        self,
        mv_data: MultiViewData,
        per_view_results: List[Optional[Dict]],
        part_phrases: List[GroundingPhrase],
        erosion_px: int = 0,
    ) -> Dict[str, List[PointCloud3D]]:
        """
        Build per-part point clouds across views.

        Returns {part_name: [PointCloud3D per view]}
        """
        clouds: Dict[str, List[PointCloud3D]] = {}

        for view, vr in zip(mv_data.views, per_view_results):
            if vr is None:
                continue

            crop_bbox = vr["crop_bbox"]
            dino_feat = vr["dino_features"]
            part_masks = vr["part_masks"]

            for pc in part_phrases:
                seg_results = part_masks.get(pc.phrase, [])
                if not seg_results:
                    continue

                # Use the first (best) mask for this part
                part_mask_crop, _score = seg_results[0]

                full_mask = paste_crop_mask(part_mask_crop, crop_bbox,
                                            view.depth.shape)

                # Build point cloud with DINOv2 features.
                # Depth-edge filtering happens inside build_view_pointcloud
                # (replaces the old mask-erosion step which was splitting
                # thin parts like mug handles into disconnected clusters).
                cloud = build_view_pointcloud(
                    view=view,
                    part_mask=full_mask,
                    dino_features=dino_feat,
                    crop_bbox=crop_bbox,
                    region_name=pc.name,
                    depth_edge_rel_threshold=self.depth_edge_rel_threshold,
                    erosion_px=erosion_px,
                )

                if pc.name not in clouds:
                    clouds[pc.name] = []
                clouds[pc.name].append(cloud)

        return clouds

    @staticmethod
    def _view_consensus_filter(
        clouds: List[PointCloud3D],
        max_centroid_dist: float,
        part_name: str = "",
        max_size_ratio: float = 1.8,
    ) -> List[PointCloud3D]:
        """Drop per-view part clouds that disagree with the majority location.

        Each view contributes one cloud for a given part; a single-view
        mis-detection lands that part in the wrong 3D spot. We take the
        (coordinate-wise) median of the per-view centroids and reject any
        view whose centroid sits further than ``max_centroid_dist`` metres
        from it. With >=3 views this is a robust majority vote — one bad
        view is outvoted. With <=2 views there is no majority to appeal to,
        so all are kept.
        """
        valid = [c for c in clouds if c is not None and len(c.points) > 0]
        if max_centroid_dist <= 0 or len(valid) <= 2:
            return valid
        centroids = np.stack([c.points.mean(axis=0) for c in valid])  # (V, 3)
        median = np.median(centroids, axis=0)
        dists = np.linalg.norm(centroids - median, axis=1)
        # Size as well as location.  A view that grounded the whole OBJECT
        # instead of the part puts its cloud in almost the same place (a handle
        # sits on its mug), so the centroid test waves it through; what gives it
        # away is that it is several times bigger.  That exact failure sent a
        # demo's keypoints onto the mug body, outside the handle the warp was
        # fitted on.
        radii = np.array([
            float(np.sqrt(((np.asarray(c.points) - np.asarray(c.points).mean(0)) ** 2)
                          .sum(1).mean())) for c in valid])
        med_r = float(np.median(radii))
        ok = [(d <= max_centroid_dist) and (r <= max_size_ratio * max(med_r, 1e-6))
              for d, r in zip(dists, radii)]
        kept = [c for c, good in zip(valid, ok) if good]
        if len(kept) < len(valid):
            why = [f"centroid {d * 100:.1f}cm off" if d > max_centroid_dist
                   else f"{r / max(med_r, 1e-6):.1f}x median size"
                   for d, r, good in zip(dists, radii, ok) if not good]
            print(
                f"    [consensus] part '{part_name}': dropped "
                f"{len(valid) - len(kept)}/{len(valid)} outlier view(s) "
                f"({'; '.join(why)})"
            )
        # Never return empty — if every view disagrees, fall back to all.
        return kept if kept else valid

    # ------------------------------------------------------------------
    # Helpers (reused from 2D pipeline)
    # ------------------------------------------------------------------

    @staticmethod
    def _crop_to_bbox(
        image: Image.Image,
        bbox: List[float],
        mask: np.ndarray,
        pad_ratio: float = 0.1,
        min_size: int = 56,
    ) -> Tuple[Image.Image, np.ndarray, List[float]]:
        """Crop image and mask to bbox with padding.

        Ensures crop is at least min_size pixels in each dimension
        (Rex-Omni / Qwen2-VL requires >= 28px, we use 56 for safety).
        """
        x0, y0, x1, y1 = bbox
        w, h = x1 - x0, y1 - y0
        px, py = w * pad_ratio, h * pad_ratio
        img_w, img_h = image.size

        cx0 = max(0, int(x0 - px))
        cy0 = max(0, int(y0 - py))
        cx1 = min(img_w, int(x1 + px))
        cy1 = min(img_h, int(y1 + py))

        # Ensure minimum crop size
        crop_w = cx1 - cx0
        crop_h = cy1 - cy0
        if crop_w < min_size:
            expand = (min_size - crop_w) // 2 + 1
            cx0 = max(0, cx0 - expand)
            cx1 = min(img_w, cx1 + expand)
        if crop_h < min_size:
            expand = (min_size - crop_h) // 2 + 1
            cy0 = max(0, cy0 - expand)
            cy1 = min(img_h, cy1 + expand)

        crop_img = image.crop((cx0, cy0, cx1, cy1))
        crop_mask = mask[cy0:cy1, cx0:cx1]
        crop_bbox = [float(cx0), float(cy0), float(cx1), float(cy1)]

        return crop_img, crop_mask, crop_bbox

    @staticmethod
    def _intersect_masks_with_object(
        part_masks_dict: Dict[str, List[Tuple[np.ndarray, float]]],
        object_mask: np.ndarray,
        min_object_overlap: float = 0.5,
    ) -> Dict[str, List[Tuple[np.ndarray, float]]]:
        """AND each part mask with the object mask, rejecting stray detections.

        A part box grounded by the MLLM occasionally lands on the background or
        a neighbouring object.  A detection is kept only if at least
        ``min_object_overlap`` of its mask area lies inside the object mask; a
        thin sliver of overlap is not a real part.

        ``min_object_overlap <= 0`` turns the gate off, and the AND with it:
        the part mask is used exactly as detected, whether or not it sits on
        the object.  Both halves have to go together.  Dropping only the
        threshold still left the AND, and a part entirely off the object
        intersects to nothing — an empty part mask, which downstream is an
        empty part cloud, whose centroid is NaN, which surfaces as an
        unreadable error from inside a KD-tree query several stages later.

        Off means off, including where the two DO overlap: trimming a part back
        to the object mask is only right when that mask is right, and the
        situation this exists for is the one where it is not.
        """
        obj_bool = object_mask.astype(bool)
        gate_on = min_object_overlap > 0
        result = {}
        for phrase, mask_list in part_masks_dict.items():
            new_list = []
            for mask, score in mask_list:
                m_bool = mask.astype(bool)
                area = int(m_bool.sum())
                if area == 0:
                    continue
                intersected = m_bool & obj_bool
                overlap = int(intersected.sum()) / area
                if not gate_on:
                    print(f"    [keep] part '{phrase}' as detected ({area} px, "
                          f"{overlap:.2f} of it on the object) — "
                          f"part_min_object_overlap is off")
                    new_list.append((m_bool, score))
                    continue
                if overlap < min_object_overlap:
                    print(
                        f"    [reject] part '{phrase}' overlap "
                        f"{overlap:.2f} < {min_object_overlap:.2f} "
                        f"-> dropped (mostly outside object)"
                    )
                    continue
                new_list.append((intersected, score))
            result[phrase] = new_list
        return result

    def _select_part_features(
        self,
        full_crop_feat: Optional[DINOv2Features],
        part_masks_dict: Dict[str, List[Tuple[np.ndarray, float]]],
        phrase_configs: List[GroundingPhrase],
    ) -> Dict[str, DINOv2Features]:
        """Select part features from full-crop DINOv2 features.

        Empty when the extractor was not loaded: geometry-only matching never
        reads these, and returning {} keeps that a stated absence rather than
        an AttributeError several frames deep.
        """
        result = {}
        if full_crop_feat is None:
            return result
        gh, gw = full_crop_feat.patch_grid_shape
        fg_flat = full_crop_feat.fg_mask.reshape(-1).astype(bool)
        fg_indices = np.where(fg_flat)[0]

        for pc in phrase_configs:
            seg_results = part_masks_dict.get(pc.phrase, [])
            if not seg_results:
                continue

            mask, _score = seg_results[0]
            part_grid = self.extractor._downsample_mask_to_patches(
                mask.astype(np.uint8),
                gh,
            )
            part_and_fg_flat = part_grid.reshape(-1).astype(bool) & fg_flat
            part_fg_indices = np.where(part_and_fg_flat)[0]

            if len(part_fg_indices) == 0:
                continue

            local_idx = np.searchsorted(fg_indices, part_fg_indices)
            local_idx = np.clip(local_idx, 0, len(fg_indices) - 1)
            valid = fg_indices[local_idx] == part_fg_indices
            local_idx = local_idx[valid]

            if len(local_idx) == 0:
                continue

            selected_patches = full_crop_feat.patch_tokens[local_idx]
            masked_global = selected_patches.mean(dim=0, keepdim=True)
            part_fg_mask = part_and_fg_flat.reshape(gh, gw)

            result[pc.name] = DINOv2Features(
                cls_token=full_crop_feat.cls_token,
                patch_tokens=selected_patches,
                patch_grid_shape=(gh, gw),
                image_size=full_crop_feat.image_size,
                bbox=full_crop_feat.bbox,
                fg_mask=part_fg_mask,
                masked_global=masked_global,
            )

        return result

    # ------------------------------------------------------------------
    # Saving helpers
    # ------------------------------------------------------------------

    def _save_concat_debug(self, output_dir: str):
        """Save concat-mode debug images: concat image with part bboxes."""
        import cv2

        concat_dir = os.path.join(output_dir, "1_concat")
        os.makedirs(concat_dir, exist_ok=True)

        for label in ["demo", "target"]:
            if label not in self._concat_debug:
                continue

            info = self._concat_debug[label]
            concat_img = info["concat_img"]
            part_gr = info["part_grounding"]
            x_offsets = info["x_offsets"]
            crop_widths = info["crop_widths"]
            valid_indices = info["valid_indices"]

            # Save raw concat image
            concat_img.save(os.path.join(concat_dir, f"{label}_concat.png"))

            # Save concat image with part bboxes
            bbox_img = self.bbox_drawer.draw_boxes_by_category(
                concat_img, part_gr.predictions,
            )
            bbox_img.save(os.path.join(concat_dir, f"{label}_concat_part_bbox.png"))

            # Save concat with view boundaries drawn
            concat_np = np.array(concat_img).copy()
            h = concat_np.shape[0]
            for j, (x_off, cw, vi) in enumerate(zip(x_offsets, crop_widths, valid_indices)):
                if j > 0:
                    cv2.line(concat_np, (x_off, 0), (x_off, h), (255, 0, 0), 2)
                cv2.putText(concat_np, f"v{vi}", (x_off + 5, 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
            cv2.imwrite(
                os.path.join(concat_dir, f"{label}_concat_views.png"),
                cv2.cvtColor(concat_np, cv2.COLOR_RGB2BGR),
            )

        print(f"  Concat debug saved to {concat_dir}")

    def _save_per_view(
        self,
        output_dir: str,
        per_view_results: List[Optional[Dict]],
        label: str,
        mv_data: Optional[MultiViewData] = None,
    ) -> None:
        """Save per-view detection and segmentation results."""
        view_dir = os.path.join(output_dir, "1_per_view")
        os.makedirs(view_dir, exist_ok=True)

        # Build view_idx → CameraView lookup for full-image bbox rendering
        view_lookup = {}
        if mv_data is not None:
            for view in mv_data.views:
                view_lookup[view.view_idx] = view

        for vr in per_view_results:
            if vr is None:
                continue
            vi = vr["view_idx"]
            prefix = f"{label}_view_{vi}"

            # Save crop image
            vr["crop_img"].save(os.path.join(view_dir, f"{prefix}_crop.png"))

            # Save object-level bbox on full RGB image
            if vi in view_lookup and "object_grounding" in vr:
                obj_bbox_img = self.bbox_drawer.draw_boxes_by_category(
                    view_lookup[vi].rgb,
                    vr["object_grounding"].predictions,
                )
                obj_bbox_img.save(os.path.join(view_dir, f"{prefix}_object_bbox.png"))

            # Save part-level bbox on crop image
            if "part_grounding" in vr:
                part_bbox_img = self.bbox_drawer.draw_boxes_by_category(
                    vr["crop_img"],
                    vr["part_grounding"].predictions,
                )
                part_bbox_img.save(os.path.join(view_dir, f"{prefix}_part_bbox.png"))

            # Save raw object mask as numpy (full image resolution)
            np.save(
                os.path.join(view_dir, f"{prefix}_object_mask.npy"),
                vr["object_mask"].astype(np.uint8),
            )

            # Save object mask overlay
            crop_img = vr["crop_img"]
            crop_mask = vr["crop_mask"]
            overlay = self._mask_overlay(crop_img, crop_mask)
            overlay.save(os.path.join(view_dir, f"{prefix}_object_mask.png"))

            # Save part masks (overlay PNG + full-resolution NPY)
            crop_bbox = vr["crop_bbox"]
            obj_mask_shape = vr["object_mask"].shape  # full image (H, W)
            for phrase, masks in vr["part_masks"].items():
                for mi, (mask, score) in enumerate(masks):
                    part_overlay = self._mask_overlay(crop_img, mask, color=(0, 255, 0))
                    safe_phrase = phrase.replace(" ", "_")[:30]
                    part_overlay.save(
                        os.path.join(view_dir, f"{prefix}_part_{safe_phrase}_{mi}.png")
                    )
                    # Save part mask as NPY in full image coordinates
                    cx0, cy0, cx1, cy1 = [int(c) for c in crop_bbox]
                    full_part_mask = np.zeros(obj_mask_shape, dtype=np.uint8)
                    crop_h = cy1 - cy0
                    crop_w = cx1 - cx0
                    mask_bool = mask.astype(bool)
                    # Crop mask may differ slightly in size due to rounding
                    mh, mw = mask_bool.shape[:2]
                    h = min(mh, crop_h)
                    w = min(mw, crop_w)
                    full_part_mask[cy0 : cy0 + h, cx0 : cx0 + w] = mask_bool[:h, :w]
                    np.save(
                        os.path.join(view_dir, f"{prefix}_part_{safe_phrase}_{mi}.npy"),
                        full_part_mask,
                    )

        print(f"  [saved] per-view → {view_dir}/")

    def _save_pointclouds(
        self,
        output_dir: str,
        demo_merged: Dict[str, PointCloud3D],
        target_merged: Dict[str, PointCloud3D],
        demo_object_cloud: Optional[PointCloud3D] = None,
        target_object_cloud: Optional[PointCloud3D] = None,
        demo_part_per_view: Optional[Dict[str, List[PointCloud3D]]] = None,
        target_part_per_view: Optional[Dict[str, List[PointCloud3D]]] = None,
        demo_object_per_view: Optional[List[Optional[PointCloud3D]]] = None,
        target_object_per_view: Optional[List[Optional[PointCloud3D]]] = None,
    ) -> None:
        """Save point cloud visualizations."""
        cloud_dir = os.path.join(output_dir, "2_pointclouds")
        os.makedirs(cloud_dir, exist_ok=True)

        demo_clouds_list = list(demo_merged.values())
        target_clouds_list = list(target_merged.values())
        demo_names = list(demo_merged.keys())
        target_names = list(target_merged.keys())

        self.viz.plot_pointclouds(
            demo_clouds_list,
            demo_names,
            title="Demo Point Clouds",
        ).savefig(
            os.path.join(cloud_dir, "demo_cloud.png"), dpi=150, bbox_inches="tight"
        )

        self.viz.plot_pointclouds(
            target_clouds_list,
            target_names,
            title="Target Point Clouds",
        ).savefig(
            os.path.join(cloud_dir, "target_cloud.png"), dpi=150, bbox_inches="tight"
        )

        # Raw object clouds in their own world frames (RGB-colored).
        # Lets you spot stale/wrong extrinsics: if the reconstruction doesn't
        # look like the object (distorted shape, scrambled colors, wrong
        # position relative to the robot base), extrinsics are suspect.
        if demo_object_cloud is not None:
            self.viz.plot_pointclouds(
                [demo_object_cloud],
                ["demo object"],
                title="Demo Object (raw world frame, RGB)",
                use_rgb=True,
            ).savefig(
                os.path.join(cloud_dir, "demo_object_raw.png"),
                dpi=150, bbox_inches="tight",
            )

        if target_object_cloud is not None:
            self.viz.plot_pointclouds(
                [target_object_cloud],
                ["target object"],
                title="Target Object (raw world frame, RGB)",
                use_rgb=True,
            ).savefig(
                os.path.join(cloud_dir, "target_object_raw.png"),
                dpi=150, bbox_inches="tight",
            )

        # Both overlaid in the same world frame, NO affine — exposes whether
        # demo and target actually occupy compatible world-coordinate regions
        # (they should, if extrinsics are consistent across the two captures).
        if demo_object_cloud is not None and target_object_cloud is not None:
            self.viz.plot_pointclouds(
                [demo_object_cloud, target_object_cloud],
                ["demo object", "target object"],
                title="Demo vs Target Objects (raw world frame, no alignment)",
                use_rgb=False,  # flat colors so demo/target are distinguishable
            ).savefig(
                os.path.join(cloud_dir, "objects_world_raw.png"),
                dpi=150, bbox_inches="tight",
            )

        # Per-view diagnostics: expose each camera's unfiltered contribution.
        # Use these to spot a view whose mask grounded the wrong region, or
        # whose depth is sparse/noisy enough that the merge+largest-cluster
        # filter drops it.
        self._save_per_view_clouds(
            cloud_dir, "demo",
            part_per_view=demo_part_per_view,
            object_per_view=demo_object_per_view,
        )
        self._save_per_view_clouds(
            cloud_dir, "target",
            part_per_view=target_part_per_view,
            object_per_view=target_object_per_view,
        )

        import matplotlib.pyplot as plt

        plt.close("all")
        print(f"  [saved] point clouds → {cloud_dir}/")

    def _save_per_view_clouds(
        self,
        cloud_dir: str,
        label: str,
        part_per_view: Optional[Dict[str, List[PointCloud3D]]] = None,
        object_per_view: Optional[List[Optional[PointCloud3D]]] = None,
    ) -> None:
        """Save per-view raw (pre-merge, pre-filter) point clouds for debugging.

        One figure per side (demo/target): a grid with rows = {object, parts}
        and columns = view index. Shows exactly what each view contributed
        before the merge / SOR / largest-cluster filter.
        """
        if not part_per_view and not object_per_view:
            return

        import matplotlib.pyplot as plt

        # Infer number of views. object_per_view is padded with None per view;
        # part_per_view only lists views that produced a detection, so use
        # each cloud's source_view tag as the authoritative view index.
        n_views = 0
        if object_per_view is not None:
            n_views = max(n_views, len(object_per_view))
        if part_per_view:
            for clouds in part_per_view.values():
                for c in clouds:
                    if c is not None and c.source_view is not None and len(c.source_view):
                        n_views = max(n_views, int(c.source_view[0]) + 1)
        if n_views == 0:
            return

        part_names = list(part_per_view.keys()) if part_per_view else []
        n_rows = (1 if object_per_view is not None else 0) + len(part_names)
        if n_rows == 0:
            return

        fig = plt.figure(figsize=(4 * n_views, 4 * n_rows))
        row = 0

        if object_per_view is not None:
            for vi in range(n_views):
                ax = fig.add_subplot(n_rows, n_views, row * n_views + vi + 1,
                                     projection="3d")
                cloud = object_per_view[vi] if vi < len(object_per_view) else None
                if cloud is not None and len(cloud.points) > 0:
                    pts = cloud.points
                    if cloud.colors is not None:
                        c = cloud.colors.astype(np.float32) / 255.0
                    else:
                        c = "steelblue"
                    ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], c=c, s=1.0)
                    ax.set_title(f"{label} object v{vi} (N={len(pts)})", fontsize=9)
                else:
                    ax.set_title(f"{label} object v{vi} (empty)", fontsize=9)
                ax.set_xlabel("X"); ax.set_ylabel("Y"); ax.set_zlabel("Z")
                _equalize_axes(ax)
            row += 1

        for part_name in part_names:
            # _build_clouds skips views with no detection, so list position
            # != view index. Use source_view[0] on each cloud as the true idx.
            raw_clouds = part_per_view.get(part_name, [])
            by_view: Dict[int, PointCloud3D] = {}
            for c in raw_clouds:
                if c is not None and c.source_view is not None and len(c.source_view):
                    by_view[int(c.source_view[0])] = c
            for vi in range(n_views):
                ax = fig.add_subplot(n_rows, n_views, row * n_views + vi + 1,
                                     projection="3d")
                cloud = by_view.get(vi)
                if cloud is not None and len(cloud.points) > 0:
                    ax.scatter(
                        cloud.points[:, 0], cloud.points[:, 1], cloud.points[:, 2],
                        c="darkorange", s=1.0,
                    )
                    ax.set_title(
                        f"{label} [{part_name}] v{vi} (N={len(cloud.points)})",
                        fontsize=9,
                    )
                else:
                    ax.set_title(
                        f"{label} [{part_name}] v{vi} (empty)", fontsize=9
                    )
                ax.set_xlabel("X"); ax.set_ylabel("Y"); ax.set_zlabel("Z")
                _equalize_axes(ax)
            row += 1

        fig.suptitle(
            f"{label}: raw per-view clouds (pre-merge, pre-filter)",
            fontsize=12,
        )
        fig.tight_layout()
        fig.savefig(
            os.path.join(cloud_dir, f"{label}_per_view_raw.png"),
            dpi=150, bbox_inches="tight",
        )
        plt.close(fig)

        # Overlay: all views in one 3D plot, colored by view, to spot
        # cross-view misregistration (the classic symptom of bad extrinsics).
        fig2 = plt.figure(figsize=(10, 8))
        ax2 = fig2.add_subplot(111, projection="3d")
        view_colors = [
            (0.122, 0.467, 0.706),  # blue
            (1.000, 0.498, 0.055),  # orange
            (0.173, 0.627, 0.173),  # green
            (0.839, 0.153, 0.157),  # red
            (0.580, 0.404, 0.741),  # purple
        ]
        any_plotted = False
        if object_per_view is not None:
            for vi in range(n_views):
                c = object_per_view[vi] if vi < len(object_per_view) else None
                if c is None or len(c.points) == 0:
                    continue
                col = view_colors[vi % len(view_colors)]
                ax2.scatter(
                    c.points[:, 0], c.points[:, 1], c.points[:, 2],
                    c=[col], s=1.0, alpha=0.4, label=f"view {vi} object",
                )
                any_plotted = True
        if part_per_view:
            for part_name, clouds_list in part_per_view.items():
                for c in clouds_list:
                    if c is None or c.source_view is None or len(c.points) == 0:
                        continue
                    vi = int(c.source_view[0])
                    col = view_colors[vi % len(view_colors)]
                    ax2.scatter(
                        c.points[:, 0], c.points[:, 1], c.points[:, 2],
                        c=[col], s=4.0, alpha=0.9, marker="^",
                        edgecolors="black", linewidths=0.3,
                        label=f"view {vi} [{part_name}]",
                    )
                    any_plotted = True
        if any_plotted:
            ax2.set_xlabel("X"); ax2.set_ylabel("Y"); ax2.set_zlabel("Z")
            ax2.set_title(
                f"{label}: per-view overlay (views colored; should register)",
            )
            handles, labels_lst = ax2.get_legend_handles_labels()
            by_label = dict(zip(labels_lst, handles))
            ax2.legend(
                by_label.values(), by_label.keys(),
                loc="upper right", fontsize=8,
            )
            _equalize_axes(ax2)
            fig2.savefig(
                os.path.join(cloud_dir, f"{label}_per_view_overlay.png"),
                dpi=150, bbox_inches="tight",
            )
        plt.close(fig2)

    def _save_keypoints(
        self,
        output_dir: str,
        demo_kps: List[Keypoint3D],
        target_kps: List[Keypoint3D],
        demo_merged: Dict[str, PointCloud3D],
        target_merged: Dict[str, PointCloud3D],
    ) -> None:
        """Save keypoint visualizations."""
        kp_dir = os.path.join(output_dir, "3_keypoints")
        os.makedirs(kp_dir, exist_ok=True)

        self.viz.plot_keypoints(
            list(demo_merged.values()),
            demo_kps,
            title="Demo Keypoints",
        ).savefig(
            os.path.join(kp_dir, "demo_keypoints.png"), dpi=150, bbox_inches="tight"
        )

        self.viz.plot_keypoints(
            list(target_merged.values()),
            target_kps,
            title="Target Keypoints",
        ).savefig(
            os.path.join(kp_dir, "target_keypoints.png"), dpi=150, bbox_inches="tight"
        )

        import matplotlib.pyplot as plt

        plt.close("all")
        print(f"  [saved] keypoints → {kp_dir}/")

    def _save_matching(
        self,
        output_dir: str,
        affine_result: AffineResult3D,
        demo_kps: List[Keypoint3D],
        target_kps: List[Keypoint3D],
        demo_merged: Dict[str, PointCloud3D],
        target_merged: Dict[str, PointCloud3D],
        demo_object_cloud: Optional[PointCloud3D] = None,
        target_object_cloud: Optional[PointCloud3D] = None,
    ) -> None:
        """Save matching results and visualizations."""
        match_dir = os.path.join(output_dir, "4_matching")
        os.makedirs(match_dir, exist_ok=True)

        # Correspondence plot
        self.viz.plot_correspondences(
            list(demo_merged.values()),
            list(target_merged.values()),
            affine_result,
            title="3D Correspondences",
        ).savefig(
            os.path.join(match_dir, "correspondences_3d.png"),
            dpi=150,
            bbox_inches="tight",
        )

        # Init candidates visualization (brute-force debug)
        if affine_result.bruteforce_debug is not None:
            self.viz.plot_init_candidates(
                affine_result.bruteforce_debug,
                n_pairs=3,
            ).savefig(
                os.path.join(match_dir, "init_candidates.png"),
                dpi=150,
                bbox_inches="tight",
            )
            self.viz.plot_init_candidates_interactive(
                affine_result.bruteforce_debug,
                output_path=os.path.join(match_dir, "init_candidates.html"),
                n_pairs=3,
            )

        # Affine overlay (transformed demo on target) — part clouds
        self.viz.plot_affine_overlay(
            list(demo_merged.values()),
            list(target_merged.values()),
            affine_result,
            title="Affine Overlay (parts)",
        ).savefig(
            os.path.join(match_dir, "affine_overlay.png"), dpi=150, bbox_inches="tight"
        )

        # Affine overlay with full-object clouds (easier debugging than
        # part-only, since part clouds often overlap in a tight region).
        # Part clouds are overlaid on top with one color per region.
        if demo_object_cloud is not None and target_object_cloud is not None:
            self.viz.plot_affine_overlay(
                [demo_object_cloud],
                [target_object_cloud],
                affine_result,
                title="Affine Overlay (objects)",
                demo_part_clouds=list(demo_merged.values()),
                target_part_clouds=list(target_merged.values()),
            ).savefig(
                os.path.join(match_dir, "affine_overlay_objects.png"),
                dpi=150, bbox_inches="tight",
            )

        import matplotlib.pyplot as plt

        plt.close("all")

        # Save affine matrix as JSON
        affine_data = {
            "affine_matrix": affine_result.affine_matrix.tolist(),
            "n_matches": len(affine_result.matches),
            "avg_similarity": (
                float(np.mean([m.similarity for m in affine_result.matches]))
                if affine_result.matches
                else 0.0
            ),
            "correspondences": [
                {
                    "demo_xyz": m.demo_kp.position.tolist(),
                    "target_xyz": m.target_xyz.tolist(),
                    "similarity": round(m.similarity, 4),
                    "region": m.demo_kp.region_name,
                }
                for m in affine_result.matches
            ],
        }
        with open(os.path.join(match_dir, "affine_matrix.json"), "w") as f:
            json.dump(affine_data, f, indent=2)

        print(f"  [saved] matching → {match_dir}/")

    @staticmethod
    def _mask_overlay(
        image: Image.Image,
        mask: np.ndarray,
        color: Tuple[int, int, int] = (255, 0, 0),
        alpha: float = 0.4,
    ) -> Image.Image:
        """Simple mask overlay for saving."""
        img_np = np.asarray(image).copy()
        mask_bool = mask.astype(bool)
        for c in range(3):
            img_np[:, :, c] = np.where(
                mask_bool,
                (1 - alpha) * img_np[:, :, c] + alpha * color[c],
                img_np[:, :, c],
            ).astype(np.uint8)
        return Image.fromarray(img_np)

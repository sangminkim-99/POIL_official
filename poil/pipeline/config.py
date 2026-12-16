"""Pipeline configuration dataclasses and YAML loader.

Loads a single YAML file that captures all parameters for run_pipeline.py:
camera config path, checkpoint, device, demo/target phrases, grasp settings,
BCSDM parameters, and output options.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from typing import List, Optional

from pathlib import Path

import yaml


@dataclass
class DemoConfig:
    """Demo recording and phrase settings."""

    data_dir: str  # recorded RGBD sequence (e.g. data/03032017_mug_rack)
    object_phrase: str  # for extract_and_fit keypoint extraction
    part_phrase: str  # for extract_and_fit keypoint extraction
    n_keypoints: int = 10
    enable_support_keypoints: bool = True
    support_keypoint_types: List[str] = field(default_factory=lambda: ["object_mask"])
    n_support_keypoints: int = 40


@dataclass
class TargetConfig:
    """Target object phrase settings."""

    object_phrase: str  # for grasp segmentation + semantic transfer
    part_phrase: str  # for semantic transfer matching
    grasp_part_phrase: str = ""  # for grasp part filtering. If empty, AnyGrasp
                                 # candidates are filtered by the whole object
                                 # mask (no extra Rex-Omni call per view)


@dataclass
class SemanticTransferConfig:
    """Semantic (part) transfer parameters.

    part_detection_mode selects how Rex-Omni part detection is run across the
    multi-view RGBD snapshot:
      - "per_view": detect parts independently in each view (default).
      - "concat":   segment the object per-view, then concatenate the cropped
                    views into one image and run part detection once on it
                    (SemanticTransferPipeline3D's concat_views mode). Helps the
                    MLLM disambiguate part identity (e.g. front/back) using
                    cross-view context.
    """

    # World z (m) below which target part points are discarded; null = off.
    # This sensor measures a thin part (a mug handle) too far back — the part's
    # OWN points, not just its edges, land at or under the tabletop, where no
    # outlier statistic will call them strays because they are dense and
    # locally consistent.  "Below the table there is no mug" is the fact that
    # removes them.
    #
    # Set it a little ABOVE the measured table height, because the surface is
    # not a perfect plane: 0.2-0.5 deg of tilt is ~5 mm across this table, the
    # two cameras disagree on its height by 4-7 mm, and the depth itself is
    # noisy by a few mm.  With the table at z ~ 0, 0.015 clears all of that.
    # The cost is that real geometry within that height is cut too, so leave it
    # null for scenes where the part can legitimately touch the surface (a mug
    # lying on its side, a plate).
    table_cut_z: Optional[float] = None
    # Relative depth jump that marks a discontinuity when building a part cloud.
    # Raised from the old hardcoded 0.05 after measuring on this cell's ZED: the
    # tight value removed nothing from the target and up to 48% of a view from
    # the sim-rendered demo.  Lower it only if flying pixels come back.
    depth_edge_rel_threshold: float = 0.20
    # Points to farthest-point-sample from each part cloud before the sim3 fit
    # takes its moments (0 = use every point).  See MatcherSim3 for why the raw
    # clouds bias the fit and what 15 was measured against.
    match_fps_n: int = 15
    # Mask erosion in pixels, per side.  The two sides fail differently: a
    # RENDERED demo has exact depth but a mask that can overshoot the
    # silhouette onto background depth, which erosion removes; a MEASURED
    # target has no depth at the boundary at all, so erosion only eats interior.
    demo_erosion_px: int = 1
    target_erosion_px: int = 1
    # Denoising of the part clouds.  Separable because the two do different
    # jobs: the statistical pass drops sparse strays, the cluster pass drops a
    # compact blob that survived it.  Both were sized against a tabletop smear
    # this sensor no longer produces — see the base config for the measurement.
    outlier_removal: bool = True
    cluster_filter: bool = True
    # Fraction of a grounded part mask that must lie inside the object mask for
    # the detection to count.  0 turns the gate off AND stops intersecting with
    # the object, so a part that does not sit on it survives as detected.
    part_min_object_overlap: float = 0.5
    # Even-coverage resampling of the two clouds handed to OAReg (0 = off).
    # Its MCC/LLR losses are sums over points, so density steers the field the
    # same way it steers the sim3 moments.  Bigger than match_fps_n on purpose:
    # a deformation field needs enough points to stay pinned, and OAReg's LLR
    # term alone wants 30 neighbours.
    oareg_fps_n: int = 30
    # SIREN steps for the part-transfer deformation.  None = OAReg's own 200.
    oareg_n_steps: Optional[int] = None
    # Neighbours for OAReg's local-linear-rigidity term, PART transfer only.
    # None = OAReg's own 30.  It has to come down with oareg_fps_n: LLR asks
    # each point for that many neighbours, so 30 neighbours on a 30-point cloud
    # is every point in one neighbourhood, which is a global rigidity term
    # wearing a local one's name.  The goal transfer keeps the default — its
    # clouds are not the ones that went sparse.
    oareg_llr_neighbors: Optional[int] = None

    part_detection_mode: str = "concat"
    concat_labels: bool = False
    matching_method: str = "affine"

    # ── OAReg non-rigid part transfer (optional) ─────────────────────────────
    # After the rigid sim3/affine match, optionally fit an OAReg-Corr TPS warp
    # between the demo part cloud and the target part cloud (MCC+LLR, no clicks;
    # sim3 pre-aligns). When on, the warp REPLACES the affine for mapping demo
    # keypoints -> target keypoints (build_bcsdm_controller's target_qp). Runs
    # the SIREN/correspondence steps in the graspqp env — same install as
    # goal_matching, so oareg_root/graspqp_python fall back to goal_matching's.
    use_oareg: bool = False
    oareg_root: Optional[str] = None            # None -> goal_matching.oareg_root
    oareg_graspqp_python: Optional[str] = None  # None -> goal_matching's
    oareg_max_control: int = 400                # TPS control-point cap
    oareg_regularization: float = 1e-3          # TPS smoothing lambda
    oareg_reuse: bool = True                    # reuse cached deform/correspondence
    oareg_cache_dir: Optional[str] = None       # None -> <output>/part_oareg
    # Symmetric handles/rims can make the first rigid alignment land on the
    # wrong side. Multi-init runs OAReg from several right-handed PCA sign-flip
    # pre-alignments, then Phase F.5 can pick the one whose robot-coupled task
    # rollout actually converges.
    oareg_multi_init: bool = False
    oareg_multi_init_signs: str = "pca_rot4"    # pca_rot4 | source_sym_rot180
    oareg_source_sym_threshold: float = 0.12    # Chamfer/radius gate for source_sym_rot180
    oareg_max_init_angle_from_rigid_deg: Optional[float] = None


@dataclass
class GraspConfig:
    """Grasp detection and filtering parameters."""

    max_gripper_width: float = 0.08
    gripper_height: float = 0.03
    top_down_grasp: bool = True
    part_distance_threshold: float = 0.03
    server_timeout: float = 30.0
    tcp_offset: float = 0.08
    pregrasp_offset: float = 0.05
    # Push every commanded grasp this much deeper along its own approach axis
    # (m, + = deeper).  This is a CORRECTION, not geometry: it exists because
    # the grasp detector's frame and the robot's do not agree perfectly, and
    # the fingers close a little short of where the grasp was meant to be.
    # Keep tcp_offset as the measured hand-to-fingertip distance and put the
    # disagreement here, so the two do not get confused for each other.
    depth_offset: float = 0.0
    # Re-solve the pregrasp/grasp IK without the posture bias before using it.
    # Off restores the pre-2026-08 behaviour, where the solver's steady-state
    # residual (3-10 mm) rode along into the commanded poses.
    ik_polish: bool = True
    # What cloud AnyGrasp is given: "object" (the target's mask only, the
    # original behaviour) or "scene" (everything, cropped to scene_bounds).
    # Scene is what AnyGrasp was trained on — a table with things on it — and
    # it gives its collision check something to collide with.  The grasp is
    # then chosen near the object by part_distance_threshold, as before.
    cloud_mode: str = "object"
    # World-frame (xmin, xmax, ymin, ymax, zmin, zmax) for cloud_mode: scene.
    # Not optional in practice: AnyGrasp derives its workspace limits from the
    # cloud's own extent, so an uncropped scene makes them the whole room.
    scene_bounds: Optional[list] = None
    antipodal_weight: float = 0.7
    selection_cost: str = "task"
    task_feasibility: bool = True
    task_feasibility_mode: str = "object_rollout"  # object_rollout | robot_coupled
    task_min_reach_fraction: float = 1.0  # reject grasps reaching < this fraction
                                          # of the rolled-out object path
    task_rollout_dt: float = 0.05         # BCSDM forward-sim step for the path
    task_rollout_max_steps: int = 2000    # cap on rollout length
    task_stride: int = 5                  # subsample path waypoints for the sweep
    task_robot_damping: float = 0.05       # DLS damping for robot-coupled rollout
    task_robot_max_joint_vel: float = 1.0  # rad/s cap for robot-coupled rollout
    task_robot_bounded_dls: bool = False   # enforce qdot/position bounds inside DLS
    task_robot_orientation_weight: float = 1.0  # <1 favors translation at limits
    task_robot_terminal_orientation_weight: float | None = None
    task_robot_terminal_activation_distance: float = 0.06
    task_robot_qdot_smoothness_weight: float = 0.0
    task_robot_max_joint_accel: float | None = None
    task_collision_samples: int = 10       # robot-coupled: post-rollout collision samples
    task_use_ransac: bool = False          # synthetic rollout has no tracker outliers
    # Jaw opening drawn along the approach path — must match the controller's
    # grasp.open_margin / grasp.max_open, or the picture disagrees with the robot.
    approach_open_margin: float = 0.03
    approach_max_open: Optional[float] = None   # None = no cap
    task_viz: bool = True
    # Last-resort fallback when NOTHING is feasible: instead of aborting, execute
    # the rejected grasp that carried the object furthest before IK broke (ties
    # → least penetration, then AnyGrasp score). The carry path is known to be
    # unreachable past that waypoint, so the arm will stall there — useful to see
    # how far the task actually gets, not to complete it. Only task_reach /
    # collision rejects qualify (pregrasp_ik / grasp_ik have no IK solution to
    # execute). Also settable per-run with --run-best-rejected.
    run_best_rejected: bool = False
    # The object is held rigidly, so orientation matters as much as position
    # along the task path. The default ik() only enforces rot_tol≈17°, so a
    # grasp can "reach" a waypoint while the object silently rotates up to 17°
    # in the gripper. The task sweep tightens rot_tol so reach_fraction reflects
    # true rigid-hold feasibility (grasp-reach IK is left at its defaults).
    #
    # rot_tol is what enforces orientation (the acceptance threshold). Keep
    # pos_weight HIGH (=ik default 10): it only steers the DLS descent, not the
    # threshold, and lowering it starves the chained warm-start of convergence,
    # producing false-negative rejections of waypoints that are actually
    # orientation-feasible. Verified: pw=10 → full reach at ≤2.3°; pw=1 → spurious
    # early break regardless of max_iter.
    task_rot_tol_deg: float = 3.0         # sweep IK orientation tolerance (deg)
    task_pos_weight: float = 10.0         # keep high for warm-start convergence
    task_nullspace_weight: float = 0.0    # weak secondary posture bias for IK
    task_joint_limit_padding_deg: float = 0.0  # shrink IK bounds before real limits
    task_freeze_limit_joints: bool = False     # hold joints stuck at padded bounds
    task_limit_avoid_weight: float = 0.0        # soft inward velocity near limits
    task_limit_avoid_margin_deg: float = 10.0   # ramp distance for limit avoidance

    # ── Post-grasp environment-collision metric ──────────────────────────────
    # Rides on top of the task sweep (needs task_feasibility=True). Scores each
    # candidate's whole post-grasp path against the scene point cloud (minus the
    # grasped object) with a sphere-swept arm model: a CHOMP-style arc-length-
    # weighted penetration integral (task_collision_cost) plus the worst single
    # penetration (task_max_penetration). Graded, not binary — robust to noisy
    # clouds via a k-nearest-neighbor (radius-search) clearance test.
    # The arm/gripper dimensions below default to None = take the per-robot
    # preset (_ROBOT_COLLISION_GEOM in run_grasp.py, keyed by robot_type). The
    # Panda and the Piper differ enough — EE frame, link thickness, jaw travel —
    # that one shared number is wrong for whichever arm it was not tuned on. Set
    # a value here only to override the preset for this config.
    collision_check: bool = True
    collision_link_radius: Optional[float] = None  # arm capsule radius, m
    collision_safety_margin: float = 0.02  # clearance band where cost starts, m
    collision_n_per_link: int = 4          # sphere samples per link segment
    collision_k_neighbors: int = 3         # k-th NN clearance (outlier rejection)
    collision_skip_base_links: int = 2     # drop base segments (static vs mount)
    collision_max_points: int = 40000      # cap on scene tree size
    # Gripper geometry (the wide flat hand + fingers that actually touch): added
    # as their own thinner spheres in the EE frame, out to the fingertips at
    # tcp_offset, with the finger spread taken from each grasp's width.
    collision_hand_radius: Optional[float] = None      # hand-plate half-thick, m
    collision_finger_radius: Optional[float] = None    # finger sphere radius, m
    collision_hand_half_width: Optional[float] = None  # hand half-width in Y, m
    # Full sphere-geometry override, merged over the robot's preset (see
    # _ROBOT_COLLISION_GEOM / resolve_collision_geom in run_grasp.py). Accepts
    # any preset field — link_radius, hand_half_width, hand_radius, hand_z,
    # jaw_y, jaw_z, jaw_r, jaw_tracks_width — and an unknown key raises. Tune it
    # live and dump a ready-to-paste block with
    #   visualize_collision_spheres.py --robot piper --dump-geom piper_geom.yaml
    # May also be given as a PATH to a YAML file in the config, which is loaded
    # into this dict at config-load time (see _load_collision_geom). That is how
    # a tuned sphere list from tune_collision_spheres.py is consumed: point at
    # the file the tuner saves and re-tuning takes effect without re-pasting 30
    # entries into every task config.
    collision_geom: Optional[dict] = None
    # The rule most configs actually want, in the terms they want it: reject a
    # grasp when any collision sphere's SURFACE comes within this of an obstacle
    # point.  Setting it fixes safety_margin to the same value and pins the gate
    # at 0, so there is one number instead of two whose DIFFERENCE is the rule.
    # Leave it unset to drive safety_margin / max_pen_gate separately, which is
    # only worth doing to rank over a wider band than you reject on.
    collision_min_clearance: Optional[float] = None
    # Hard-reject a grasp whose worst penetration exceeds this (m).  None (the
    # key absent) = no hard reject, collision only ranks.  NOT 0.0: that used to
    # be the off-switch, which made `gate: 0.0` — the natural way to write
    # "reject any penetration at all" — silently disable the check instead.
    collision_max_pen_gate: Optional[float] = None
    # World-frame AABB [xmin, xmax, ymin, ymax, zmin, zmax] the obstacle cloud is
    # cropped to before use. The scene depth also sees the ROBOT at its home pose;
    # those points would otherwise become obstacles and the arm "collides" with
    # its own initial-pose shadow. Restrict to the workspace (table/rack region,
    # excluding the arm column) to drop them. None = no crop (whole scene).
    collision_workspace_bounds: Optional[list] = field(
        default_factory=lambda: [0.35, 0.85, -0.45, 0.45, 0.14, 0.6]
    )
    # Remove scene points already near the start-pose robot collision geometry.
    # Useful for Piper real-world captures where AABB cropping is awkward and the
    # depth cloud includes the robot itself. 0 = disabled.
    collision_remove_start_robot_radius: float = 0.0


@dataclass
class BCSDMConfig:
    """BCSDM controller parameters."""

    eta: float = 3.0
    velocity_scale: float = 0.5
    v_max: float = 0.3
    omega_max: float = 3.0
    convergence_threshold: float = 0.02
    phase_mode: str = "independent"
    tau_percentile: float = 50.0
    tau_ema_alpha: float = 0.3
    velocity_ema_alpha: float = 0.8
    tau_weight_sigma: float = 0.1
    rigid_body_damping: float = 0.01
    cvf_saturation_dist: float = 0.05
    dt: float = 0.02
    use_rigid: bool = True
    use_ransac: bool = True
    ransac_threshold: float = 0.02
    ransac_iters: int = 50


@dataclass
class GoalMatchingConfig:
    """Goal matching / goal-transfer parameters.

    mode selects how the demo goal is adapted to the current scene:
      - "rigid":  interactive rigid SE(3) registration (goalpoint/goal_matching).
      - "oareg":  non-rigid TPS warp fitted from OAReg-Corr artifacts
                  (goalpoint/oareg_warp). Requires oareg_dir to point at a dir
                  holding source/source.ply, target/target.ply and
                  correspondence/correspondence.npy (see scripts/run_oareg_corr.sh).
      - "none":   no goal adaptation (demo trajectory used as-is).
    """

    enabled: bool = False
    mode: str = "oareg"
    demo_cam_view: int = 0         # camera index for demo point selection
    cur_cam_view: int = 0          # camera index for current scene point selection
    lam: float = 0.03             # obj chamfer weight relative to seg chamfer
    robust_c: float = 0.005       # Geman-McClure robust kernel parameter
    multi_init: bool = True        # try multiple rotation initializations
    # OAReg non-rigid warp settings (mode == "oareg")
    oareg_inline: bool = True      # run OAReg live during the pipeline (snapshot
                                   # demo+live goal clouds in the tracker frame,
                                   # subprocess the pytorch3d steps). If False,
                                   # load cached artifacts from oareg_dir.
    oareg_dir: str = "third_party/OAReg-Corr/data"  # cached-artifact dir (inline=False)
    oareg_root: str = "third_party/OAReg-Corr"      # OAReg repo root (for src/ scripts)
    oareg_graspqp_python: str = ""
    oareg_ref_view: int = 0        # reference camera for interactive picking
    # After fitting the (non-rigid TPS) goal warp, extract a single rigid SE(3)
    # from the warped TERMINAL keypoints (Kabsch) and apply THAT rigidly to the
    # whole reference trajectory, instead of warping every trajectory point with
    # the TPS. Avoids TPS extrapolation/fold-over on the carry path far from the
    # goal cloud; right when the goal change is essentially rigid (e.g. a tilted
    # slot). The terminal still lands on the warped goal.
    rigidify_warp: bool = False
    # Rigidly pre-align source->target (closed-form SE(3) from the clicked anchor
    # pairs) BEFORE the SIREN/TPS non-rigid fit. With few anchors (e.g. 2) the
    # rotation is ill-posed and can hurt; the dense find_correspondence pairs let
    # the non-rigid fit absorb the gross motion on its own. Set False to skip the
    # rigid pre-step and let the non-rigid warp handle everything.
    # Per-side picking views.  None = use oareg_ref_view for both; set them
    # when the demo rig and the cell are not the same shape (three sim cameras
    # vs two ZEDs), or when a demo's action was mirrored and the informative
    # side flipped.
    oareg_ref_view_demo: Optional[int] = None
    oareg_ref_view_cur: Optional[int] = None
    oareg_pre_align: bool = True
    # "yaw_icp" (default): fit yaw + translation to the WHOLE part clouds, with
    # the clicked anchors seeding only the translation.  "anchor_se3": the older
    # Procrustes on the anchors alone, which with the usual two clicks cannot
    # determine rotation at all and therefore does not rotate.
    oareg_pre_align_mode: str = "yaw_icp"
    oareg_cross_view: bool = True  # propagate the ref-view mask to the other views
                                   # and fuse (multi-view cloud). False = use ONLY
                                   # the ref view (avoids propagation drift/mismatch
                                   # at the cost of a thinner single-view cloud).
    oareg_cache_dir: Optional[str] = None  # stable inline-artifact dir; reuse across
                                   # runs (None = under per-run output_dir)
    oareg_reuse: bool = True       # reuse existing inline artifacts (skip re-click /
                                   # re-deform when source/target/correspondence exist)
    oareg_max_control: int = 400   # cap on TPS control points
    oareg_regularization: float = 1e-3  # TPS smoothing lambda


@dataclass
class PipelineConfig:
    """Top-level pipeline configuration."""

    camera_config: str = "end2end/configs/sim_config.yaml"
    checkpoint: str = "checkpoints/mvtracker/mvtracker_200000_june2025.pth"
    device: str = "cuda"

    demo: DemoConfig = field(default_factory=lambda: DemoConfig(
        data_dir="", object_phrase="", part_phrase=""
    ))
    target: TargetConfig = field(default_factory=lambda: TargetConfig(
        object_phrase="", part_phrase="", grasp_part_phrase=""
    ))
    grasp: GraspConfig = field(default_factory=GraspConfig)
    semantic_transfer: SemanticTransferConfig = field(default_factory=SemanticTransferConfig)
    bcsdm: BCSDMConfig = field(default_factory=BCSDMConfig)
    goal_matching: GoalMatchingConfig = field(default_factory=GoalMatchingConfig)

    # Transport overrides (override camera_config settings)
    transport: Optional[str] = None  # "lcm" or "zmq"
    lcm_url: Optional[str] = None
    robot_base_to_world: Optional[str] = "end2end/configs/robot_base_to_world.npy"
    output_dir: Optional[str] = None
    log_interval: int = 10
    debug: bool = False
    port: int = 8080
    robot_type: str = "panda"
    enable_predict: bool = True
    inference_interval: Optional[float] = 1.0
    depth_z_min: Optional[float] = None
    tracker_center_scene: bool = False
    tracker_scene_offset: Optional[list] = field(default_factory=lambda: [0, 0, 0.0])
    tracker_rotation_bank_deg: Optional[list] = None  # in-plane rotation-template
                                         # bank init angles (deg), e.g. [0,30,...,330];
                                         # fixes CNN rotation non-equivariance. None=off


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursive dict merge; ``override`` wins, nested sections merge per key."""
    out = dict(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_raw_pipeline_config(yaml_path: str, _seen=None) -> dict:
    """Read a config YAML, resolving an optional ``extends:`` chain.

    A task differs from its neighbours in a handful of places — which object,
    which demo, a couple of thresholds — but a self-contained file has to
    restate the other hundred lines, and then they drift: two configs that were
    meant to share a setting quietly stop sharing it.  ``extends`` points at a
    base file (path relative to this file's directory or the repo root) and the
    task file carries only its differences.  Merging is per key, so a task can
    override one field of a section without repeating the section.
    """
    path = Path(yaml_path)
    _seen = _seen or []
    resolved = str(path.resolve())
    if resolved in _seen:
        raise ValueError(f"circular extends: {' -> '.join(_seen + [resolved])}")
    with open(path, "r") as f:
        raw = yaml.safe_load(f) or {}

    parent = raw.pop("extends", None)
    if not parent:
        return raw
    candidates = [path.parent / parent, Path(parent)]
    for cand in candidates:
        if cand.exists():
            base = load_raw_pipeline_config(str(cand), _seen + [resolved])
            return _deep_merge(base, raw)
    raise FileNotFoundError(
        f"{yaml_path}: extends: {parent!r} not found (looked in "
        f"{[str(c) for c in candidates]})")


def _load_collision_geom(raw, yaml_path):
    """Resolve ``grasp.collision_geom``: a mapping, or a path to one.

    ``tune_collision_spheres.py`` writes a full ``{"grasp": {"collision_geom":
    {...}}}`` document so its output is also paste-able into a pipeline config;
    a bare mapping is accepted too.  Relative paths resolve against the config
    file first, then the working directory, so a config can sit next to its
    sphere file and still be run from the repo root.
    """
    if raw is None or isinstance(raw, dict):
        return raw
    if not isinstance(raw, str):
        raise TypeError(
            f"grasp.collision_geom must be a mapping or a path, got {type(raw)}")
    import yaml as _yaml
    cands = [Path(yaml_path).parent / raw, Path(raw)]
    src = next((c for c in cands if c.exists()), None)
    if src is None:
        raise FileNotFoundError(
            f"grasp.collision_geom: {raw!r} not found (tried {[str(c) for c in cands]})")
    doc = _yaml.safe_load(open(src)) or {}
    if "grasp" in doc and isinstance(doc["grasp"], dict):
        doc = doc["grasp"].get("collision_geom") or {}
    n = len(doc.get("spheres") or [])
    print(f"[Config] collision_geom from {src}"
          + (f" ({n} explicit spheres)" if n else ""))
    return doc


def load_pipeline_config(yaml_path: str) -> PipelineConfig:
    """Load PipelineConfig from a YAML file (see `extends` in
    :func:`load_raw_pipeline_config`).

    Args:
        yaml_path: Path to pipeline config YAML.

    Returns:
        Populated PipelineConfig instance.
    """
    raw = load_raw_pipeline_config(yaml_path)

    demo_raw = raw.get("demo", {})
    target_raw = raw.get("target", {})
    grasp_raw = raw.get("grasp", {})
    bcsdm_raw = raw.get("bcsdm", {})

    demo = DemoConfig(
        data_dir=demo_raw["data_dir"],
        object_phrase=demo_raw["object_phrase"],
        part_phrase=demo_raw.get("part_phrase", demo_raw["object_phrase"]),
        n_keypoints=demo_raw.get("n_keypoints", 10),
        enable_support_keypoints=demo_raw.get("enable_support_keypoints", True),
        support_keypoint_types=demo_raw.get("support_keypoint_types", ["object_mask"]),
        n_support_keypoints=demo_raw.get("n_support_keypoints", 40),
    )

    tgt_obj = target_raw.get("object_phrase", demo.object_phrase)
    target = TargetConfig(
        object_phrase=tgt_obj,
        part_phrase=target_raw.get("part_phrase", demo.part_phrase),
        grasp_part_phrase=target_raw.get("grasp_part_phrase", tgt_obj),
    )

    st_raw = raw.get("semantic_transfer", {})
    part_detection_mode = st_raw.get("part_detection_mode", "concat")
    if part_detection_mode not in ("per_view", "concat"):
        raise ValueError(
            f"semantic_transfer.part_detection_mode must be 'per_view' or 'concat', "
            f"got {part_detection_mode!r}"
        )
    semantic_transfer = SemanticTransferConfig(
        part_detection_mode=part_detection_mode,
        concat_labels=st_raw.get("concat_labels", False),
        matching_method=st_raw.get("matching_method", "affine"),
        table_cut_z=st_raw.get("table_cut_z", None),
        depth_edge_rel_threshold=float(
            st_raw.get("depth_edge_rel_threshold", 0.20)),
        match_fps_n=int(st_raw.get("match_fps_n", 15)),
        demo_erosion_px=int(st_raw.get("demo_erosion_px", 1)),
        target_erosion_px=int(st_raw.get("target_erosion_px", 1)),
        outlier_removal=bool(st_raw.get("outlier_removal", True)),
        cluster_filter=bool(st_raw.get("cluster_filter", True)),
        part_min_object_overlap=float(
            st_raw.get("part_min_object_overlap", 0.5)),
        oareg_fps_n=int(st_raw.get("oareg_fps_n", 30)),
        oareg_n_steps=(None if st_raw.get("oareg_n_steps") is None
                       else int(st_raw["oareg_n_steps"])),
        oareg_llr_neighbors=(None if st_raw.get("oareg_llr_neighbors") is None
                             else int(st_raw["oareg_llr_neighbors"])),
        use_oareg=st_raw.get("use_oareg", False),
        oareg_root=st_raw.get("oareg_root"),
        oareg_graspqp_python=st_raw.get("oareg_python") or st_raw.get("oareg_graspqp_python"),
        oareg_max_control=st_raw.get("oareg_max_control", 400),
        oareg_regularization=st_raw.get("oareg_regularization", 1e-3),
        oareg_reuse=st_raw.get("oareg_reuse", True),
        oareg_cache_dir=st_raw.get("oareg_cache_dir"),
        oareg_multi_init=st_raw.get("oareg_multi_init", False),
        oareg_multi_init_signs=st_raw.get("oareg_multi_init_signs", "pca_rot4"),
        oareg_source_sym_threshold=st_raw.get("oareg_source_sym_threshold", 0.12),
        oareg_max_init_angle_from_rigid_deg=st_raw.get(
            "oareg_max_init_angle_from_rigid_deg"),
    )

    _mc = grasp_raw.get("collision_min_clearance")
    grasp = GraspConfig(
        max_gripper_width=grasp_raw.get("max_gripper_width", 0.08),
        gripper_height=grasp_raw.get("gripper_height", 0.03),
        top_down_grasp=grasp_raw.get("top_down_grasp", True),
        part_distance_threshold=grasp_raw.get("part_distance_threshold", 0.03),
        server_timeout=grasp_raw.get("server_timeout", 30.0),
        tcp_offset=grasp_raw.get("tcp_offset", 0.08),
        pregrasp_offset=grasp_raw.get("pregrasp_offset", 0.05),
        depth_offset=grasp_raw.get("depth_offset", 0.0),
        ik_polish=bool(grasp_raw.get("ik_polish", True)),
        cloud_mode=str(grasp_raw.get("cloud_mode", "object")),
        scene_bounds=grasp_raw.get("scene_bounds"),
        antipodal_weight=grasp_raw.get("antipodal_weight", 0.7),
        selection_cost=grasp_raw.get("selection_cost", "task"),
        task_feasibility=grasp_raw.get("task_feasibility", True),
        task_feasibility_mode=grasp_raw.get(
            "task_feasibility_mode", "object_rollout"),
        task_min_reach_fraction=grasp_raw.get("task_min_reach_fraction", 1.0),
        task_rollout_dt=grasp_raw.get("task_rollout_dt", 0.05),
        task_rollout_max_steps=grasp_raw.get("task_rollout_max_steps", 2000),
        task_stride=grasp_raw.get("task_stride", 5),
        task_robot_damping=grasp_raw.get("task_robot_damping", 0.05),
        task_robot_max_joint_vel=grasp_raw.get("task_robot_max_joint_vel", 1.0),
        task_robot_bounded_dls=grasp_raw.get("task_robot_bounded_dls", False),
        task_robot_orientation_weight=grasp_raw.get(
            "task_robot_orientation_weight", 1.0),
        task_robot_terminal_orientation_weight=grasp_raw.get(
            "task_robot_terminal_orientation_weight"),
        task_robot_terminal_activation_distance=grasp_raw.get(
            "task_robot_terminal_activation_distance", 0.06),
        task_robot_qdot_smoothness_weight=grasp_raw.get(
            "task_robot_qdot_smoothness_weight", 0.0),
        task_robot_max_joint_accel=grasp_raw.get(
            "task_robot_max_joint_accel"),
        task_collision_samples=grasp_raw.get("task_collision_samples", 10),
        task_use_ransac=grasp_raw.get("task_use_ransac", False),
        approach_open_margin=grasp_raw.get("approach_open_margin", 0.03),
        approach_max_open=grasp_raw.get("approach_max_open"),
        task_viz=grasp_raw.get("task_viz", True),
        run_best_rejected=grasp_raw.get("run_best_rejected", False),
        task_rot_tol_deg=grasp_raw.get("task_rot_tol_deg", 3.0),
        task_pos_weight=grasp_raw.get("task_pos_weight", 10.0),
        task_nullspace_weight=grasp_raw.get("task_nullspace_weight", 0.0),
        task_joint_limit_padding_deg=grasp_raw.get(
            "task_joint_limit_padding_deg", 0.0),
        task_freeze_limit_joints=grasp_raw.get("task_freeze_limit_joints", False),
        task_limit_avoid_weight=grasp_raw.get("task_limit_avoid_weight", 0.0),
        task_limit_avoid_margin_deg=grasp_raw.get(
            "task_limit_avoid_margin_deg", 10.0),
        collision_check=grasp_raw.get("collision_check", True),
        collision_link_radius=grasp_raw.get("collision_link_radius"),
        collision_safety_margin=(_mc if _mc is not None
                                 else grasp_raw.get("collision_safety_margin", 0.02)),
        collision_n_per_link=grasp_raw.get("collision_n_per_link", 4),
        collision_k_neighbors=grasp_raw.get("collision_k_neighbors", 3),
        collision_skip_base_links=grasp_raw.get("collision_skip_base_links", 2),
        collision_max_points=grasp_raw.get("collision_max_points", 40000),
        collision_min_clearance=_mc,
        collision_max_pen_gate=(0.0 if _mc is not None
                                else grasp_raw.get("collision_max_pen_gate")),
        collision_hand_radius=grasp_raw.get("collision_hand_radius"),
        collision_finger_radius=grasp_raw.get("collision_finger_radius"),
        collision_hand_half_width=grasp_raw.get("collision_hand_half_width"),
        collision_geom=_load_collision_geom(
            grasp_raw.get("collision_geom"), yaml_path),
        collision_workspace_bounds=grasp_raw.get(
            "collision_workspace_bounds", [0.35, 0.85, -0.45, 0.45, 0.14, 0.6]),
        collision_remove_start_robot_radius=grasp_raw.get(
            "collision_remove_start_robot_radius", 0.0),
    )

    bcsdm = BCSDMConfig(
        eta=bcsdm_raw.get("eta", 3.0),
        velocity_scale=bcsdm_raw.get("velocity_scale", 0.5),
        v_max=bcsdm_raw.get("v_max", 0.3),
        omega_max=bcsdm_raw.get("omega_max", 3.0),
        convergence_threshold=bcsdm_raw.get("convergence_threshold", 0.02),
        phase_mode=bcsdm_raw.get("phase_mode", "independent"),
        tau_percentile=bcsdm_raw.get("tau_percentile", 50.0),
        tau_ema_alpha=bcsdm_raw.get("tau_ema_alpha", 0.3),
        velocity_ema_alpha=bcsdm_raw.get("velocity_ema_alpha", 0.8),
        tau_weight_sigma=bcsdm_raw.get("tau_weight_sigma", 0.1),
        rigid_body_damping=bcsdm_raw.get("rigid_body_damping", 0.01),
        cvf_saturation_dist=bcsdm_raw.get("cvf_saturation_dist", 0.05),
        dt=bcsdm_raw.get("dt", 0.02),
        use_rigid=bcsdm_raw.get("use_rigid", True),
        use_ransac=bcsdm_raw.get("use_ransac", True),
        ransac_threshold=bcsdm_raw.get("ransac_threshold", 0.02),
        ransac_iters=bcsdm_raw.get("ransac_iters", 50),
    )

    gm_raw = raw.get("goal_matching", {})
    oareg_cache_dir = gm_raw.get("oareg_cache_dir")
    goal_matching = GoalMatchingConfig(
        enabled=gm_raw.get("enabled", False),
        mode=gm_raw.get("mode", "oareg"),
        demo_cam_view=gm_raw.get("demo_cam_view", gm_raw.get("cam_view", 0)),
        cur_cam_view=gm_raw.get("cur_cam_view", gm_raw.get("cam_view", 0)),
        lam=gm_raw.get("lam", 0.03),
        robust_c=gm_raw.get("robust_c", 0.005),
        multi_init=gm_raw.get("multi_init", True),
        oareg_inline=gm_raw.get("oareg_inline", True),
        oareg_dir=gm_raw.get("oareg_dir") or oareg_cache_dir or "third_party/OAReg-Corr/data",
        oareg_root=gm_raw.get("oareg_root", "third_party/OAReg-Corr"),
        oareg_graspqp_python=(
            gm_raw.get("oareg_python")
            or gm_raw.get("oareg_graspqp_python")
            or os.environ.get("POIL_OAREG_PYTHON")
            or sys.executable
        ),
        oareg_ref_view=gm_raw.get("oareg_ref_view", 0),
        rigidify_warp=gm_raw.get("rigidify_warp", False),
        oareg_ref_view_demo=gm_raw.get("oareg_ref_view_demo", None),
        oareg_ref_view_cur=gm_raw.get("oareg_ref_view_cur", None),
        oareg_pre_align=gm_raw.get("oareg_pre_align", True),
        oareg_pre_align_mode=gm_raw.get("oareg_pre_align_mode", "yaw_icp"),
        oareg_cross_view=gm_raw.get("oareg_cross_view", True),
        oareg_cache_dir=oareg_cache_dir,
        oareg_reuse=gm_raw.get("oareg_reuse", True),
        oareg_max_control=gm_raw.get("oareg_max_control", 400),
        oareg_regularization=gm_raw.get("oareg_regularization", 1e-3),
    )

    return PipelineConfig(
        camera_config=raw.get("camera_config", "end2end/configs/sim_config.yaml"),
        checkpoint=raw.get("checkpoint", "checkpoints/mvtracker/mvtracker_200000_june2025.pth"),
        device=raw.get("device", "cuda"),
        demo=demo,
        target=target,
        grasp=grasp,
        semantic_transfer=semantic_transfer,
        bcsdm=bcsdm,
        goal_matching=goal_matching,
        transport=raw.get("transport"),
        lcm_url=raw.get("lcm_url"),
        robot_base_to_world=raw.get("robot_base_to_world", "end2end/configs/robot_base_to_world.npy"),
        output_dir=raw.get("output_dir"),
        log_interval=raw.get("log_interval", 10),
        debug=raw.get("debug", False),
        port=raw.get("port", 8080),
        robot_type=raw.get("robot_type", "panda"),
        enable_predict=raw.get("enable_predict", True),
        inference_interval=raw.get("inference_interval", 1.0),
        depth_z_min=raw.get("depth_z_min"),
        tracker_center_scene=raw.get("tracker_center_scene", False),
        tracker_scene_offset=raw.get("tracker_scene_offset", [0, 0, 0.0]),
        tracker_rotation_bank_deg=raw.get("tracker_rotation_bank_deg"),
    )

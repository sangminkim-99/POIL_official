"""
3D visualization for semantic transfer point clouds and correspondences.

Uses matplotlib for 3D scatter plots with optional PCA feature coloring.
"""

from typing import List, Optional, Tuple

import numpy as np

from .matcher_3d import AffineResult3D, BruteforceDebug, Keypoint3D
from .pointcloud import PointCloud3D


# Part colors (tab10 palette)
_PART_COLORS = [
    (0.122, 0.467, 0.706),  # blue
    (1.000, 0.498, 0.055),  # orange
    (0.173, 0.627, 0.173),  # green
    (0.839, 0.153, 0.157),  # red
    (0.580, 0.404, 0.741),  # purple
    (0.549, 0.337, 0.294),  # brown
    (0.890, 0.467, 0.761),  # pink
    (0.498, 0.498, 0.498),  # gray
]


class Visualizer3D:
    """3D matplotlib visualizations for point clouds and correspondences."""

    def plot_pointclouds(
        self,
        clouds: List[PointCloud3D],
        names: List[str],
        title: str = "Point Clouds",
        use_rgb: bool = True,
        point_size: float = 1.0,
    ):
        """
        Plot multiple point clouds in a single 3D figure.

        Parameters
        ----------
        clouds : list of PointCloud3D
        names : list of str
        title : str
        use_rgb : bool — if True and colors available, use RGB colors; else use part colors
        point_size : float

        Returns
        -------
        fig : matplotlib figure
        """
        import matplotlib.pyplot as plt

        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection="3d")

        for i, (cloud, name) in enumerate(zip(clouds, names)):
            if len(cloud.points) == 0:
                continue

            pts = cloud.points
            if use_rgb and cloud.colors is not None:
                colors = cloud.colors.astype(np.float32) / 255.0
            else:
                ci = i % len(_PART_COLORS)
                colors = np.tile(_PART_COLORS[ci], (len(pts), 1))

            ax.scatter(
                pts[:, 0], pts[:, 1], pts[:, 2],
                c=colors, s=point_size, alpha=0.6, label=name,
            )

        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.set_zlabel("Z")
        ax.set_title(title)
        ax.legend(loc="upper right", fontsize=8)
        _equalize_axes(ax)

        return fig

    def plot_keypoints(
        self,
        clouds: List[PointCloud3D],
        keypoints: List[Keypoint3D],
        title: str = "Keypoints",
        point_size: float = 0.5,
        kp_size: float = 30.0,
    ):
        """
        Plot point clouds with keypoints highlighted.

        Returns
        -------
        fig : matplotlib figure
        """
        import matplotlib.pyplot as plt

        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection="3d")

        # Background point cloud (gray)
        for cloud in clouds:
            if len(cloud.points) == 0:
                continue
            ax.scatter(
                cloud.points[:, 0], cloud.points[:, 1], cloud.points[:, 2],
                c="lightgray", s=point_size, alpha=0.3,
            )

        # Keypoints colored by region
        region_names = sorted(set(kp.region_name for kp in keypoints))
        for ri, rname in enumerate(region_names):
            rk = [kp for kp in keypoints if kp.region_name == rname]
            if not rk:
                continue
            pos = np.array([kp.position for kp in rk])
            ci = ri % len(_PART_COLORS)
            ax.scatter(
                pos[:, 0], pos[:, 1], pos[:, 2],
                c=[_PART_COLORS[ci]], s=kp_size, alpha=0.9,
                label=rname, edgecolors="black", linewidths=0.5,
            )

        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.set_zlabel("Z")
        ax.set_title(title)
        ax.legend(loc="upper right", fontsize=8)
        _equalize_axes(ax)

        return fig

    def plot_correspondences(
        self,
        demo_clouds: List[PointCloud3D],
        target_clouds: List[PointCloud3D],
        affine_result: AffineResult3D,
        title: str = "Correspondences",
        point_size: float = 0.5,
        line_alpha: float = 0.4,
    ):
        """
        Plot demo and target clouds side-by-side with correspondence lines.

        Demo clouds are shifted along X for visibility.

        Returns
        -------
        fig : matplotlib figure
        """
        import matplotlib.pyplot as plt

        fig = plt.figure(figsize=(14, 8))
        ax = fig.add_subplot(111, projection="3d")

        # Compute shift for demo (place demo to the left of target).
        # If either side has zero points (all detections failed), plot whatever
        # we do have without correspondence lines instead of crashing.
        target_pts = [c.points for c in target_clouds if len(c.points) > 0]
        demo_pts = [c.points for c in demo_clouds if len(c.points) > 0]
        if not target_pts or not demo_pts:
            ax.set_title(f"{title} (no correspondences — empty point cloud)")
            ax.set_xlabel("X"); ax.set_ylabel("Y"); ax.set_zlabel("Z")
            return fig
        all_target = np.concatenate(target_pts)
        all_demo = np.concatenate(demo_pts)
        shift_x = (all_target[:, 0].max() - all_demo[:, 0].min()) + \
                  0.3 * (all_target[:, 0].max() - all_target[:, 0].min() + 1e-6)
        shift = np.array([-shift_x, 0, 0])

        # Demo clouds (blue-ish)
        for cloud in demo_clouds:
            if len(cloud.points) == 0:
                continue
            pts = cloud.points + shift
            ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2],
                       c="steelblue", s=point_size, alpha=0.3)

        # Target clouds (orange-ish)
        for cloud in target_clouds:
            if len(cloud.points) == 0:
                continue
            ax.scatter(cloud.points[:, 0], cloud.points[:, 1], cloud.points[:, 2],
                       c="coral", s=point_size, alpha=0.3)

        # Correspondence lines
        for match in affine_result.matches:
            demo_pt = match.demo_kp.position + shift
            target_pt = match.target_xyz
            sim = match.similarity

            color = plt.cm.RdYlGn(max(0, min(1, (sim + 1) / 2)))
            ax.plot(
                [demo_pt[0], target_pt[0]],
                [demo_pt[1], target_pt[1]],
                [demo_pt[2], target_pt[2]],
                color=color, alpha=line_alpha, linewidth=0.8,
            )

        # Demo keypoints
        for match in affine_result.matches:
            p = match.demo_kp.position + shift
            ax.scatter(p[0], p[1], p[2], c="blue", s=20, zorder=5)
        # Target positions
        for match in affine_result.matches:
            p = match.target_xyz
            ax.scatter(p[0], p[1], p[2], c="red", s=20, zorder=5)

        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.set_zlabel("Z")
        ax.set_title(title)
        _equalize_axes(ax)

        return fig

    def plot_affine_overlay(
        self,
        demo_clouds: List[PointCloud3D],
        target_clouds: List[PointCloud3D],
        affine_result: AffineResult3D,
        title: str = "Affine Overlay",
        point_size: float = 1.0,
        demo_part_clouds: Optional[List[PointCloud3D]] = None,
        target_part_clouds: Optional[List[PointCloud3D]] = None,
    ):
        """
        Plot target cloud with affine-transformed demo cloud overlaid.

        If `demo_part_clouds` / `target_part_clouds` are provided, the main
        clouds are drawn faded (gray) as background and the part clouds are
        drawn on top with a distinct color per region (shared by demo/target).
        Demo parts are rendered as open circles, target parts as filled.

        Returns
        -------
        fig : matplotlib figure
        """
        import matplotlib.pyplot as plt

        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection="3d")

        use_parts = bool(demo_part_clouds) or bool(target_part_clouds)
        bg_target_color = (0.7, 0.7, 0.7) if use_parts else "coral"
        bg_demo_color = (0.5, 0.5, 0.5) if use_parts else "steelblue"
        bg_target_alpha = 0.15 if use_parts else 0.4
        bg_demo_alpha = 0.15 if use_parts else 0.4
        target_label = "target (object)" if use_parts else "target"
        demo_label = "demo (transformed, object)" if use_parts else "demo (transformed)"

        # Base clouds (full objects) — faded when parts are overlaid
        for cloud in target_clouds:
            if len(cloud.points) == 0:
                continue
            ax.scatter(
                cloud.points[:, 0], cloud.points[:, 1], cloud.points[:, 2],
                c=[bg_target_color], s=point_size, alpha=bg_target_alpha,
                label=target_label,
            )

        for cloud in demo_clouds:
            if len(cloud.points) == 0:
                continue
            transformed = affine_result.map_points(cloud.points)
            ax.scatter(
                transformed[:, 0], transformed[:, 1], transformed[:, 2],
                c=[bg_demo_color], s=point_size, alpha=bg_demo_alpha,
                label=demo_label,
            )

        # Part clouds — one color per region_name, shared across demo/target
        if use_parts:
            all_parts = list(demo_part_clouds or []) + list(target_part_clouds or [])
            region_names = []
            for c in all_parts:
                name = c.region_name or "unknown"
                if name not in region_names:
                    region_names.append(name)
            region_to_color = {
                name: _PART_COLORS[i % len(_PART_COLORS)]
                for i, name in enumerate(region_names)
            }

            for cloud in (target_part_clouds or []):
                if len(cloud.points) == 0:
                    continue
                color = region_to_color[cloud.region_name or "unknown"]
                ax.scatter(
                    cloud.points[:, 0], cloud.points[:, 1], cloud.points[:, 2],
                    c=[color], s=point_size * 2.0, alpha=0.8,
                    marker="o", edgecolors="none",
                    label=f"target [{cloud.region_name or 'unknown'}]",
                )

            for cloud in (demo_part_clouds or []):
                if len(cloud.points) == 0:
                    continue
                color = region_to_color[cloud.region_name or "unknown"]
                transformed = affine_result.map_points(cloud.points)
                ax.scatter(
                    transformed[:, 0], transformed[:, 1], transformed[:, 2],
                    facecolors="none", edgecolors=[color],
                    s=point_size * 3.0, alpha=0.9, linewidths=0.6,
                    marker="o",
                    label=f"demo [{cloud.region_name or 'unknown'}]",
                )

        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.set_zlabel("Z")
        ax.set_title(title)
        # Deduplicate legend entries
        handles, labels = ax.get_legend_handles_labels()
        by_label = dict(zip(labels, handles))
        ax.legend(by_label.values(), by_label.keys(), loc="upper right", fontsize=8)
        _equalize_axes(ax)

        return fig


    def plot_init_candidates(
        self,
        debug: BruteforceDebug,
        n_pairs: int = 3,
        point_size: float = 0.3,
    ):
        """
        Visualize brute-force initialization candidates for debugging.

        For `n_pairs` selected (demo_anchor, target_anchor) pairs, plot all
        rotation candidates showing the transformed demo cloud overlaid on the
        target cloud.  Each subplot is one anchor pair.  Transformed clouds are
        colored by cost (green = low, red = high).

        Parameters
        ----------
        debug : BruteforceDebug from the matcher
        n_pairs : int — number of anchor pairs to visualize
        point_size : float

        Returns
        -------
        fig : matplotlib figure
        """
        import matplotlib.pyplot as plt
        from matplotlib.cm import ScalarMappable
        from matplotlib.colors import Normalize

        costs = debug.costs          # (n_rots, Na, Nb)
        n_rots, Na, Nb = costs.shape
        demo_anchors = debug.demo_anchors    # (Na, 3)
        target_anchors = debug.target_anchors  # (Nb, 3)
        rotations = debug.rotations          # (n_rots, 3, 3)
        scale = debug.scale
        demo_pts = debug.demo_keypoint_pos   # (N, 3)
        target_pts = debug.target_cloud_pos  # (M, 3)

        # Pick the n_pairs anchor pairs with the lowest min-cost across rotations
        # min_costs_per_pair shape: (Na, Nb)
        min_costs_per_pair = costs.min(axis=0)
        flat_idx = np.argsort(min_costs_per_pair.ravel())[:n_pairs]
        pair_indices = np.unravel_index(flat_idx, (Na, Nb))

        fig, axes = plt.subplots(
            1, n_pairs, figsize=(7 * n_pairs, 7),
            subplot_kw={"projection": "3d"},
        )
        if n_pairs == 1:
            axes = [axes]

        # Global cost range for color normalization
        global_min_cost = costs.min()
        global_max_cost = costs.max()
        norm = Normalize(vmin=global_min_cost, vmax=global_max_cost)
        cmap = plt.cm.RdYlGn_r  # low cost = green, high = red

        for pi in range(n_pairs):
            ax = axes[pi]
            ai = pair_indices[0][pi]
            bi = pair_indices[1][pi]
            da = demo_anchors[ai]
            ta = target_anchors[bi]
            pair_costs = costs[:, ai, bi]  # (n_rots,)

            # Target cloud (gray background)
            ax.scatter(
                target_pts[:, 0], target_pts[:, 1], target_pts[:, 2],
                c="lightgray", s=point_size, alpha=0.2,
            )

            # Target anchor (large red diamond)
            ax.scatter(
                [ta[0]], [ta[1]], [ta[2]],
                c="red", s=80, marker="D", edgecolors="black",
                linewidths=1, zorder=10, label="target anchor",
            )

            # Sort rotations by cost (draw worst first so best is on top)
            sort_idx = np.argsort(-pair_costs)

            for ri in sort_idx:
                R = rotations[ri]
                cost = pair_costs[ri]
                # T(x) = scale * R @ (x - da) + ta
                transformed = scale * (demo_pts - da) @ R.T + ta
                color = cmap(norm(cost))
                ax.scatter(
                    transformed[:, 0], transformed[:, 1], transformed[:, 2],
                    c=[color], s=point_size * 2, alpha=0.35,
                )

            # Demo anchor (large blue diamond)
            ax.scatter(
                [da[0]], [da[1]], [da[2]],
                c="blue", s=80, marker="D", edgecolors="black",
                linewidths=1, zorder=10, label="demo anchor",
            )

            best_rot = int(np.argmin(pair_costs))
            ax.set_title(
                f"Pair {pi}: a={ai}, b={bi}\n"
                f"min cost={pair_costs[best_rot]:.3f}, "
                f"rot={best_rot}/{n_rots}",
                fontsize=9,
            )
            ax.set_xlabel("X", fontsize=7)
            ax.set_ylabel("Y", fontsize=7)
            ax.set_zlabel("Z", fontsize=7)
            _equalize_axes(ax)

        # Colorbar
        sm = ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])
        fig.colorbar(sm, ax=axes, shrink=0.6, label="Init Cost")

        fig.suptitle(
            f"Brute-force Init Candidates — {n_rots} rotations, "
            f"scale={scale:.2f}, {Na}x{Nb} anchors",
            fontsize=11,
        )
        fig.tight_layout(rect=[0, 0, 0.92, 0.95])
        return fig


    def plot_init_candidates_interactive(
        self,
        debug: BruteforceDebug,
        output_path: str,
        n_pairs: int = 3,
        max_points_per_rot: int = 0,
    ) -> str:
        """
        Interactive plotly viewer for brute-force initialization candidates.

        Generates an HTML file with:
        - Dropdown to select anchor pair
        - All rotation candidates shown as colored point clouds
        - Color = cost (green=good, red=bad)
        - Hover info showing rotation index and cost
        - Target cloud as background

        Parameters
        ----------
        debug : BruteforceDebug
        output_path : str — path to save the HTML file
        n_pairs : int — number of anchor pairs to include
        max_points_per_rot : int — subsample demo points per rotation for speed
            (0 = use all keypoints, recommended for large clouds)

        Returns
        -------
        output_path : str
        """
        import plotly.graph_objects as go

        costs = debug.costs          # (n_rots, Na, Nb)
        n_rots, Na, Nb = costs.shape
        demo_anchors = debug.demo_anchors
        target_anchors = debug.target_anchors
        rotations = debug.rotations
        scale = debug.scale
        demo_pts = debug.demo_keypoint_pos
        target_pts = debug.target_cloud_pos

        # Pick best anchor pairs
        min_costs_per_pair = costs.min(axis=0)
        flat_idx = np.argsort(min_costs_per_pair.ravel())[:n_pairs]
        pair_indices = np.unravel_index(flat_idx, (Na, Nb))

        # Subsample demo points for rendering speed
        pts = demo_pts
        if max_points_per_rot > 0 and len(pts) > max_points_per_rot:
            idx = np.linspace(0, len(pts) - 1, max_points_per_rot, dtype=int)
            pts = pts[idx]

        # Cost range for color normalization
        c_min = float(costs.min())
        c_max = float(costs.max())

        # Build per-pair figures with dropdown
        fig = go.Figure()
        buttons = []

        for pi in range(n_pairs):
            ai = pair_indices[0][pi]
            bi = pair_indices[1][pi]
            da = demo_anchors[ai]
            ta = target_anchors[bi]
            pair_costs = costs[:, ai, bi]
            best_ri = int(np.argmin(pair_costs))

            # Track how many traces we add for this pair
            pair_traces_start = len(fig.data)

            # Target cloud (background)
            fig.add_trace(go.Scatter3d(
                x=target_pts[:, 0], y=target_pts[:, 1], z=target_pts[:, 2],
                mode="markers",
                marker=dict(size=1.5, color="lightgray", opacity=0.3),
                name="target cloud",
                hoverinfo="skip",
                visible=(pi == 0),
            ))

            # Target anchor
            fig.add_trace(go.Scatter3d(
                x=[ta[0]], y=[ta[1]], z=[ta[2]],
                mode="markers",
                marker=dict(size=8, color="red", symbol="diamond",
                            line=dict(width=1, color="black")),
                name=f"target anchor (b={bi})",
                visible=(pi == 0),
            ))

            # Demo anchor (original position)
            fig.add_trace(go.Scatter3d(
                x=[da[0]], y=[da[1]], z=[da[2]],
                mode="markers",
                marker=dict(size=8, color="blue", symbol="diamond",
                            line=dict(width=1, color="black")),
                name=f"demo anchor (a={ai})",
                visible=(pi == 0),
            ))

            # Sort rotations by cost (best last so they render on top)
            sort_idx = np.argsort(-pair_costs)

            for ri in sort_idx:
                R = rotations[ri]
                cost = float(pair_costs[ri])
                transformed = scale * (pts - da) @ R.T + ta

                # Normalize cost to [0,1] for color
                t = (cost - c_min) / (c_max - c_min + 1e-8)
                # RdYlGn_r: 0=green, 1=red
                r_c = int(min(255, 50 + 205 * t))
                g_c = int(min(255, 200 * (1 - t)))
                color = f"rgb({r_c},{g_c},50)"

                is_best = (ri == best_ri)
                fig.add_trace(go.Scatter3d(
                    x=transformed[:, 0],
                    y=transformed[:, 1],
                    z=transformed[:, 2],
                    mode="markers",
                    marker=dict(
                        size=2.5 if is_best else 1.5,
                        color=color,
                        opacity=0.8 if is_best else 0.4,
                    ),
                    name=f"rot {ri} (cost={cost:.3f})"
                          + (" BEST" if is_best else ""),
                    hovertemplate=(
                        f"rot={ri}, cost={cost:.3f}<br>"
                        "x=%{x:.4f}, y=%{y:.4f}, z=%{z:.4f}<extra></extra>"
                    ),
                    visible=(pi == 0),
                ))

            pair_traces_end = len(fig.data)

            # Build visibility array for this pair's button
            vis = [False] * len(fig.data)
            for ti in range(pair_traces_start, pair_traces_end):
                vis[ti] = True

            buttons.append(dict(
                label=f"Pair {pi}: a={ai},b={bi} "
                      f"(best cost={pair_costs[best_ri]:.3f})",
                method="update",
                args=[{"visible": vis}],
            ))

        fig.update_layout(
            title=dict(
                text=(f"Brute-force Init Candidates — "
                      f"{n_rots} rotations, scale={scale:.2f}, "
                      f"{Na}x{Nb} anchors"),
                font=dict(size=14),
            ),
            updatemenus=[dict(
                type="dropdown",
                direction="down",
                x=0.0, xanchor="left",
                y=1.12, yanchor="top",
                buttons=buttons,
                font=dict(size=11),
            )],
            scene=dict(
                xaxis_title="X", yaxis_title="Y", zaxis_title="Z",
                aspectmode="data",
            ),
            width=1200, height=800,
            margin=dict(l=0, r=0, t=80, b=0),
            legend=dict(
                font=dict(size=8),
                itemsizing="constant",
                tracegroupgap=2,
            ),
        )

        fig.write_html(output_path)
        print(f"  [saved] interactive viewer → {output_path}")
        return output_path


def _equalize_axes(ax):
    """Make 3D axes have equal scale."""
    limits = np.array([
        ax.get_xlim3d(),
        ax.get_ylim3d(),
        ax.get_zlim3d(),
    ])
    center = limits.mean(axis=1)
    max_range = (limits[:, 1] - limits[:, 0]).max() / 2.0

    ax.set_xlim3d(center[0] - max_range, center[0] + max_range)
    ax.set_ylim3d(center[1] - max_range, center[1] + max_range)
    ax.set_zlim3d(center[2] - max_range, center[2] + max_range)

"""Render 3D pose skeletons from pose_3d CSV using matplotlib."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
import numpy as np

matplotlib.use("Agg")  # non-interactive backend for headless rendering

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from video_analysis.visualize_pose_tracks import (  # noqa: E402
    COCO17_EDGES,
    TRACK_COLORS,
    _VideoFrameWriter,
)


@dataclass
class Visualize3DConfig:
    """Configuration for 3D pose skeleton rendering."""

    pose_csv: str
    output_dir: str
    start_frame: int = 0
    max_frames: Optional[int] = None
    snapshot_interval: int = 1
    output_video: Optional[str] = None
    output_fps: float = 6.0
    keypoint_conf_thresh: float = 0.2
    show_occluded: bool = False
    elev: float = 20.0
    azim: float = -60.0
    rotate: bool = False
    figsize: Tuple[float, float] = (8.0, 6.0)
    dpi: int = 100


def _bgr_to_rgb_normalized(bgr: Tuple[int, int, int]) -> Tuple[float, float, float]:
    """Convert BGR (0-255) to RGB (0.0-1.0) for matplotlib."""
    return (bgr[2] / 255.0, bgr[1] / 255.0, bgr[0] / 255.0)


def _color_for_track_mpl(track_id: int) -> Tuple[float, float, float]:
    """Return matplotlib RGB color for a track_id."""
    bgr = TRACK_COLORS.get(track_id, (180, 180, 180))
    return _bgr_to_rgb_normalized(bgr)


def _keypoint_name_to_index(name: str) -> int:
    """Map keypoint name string to COCO-17 integer index.

    Args:
        name: Keypoint name string (e.g. 'kp_000' or 'kp_016').

    Returns:
        Integer index 0-16.

    Raises:
        ValueError: If name is not recognized.
    """
    if name.startswith("kp_"):
        return int(name[3:])
    raise ValueError(f"Unknown keypoint name: {name!r}")


def load_pose_data(
    pose_csv: str,
    start_frame: int = 0,
    max_frames: Optional[int] = None,
) -> pd.DataFrame:
    """Load and filter pose_3d CSV data.

    Args:
        pose_csv: Path to the pose CSV file.
        start_frame: First frame_idx to include.
        max_frames: Maximum number of distinct frames to include.

    Returns:
        Filtered DataFrame with pose data.

    Raises:
        FileNotFoundError: If pose_csv does not exist.
    """
    path = Path(pose_csv)
    if not path.exists():
        raise FileNotFoundError(f"Pose CSV not found: {path}")

    df = pd.read_csv(path)
    required = {"frame_idx", "track_id", "keypoint_name", "x_m", "y_m", "z_m"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    if start_frame > 0:
        df = df[df["frame_idx"] >= start_frame]

    if max_frames is not None:
        unique_frames = sorted(df["frame_idx"].unique())
        keep_frames = set(unique_frames[:max_frames])
        df = df[df["frame_idx"].isin(keep_frames)]

    return df.reset_index(drop=True)


def compute_axis_limits(
    pose_df: pd.DataFrame,
    padding_frac: float = 0.1,
    keypoint_conf_thresh: float = 0.2,
) -> Dict[str, Tuple[float, float]]:
    """Compute fixed robust axis limits across all frames.

    Filters to finite coordinates passing ``keypoint_conf_thresh`` (using
    ``visibility_score`` when present, else ``keypoint_confidence``) and computes
    ``[p1, p99]`` percentiles plus ``padding_frac`` padding so isolated outliers
    and NaNs never blow out the 3D viewport.

    Args:
        pose_df: Filtered pose DataFrame.
        padding_frac: Fractional padding to add to each axis range.
        keypoint_conf_thresh: Minimum confidence/visibility score to include.

    Returns:
        Dict with keys 'x', 'y', 'z', each mapping to (min, max) tuple.
    """
    x = pd.to_numeric(pose_df["x_m"], errors="coerce").to_numpy(dtype=float)
    y = pd.to_numeric(pose_df["y_m"], errors="coerce").to_numpy(dtype=float)
    z = pd.to_numeric(pose_df["z_m"], errors="coerce").to_numpy(dtype=float)
    finite_xyz = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)

    score_col: Optional[str] = None
    if "visibility_score" in pose_df.columns:
        score_col = "visibility_score"
    elif "keypoint_confidence" in pose_df.columns:
        score_col = "keypoint_confidence"

    if score_col is not None:
        scores = pd.to_numeric(pose_df[score_col], errors="coerce").to_numpy(
            dtype=float
        )
        valid = (
            finite_xyz & np.isfinite(scores) & (scores >= float(keypoint_conf_thresh))
        )
    else:
        valid = finite_xyz

    mask = valid if valid.any() else finite_xyz
    limits: Dict[str, Tuple[float, float]] = {}
    for vals_all, key in ((x, "x"), (y, "y"), (z, "z")):
        if mask.any():
            vals = vals_all[mask]
            vmin = float(np.percentile(vals, 1))
            vmax = float(np.percentile(vals, 99))
            span = max(vmax - vmin, 1e-6)
            pad = span * float(padding_frac)
            limits[key] = (vmin - pad, vmax + pad)
        else:
            limits[key] = (-1.0, 1.0)
    return limits


def _alpha_for_score(score: float, v_min: float) -> float:
    """Map visibility/confidence score to a smooth matplotlib alpha in ``[0.30, 1.0]``."""
    v_full = min(1.0, max(float(v_min) + 0.4, 0.7))
    denom = max(v_full - float(v_min), 1e-6)
    t = float(np.clip((float(score) - float(v_min)) / denom, 0.0, 1.0))
    return 0.30 + 0.70 * t


def _render_frame_3d(
    frame_df: pd.DataFrame,
    frame_idx: int,
    axis_limits: Dict[str, Tuple[float, float]],
    config: Visualize3DConfig,
    azim_override: Optional[float] = None,
) -> plt.Figure:
    """Render a single frame's 3D skeleton plot.

    Args:
        frame_df: Pose rows for a single frame_idx.
        frame_idx: The frame index (for title display).
        axis_limits: Fixed axis limits from compute_axis_limits.
        config: Visualization configuration.
        azim_override: Override azimuth (for rotation mode).

    Returns:
        Matplotlib Figure object.
    """
    fig = plt.figure(figsize=config.figsize)
    ax = fig.add_subplot(111, projection="3d")

    # Lighten grid lines and pane backgrounds.
    ax.xaxis.pane.set_alpha(0.05)
    ax.yaxis.pane.set_alpha(0.05)
    ax.zaxis.pane.set_alpha(0.05)
    ax.xaxis._axinfo["grid"]["color"] = (0.8, 0.8, 0.8, 0.15)
    ax.yaxis._axinfo["grid"]["color"] = (0.8, 0.8, 0.8, 0.15)
    ax.zaxis._axinfo["grid"]["color"] = (0.8, 0.8, 0.8, 0.15)

    # Flipped Y limits: negate and swap so min < max.
    # Axis mapping: mpl_X = x_m, mpl_Y = z_m (depth), mpl_Z = -y_m (up).
    y_up_lo = -axis_limits["y"][1]
    y_up_hi = -axis_limits["y"][0]

    y_floor = y_up_lo  # bottom of scene (max pixel y, negated)
    xx = np.array([axis_limits["x"][0], axis_limits["x"][1]])
    zz_depth = np.array([axis_limits["z"][0], axis_limits["z"][1]])
    xx_grid, zz_grid = np.meshgrid(xx, zz_depth)
    yy_grid = np.full_like(xx_grid, y_floor)
    ax.plot_surface(xx_grid, zz_grid, yy_grid, alpha=0.08, color="gray")

    has_vis = "visibility_score" in frame_df.columns
    has_interp = "interpolated" in frame_df.columns
    has_vis_state = "vis_state" in frame_df.columns

    for track_id, group in frame_df.groupby("track_id"):
        color = _color_for_track_mpl(int(track_id))

        # Build keypoint index -> (x, z_depth, y_up, score, is_vis, is_interp) mapping.
        # mpl_X = x_m, mpl_Y = z_m (depth), mpl_Z = -y_m (up).
        kp_map: Dict[int, Tuple[float, float, float, float, bool, bool]] = {}
        for _, row in group.iterrows():
            try:
                kp_idx = _keypoint_name_to_index(str(row["keypoint_name"]))
            except ValueError:
                continue

            x_val = float(row["x_m"])
            y_val = float(row["y_m"])
            z_val = float(row["z_m"])
            if not (
                math.isfinite(x_val) and math.isfinite(y_val) and math.isfinite(z_val)
            ):
                continue

            raw_score = (
                row["visibility_score"]
                if has_vis
                else row.get("keypoint_confidence", 1.0)
            )
            score = float(raw_score)
            if not math.isfinite(score):
                continue

            interpolated = (
                bool(row["interpolated"])
                if has_interp and pd.notna(row["interpolated"])
                else False
            )
            vis_state = (
                str(row["vis_state"])
                if has_vis_state and pd.notna(row["vis_state"])
                else None
            )
            if vis_state in {"occluded", "out_of_frame"}:
                is_vis = False
            elif vis_state == "inferred":
                is_vis = True
                interpolated = True
            else:
                is_vis = (score >= config.keypoint_conf_thresh) or interpolated

            if not is_vis and not config.show_occluded:
                continue

            kp_map[kp_idx] = (x_val, z_val, -y_val, score, is_vis, interpolated)

        # Draw skeleton edges with per-segment alpha ramp and dashed/dotted styling.
        for i, j in COCO17_EDGES:
            if i not in kp_map or j not in kp_map:
                continue
            p1, p2 = kp_map[i], kp_map[j]
            if p1[4] and p2[4]:
                edge_interp = p1[5] or p2[5]
                edge_alpha = _alpha_for_score(
                    min(p1[3], p2[3]), config.keypoint_conf_thresh
                )
                ax.plot3D(
                    [p1[0], p2[0]],
                    [p1[1], p2[1]],
                    [p1[2], p2[2]],
                    color=color,
                    linewidth=1.5 if edge_interp else 2.0,
                    linestyle="--" if edge_interp else "-",
                    alpha=edge_alpha,
                )
            elif config.show_occluded:
                ax.plot3D(
                    [p1[0], p2[0]],
                    [p1[1], p2[1]],
                    [p1[2], p2[2]],
                    color=color,
                    linewidth=1.2,
                    linestyle=":",
                    alpha=0.25,
                )

        # Draw keypoint scatter (solid observed, hollow dashed bridged, faint occluded).
        obs_pts = [v for v in kp_map.values() if v[4] and not v[5]]
        interp_pts = [v for v in kp_map.values() if v[4] and v[5]]
        occ_pts = [v for v in kp_map.values() if not v[4]]

        if obs_pts:
            rgba = [
                (*color, _alpha_for_score(v[3], config.keypoint_conf_thresh))
                for v in obs_pts
            ]
            ax.scatter3D(
                [v[0] for v in obs_pts],
                [v[1] for v in obs_pts],
                [v[2] for v in obs_pts],
                color=rgba,
                s=20,
            )
        if interp_pts:
            rgba = [
                (*color, _alpha_for_score(v[3], config.keypoint_conf_thresh))
                for v in interp_pts
            ]
            ax.scatter3D(
                [v[0] for v in interp_pts],
                [v[1] for v in interp_pts],
                [v[2] for v in interp_pts],
                facecolors="none",
                edgecolors=rgba,
                s=22,
                linewidths=1.2,
            )
        if occ_pts and config.show_occluded:
            ax.scatter3D(
                [v[0] for v in occ_pts],
                [v[1] for v in occ_pts],
                [v[2] for v in occ_pts],
                facecolors="none",
                edgecolors=[(*color, 0.25)] * len(occ_pts),
                s=18,
                linewidths=1.0,
            )

    ax.set_xlim(axis_limits["x"])
    ax.set_ylim(axis_limits["z"])
    ax.set_zlim(y_up_lo, y_up_hi)
    ax.set_xlabel("X (px)")
    ax.set_ylabel("Z (depth)")
    ax.set_zlabel("Y (up)")
    ax.set_title(f"Frame {frame_idx}", fontsize=12, fontweight="bold")
    azim = config.azim if azim_override is None else azim_override
    ax.view_init(elev=config.elev, azim=azim)

    fig.tight_layout()
    return fig


def render_pose_3d(config: Visualize3DConfig) -> Dict[str, Any]:
    """Render 3D pose skeletons from pose CSV.

    Produces PNG snapshots at configurable intervals. Optionally stitches
    them into an H.264 MP4 via ffmpeg (falling back to OpenCV ``mp4v``).

    Args:
        config: Visualization configuration.

    Returns:
        Summary dict with frame counts and output paths.
    """
    pose_df = load_pose_data(
        config.pose_csv,
        start_frame=config.start_frame,
        max_frames=config.max_frames,
    )

    if pose_df.empty:
        return {"rendered_frames": 0, "output_dir": config.output_dir}

    axis_limits = compute_axis_limits(
        pose_df, keypoint_conf_thresh=config.keypoint_conf_thresh
    )
    unique_frames = sorted(pose_df["frame_idx"].unique())

    # Apply snapshot interval.
    selected_frames = unique_frames[:: config.snapshot_interval]

    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rendered = 0
    total = len(selected_frames)
    saved_paths: List[str] = []

    for i, frame_idx in enumerate(selected_frames):
        frame_df = pose_df[pose_df["frame_idx"] == frame_idx]

        azim_override = None
        if config.rotate and total > 1:
            azim_override = config.azim + (i / total) * 360.0

        fig = _render_frame_3d(frame_df, frame_idx, axis_limits, config, azim_override)
        png_path = output_dir / f"pose3d_frame_{frame_idx:06d}.png"
        fig.savefig(str(png_path), dpi=config.dpi)
        plt.close(fig)
        saved_paths.append(str(png_path))
        rendered += 1

        if rendered % 50 == 0:
            print(f"[video-visualize-3d] rendered {rendered}/{total} frames")

    summary: Dict[str, Any] = {
        "output_dir": str(output_dir),
        "rendered_frames": rendered,
        "total_unique_frames": len(unique_frames),
        "snapshot_interval": config.snapshot_interval,
    }

    # Optionally stitch into video using H.264 ffmpeg with mp4v fallback.
    if config.output_video and saved_paths:
        import cv2

        first_img = cv2.imread(saved_paths[0])
        if first_img is not None:
            h, w = first_img.shape[:2]
            video_path = Path(config.output_video)
            video_path.parent.mkdir(parents=True, exist_ok=True)
            writer = _VideoFrameWriter(video_path, w, h, config.output_fps)
            try:
                for png_path in saved_paths:
                    img = cv2.imread(png_path)
                    if img is not None:
                        writer.write(img)
            finally:
                writer.close()
            summary["output_video"] = str(video_path)
            summary["codec"] = writer.codec

    print(f"[video-visualize-3d] done: {rendered} frames rendered")
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for video-visualize-3d."""
    parser = argparse.ArgumentParser(
        prog="video-visualize-3d",
        description="Render 3D pose skeletons from pose_3d CSV data.",
    )
    parser.add_argument("--pose-csv", required=True, type=str)
    parser.add_argument("--output-dir", required=True, type=str)
    parser.add_argument("--start-frame", default=0, type=int)
    parser.add_argument("--max-frames", default=None, type=int)
    parser.add_argument("--snapshot-interval", default=1, type=int)
    parser.add_argument("--output-video", default=None, type=str)
    parser.add_argument("--output-fps", default=6.0, type=float)
    parser.add_argument("--keypoint-conf-thresh", default=0.2, type=float)
    parser.add_argument(
        "--show-occluded",
        action="store_true",
        default=False,
        help="Also draw below-threshold/occluded limbs as faint dotted lines.",
    )
    parser.add_argument("--elev", default=20.0, type=float)
    parser.add_argument("--azim", default=-60.0, type=float)
    parser.add_argument("--rotate", action="store_true", default=False)
    parser.add_argument("--figsize", default="8,6", type=str)
    parser.add_argument("--dpi", default=100, type=int)
    return parser


def main() -> None:
    """CLI entry point for video-visualize-3d."""
    parser = build_arg_parser()
    args = parser.parse_args()
    figsize = tuple(float(v) for v in args.figsize.split(","))
    cfg = Visualize3DConfig(
        pose_csv=args.pose_csv,
        output_dir=args.output_dir,
        start_frame=args.start_frame,
        max_frames=args.max_frames,
        snapshot_interval=args.snapshot_interval,
        output_video=args.output_video,
        output_fps=args.output_fps,
        keypoint_conf_thresh=args.keypoint_conf_thresh,
        show_occluded=args.show_occluded,
        elev=args.elev,
        azim=args.azim,
        rotate=args.rotate,
        figsize=figsize,
        dpi=args.dpi,
    )
    summary = render_pose_3d(cfg)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

"""Render 3D pose skeletons from pose_3d CSV using matplotlib."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from video_analysis._common import (
    COCO17_EDGES,
    TRACK_COLORS,
    FrameVideoWriter,
    build_cli_parser,
    keypoint_name_to_index,
)

_keypoint_name_to_index = keypoint_name_to_index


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
    elev: float = 20.0
    azim: float = -60.0
    rotate: bool = False
    figsize: Tuple[float, float] = (8.0, 6.0)
    dpi: int = 100


def _bgr_to_rgb_normalized(bgr: Tuple[int, int, int]) -> Tuple[float, float, float]:
    return (bgr[2] / 255.0, bgr[1] / 255.0, bgr[0] / 255.0)


def load_pose_data(
    pose_csv: str, start_frame: int = 0, max_frames: Optional[int] = None
) -> pd.DataFrame:
    """Load and filter pose_3d CSV data."""
    path = Path(pose_csv)
    if not path.exists():
        raise FileNotFoundError(f"Pose CSV not found: {path}")
    df = pd.read_csv(path)
    req = {"frame_idx", "track_id", "keypoint_name", "x_m", "y_m", "z_m"}
    if missing := req - set(df.columns):
        raise ValueError(f"Missing required columns: {missing}")
    if start_frame > 0:
        df = df[df["frame_idx"] >= start_frame]
    if max_frames is not None:
        keep = set(sorted(df["frame_idx"].unique())[:max_frames])
        df = df[df["frame_idx"].isin(keep)]
    return df.reset_index(drop=True)


def compute_axis_limits(
    pose_df: pd.DataFrame, padding_frac: float = 0.1, conf_thresh: float = 0.0
) -> Dict[str, Tuple[float, float]]:
    """Compute fixed axis limits across frames, excluding low-conf outliers."""
    sub = pose_df
    if conf_thresh > 0 and "keypoint_confidence" in pose_df.columns:
        filt = pose_df[pose_df["keypoint_confidence"] >= conf_thresh]
        if not filt.empty:
            sub = filt
    limits: Dict[str, Tuple[float, float]] = {}
    for col, key in (("x_m", "x"), ("y_m", "y"), ("z_m", "z")):
        vals = sub[col].to_numpy(dtype=float)
        vals = vals[np.isfinite(vals)]
        lo, hi = (float(vals.min()), float(vals.max())) if vals.size else (0.0, 1.0)
        pad = max(hi - lo, 1e-6) * padding_frac
        limits[key] = (lo - pad, hi + pad)
    return limits


def _render_frame_3d(
    frame_df: pd.DataFrame,
    frame_idx: int,
    axis_limits: Dict[str, Tuple[float, float]],
    config: Visualize3DConfig,
    azim_override: Optional[float] = None,
) -> plt.Figure:
    fig = plt.figure(figsize=config.figsize)
    ax = fig.add_subplot(111, projection="3d")
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_alpha(0.05)
        axis._axinfo["grid"]["color"] = (0.8, 0.8, 0.8, 0.15)

    y_lo, y_hi = -axis_limits["y"][1], -axis_limits["y"][0]
    xx, zz = np.meshgrid(np.array(axis_limits["x"]), np.array(axis_limits["z"]))
    ax.plot_surface(xx, zz, np.full_like(xx, y_lo), alpha=0.08, color="gray")

    has_c = "keypoint_confidence" in frame_df.columns
    for tid, grp in frame_df.groupby("track_id"):
        color = _bgr_to_rgb_normalized(TRACK_COLORS.get(int(tid), (180, 180, 180)))
        cs = grp["keypoint_confidence"].to_numpy(float) if has_c else np.ones(len(grp))
        xs, ys, zs = (
            grp["x_m"].to_numpy(float),
            grp["y_m"].to_numpy(float),
            grp["z_m"].to_numpy(float),
        )
        kp_map: Dict[int, Tuple[float, float, float]] = {}
        for kn, x, y, z, c in zip(grp["keypoint_name"].astype(str), xs, ys, zs, cs):
            if c < config.keypoint_conf_thresh or not np.isfinite([x, y, z]).all():
                continue
            try:
                kp_map[_keypoint_name_to_index(kn)] = (float(x), float(z), -float(y))
            except ValueError:
                continue
        for i, j in COCO17_EDGES:
            if i in kp_map and j in kp_map:
                ax.plot3D(*zip(kp_map[i], kp_map[j]), color=color, linewidth=2)
        if kp_map:
            ax.scatter3D(*zip(*kp_map.values()), color=color, s=20)

    ax.set(xlim=axis_limits["x"], ylim=axis_limits["z"], zlim=(y_lo, y_hi))
    ax.set(xlabel="X (px)", ylabel="Z (depth)", zlabel="Y (up)")
    ax.set_title(f"Frame {frame_idx}", fontsize=12, fontweight="bold")
    az = config.azim if azim_override is None else azim_override
    ax.view_init(elev=config.elev, azim=az)
    fig.tight_layout()
    return fig


def render_pose_3d(config: Visualize3DConfig) -> Dict[str, Any]:
    """Render 3D pose skeletons from pose CSV to PNGs and optional MP4."""
    pose_df = load_pose_data(config.pose_csv, config.start_frame, config.max_frames)
    if pose_df.empty:
        return {"rendered_frames": 0, "output_dir": config.output_dir}
    limits = compute_axis_limits(pose_df, conf_thresh=config.keypoint_conf_thresh)
    grouped = {int(f): grp for f, grp in pose_df.groupby("frame_idx", sort=True)}
    unique = sorted(grouped)
    selected = unique[:: config.snapshot_interval]

    out_dir = Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: List[str] = []
    n_sel = len(selected)
    for i, fidx in enumerate(selected):
        az = config.azim + (i / n_sel) * 360.0 if config.rotate and n_sel > 1 else None
        fig = _render_frame_3d(grouped[fidx], fidx, limits, config, az)
        png = out_dir / f"pose3d_frame_{fidx:06d}.png"
        fig.savefig(str(png), dpi=config.dpi)
        plt.close(fig)
        saved.append(str(png))

    summary: Dict[str, Any] = {
        "output_dir": str(out_dir),
        "rendered_frames": len(saved),
        "total_unique_frames": len(unique),
        "snapshot_interval": config.snapshot_interval,
    }
    if config.output_video and saved:
        import cv2

        if (first := cv2.imread(saved[0])) is not None:
            h, w = first.shape[:2]
            writer = FrameVideoWriter(
                Path(config.output_video), config.output_fps, w, h
            )
            try:
                for p in saved:
                    if (img := cv2.imread(p)) is not None:
                        writer.write(img)
            finally:
                writer.release()
            summary["output_video"] = str(Path(config.output_video))
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for video-visualize-3d."""
    specs = [
        ("--pose-csv", str),
        ("--output-dir", str),
        ("--start-frame", 0, int),
        ("--max-frames", None, int),
        ("--snapshot-interval", 1, int),
        ("--output-video", None, str),
        ("--output-fps", 6.0, float),
        ("--keypoint-conf-thresh", 0.2, float),
        ("--elev", 20.0, float),
        ("--azim", -60.0, float),
        ("--rotate", {"action": "store_true", "default": False}),
        ("--figsize", "8,6", str),
        ("--dpi", 100, int),
    ]
    return build_cli_parser("video-visualize-3d", "Render 3D pose skeletons.", specs)


def main() -> None:
    """CLI entry point for video-visualize-3d."""
    kw = vars(build_arg_parser().parse_args())
    kw["figsize"] = tuple(float(v) for v in kw["figsize"].split(","))
    print(json.dumps(render_pose_3d(Visualize3DConfig(**kw)), indent=2))


if __name__ == "__main__":
    main()

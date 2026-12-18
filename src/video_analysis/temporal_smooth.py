"""Temporal EMA smoothing and confidence-gated keypoint infill."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from video_analysis._common import build_cli_parser, write_json

POSE_POSITION_COLUMNS = ["x_m", "y_m", "z_m"]
TRACK_POSITION_COLUMNS = ["bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2"]


@dataclass
class SmoothingConfig:
    """Configuration for temporal smoothing on one camera output directory."""

    camera_dir: str
    tau: float = 0.15
    conf_threshold: float = 0.3
    conf_gate: float = 0.3
    max_infill_gap_s: float = 1.0
    pose_input: str = "pose_3d_interpolated.csv"
    tracks_input: str = "tracks_2d_interpolated.csv"
    pose_output: str = "pose_3d_smooth.csv"
    tracks_output: str = "tracks_2d_smooth.csv"
    summary_output: str = "smoothing_summary.json"


def _apply_ema_forward(
    values: np.ndarray,
    tau: float,
    timestamps: np.ndarray | None = None,
    max_gap: float = 0.0,
) -> np.ndarray:
    out = np.empty_like(values, dtype=float)
    out[0] = values[0]
    for i in range(1, len(values)):
        dt = (
            abs(float(timestamps[i] - timestamps[i - 1]))
            if timestamps is not None
            else 1.0
        )
        if max_gap > 0 and timestamps is not None and dt > max_gap:
            out[i] = values[i]
        else:
            alpha = 1.0 - np.exp(-dt / tau) if tau > 0 else 1.0
            out[i] = alpha * values[i] + (1.0 - alpha) * out[i - 1]
    return out


def _apply_ema(
    values: np.ndarray,
    tau: float,
    timestamps: np.ndarray | None = None,
    max_gap: float = 0.0,
) -> np.ndarray:
    fwd = _apply_ema_forward(values, tau, timestamps, max_gap)
    ts_r = timestamps[::-1].copy() if timestamps is not None else None
    bwd = _apply_ema_forward(values[::-1].copy(), tau, ts_r, max_gap)[::-1]
    return (fwd + bwd) / 2.0


def _smooth_table(
    df: pd.DataFrame,
    group_cols: List[str] | str,
    pos_cols: List[str],
    tau: float,
    max_gap: float,
    conf_gate: float = 0.0,
) -> pd.DataFrame:
    if df.empty:
        return df.copy()
    has_interp = "interpolated" in df.columns
    groups: List[pd.DataFrame] = []
    for _, grp in df.groupby(group_cols, sort=False):
        grp = grp.sort_values("timestamp_s").reset_index(drop=True).copy()
        if len(grp) > 1:
            ts = grp["timestamp_s"].to_numpy(dtype=float)
            high = None
            if conf_gate > 0:
                high = grp["keypoint_confidence"].to_numpy(dtype=float) >= conf_gate
                if has_interp:
                    high &= ~grp["interpolated"].fillna(False).to_numpy(dtype=bool)
            for col in pos_cols:
                orig = grp[col].to_numpy(dtype=float, copy=True)
                sm = _apply_ema(orig.copy(), tau, ts, max_gap)
                if high is not None:
                    sm[high] = orig[high]
                grp[col] = sm
        groups.append(grp)
    return pd.concat(groups, ignore_index=True)[df.columns.tolist()]


def smooth_pose_3d(
    pose_df: pd.DataFrame,
    tau: float = 0.15,
    max_gap: float = 2.0,
    conf_gate: float = 0.0,
) -> pd.DataFrame:
    """Apply per-keypoint time-aware EMA smoothing to pose position columns."""
    return _smooth_table(
        pose_df,
        ["track_id", "keypoint_name"],
        POSE_POSITION_COLUMNS,
        tau,
        max_gap,
        conf_gate,
    )


def smooth_tracks_2d(
    tracks_df: pd.DataFrame, tau: float = 0.15, max_gap: float = 2.0
) -> pd.DataFrame:
    """Apply per-track time-aware EMA smoothing to bounding box columns."""
    return _smooth_table(tracks_df, "track_id", TRACK_POSITION_COLUMNS, tau, max_gap)


def _short_run_mask(mask: np.ndarray, max_run: int) -> np.ndarray:
    out = np.zeros_like(mask, dtype=bool)
    if max_run <= 0 or mask.size == 0:
        return out
    padded = np.concatenate([[False], mask, [False]])
    starts = np.flatnonzero(padded[1:] & ~padded[:-1])
    ends = np.flatnonzero(~padded[1:] & padded[:-1])
    for s, e in zip(starts, ends):
        if e - s <= max_run:
            out[s:e] = True
    return out


def infill_low_confidence_keypoints(
    pose_df: pd.DataFrame, conf_threshold: float = 0.3, max_infill_run: int = 3
) -> pd.DataFrame:
    """Replace short low-confidence keypoint runs with interpolated neighbors."""
    if pose_df.empty:
        return pose_df.copy()
    out_cols = list(pose_df.columns)
    if "interpolated" not in out_cols:
        out_cols.append("interpolated")
    if max_infill_run <= 0:
        out = pose_df.copy()
        if "interpolated" not in out.columns:
            out["interpolated"] = False
        return out[out_cols]

    groups: List[pd.DataFrame] = []
    for _, grp in pose_df.groupby(["track_id", "keypoint_name"], sort=False):
        grp = grp.sort_values("timestamp_s").reset_index(drop=True).copy()
        if "interpolated" not in grp.columns:
            grp["interpolated"] = False
        times = grp["timestamp_s"].to_numpy(dtype=float)
        diffs = np.diff(times)
        step = float(np.median(diffs[diffs > 0])) if (diffs > 0).any() else 0.0
        stretch = (
            np.concatenate([[0], np.cumsum(diffs > 1.5 * step)])
            if step
            else np.zeros(len(grp), dtype=int)
        )
        for sid in np.unique(stretch):
            rows = np.flatnonzero(stretch == sid)
            part = grp.iloc[rows]
            low = (part["keypoint_confidence"] < conf_threshold).to_numpy()
            infill = _short_run_mask(low, max_infill_run)
            if not (infill.any() and (~low).any()):
                continue
            idx = grp.index[rows]
            for col in POSE_POSITION_COLUMNS:
                s = pd.Series(part[col].to_numpy(dtype=float), index=times[rows])
                s[infill] = np.nan
                grp.loc[idx, col] = s.interpolate(
                    method="index", limit_direction="both"
                ).to_numpy()
            min_hi = float(part.loc[~low, "keypoint_confidence"].min())
            grp.loc[idx[infill], "keypoint_confidence"] = max(
                0.0, min(conf_threshold, min_hi) - 1e-3
            )
            grp.loc[idx[infill], "interpolated"] = True
        groups.append(grp)
    return pd.concat(groups, ignore_index=True)[out_cols]


def smooth_camera_outputs(config: SmoothingConfig) -> Dict[str, object]:
    """Run infill + smoothing on one camera output directory."""
    cdir = Path(config.camera_dir)
    if not cdir.exists():
        raise FileNotFoundError(f"camera_dir does not exist: {cdir}")
    p_path, t_path = cdir / config.pose_input, cdir / config.tracks_input
    for lbl, path in (("pose", p_path), ("tracks", t_path)):
        if not path.exists():
            raise FileNotFoundError(f"{lbl} input not found: {path}")

    pose_df, tracks_df = pd.read_csv(p_path), pd.read_csv(t_path)
    if config.max_infill_gap_s <= 0:
        max_run = 0
    else:
        ts = np.sort(pose_df["timestamp_s"].astype(float).unique())
        dt = float(np.median(np.diff(ts))) if ts.size > 1 else 0.0
        max_run = max(1, int(round(config.max_infill_gap_s / dt))) if dt > 0 else 3

    infilled = infill_low_confidence_keypoints(pose_df, config.conf_threshold, max_run)
    pose_sm = smooth_pose_3d(infilled, config.tau, conf_gate=config.conf_gate)
    tracks_sm = smooth_tracks_2d(tracks_df, config.tau)
    pose_sm.to_csv(cdir / config.pose_output, index=False)
    tracks_sm.to_csv(cdir / config.tracks_output, index=False)

    summary: Dict[str, object] = {
        "config": asdict(config),
        "tau": config.tau,
        "conf_threshold": config.conf_threshold,
        "conf_gate": config.conf_gate,
        "pose_rows": len(pose_sm),
        "tracks_rows": len(tracks_sm),
    }
    write_json(cdir / config.summary_output, summary)
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for video-smooth."""
    specs = [
        ("--camera-dir", str),
        ("--tau", 0.15, float),
        ("--conf-threshold", 0.3, float),
        ("--conf-gate", 0.3, float),
        ("--max-infill-gap-s", 1.0, float),
        ("--pose-input", "pose_3d_interpolated.csv", str),
        ("--tracks-input", "tracks_2d_interpolated.csv", str),
        ("--pose-output", "pose_3d_smooth.csv", str),
        ("--tracks-output", "tracks_2d_smooth.csv", str),
        ("--summary-output", "smoothing_summary.json", str),
    ]
    return build_cli_parser(
        "video-smooth", "Apply temporal EMA smoothing and infill.", specs
    )


def main() -> None:
    """CLI entry point for video-smooth."""
    smooth_camera_outputs(SmoothingConfig(**vars(build_arg_parser().parse_args())))


if __name__ == "__main__":
    main()

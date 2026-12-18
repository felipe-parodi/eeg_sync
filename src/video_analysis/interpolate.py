"""Interpolate low-FPS video inference outputs to a target timeline."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from video_analysis._common import (
    build_cli_parser,
    read_achieved_fps,
    read_frame_index,
    validate_required_columns,
    write_json,
)

TRACK_NUMERIC_COLUMNS = ["bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2", "track_confidence"]
POSE_NUMERIC_COLUMNS = ["x_m", "y_m", "z_m", "keypoint_confidence"]


@dataclass
class InterpolationConfig:
    """Interpolation config for one camera output directory."""

    camera_dir: str
    target_fps: float = 8.0
    max_gap_seconds: float = 1.0
    tracks_input: str = "tracks_2d.csv"
    pose_input: str = "pose_3d.csv"
    tracks_output: str = "tracks_2d_interpolated.csv"
    pose_output: str = "pose_3d_interpolated.csv"
    summary_output: str = "interpolation_summary.json"


def _build_target_timestamps(
    tracks_df: pd.DataFrame, pose_df: pd.DataFrame, target_fps: float
) -> np.ndarray:
    if target_fps <= 0:
        raise ValueError("target_fps must be > 0")
    times = [
        *(tracks_df["timestamp_s"].astype(float) if not tracks_df.empty else ()),
        *(pose_df["timestamp_s"].astype(float) if not pose_df.empty else ()),
    ]
    if not times:
        return np.asarray([], dtype=float)
    step = 1.0 / target_fps
    return np.arange(min(times), max(times) + step * 0.5, step, dtype=float)


def _infer_source_fps(df: pd.DataFrame) -> float:
    if df.empty or "timestamp_s" not in df.columns:
        return 0.0
    diffs = np.diff(np.sort(df["timestamp_s"].astype(float).unique()))
    diffs = diffs[diffs > 1e-9]
    return float(1.0 / np.median(diffs)) if diffs.size else 0.0


def _interpolate_group(
    group_df: pd.DataFrame,
    target_timestamps: np.ndarray,
    numeric_columns: List[str],
    max_gap_seconds: float = 0.0,
    window_by_time: Optional[Dict[float, str]] = None,
) -> pd.DataFrame:
    indexed = (
        group_df.sort_values("timestamp_s")
        .drop_duplicates(subset=["timestamp_s"], keep="last")
        .set_index("timestamp_s")
    )
    indexed.index = np.round(indexed.index.to_numpy(dtype=float), 6)
    indexed = indexed[~indexed.index.duplicated(keep="last")]
    obs_t = indexed.index.to_numpy(dtype=float)
    obs_v = indexed[numeric_columns].to_numpy(dtype=float)

    target = np.union1d(np.round(np.asarray(target_timestamps, dtype=float), 6), obs_t)
    diffs = np.diff(target)
    diffs = diffs[diffs > 1e-9]
    step = float(np.median(diffs)) if diffs.size else 0.0

    observed = np.isin(target, obs_t)
    values = np.full((len(target), len(numeric_columns)), np.nan)
    pos = np.searchsorted(obs_t, target)
    values[observed] = obs_v[pos[observed]]

    fill = np.zeros(len(target), dtype=bool)
    if max_gap_seconds > 0 and len(obs_t) >= 2:
        has_both = (~observed) & (pos > 0) & (pos < len(obs_t))
        prev_t = np.where(has_both, obs_t[np.clip(pos - 1, 0, None)], np.nan)
        next_t = np.where(has_both, obs_t[np.clip(pos, None, len(obs_t) - 1)], np.nan)
        fill = has_both & ((next_t - prev_t - step) <= max_gap_seconds + 1e-6)
        if window_by_time:
            for i in np.flatnonzero(fill):
                ts3 = (target[i], prev_t[i], next_t[i])
                known = {
                    window_by_time[float(t)] for t in ts3 if float(t) in window_by_time
                }
                if len(known) > 1:
                    fill[i] = False
        for c in range(len(numeric_columns)):
            values[fill, c] = np.interp(target[fill], obs_t, obs_v[:, c])

    keep = observed | fill
    expanded = indexed.reindex(target[keep])
    expanded[numeric_columns] = values[keep]
    expanded["interpolated"] = ~observed[keep]
    expanded["timestamp_s"] = target[keep]
    return expanded.reset_index(drop=True)


def _interpolate_table(
    df: pd.DataFrame,
    name: str,
    group_cols: List[str],
    num_cols: List[str],
    out_cols: List[str],
    target_ts: np.ndarray,
    target_fps: float,
    max_gap_s: float,
    win_map: Optional[Dict[float, str]],
    fidx_map: Optional[Dict[float, int]],
) -> pd.DataFrame:
    validate_required_columns(df, [c for c in out_cols if c != "interpolated"], name)
    if df.empty or target_ts.size == 0:
        empty = df.copy()
        if "interpolated" not in empty.columns:
            empty["interpolated"] = pd.Series(dtype=bool)
        return empty

    rows: List[pd.DataFrame] = []
    by = group_cols[0] if len(group_cols) == 1 else group_cols
    for key, grp in df.groupby(by, dropna=False):
        keys = (key,) if len(group_cols) == 1 else key
        out = _interpolate_group(grp.copy(), target_ts, num_cols, max_gap_s, win_map)
        out["track_id"] = int(keys[0])
        if len(group_cols) > 1:
            out["keypoint_name"] = str(keys[1])
        mode = grp["track_label"].mode(dropna=True)
        out["track_label"] = "unknown" if mode.empty else str(mode.iloc[0])
        ts_r = np.round(out["timestamp_s"].to_numpy(dtype=float), 6)
        fb = np.rint(ts_r * target_fps).astype(int)
        if fidx_map:
            ex = out["frame_idx"].to_numpy()
            out["frame_idx"] = [
                fidx_map.get(float(t), int(e) if pd.notna(e) else int(f))
                for t, e, f in zip(ts_r, ex, fb)
            ]
        else:
            out["frame_idx"] = fb
        rows.append(out.dropna(subset=num_cols))

    if not rows:
        return pd.DataFrame(columns=out_cols)
    merged = pd.concat(rows, ignore_index=True)[out_cols]
    return merged.sort_values(["frame_idx", *group_cols], ignore_index=True)


def interpolate_tracks_2d(
    tracks_df: pd.DataFrame,
    target_timestamps: np.ndarray,
    target_fps: float,
    max_gap_seconds: float = 1.0,
    window_by_time: Optional[Dict[float, str]] = None,
    frame_idx_by_time: Optional[Dict[float, int]] = None,
) -> pd.DataFrame:
    """Interpolate 2D tracks to target timestamps."""
    cols = ["frame_idx", "timestamp_s", "track_id", "track_label"]
    cols += [*TRACK_NUMERIC_COLUMNS, "interpolated"]
    return _interpolate_table(
        tracks_df,
        "tracks_2d",
        ["track_id"],
        TRACK_NUMERIC_COLUMNS,
        cols,
        target_timestamps,
        target_fps,
        max_gap_seconds,
        window_by_time,
        frame_idx_by_time,
    )


def interpolate_pose_3d(
    pose_df: pd.DataFrame,
    target_timestamps: np.ndarray,
    target_fps: float,
    max_gap_seconds: float = 1.0,
    window_by_time: Optional[Dict[float, str]] = None,
    frame_idx_by_time: Optional[Dict[float, int]] = None,
) -> pd.DataFrame:
    """Interpolate 3D pose keypoints to target timestamps."""
    cols = ["frame_idx", "timestamp_s", "track_id", "track_label", "keypoint_name"]
    cols += [*POSE_NUMERIC_COLUMNS, "interpolated"]
    return _interpolate_table(
        pose_df,
        "pose_3d",
        ["track_id", "keypoint_name"],
        POSE_NUMERIC_COLUMNS,
        cols,
        target_timestamps,
        target_fps,
        max_gap_seconds,
        window_by_time,
        frame_idx_by_time,
    )


def _frame_index_targets(
    camera_dir: Path,
) -> Tuple[
    Optional[np.ndarray], Optional[Dict[float, str]], Optional[Dict[float, int]]
]:
    idx = read_frame_index(camera_dir / "frames")
    if idx is None:
        return None, None, None
    ts = np.round(idx["timestamp_s"].to_numpy(dtype=float), 6)
    wins = (
        dict(zip(ts.tolist(), idx["window_name"].astype(str)))
        if "window_name" in idx.columns
        else None
    )
    fmap = (
        dict(zip(ts.tolist(), idx["frame_idx"].to_numpy(dtype=int).tolist()))
        if "frame_idx" in idx.columns
        else None
    )
    return np.unique(ts), wins, fmap


def interpolate_camera_outputs(config: InterpolationConfig) -> Dict[str, object]:
    """Run gap-bounded interpolation for one camera directory."""
    cdir = Path(config.camera_dir)
    if not cdir.exists():
        raise FileNotFoundError(f"camera_dir does not exist: {cdir}")
    t_path, p_path = cdir / config.tracks_input, cdir / config.pose_input
    for lbl, path in (("tracks", t_path), ("pose", p_path)):
        if not path.exists():
            raise FileNotFoundError(f"{lbl} input not found: {path}")

    tracks_df, pose_df = pd.read_csv(t_path), pd.read_csv(p_path)
    src_fps = max(_infer_source_fps(tracks_df), _infer_source_fps(pose_df))
    target_ts, win_map, fidx_map = _frame_index_targets(cdir)
    if target_ts is None:
        eff_fps = config.target_fps
        target_ts = _build_target_timestamps(tracks_df, pose_df, config.target_fps)
    else:
        eff_fps = read_achieved_fps(cdir / "frames", default=config.target_fps)

    t_out = interpolate_tracks_2d(
        tracks_df, target_ts, eff_fps, config.max_gap_seconds, win_map, fidx_map
    )
    p_out = interpolate_pose_3d(
        pose_df, target_ts, eff_fps, config.max_gap_seconds, win_map, fidx_map
    )
    t_out.to_csv(cdir / config.tracks_output, index=False)
    p_out.to_csv(cdir / config.pose_output, index=False)

    summary: Dict[str, object] = {
        "config": asdict(config),
        "source_fps_estimate": src_fps,
        "target_fps": eff_fps,
        "tracks_rows_input": len(tracks_df),
        "tracks_rows_output": len(t_out),
        "pose_rows_input": len(pose_df),
        "pose_rows_output": len(p_out),
        "timestamps_output_count": int(target_ts.size),
    }
    write_json(cdir / config.summary_output, summary)
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for video-interpolate."""
    specs = [
        ("--camera-dir", str),
        ("--target-fps", 8.0, float),
        ("--max-gap-seconds", 1.0, float),
        ("--tracks-input", "tracks_2d.csv", str),
        ("--pose-input", "pose_3d.csv", str),
        ("--tracks-output", "tracks_2d_interpolated.csv", str),
        ("--pose-output", "pose_3d_interpolated.csv", str),
        ("--summary-output", "interpolation_summary.json", str),
    ]
    return build_cli_parser("video-interpolate", "Interpolate low-FPS outputs.", specs)


def main() -> None:
    """CLI entry point for video-interpolate."""
    interpolate_camera_outputs(
        InterpolationConfig(**vars(build_arg_parser().parse_args()))
    )


if __name__ == "__main__":
    main()

"""Interpolate low-FPS video inference outputs to a higher target FPS."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

TRACK_NUMERIC_COLUMNS = [
    "bbox_x1",
    "bbox_y1",
    "bbox_x2",
    "bbox_y2",
    "track_confidence",
]
POSE_NUMERIC_COLUMNS = ["x_m", "y_m", "z_m", "keypoint_confidence"]


@dataclass
class InterpolationConfig:
    """Interpolation config for one camera output directory."""

    camera_dir: str
    target_fps: float = 8.0
    # Maximum gap to bridge, in seconds. Missing spans longer than this are
    # left empty rather than straight-line guessed. Time-based (not a frame
    # count) so it is independent of the sampling rate. Filled rows are flagged
    # in the ``interpolated`` column. This value feeds the downstream metrics,
    # so it is kept conservative to limit fabricated motion.
    max_gap_seconds: float = 1.0
    tracks_input: str = "tracks_2d.csv"
    pose_input: str = "pose_3d.csv"
    tracks_output: str = "tracks_2d_interpolated.csv"
    pose_output: str = "pose_3d_interpolated.csv"
    summary_output: str = "interpolation_summary.json"
    fill_confidence: Optional[float] = None
    min_endpoint_conf: float = 0.30
    max_clone_iou: float = 0.70


def _validate_required_columns(
    df: pd.DataFrame, required: Iterable[str], name: str
) -> None:
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}")


def _build_target_timestamps(
    tracks_df: pd.DataFrame,
    pose_df: pd.DataFrame,
    target_fps: float,
) -> np.ndarray:
    if target_fps <= 0:
        raise ValueError("target_fps must be > 0")

    times: List[float] = []
    if not tracks_df.empty:
        times.extend(tracks_df["timestamp_s"].astype(float).tolist())
    if not pose_df.empty:
        times.extend(pose_df["timestamp_s"].astype(float).tolist())

    if not times:
        return np.asarray([], dtype=float)

    start = float(min(times))
    end = float(max(times))
    step = 1.0 / target_fps
    return np.arange(start, end + (step * 0.5), step, dtype=float)


def _infer_source_fps(df: pd.DataFrame) -> float:
    if df.empty or "timestamp_s" not in df.columns:
        return 0.0
    unique_ts = np.sort(df["timestamp_s"].astype(float).unique())
    if unique_ts.size < 2:
        return 0.0
    diffs = np.diff(unique_ts)
    diffs = diffs[diffs > 1e-9]
    if diffs.size == 0:
        return 0.0
    return float(1.0 / np.median(diffs))


def _mode_or_default(series: pd.Series, default: str) -> str:
    mode = series.mode(dropna=True)
    if mode.empty:
        return default
    return str(mode.iloc[0])


def _interpolate_group(
    group_df: pd.DataFrame,
    target_timestamps: np.ndarray,
    numeric_columns: List[str],
    max_gap_seconds: float = 0.0,
    window_by_time: Optional[Dict[float, str]] = None,
    confidence_column: Optional[str] = None,
    fill_confidence: Optional[float] = None,
    min_endpoint_conf: Optional[float] = None,
) -> pd.DataFrame:
    """Fill one track (or one keypoint) at the target times.

    A target time with no observation is filled by straight-line
    interpolation only when there is an observation before and after it, the
    missing stretch between those two observations is at most
    ``max_gap_seconds``, and (when blocks are known) both observations and the
    target are in the same block. Longer gaps stay empty: nothing is filled
    partway into them. Observed rows are always kept.

    When ``min_endpoint_conf`` is supplied (for pose keypoints), linear
    bridging is gated on BOTH bracketing observations having finite
    coordinates and visibility/confidence ``>= min_endpoint_conf``. When either
    bracketing observation is occluded, a finite row is still emitted using
    nearest-observation coordinates with zero confidence/visibility and
    ``vis_state = "occluded"`` (when present), preserving the 17-keypoints-per-
    person-frame invariant without linearly interpolating occluded noise.

    Args:
        group_df: Rows for one track or one track/keypoint.
        target_timestamps: Times at which a row may exist (extracted frames).
        numeric_columns: Columns to interpolate.
        max_gap_seconds: Longest missing stretch to bridge, in seconds.
        window_by_time: Optional map from rounded time to block name.
        confidence_column: Optional name of the confidence column inside
            ``numeric_columns``.
        fill_confidence: If set alongside ``confidence_column``, assign this
            explicit confidence (e.g. ``0.0``) to interpolated gap rows
            instead of linearly fabricating high detector confidence.
        min_endpoint_conf: Optional minimum visibility/confidence required on
            both bracketing endpoints to allow linear coordinate bridging.

    Returns:
        One row per observed or filled time, with an ``interpolated`` flag.
    """
    indexed = (
        group_df.sort_values("timestamp_s")
        .drop_duplicates(subset=["timestamp_s"], keep="last")
        .set_index("timestamp_s")
    )
    # Round to the microsecond so float noise in timestamps never prevents an
    # observation from matching its frame time.
    indexed.index = np.round(indexed.index.to_numpy(dtype=float), 6)
    indexed = indexed[~indexed.index.duplicated(keep="last")]
    obs_t = indexed.index.to_numpy(dtype=float)
    obs_v = indexed[numeric_columns].to_numpy(dtype=float)

    target = np.round(np.asarray(target_timestamps, dtype=float), 6)
    target = np.union1d(target, obs_t)  # observed rows are never dropped
    diffs = np.diff(target)
    diffs = diffs[diffs > 1e-9]
    step = float(np.median(diffs)) if diffs.size else 0.0

    observed = np.isin(target, obs_t)
    values = np.full((len(target), len(numeric_columns)), np.nan)
    pos = np.searchsorted(obs_t, target)
    values[observed] = obs_v[pos[observed]]

    fill = np.zeros(len(target), dtype=bool)
    bridged_fill = np.zeros(len(target), dtype=bool)
    occluded_fill = np.zeros(len(target), dtype=bool)
    nearest_obs = np.full(len(target), -1, dtype=int)

    if max_gap_seconds > 0 and len(obs_t) >= 2:
        has_both = (~observed) & (pos > 0) & (pos < len(obs_t))
        prev_idx_all = np.clip(pos - 1, 0, len(obs_t) - 1)
        next_idx_all = np.clip(pos, 0, len(obs_t) - 1)
        prev_t = np.where(has_both, obs_t[prev_idx_all], np.nan)
        next_t = np.where(has_both, obs_t[next_idx_all], np.nan)
        missing_span = next_t - prev_t - step
        fill = has_both & (missing_span <= max_gap_seconds + 1e-6)
        if window_by_time:
            for i in np.flatnonzero(fill):
                here = window_by_time.get(float(target[i]))
                before = window_by_time.get(float(prev_t[i]))
                after = window_by_time.get(float(next_t[i]))
                known = [w for w in (here, before, after) if w is not None]
                if len(set(known)) > 1:
                    fill[i] = False

        if fill.any():
            coord_cols = [
                c
                for c, name in enumerate(numeric_columns)
                if confidence_column is None or name != confidence_column
            ]
            obs_coords_finite = (
                np.all(np.isfinite(obs_v[:, coord_cols]), axis=1)
                if coord_cols
                else np.ones(len(obs_t), dtype=bool)
            )
            obs_score: Optional[np.ndarray] = None
            if min_endpoint_conf is not None:
                if "visibility_score" in indexed.columns:
                    obs_score = indexed["visibility_score"].to_numpy(dtype=float)
                elif (
                    confidence_column is not None
                    and confidence_column in indexed.columns
                ):
                    obs_score = indexed[confidence_column].to_numpy(dtype=float)

            for i in np.flatnonzero(fill):
                pi = int(prev_idx_all[i])
                ni = int(next_idx_all[i])
                dt_prev = float(target[i] - obs_t[pi])
                dt_next = float(obs_t[ni] - target[i])
                p_fin = bool(obs_coords_finite[pi])
                n_fin = bool(obs_coords_finite[ni])

                if p_fin and not n_fin:
                    near_i = pi
                elif n_fin and not p_fin:
                    near_i = ni
                elif dt_prev < dt_next - 1e-9:
                    near_i = pi
                elif dt_next < dt_prev - 1e-9:
                    near_i = ni
                elif obs_score is not None:
                    p_sc = float(obs_score[pi]) if np.isfinite(obs_score[pi]) else -1.0
                    n_sc = float(obs_score[ni]) if np.isfinite(obs_score[ni]) else -1.0
                    near_i = pi if p_sc >= n_sc else ni
                else:
                    near_i = pi
                nearest_obs[i] = near_i

                both_valid = p_fin and n_fin
                if (
                    both_valid
                    and min_endpoint_conf is not None
                    and obs_score is not None
                ):
                    p_ok = bool(
                        np.isfinite(obs_score[pi])
                        and obs_score[pi] >= min_endpoint_conf
                    )
                    n_ok = bool(
                        np.isfinite(obs_score[ni])
                        and obs_score[ni] >= min_endpoint_conf
                    )
                    both_valid = p_ok and n_ok

                if both_valid:
                    bridged_fill[i] = True
                    span = float(obs_t[ni] - obs_t[pi])
                    alpha = dt_prev / span if span > 1e-12 else 0.0
                    for col, col_name in enumerate(numeric_columns):
                        if (
                            fill_confidence is not None
                            and confidence_column is not None
                            and col_name == confidence_column
                        ):
                            values[i, col] = float(fill_confidence)
                        else:
                            values[i, col] = (1.0 - alpha) * obs_v[
                                pi, col
                            ] + alpha * obs_v[ni, col]
                else:
                    occluded_fill[i] = True
                    for col, col_name in enumerate(numeric_columns):
                        if (
                            confidence_column is not None
                            and col_name == confidence_column
                        ):
                            values[i, col] = 0.0
                        else:
                            values[i, col] = obs_v[near_i, col]

    keep = observed | fill
    expanded = indexed.reindex(target[keep]).reset_index(drop=True)
    expanded[numeric_columns] = values[keep]

    kept_obs = observed[keep]
    kept_bridged = bridged_fill[keep]
    kept_occluded = occluded_fill[keep]
    kept_fill = kept_bridged | kept_occluded
    kept_nearest = nearest_obs[keep]

    orig_interp = np.zeros(len(expanded), dtype=bool)
    if "interpolated" in indexed.columns:
        obs_interp = indexed["interpolated"].fillna(False).astype(bool).to_numpy()
        orig_interp[kept_obs] = obs_interp[pos[keep][kept_obs]]
    expanded["interpolated"] = orig_interp | (~kept_obs)
    expanded["timestamp_s"] = target[keep]

    if kept_fill.any():
        if "visibility_score" in expanded.columns:
            expanded.loc[kept_fill, "visibility_score"] = 0.0
        if "raw_keypoint_confidence" in expanded.columns:
            expanded.loc[kept_fill, "raw_keypoint_confidence"] = 0.0
        if "vis_state" in expanded.columns:
            if kept_bridged.any():
                expanded.loc[kept_bridged, "vis_state"] = "inferred"
            if kept_occluded.any():
                expanded.loc[kept_occluded, "vis_state"] = "occluded"
        handled = {
            *numeric_columns,
            "interpolated",
            "timestamp_s",
            "frame_idx",
            "track_id",
            "track_label",
            "keypoint_name",
            "visibility_score",
            "raw_keypoint_confidence",
            "vis_state",
        }
        fill_rows = np.flatnonzero(kept_fill)
        near_rows = kept_nearest[fill_rows]
        for col in expanded.columns:
            if col in handled:
                continue
            col_vals = indexed[col].to_numpy()
            expanded.loc[fill_rows, col] = col_vals[near_rows]

    return expanded


def _prepare_frame_idx_lookup(
    frame_idx_by_time: Optional[Dict[float, int]],
) -> Tuple[np.ndarray, np.ndarray]:
    """Build sorted ``(timestamps, frame_indices)`` arrays for vectorized lookup."""
    if not frame_idx_by_time:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.int64)
    keys = np.fromiter(
        frame_idx_by_time.keys(), dtype=np.float64, count=len(frame_idx_by_time)
    )
    vals = np.fromiter(
        frame_idx_by_time.values(), dtype=np.int64, count=len(frame_idx_by_time)
    )
    order = np.argsort(keys)
    return keys[order], vals[order]


def _assign_frame_indices(
    timestamps: pd.Series,
    target_fps: float,
    frame_idx_by_time: Optional[Dict[float, int]] = None,
    *,
    _sorted_keys: Optional[np.ndarray] = None,
    _sorted_vals: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Resolve frame_idx from frame_index.csv when available, else time grid."""
    ts_arr = timestamps.to_numpy(dtype=float)
    fallback = np.rint(ts_arr * target_fps).astype(int)
    if _sorted_keys is None or _sorted_vals is None:
        if not frame_idx_by_time:
            return fallback
        _sorted_keys, _sorted_vals = _prepare_frame_idx_lookup(frame_idx_by_time)
    if _sorted_keys.size == 0 or ts_arr.size == 0:
        return fallback
    rounded = np.round(ts_arr, 6)
    idx = np.searchsorted(_sorted_keys, rounded)
    in_bounds = idx < _sorted_keys.size
    safe_idx = np.where(in_bounds, idx, 0)
    matched = in_bounds & (_sorted_keys[safe_idx] == rounded)
    return np.where(matched, _sorted_vals[safe_idx], fallback).astype(int, copy=False)


def _box_iou_scalar(a: np.ndarray, b: np.ndarray) -> float:
    """Compute IoU between two xyxy boxes."""
    ix1 = float(a[0]) if float(a[0]) >= float(b[0]) else float(b[0])
    iy1 = float(a[1]) if float(a[1]) >= float(b[1]) else float(b[1])
    ix2 = float(a[2]) if float(a[2]) <= float(b[2]) else float(b[2])
    iy2 = float(a[3]) if float(a[3]) <= float(b[3]) else float(b[3])
    iw = ix2 - ix1
    ih = iy2 - iy1
    if iw <= 0.0 or ih <= 0.0:
        return 0.0
    inter = iw * ih
    area_a = max(float(a[2] - a[0]), 0.0) * max(float(a[3] - a[1]), 0.0)
    area_b = max(float(b[2] - b[0]), 0.0) * max(float(b[3] - b[1]), 0.0)
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def _suppress_cross_track_clones(
    tracks_df: pd.DataFrame,
    max_clone_iou: float = 0.70,
) -> Tuple[pd.DataFrame, Set[Tuple[int, int]]]:
    """Suppress interpolated ghost-twin track boxes overlapping another track.

    On any frame where an ``interpolated=True`` track box overlaps another
    track's observed (``interpolated=False``) box — or another higher-confidence
    interpolated box — at ``IoU >= max_clone_iou``, drop that interpolated row
    and return the suppressed ``(frame_idx, track_id)`` pairs so pose rows can
    be filtered in lockstep. Observed rows (``interpolated=False``) are never
    suppressed, keeping close-contact observed frames intact.
    """
    if (
        tracks_df.empty
        or max_clone_iou <= 0.0
        or "interpolated" not in tracks_df.columns
    ):
        return tracks_df, set()

    interp_arr = tracks_df["interpolated"].fillna(False).astype(bool).to_numpy()
    if not interp_arr.any():
        return tracks_df, set()

    f_arr = tracks_df["frame_idx"].to_numpy(dtype=np.int64)
    tid_arr = tracks_df["track_id"].to_numpy(dtype=np.int64)
    conf_arr = tracks_df["track_confidence"].to_numpy(dtype=np.float64)
    boxes = tracks_df[["bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2"]].to_numpy(
        dtype=np.float64
    )

    # Tracks are already sorted by frame_idx in callers; sort defensively if not.
    if len(f_arr) > 1 and np.any(f_arr[1:] < f_arr[:-1]):
        order = np.argsort(f_arr, kind="mergesort")
        f_sorted = f_arr[order]
    else:
        order = np.arange(len(f_arr), dtype=np.int64)
        f_sorted = f_arr

    # Locate contiguous runs per frame_idx in O(N).
    change = np.flatnonzero(np.diff(f_sorted) != 0) + 1
    starts = np.concatenate(([0], change))
    ends = np.concatenate((change, [len(f_sorted)]))

    keep_mask = np.ones(len(tracks_df), dtype=bool)
    dropped: Set[Tuple[int, int]] = set()

    for s, e in zip(starts, ends):
        if e - s < 2:
            continue
        row_idxs = order[s:e]
        if not interp_arr[row_idxs].any():
            continue
        # Priority: observed (False < True) first, then higher confidence, then lower track_id.
        prioritized = sorted(
            (int(r) for r in row_idxs),
            key=lambda r: (
                bool(interp_arr[r]),
                -(float(conf_arr[r]) if np.isfinite(conf_arr[r]) else -np.inf),
                int(tid_arr[r]),
            ),
        )
        kept_boxes: List[Tuple[int, np.ndarray]] = []
        for r in prioritized:
            tid = int(tid_arr[r])
            box = boxes[r]
            if not interp_arr[r]:
                kept_boxes.append((tid, box))
                continue
            is_clone = any(
                ktid != tid and _box_iou_scalar(box, kbox) >= max_clone_iou
                for ktid, kbox in kept_boxes
            )
            if is_clone:
                keep_mask[r] = False
                dropped.add((int(f_arr[r]), tid))
            else:
                kept_boxes.append((tid, box))

    if not dropped:
        return tracks_df, dropped
    filtered = tracks_df.loc[keep_mask].reset_index(drop=True)
    return filtered, dropped


def _interpolate_tracks_2d_core(
    tracks_df: pd.DataFrame,
    target_timestamps: np.ndarray,
    target_fps: float,
    max_gap_seconds: float = 1.0,
    window_by_time: Optional[Dict[float, str]] = None,
    frame_idx_by_time: Optional[Dict[float, int]] = None,
    fill_confidence: Optional[float] = None,
    max_clone_iou: float = 0.70,
) -> Tuple[pd.DataFrame, Set[Tuple[int, int]]]:
    _validate_required_columns(
        tracks_df,
        [
            "frame_idx",
            "timestamp_s",
            "track_id",
            "track_label",
            *TRACK_NUMERIC_COLUMNS,
        ],
        "tracks_2d",
    )
    base_cols = [
        "frame_idx",
        "timestamp_s",
        "track_id",
        "track_label",
        *TRACK_NUMERIC_COLUMNS,
    ]
    extra_cols = [
        c for c in tracks_df.columns if c not in base_cols and c != "interpolated"
    ]
    out_cols = [*base_cols, "interpolated", *extra_cols]
    if tracks_df.empty or target_timestamps.size == 0:
        empty = tracks_df.copy()
        if "interpolated" not in empty.columns:
            empty["interpolated"] = pd.Series(dtype=bool)
        return empty[out_cols], set()

    sorted_keys, sorted_vals = _prepare_frame_idx_lookup(frame_idx_by_time)
    rows: List[pd.DataFrame] = []
    for track_id, group in tracks_df.groupby("track_id", dropna=False):
        group = group.copy()
        out = _interpolate_group(
            group,
            target_timestamps,
            TRACK_NUMERIC_COLUMNS,
            max_gap_seconds,
            window_by_time,
            confidence_column="track_confidence",
            fill_confidence=fill_confidence,
        )
        out["track_id"] = int(track_id)
        out["track_label"] = _mode_or_default(group["track_label"], "unknown")
        out["frame_idx"] = _assign_frame_indices(
            out["timestamp_s"],
            target_fps,
            _sorted_keys=sorted_keys,
            _sorted_vals=sorted_vals,
        )
        out = out.dropna(subset=TRACK_NUMERIC_COLUMNS)
        rows.append(out)

    if not rows:
        return pd.DataFrame(columns=out_cols), set()

    merged = pd.concat(rows, ignore_index=True)
    merged = merged[out_cols].sort_values(["frame_idx", "track_id"], ignore_index=True)
    return _suppress_cross_track_clones(merged, max_clone_iou=max_clone_iou)


def interpolate_tracks_2d(
    tracks_df: pd.DataFrame,
    target_timestamps: np.ndarray,
    target_fps: float,
    max_gap_seconds: float = 1.0,
    window_by_time: Optional[Dict[float, str]] = None,
    frame_idx_by_time: Optional[Dict[float, int]] = None,
    fill_confidence: Optional[float] = None,
    max_clone_iou: float = 0.70,
) -> pd.DataFrame:
    merged, _ = _interpolate_tracks_2d_core(
        tracks_df=tracks_df,
        target_timestamps=target_timestamps,
        target_fps=target_fps,
        max_gap_seconds=max_gap_seconds,
        window_by_time=window_by_time,
        frame_idx_by_time=frame_idx_by_time,
        fill_confidence=fill_confidence,
        max_clone_iou=max_clone_iou,
    )
    return merged


def interpolate_pose_3d(
    pose_df: pd.DataFrame,
    target_timestamps: np.ndarray,
    target_fps: float,
    max_gap_seconds: float = 1.0,
    window_by_time: Optional[Dict[float, str]] = None,
    frame_idx_by_time: Optional[Dict[float, int]] = None,
    fill_confidence: Optional[float] = None,
    min_endpoint_conf: float = 0.30,
    drop_frame_tracks: Optional[Iterable[Tuple[int, int]]] = None,
) -> pd.DataFrame:
    _validate_required_columns(
        pose_df,
        [
            "frame_idx",
            "timestamp_s",
            "track_id",
            "track_label",
            "keypoint_name",
            *POSE_NUMERIC_COLUMNS,
        ],
        "pose_3d",
    )
    base_cols = [
        "frame_idx",
        "timestamp_s",
        "track_id",
        "track_label",
        "keypoint_name",
        *POSE_NUMERIC_COLUMNS,
    ]
    extra_cols = [
        c for c in pose_df.columns if c not in base_cols and c != "interpolated"
    ]
    out_cols = [*base_cols, "interpolated", *extra_cols]
    if pose_df.empty or target_timestamps.size == 0:
        empty = pose_df.copy()
        if "interpolated" not in empty.columns:
            empty["interpolated"] = pd.Series(dtype=bool)
        return empty[out_cols]

    sorted_keys, sorted_vals = _prepare_frame_idx_lookup(frame_idx_by_time)
    rows: List[pd.DataFrame] = []
    grouped = pose_df.groupby(["track_id", "keypoint_name"], dropna=False)
    for (track_id, keypoint_name), group in grouped:
        group = group.copy()
        out = _interpolate_group(
            group,
            target_timestamps,
            POSE_NUMERIC_COLUMNS,
            max_gap_seconds,
            window_by_time,
            confidence_column="keypoint_confidence",
            fill_confidence=fill_confidence,
            min_endpoint_conf=min_endpoint_conf,
        )
        out["track_id"] = int(track_id)
        out["track_label"] = _mode_or_default(group["track_label"], "unknown")
        out["keypoint_name"] = str(keypoint_name)
        out["frame_idx"] = _assign_frame_indices(
            out["timestamp_s"],
            target_fps,
            _sorted_keys=sorted_keys,
            _sorted_vals=sorted_vals,
        )
        out = out.dropna(subset=POSE_NUMERIC_COLUMNS)
        rows.append(out)

    if not rows:
        return pd.DataFrame(columns=out_cols)

    merged = pd.concat(rows, ignore_index=True)
    merged = merged[out_cols].sort_values(
        ["frame_idx", "track_id", "keypoint_name"], ignore_index=True
    )
    drop_set: Set[Tuple[int, int]] = (
        {(int(f), int(t)) for f, t in drop_frame_tracks}
        if drop_frame_tracks is not None
        else set()
    )
    if drop_set and not merged.empty:
        drop_frames = np.fromiter(
            {f for f, _ in drop_set},
            dtype=np.int64,
            count=len({f for f, _ in drop_set}),
        )
        f_arr = merged["frame_idx"].to_numpy(dtype=np.int64)
        t_arr = merged["track_id"].to_numpy(dtype=np.int64)
        cand = np.flatnonzero(np.isin(f_arr, drop_frames))
        if cand.size > 0:
            keep = np.ones(len(merged), dtype=bool)
            for idx in cand:
                if (int(f_arr[idx]), int(t_arr[idx])) in drop_set:
                    keep[idx] = False
            if not keep.all():
                merged = merged.loc[keep].reset_index(drop=True)
    return merged


def _frame_index_targets(
    camera_dir: Path,
) -> Tuple[
    Optional[np.ndarray], Optional[Dict[float, str]], Optional[Dict[float, int]]
]:
    """Read extracted frame times, blocks, and true frame_idx from frame_index.csv.

    Args:
        camera_dir: Camera output directory.

    Returns:
        ``(times, window_by_time, frame_idx_by_time)``, or ``(None, None, None)``
        when no index exists (older outputs), in which case a regular grid is
        used instead.
    """
    index_path = camera_dir / "frames" / "frame_index.csv"
    if not index_path.exists():
        return None, None, None
    index = pd.read_csv(index_path)
    if index.empty:
        return None, None, None
    times = np.round(index["timestamp_s"].to_numpy(dtype=float), 6)
    windows = None
    if "window_name" in index.columns:
        windows = {
            float(t): str(w) for t, w in zip(times, index["window_name"].astype(str))
        }
    frame_idx_by_time = None
    if "frame_idx" in index.columns:
        frame_idx_by_time = {
            float(t): int(f) for t, f in zip(times, index["frame_idx"].astype(int))
        }
    return np.unique(times), windows, frame_idx_by_time


def _read_achieved_fps(camera_dir: Path) -> Optional[float]:
    """Read achieved extraction FPS from ``frames/extraction_info.json`` if present."""
    info_path = camera_dir / "frames" / "extraction_info.json"
    if not info_path.is_file():
        return None
    try:
        info = json.loads(info_path.read_text(encoding="utf-8"))
        for key in ("achieved_frame_rate", "achieved_fps"):
            val = info.get(key)
            if val is not None:
                fps = float(val)
                if math.isfinite(fps) and fps > 0:
                    return fps
    except Exception:
        pass
    return None


def interpolate_camera_outputs(config: InterpolationConfig) -> Dict[str, object]:
    camera_dir = Path(config.camera_dir)
    if not camera_dir.exists():
        raise FileNotFoundError(f"camera_dir does not exist: {camera_dir}")

    tracks_path = camera_dir / config.tracks_input
    pose_path = camera_dir / config.pose_input
    if not tracks_path.exists():
        raise FileNotFoundError(f"tracks input not found: {tracks_path}")
    if not pose_path.exists():
        raise FileNotFoundError(f"pose input not found: {pose_path}")

    tracks_df = pd.read_csv(tracks_path)
    pose_df = pd.read_csv(pose_path)
    source_fps = max(_infer_source_fps(tracks_df), _infer_source_fps(pose_df))
    target_timestamps, window_by_time, frame_idx_by_time = _frame_index_targets(
        camera_dir
    )
    has_frame_index = target_timestamps is not None
    effective_fps = config.target_fps
    if has_frame_index:
        achieved_fps = _read_achieved_fps(camera_dir)
        if achieved_fps is not None:
            effective_fps = achieved_fps
    else:
        target_timestamps = _build_target_timestamps(
            tracks_df=tracks_df,
            pose_df=pose_df,
            target_fps=config.target_fps,
        )

    # When gap-filling against real extracted frames (frame_index.csv) or when
    # explicitly configured (e.g. CLI default 0.0), missing detections were not
    # observed by the detector, so assign explicit fill_confidence rather than
    # fabricating ~0.9 interpolated confidence.
    if config.fill_confidence is not None:
        fill_confidence: Optional[float] = float(config.fill_confidence)
    else:
        fill_confidence = 0.0 if has_frame_index else None

    tracks_interp, dropped_clone_pairs = _interpolate_tracks_2d_core(
        tracks_df=tracks_df,
        target_timestamps=target_timestamps,
        target_fps=effective_fps,
        max_gap_seconds=config.max_gap_seconds,
        window_by_time=window_by_time,
        frame_idx_by_time=frame_idx_by_time,
        fill_confidence=fill_confidence,
        max_clone_iou=config.max_clone_iou,
    )
    pose_interp = interpolate_pose_3d(
        pose_df=pose_df,
        target_timestamps=target_timestamps,
        target_fps=effective_fps,
        max_gap_seconds=config.max_gap_seconds,
        window_by_time=window_by_time,
        frame_idx_by_time=frame_idx_by_time,
        fill_confidence=fill_confidence,
        min_endpoint_conf=config.min_endpoint_conf,
        drop_frame_tracks=dropped_clone_pairs,
    )

    tracks_out = camera_dir / config.tracks_output
    pose_out = camera_dir / config.pose_output
    summary_out = camera_dir / config.summary_output
    tracks_interp.to_csv(tracks_out, index=False)
    pose_interp.to_csv(pose_out, index=False)

    summary = {
        "config": asdict(config),
        "source_fps_estimate": source_fps,
        "target_fps": effective_fps,
        "tracks_rows_input": int(len(tracks_df)),
        "tracks_rows_output": int(len(tracks_interp)),
        "pose_rows_input": int(len(pose_df)),
        "pose_rows_output": int(len(pose_interp)),
        "timestamps_output_count": int(target_timestamps.size),
        "clones_suppressed": int(len(dropped_clone_pairs)),
    }
    summary_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="video-interpolate",
        description="Interpolate low-FPS inference outputs to a higher FPS timeline.",
    )
    parser.add_argument("--camera-dir", required=True, type=str)
    parser.add_argument("--target-fps", default=8.0, type=float)
    parser.add_argument(
        "--max-gap-seconds",
        default=1.0,
        type=float,
        help="Maximum gap to bridge, in seconds. Longer gaps are left empty.",
    )
    parser.add_argument("--tracks-input", default="tracks_2d.csv", type=str)
    parser.add_argument("--pose-input", default="pose_3d.csv", type=str)
    parser.add_argument(
        "--tracks-output",
        default="tracks_2d_interpolated.csv",
        type=str,
    )
    parser.add_argument(
        "--pose-output",
        default="pose_3d_interpolated.csv",
        type=str,
    )
    parser.add_argument(
        "--summary-output",
        default="interpolation_summary.json",
        type=str,
    )
    parser.add_argument(
        "--fill-confidence",
        default=0.0,
        type=float,
        help="Confidence assigned to gap-filled rows (default: 0.0).",
    )
    parser.add_argument(
        "--min-endpoint-conf",
        default=0.30,
        type=float,
        help="Minimum endpoint visibility/confidence required to linearly "
        "bridge missing pose frames (default: 0.30).",
    )
    parser.add_argument(
        "--max-clone-iou",
        default=0.70,
        type=float,
        help="Suppress interpolated track boxes overlapping another track at "
        "IoU >= this threshold (<= 0 disables; default: 0.70).",
    )
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    cfg = InterpolationConfig(
        camera_dir=args.camera_dir,
        target_fps=args.target_fps,
        max_gap_seconds=args.max_gap_seconds,
        tracks_input=args.tracks_input,
        pose_input=args.pose_input,
        tracks_output=args.tracks_output,
        pose_output=args.pose_output,
        summary_output=args.summary_output,
        fill_confidence=args.fill_confidence,
        min_endpoint_conf=args.min_endpoint_conf,
        max_clone_iou=args.max_clone_iou,
    )
    interpolate_camera_outputs(cfg)


if __name__ == "__main__":
    main()

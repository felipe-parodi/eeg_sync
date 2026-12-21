"""Per-block pose metrics: torso proximity and movement synchrony.

Computes torso-centroid distance and movement cross-correlation for
parent-child dyads, then generates per-block comparison plots.
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from gaze_analysis.config import SessionBlock, load_session_config
from gaze_analysis.synchrony import (
    _TORSO_KEYPOINTS,
    SYNC_COLUMNS,
    SYNC_CONF_MIN,
    SYNC_SHIFT_STEP_S,
    SYNC_WINDOW_S,
    XCORR_CHANCE_SHIFT_S,
    XCORR_COLUMNS,
    _body_energy,
    _chance_shifts,
    _compute_velocity,
    _frame_interval,
    _keypoint_grids,
    _lag0_windows,
    _SpeedRuns,
    _torso_centroid,
    _torso_length,
    _windowed_xcorr,
    chance_summary,
    contiguous_runs,
)
from video_inference.visibility import VISIBILITY_VERSION

# ---------------------------------------------------------------------------
# Nature journal style
# ---------------------------------------------------------------------------

plt.rcParams.update(
    {
        "font.size": 12,
        "axes.labelsize": 14,
        "axes.titlesize": 14,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
        "legend.fontsize": 11,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)

# Colorblind-safe block colors
BLOCK_COLORS = {
    "grocery": "#2196F3",
    "synchrony": "#4CAF50",
    "storybook": "#FF9800",
}


# Blocks where both people are tracked in fewer than this share of frames are
# flagged: their metrics describe only part of the block.
LOW_COVERAGE_THRESHOLD = 0.5

# Thresholds behind ``quality_verdict``; "usable" is the recommended inclusion
# rule for a task (pieces joined). Basis (2026-11-16, 1011v3-1020v3): across
# dyads, distance from a 2 min sample correlates r = 0.85 with the full-task
# value, and synchrony from 10 windows r ~ 0.87 (3 windows only r = 0.66).
# Need at least this much time with both people tracked.
MIN_VALID_SECONDS = 120.0
# Movement synchrony needs at least this many 20 s windows (about 2 minutes of
# unbroken tracking); with fewer it is not reported.
MIN_SYNC_WINDOWS = 10
# Torso ruler needs at least this many confident frames per person (10 s).
MIN_RULER_FRAMES = 50
# Bump when metric definitions change; stored with every block's metrics so
# tables never silently mix definitions. 2026-11-16: 5 fps even frame timing,
# short-gap-only filling, whole-body synchrony, task table, verdict.
# 2026-11-25: torso-normalized distance, one chance-shift rule for all block
# lengths (>= 3 shifts, at the real windows), flat windows left out, verdict
# fails closed.
# 2026-12-17: a split task's synchrony chance level is computed once over the
# whole task (child shifted across all pieces), not averaged from the pieces,
# so a piece too short for its own no longer leaves the task without one.
# 2026-12-18: calibrated multi-cue visibility promoted into pose confidence,
# adaptive-offset torso centroid (prevents vertical jumps when hips occlude),
# and bridged-inferred velocity guard in whole-body movement synchrony.
# 2026-12-19: exact half-open block_frames count, conditional visibility_version
# provenance ("raw_confidence" when visibility_score is absent), and mixed-
# support gaze chance pooling.
METRICS_VERSION = "2026-12-19"
RAW_CONFIDENCE_VISIBILITY_VERSION = "raw_confidence"

# Per camera: one synchrony chance level per task (pieces joined).
TASK_SYNC_CHANCE_CSV = "pose_metrics_task_sync_chance.csv"
TASK_SYNC_CHANCE_COLUMNS = [
    "task",
    "parts",
    "sync_n_windows",
    "sync_chance_mean",
    "sync_chance_sd",
    "sync_chance_n_shifts",
]
_PART_SUFFIX = re.compile(r"_part\d+$")


def task_name(block: str) -> str:
    """Task a block belongs to: the block name without a ``_partN`` suffix."""
    return _PART_SUFFIX.sub("", str(block))


# ---------------------------------------------------------------------------
# Metric computation
# ---------------------------------------------------------------------------


def block_coverage(
    block_pose: pd.DataFrame,
    block: SessionBlock,
    frame_rate: float,
    parent_id: int = 0,
    child_id: int = 1,
) -> Dict[str, Any]:
    """Count how many frames of a block have the parent, the child, and both.

    Args:
        block_pose: Pose rows inside the block.
        block: The block.
        frame_rate: Analysis frame rate (frames per second).
        parent_id: Parent track ID.
        child_id: Child track ID.

    Returns:
        Coverage counts, the share of block frames with both people, and a
        ``low_coverage`` flag.
    """
    block_frames = max(1, int(round((block.end_s - block.start_s) * frame_rate)))
    times = block_pose.groupby("track_id")["timestamp_s"].apply(
        lambda t: set(np.round(t.to_numpy(float) * frame_rate).astype(int))
    )
    parent = times.get(parent_id, set())
    child = times.get(child_id, set())
    both_frames = np.array(sorted(parent & child))
    both = len(both_frames)
    coverage = min(1.0, both / block_frames) if block_frames > 0 else 0.0
    if both:
        run_lengths = np.diff(
            np.flatnonzero(np.diff(np.r_[-10, both_frames, both_frames[-1] + 10]) > 1)
        )
        n_segments = int(len(run_lengths))
        longest = float(run_lengths.max()) / frame_rate
    else:
        n_segments, longest = 0, 0.0
    return {
        "block_start_s": block.start_s,
        "block_end_s": block.end_s,
        "block_frames": block_frames,
        "frames_with_parent": len(parent),
        "frames_with_child": len(child),
        "frames_with_both": both,
        "coverage_both": round(coverage, 4),
        "low_coverage": bool(coverage < LOW_COVERAGE_THRESHOLD),
        "valid_seconds_both": round(both / frame_rate, 2),
        "n_segments": n_segments,
        "longest_segment_s": round(longest, 2),
    }


_UPPER_BODY_KP_NAMES: frozenset[str] = frozenset(f"kp_{k:03d}" for k in range(11))
_LOWER_BODY_KP_NAMES: frozenset[str] = frozenset(f"kp_{k:03d}" for k in range(11, 17))
_HIP_KP_NAMES: frozenset[str] = frozenset({"kp_011", "kp_012"})

VIS_DIAGNOSTIC_COLUMNS: tuple[str, ...] = (
    "upper_body_vis_parent",
    "upper_body_vis_child",
    "lower_body_vis_parent",
    "lower_body_vis_child",
    "hip_vis_parent",
    "hip_vis_child",
)


def block_body_visibility(
    block_pose: pd.DataFrame,
    parent_id: int = 0,
    child_id: int = 1,
    *,
    conf_thresh: float = 0.3,
) -> Dict[str, float]:
    """Per-region visibility shares over frames where both people are tracked.

    Uses ``visibility_score`` when present, otherwise ``keypoint_confidence``.
    Returns additive diagnostics (``upper_body_vis_parent/child``,
    ``lower_body_vis_parent/child``, ``hip_vis_parent/child``) in ``[0, 1]``;
    never alters ``quality_verdict`` or existing metric definitions.
    """
    if block_pose.empty or "keypoint_name" not in block_pose.columns:
        return {}
    score_col = (
        "visibility_score"
        if "visibility_score" in block_pose.columns
        else "keypoint_confidence"
    )
    if score_col not in block_pose.columns:
        return {}

    key_col = "frame_idx" if "frame_idx" in block_pose.columns else "timestamp_s"
    parent_rows = block_pose[block_pose["track_id"] == parent_id]
    child_rows = block_pose[block_pose["track_id"] == child_id]
    if parent_rows.empty or child_rows.empty:
        return {}
    both_keys = set(parent_rows[key_col].unique()) & set(child_rows[key_col].unique())
    if not both_keys:
        return {}

    out: Dict[str, float] = {}
    groups: tuple[tuple[str, frozenset[str]], ...] = (
        ("upper_body", _UPPER_BODY_KP_NAMES),
        ("lower_body", _LOWER_BODY_KP_NAMES),
        ("hip", _HIP_KP_NAMES),
    )
    for role, sub_df in (
        ("parent", parent_rows[parent_rows[key_col].isin(both_keys)]),
        ("child", child_rows[child_rows[key_col].isin(both_keys)]),
    ):
        kp_series = sub_df["keypoint_name"]
        scores = pd.to_numeric(sub_df[score_col], errors="coerce").to_numpy(dtype=float)
        for grp_name, kp_set in groups:
            mask = kp_series.isin(kp_set).to_numpy()
            if not np.any(mask):
                continue
            vals = scores[mask]
            vis_share = float(np.mean(np.isfinite(vals) & (vals >= conf_thresh)))
            out[f"{grp_name}_vis_{role}"] = round(vis_share, 4)
    return out


def _finite_or_none(value: Any) -> Optional[float]:
    """``float(value)`` when it is a finite number, else None."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


def quality_verdict(stats: Dict[str, Any]) -> tuple[str, str]:
    """Data check for one block or task: is there enough data behind the numbers?

    ``insufficient`` when both people are tracked for less than
    ``MIN_VALID_SECONDS``; ``check`` when coverage is below
    ``LOW_COVERAGE_THRESHOLD`` or there are fewer than ``MIN_SYNC_WINDOWS``
    synchrony windows; otherwise ``usable``. ``usable`` is the recommended
    inclusion rule, together with a check of the overlay clips.

    Args:
        stats: Row with ``valid_seconds_both``, ``coverage_both`` and
            (optionally) ``sync_n_windows``.

    Returns:
        ``(verdict, reasons)``; reasons are plain sentences joined by "; ".
    """
    seconds = _finite_or_none(stats.get("valid_seconds_both"))
    coverage = _finite_or_none(stats.get("coverage_both"))
    windows = _finite_or_none(stats.get("sync_n_windows"))
    windows = 0 if windows is None else int(windows)
    reasons = []
    if seconds is None or coverage is None:
        # Fail closed: unknown tracking time is not enough tracking time.
        return "insufficient", "how long both people were tracked is unknown"
    if seconds < MIN_VALID_SECONDS:
        reasons.append(
            f"both people tracked for only {seconds:.0f} s "
            f"(less than {MIN_VALID_SECONDS:.0f} s)"
        )
        return "insufficient", "; ".join(reasons)
    if coverage < LOW_COVERAGE_THRESHOLD:
        reasons.append(f"both people tracked in only {coverage:.0%} of the time")
    if windows < MIN_SYNC_WINDOWS:
        reasons.append(
            "too few unbroken 20-second stretches to measure movement synchrony"
        )
    return ("check" if reasons else "usable"), "; ".join(reasons)


def body_scaled_proximity(
    prox: pd.DataFrame, ruler_frames: Optional[pd.DataFrame] = None
) -> Dict[str, float]:
    """Torso-normalized distance: torso distance divided by a torso ruler.

    The ruler is the average of the parent's and the child's median torso
    length (medians, so brief bends and mis-detections do not move it).
    Callers pass all of a camera's frames as ``ruler_frames``, so one camera
    has one ruler: a per-task ruler would leak posture into task contrasts
    (sitting in storybook shortens the torso on screen), whereas a single
    ruler keeps the contrast between tasks the same as in pixels. It reduces
    the overall scale difference between camera views; it is not a physical
    distance and does not correct viewing angle, people moving nearer or
    farther, or lens distortion (a 2D camera cannot see distance toward or
    away from itself). Torso lengths come only from frames where all four
    torso joints are confident (see ``_torso_length``).

    Args:
        prox: Per-frame proximity rows to summarise, with torso_distance_px
            and, from runs after 2026-11-25, parent_torso_px and
            child_torso_px.
        ruler_frames: Frames to measure the ruler on (default: ``prox``).

    Returns:
        ``body_scale_px``, ``proximity_scaled_mean`` and
        ``proximity_scaled_median``, or an empty dict when torso lengths are
        not available.
    """
    ruler = prox if ruler_frames is None else ruler_frames
    if not {"parent_torso_px", "child_torso_px"} <= set(ruler.columns):
        return {}
    support = int(
        min(
            ruler["parent_torso_px"].notna().sum(),
            ruler["child_torso_px"].notna().sum(),
        )
    )
    if support < MIN_RULER_FRAMES:
        return {}
    parent = ruler["parent_torso_px"].median()
    child = ruler["child_torso_px"].median()
    if not (np.isfinite(parent) and np.isfinite(child)) or parent <= 0 or child <= 0:
        return {}
    scale = float((parent + child) / 2)
    dist = prox["torso_distance_px"]
    return {
        "body_scale_px": scale,
        "body_scale_n_frames": support,
        "proximity_scaled_mean": float(dist.mean()) / scale,
        "proximity_scaled_median": float(dist.median()) / scale,
    }


def _visibility_version_for_pose(pose_df: pd.DataFrame) -> str:
    """Return ``VISIBILITY_VERSION`` only when ``visibility_score`` is present."""
    if "visibility_score" not in pose_df.columns:
        return RAW_CONFIDENCE_VISIBILITY_VERSION
    if not pose_df.empty:
        scores = pd.to_numeric(pose_df["visibility_score"], errors="coerce")
        if not scores.notna().any():
            return RAW_CONFIDENCE_VISIBILITY_VERSION
    return VISIBILITY_VERSION


@dataclass
class _PrecomputedPoseGrids:
    """Pre-pivoted keypoint arrays shared across blocks and task chance."""

    frames: np.ndarray
    timestamps: np.ndarray
    parent: Tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        Optional[np.ndarray],
        Optional[np.ndarray],
    ]
    child: Tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        Optional[np.ndarray],
        Optional[np.ndarray],
    ]


def _precompute_pose_grids(
    pose_df: pd.DataFrame,
    parent_id: int,
    child_id: int,
) -> Optional[_PrecomputedPoseGrids]:
    """Pivot parent and child keypoint grids once over all both-tracked frames."""
    if pose_df.empty:
        return None
    times_by_frame = pose_df.groupby("frame_idx")["timestamp_s"].first()
    tracked = pose_df.groupby("track_id")["frame_idx"].apply(set)
    if parent_id not in tracked or child_id not in tracked:
        return None
    frames = np.array(sorted(tracked[parent_id] & tracked[child_id]))
    if len(frames) == 0:
        return None
    t_all = times_by_frame.reindex(frames).to_numpy(dtype=float)
    order = np.argsort(t_all)
    frames, t_all = frames[order], t_all[order]
    parent_grid = _keypoint_grids(pose_df, parent_id, frames)
    child_grid = _keypoint_grids(pose_df, child_id, frames)
    return _PrecomputedPoseGrids(
        frames=frames,
        timestamps=t_all,
        parent=parent_grid,
        child=child_grid,
    )


def _proximity_from_centroids(
    torso_pose: pd.DataFrame,
    parent_c: pd.DataFrame,
    child_c: pd.DataFrame,
    parent_id: int,
    child_id: int,
) -> pd.DataFrame:
    """Compute torso proximity from precomputed centroids + torso lengths."""
    empty_cols = [
        "frame_idx",
        "timestamp_s",
        "torso_distance_px",
        "parent_torso_px",
        "child_torso_px",
    ]
    if parent_c.empty or child_c.empty:
        return pd.DataFrame(columns=empty_cols)
    merged = parent_c.merge(child_c, on="frame_idx", suffixes=("_p", "_c"))
    if merged.empty:
        return pd.DataFrame(columns=empty_cols)
    merged["torso_distance_px"] = np.sqrt(
        (merged["cx_p"] - merged["cx_c"]) ** 2 + (merged["cy_p"] - merged["cy_c"]) ** 2
    )
    lengths = _torso_length(torso_pose, parent_id).merge(
        _torso_length(torso_pose, child_id),
        on="frame_idx",
        how="outer",
        suffixes=("_p", "_c"),
    )
    merged = merged.merge(lengths, on="frame_idx", how="left")
    return merged[
        [
            "frame_idx",
            "timestamp_s_p",
            "torso_distance_px",
            "torso_length_px_p",
            "torso_length_px_c",
        ]
    ].rename(
        columns={
            "timestamp_s_p": "timestamp_s",
            "torso_length_px_p": "parent_torso_px",
            "torso_length_px_c": "child_torso_px",
        }
    )


def _speed_runs_from_centroids(
    parent_c: pd.DataFrame,
    child_c: pd.DataFrame,
    dt: float,
    window_s: float,
    max_lag_s: float,
) -> Optional[_SpeedRuns]:
    """Build contiguous speed runs once from precomputed torso centroids."""
    both = (
        parent_c.merge(child_c, on="frame_idx", suffixes=("_p", "_c"))
        .sort_values("timestamp_s_p")
        .reset_index(drop=True)
    )
    if both.empty:
        return None
    max_lag_frames = max(1, int(np.floor(max_lag_s / dt + 1e-9)))
    window_frames = max(2 * max_lag_frames + 1, int(round(window_s / dt)))
    runs = _SpeedRuns([], [], [], [], dt, window_frames, max_lag_frames)
    run_ids = contiguous_runs(both["timestamp_s_p"].to_numpy(float), dt)
    columns = ["frame_idx", "timestamp_s", "cx", "cy"]
    for run_id in np.unique(run_ids):
        run = both[run_ids == run_id]
        if len(run) < window_frames:
            continue
        parent_v = _compute_velocity(
            run[["frame_idx", "timestamp_s_p", "cx_p", "cy_p"]].set_axis(
                columns, axis=1
            )
        )
        child_v = _compute_velocity(
            run[["frame_idx", "timestamp_s_p", "cx_c", "cy_c"]].set_axis(
                columns, axis=1
            )
        )
        runs.run_ids.append(int(run_id))
        runs.timestamps.append(parent_v["timestamp_s"].to_numpy(float))
        runs.parent_speed.append(parent_v["speed"].to_numpy(float))
        runs.child_speed.append(child_v["speed"].to_numpy(float))
    return runs


def _xcorr_chance_from_runs(
    runs: _SpeedRuns, shift_s: float = XCORR_CHANCE_SHIFT_S
) -> pd.DataFrame:
    """Compute shifted-child movement xcorr chance reusing existing speed runs."""
    if not runs.run_ids:
        return pd.DataFrame(columns=XCORR_COLUMNS)
    child_all = np.concatenate(runs.child_speed)
    n = len(child_all)
    shift = min(int(round(shift_s / runs.dt)), n // 2)
    shifted = np.roll(child_all, -shift)
    bounds = np.cumsum([len(s) for s in runs.child_speed])[:-1]
    return _windowed_xcorr(runs, np.split(shifted, bounds))


def _movement_sync_from_grids(
    grids: Optional[_PrecomputedPoseGrids],
    sel_mask: np.ndarray,
    dt: float,
    *,
    window_s: float = SYNC_WINDOW_S,
    conf_min: float = SYNC_CONF_MIN,
    shift_step_s: float = SYNC_SHIFT_STEP_S,
    max_shifts: int = 10,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Compute whole-body movement synchrony & chance from pre-pivoted grids."""
    empty = pd.DataFrame(columns=SYNC_COLUMNS)
    if grids is None or not bool(np.any(sel_mask)):
        return empty, empty.copy()

    t_all = grids.timestamps[sel_mask]
    px, py, pc, pi, ps = grids.parent
    cx, cy, cc, ci, cs = grids.child
    px_s, py_s, pc_s = px[sel_mask], py[sel_mask], pc[sel_mask]
    pi_s = pi[sel_mask] if pi is not None else None
    ps_s = ps[sel_mask] if ps is not None else None
    cx_s, cy_s, cc_s = cx[sel_mask], cy[sel_mask], cc[sel_mask]
    ci_s = ci[sel_mask] if ci is not None else None
    cs_s = cs[sel_mask] if cs is not None else None

    window_frames = max(3, int(round(window_s / dt)))
    run_ids: List[int] = []
    times: List[np.ndarray] = []
    parent: List[np.ndarray] = []
    child: List[np.ndarray] = []
    labels = contiguous_runs(t_all, dt)
    for run_id in np.unique(labels):
        sel = labels == run_id
        if sel.sum() < window_frames:
            continue
        ts = t_all[sel]
        run_ids.append(int(run_id))
        times.append(ts)
        parent.append(
            _body_energy(
                px_s[sel],
                py_s[sel],
                pc_s[sel],
                ts,
                conf_min,
                interpolated=pi_s[sel] if pi_s is not None else None,
                vis_state=ps_s[sel] if ps_s is not None else None,
            )
        )
        child.append(
            _body_energy(
                cx_s[sel],
                cy_s[sel],
                cc_s[sel],
                ts,
                conf_min,
                interpolated=ci_s[sel] if ci_s is not None else None,
                vis_state=cs_s[sel] if cs_s is not None else None,
            )
        )
    if not run_ids:
        return empty, empty.copy()

    real = _lag0_windows(run_ids, times, parent, child, window_frames)
    if real.empty:
        return real, empty.copy()
    real_keys = real[["segment_id", "window_start_s"]]
    child_all = np.concatenate(child)
    bounds = np.cumsum([len(c) for c in child])[:-1]
    chance_tables = []
    for shift in _chance_shifts(len(child_all), dt, shift_step_s, max_shifts):
        shifted = np.split(np.roll(child_all, -shift), bounds)
        table = _lag0_windows(run_ids, times, parent, shifted, window_frames)
        table = table.merge(real_keys, on=["segment_id", "window_start_s"])
        if len(table) == len(real_keys):
            chance_tables.append(table.assign(shift_s=round(shift * dt, 6)))
    if not chance_tables:
        return real, empty.copy()
    chance = pd.concat(chance_tables, ignore_index=True)
    return real, chance


def compute_per_block_metrics(
    pose_df: pd.DataFrame,
    blocks: List[SessionBlock],
    parent_id: int = 0,
    child_id: int = 1,
    xcorr_window_s: float = 5.0,
    xcorr_max_lag_s: float = 2.0,
    frame_rate: float = 6.0,
) -> Dict[str, Any]:
    """Compute torso proximity and movement xcorr per block.

    Args:
        pose_df: Smoothed pose DataFrame.
        blocks: Session block definitions.
        parent_id: Parent track ID.
        child_id: Child track ID.
        xcorr_window_s: Cross-correlation window size in seconds.
        xcorr_max_lag_s: Maximum lag to search in seconds.
        frame_rate: Analysis frame rate, used for tracking coverage.

    Returns:
        Dict with keys: proximity_frames, xcorr_windows, block_stats.
    """
    all_proximity: List[pd.DataFrame] = []
    all_xcorr: List[pd.DataFrame] = []
    all_sync: List[pd.DataFrame] = []
    block_stats: List[Dict[str, Any]] = []
    precomputed_block_sync: Dict[str, Tuple[pd.DataFrame, pd.DataFrame]] = {}

    table_vis_version = _visibility_version_for_pose(pose_df)

    # Pre-pivot keypoint grids ONCE over all frames falling inside any block
    # instead of re-pivoting for every block and again for task sync chance.
    if not pose_df.empty and blocks:
        in_any_block = pd.Series(False, index=pose_df.index)
        for block in blocks:
            in_any_block |= (pose_df["timestamp_s"] >= block.start_s) & (
                pose_df["timestamp_s"] <= block.end_s
            )
        precomputed_grids = _precompute_pose_grids(
            pose_df[in_any_block], parent_id, child_id
        )
    else:
        precomputed_grids = None

    for block in blocks:
        block_pose = pose_df[
            (pose_df["timestamp_s"] >= block.start_s)
            & (pose_df["timestamp_s"] <= block.end_s)
        ].copy()

        coverage = block_coverage(block_pose, block, frame_rate, parent_id, child_id)
        if block_pose.empty:
            empty_stats: Dict[str, Any] = {"block": block.name, **coverage}
            empty_stats["quality_verdict"], empty_stats["quality_reasons"] = (
                quality_verdict(empty_stats)
            )
            empty_stats["metrics_version"] = METRICS_VERSION
            empty_stats["visibility_version"] = table_vis_version
            block_stats.append(empty_stats)
            continue

        block_dt = _frame_interval(block_pose)

        # Compute torso centroids ONCE per person per block and reuse across
        # torso proximity, movement xcorr, and movement xcorr chance.
        torso_pose = block_pose[block_pose["keypoint_name"].isin(_TORSO_KEYPOINTS)]
        parent_c = _torso_centroid(torso_pose, parent_id)
        child_c = _torso_centroid(torso_pose, child_id)

        prox = _proximity_from_centroids(
            torso_pose, parent_c, child_c, parent_id, child_id
        )
        if not prox.empty:
            prox["block"] = block.name
            all_proximity.append(prox)

        # Movement cross-correlation (real + chance reuse the same speed runs).
        runs = _speed_runs_from_centroids(
            parent_c, child_c, block_dt, xcorr_window_s, xcorr_max_lag_s
        )
        xcorr = (
            _windowed_xcorr(runs, runs.child_speed)
            if runs is not None
            else pd.DataFrame(columns=XCORR_COLUMNS)
        )
        if not xcorr.empty:
            xcorr["block"] = block.name
            all_xcorr.append(xcorr)

        # Per-block summary
        stats: Dict[str, Any] = {"block": block.name, **coverage}
        stats.update(block_body_visibility(block_pose, parent_id, child_id))
        if not prox.empty:
            dist = prox["torso_distance_px"]
            stats["proximity_mean"] = float(dist.mean())
            stats["proximity_std"] = float(dist.std())
            stats["proximity_median"] = float(dist.median())
            stats["proximity_n_frames"] = len(dist)
        if not xcorr.empty and runs is not None:
            stats["xcorr_mean"] = float(xcorr["peak_xcorr"].mean())
            stats["xcorr_std"] = float(xcorr["peak_xcorr"].std())
            stats["lag_mean_s"] = float(xcorr["peak_lag_s"].mean())
            stats["lag_std_s"] = float(xcorr["peak_lag_s"].std())
            stats["xcorr_n_windows"] = len(xcorr)
            chance = _xcorr_chance_from_runs(runs)
            if not chance.empty:
                stats["xcorr_chance_mean"] = float(chance["peak_xcorr"].mean())
                stats["xcorr_minus_chance"] = (
                    stats["xcorr_mean"] - stats["xcorr_chance_mean"]
                )
        # Whole-body movement synchrony (reusing pre-pivoted keypoint grids).
        if precomputed_grids is not None:
            block_mask = (precomputed_grids.timestamps >= block.start_s) & (
                precomputed_grids.timestamps <= block.end_s
            )
            sync, sync_chance = _movement_sync_from_grids(
                precomputed_grids, block_mask, block_dt
            )
        else:
            sync = pd.DataFrame(columns=SYNC_COLUMNS)
            sync_chance = pd.DataFrame(columns=SYNC_COLUMNS)
        precomputed_block_sync[block.name] = (sync, sync_chance)
        if not sync.empty:
            sync_with_block = sync.assign(block=block.name)
            all_sync.append(sync_with_block)
            stats["sync_mean"] = float(sync["sync_r"].mean())
            stats["sync_std"] = float(sync["sync_r"].std())
            stats["sync_n_windows"] = len(sync)
            reference = chance_summary(sync_chance)
            if reference:
                stats.update(reference)
                stats["sync_minus_chance"] = (
                    stats["sync_mean"] - stats["sync_chance_mean"]
                )
        stats["quality_verdict"], stats["quality_reasons"] = quality_verdict(stats)
        stats["metrics_version"] = METRICS_VERSION
        stats["visibility_version"] = _visibility_version_for_pose(block_pose)
        block_stats.append(stats)

    proximity_df = (
        pd.concat(all_proximity, ignore_index=True) if all_proximity else pd.DataFrame()
    )
    # Body-size distance: one ruler from all of this camera's frames.
    for stats in block_stats:
        if "proximity_n_frames" in stats:
            frames = proximity_df[proximity_df["block"] == stats["block"]]
            stats.update(body_scaled_proximity(frames, ruler_frames=proximity_df))
    xcorr_df = pd.concat(all_xcorr, ignore_index=True) if all_xcorr else pd.DataFrame()

    sync_df = pd.concat(all_sync, ignore_index=True) if all_sync else pd.DataFrame()
    task_chance = compute_task_sync_chance(
        pose_df,
        blocks,
        sync_df,
        parent_id,
        child_id,
        precomputed_grids=precomputed_grids,
        precomputed_block_sync=precomputed_block_sync,
    )

    return {
        "proximity_df": proximity_df,
        "xcorr_df": xcorr_df,
        "sync_df": sync_df,
        "block_stats": block_stats,
        "task_sync_chance": task_chance,
    }


def _window_keys(windows: pd.DataFrame) -> list[float]:
    """Sorted window start times, rounded, to compare two sets of windows."""
    if windows.empty or "window_start_s" not in windows:
        return []
    return sorted(round(float(t), 6) for t in windows["window_start_s"])


def compute_task_sync_chance(
    pose_df: pd.DataFrame,
    blocks: List[SessionBlock],
    sync_df: pd.DataFrame,
    parent_id: int = 0,
    child_id: int = 1,
    *,
    precomputed_grids: Optional[_PrecomputedPoseGrids] = None,
    precomputed_block_sync: Optional[
        Dict[str, Tuple[pd.DataFrame, pd.DataFrame]]
    ] = None,
) -> pd.DataFrame:
    """Synchrony chance level per task, over all of the task's pieces at once.

    A task split by extra-person windows (``<task>_part1``, ``_part2``, ...)
    pools the synchrony windows of every piece, so its chance level is
    computed the same way: ``compute_movement_sync`` on the frames of all the
    pieces together. The gaps between pieces keep the windows inside each
    piece, and the child's movement is shifted across the whole task, so
    every real window has a reference, including windows of a piece too short
    for a chance level of its own. For a task with one piece this is the
    piece's own chance level.

    The task's real windows must be exactly the pieces' windows; when they
    are not (pieces that touch would merge into one run), the chance level is
    left missing rather than paired with different windows.

    Args:
        pose_df: Pose DataFrame for the whole camera.
        blocks: Session blocks (pieces) for this camera.
        sync_df: Per-piece synchrony windows (``block`` column), as returned
            by ``compute_per_block_metrics``.
        parent_id: Track ID for the parent.
        child_id: Track ID for the child.
        precomputed_grids: Optional pre-pivoted keypoint grids from
            ``compute_per_block_metrics`` (avoids re-pivoting per task).
        precomputed_block_sync: Optional per-block ``(real, chance)`` map from
            ``compute_per_block_metrics`` (reused directly for 1-piece tasks).

    Returns:
        One row per task with windows: ``TASK_SYNC_CHANCE_COLUMNS``.
    """
    tasks: Dict[str, List[SessionBlock]] = {}
    for block in blocks:
        tasks.setdefault(task_name(block.name), []).append(block)
    grids = precomputed_grids
    if grids is None and not pose_df.empty and blocks:
        in_any = pd.Series(False, index=pose_df.index)
        for block in blocks:
            in_any |= (pose_df["timestamp_s"] >= block.start_s) & (
                pose_df["timestamp_s"] <= block.end_s
            )
        grids = _precompute_pose_grids(pose_df[in_any], parent_id, child_id)
    rows: List[Dict[str, Any]] = []
    for task, parts in tasks.items():
        names = [b.name for b in parts]
        if sync_df.empty or "block" not in sync_df:
            continue
        piece_windows = sync_df[sync_df["block"].isin(names)]
        if piece_windows.empty:
            continue
        if (
            len(parts) == 1
            and precomputed_block_sync is not None
            and parts[0].name in precomputed_block_sync
        ):
            real, chance = precomputed_block_sync[parts[0].name]
        elif grids is not None:
            in_task_pose = pd.Series(False, index=pose_df.index)
            in_task_grid = np.zeros(len(grids.timestamps), dtype=bool)
            for block in parts:
                in_task_pose |= (pose_df["timestamp_s"] >= block.start_s) & (
                    pose_df["timestamp_s"] <= block.end_s
                )
                in_task_grid |= (grids.timestamps >= block.start_s) & (
                    grids.timestamps <= block.end_s
                )
            task_dt = _frame_interval(pose_df[in_task_pose])
            real, chance = _movement_sync_from_grids(grids, in_task_grid, task_dt)
        else:
            real = pd.DataFrame(columns=SYNC_COLUMNS)
            chance = pd.DataFrame(columns=SYNC_COLUMNS)
        row: Dict[str, Any] = {
            "task": task,
            "parts": ";".join(names),
            "sync_n_windows": int(len(piece_windows)),
            "sync_chance_mean": float("nan"),
            "sync_chance_sd": float("nan"),
            "sync_chance_n_shifts": 0,
        }
        if _window_keys(real) == _window_keys(piece_windows):
            row.update(chance_summary(chance))
        rows.append(row)
    return pd.DataFrame(rows, columns=TASK_SYNC_CHANCE_COLUMNS)


def save_task_sync_chance(camera_dir: Path, table: pd.DataFrame) -> Path:
    """Write ``pose_metrics_task_sync_chance.csv`` (header only when empty).

    Args:
        camera_dir: Camera output folder.
        table: Output of ``compute_task_sync_chance``.

    Returns:
        The written path.
    """
    path = Path(camera_dir) / TASK_SYNC_CHANCE_CSV
    out = table if not table.empty else pd.DataFrame(columns=TASK_SYNC_CHANCE_COLUMNS)
    out.to_csv(path, index=False)
    print(f"[pose-metrics] wrote {path} ({len(out)} rows)")
    return path


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------


def _block_color(block: SessionBlock) -> str:
    """Resolve a block's plot color, honoring block.color and *_partN prefixes."""
    if block.color and block.color not in ("gray", "#999", "#999999"):
        return block.color
    base = task_name(block.name)
    return BLOCK_COLORS.get(block.name, BLOCK_COLORS.get(base, block.color or "#999"))


def _rolling_window_frames(
    timestamps: pd.Series,
    window_s: float = 3.0,
    frame_rate: Optional[float] = None,
) -> int:
    """Convert a time-based rolling window (seconds) to frames using observed FPS."""
    n = len(timestamps)
    if n <= 10:
        return 1
    if frame_rate is not None and np.isfinite(frame_rate) and frame_rate > 0:
        fps = float(frame_rate)
    else:
        ts = np.unique(timestamps.to_numpy(dtype=float))
        diffs = np.diff(ts)
        diffs = diffs[diffs > 1e-9]
        fps = (1.0 / float(np.median(diffs))) if diffs.size else 5.0
    target = max(1, int(round(window_s * fps)))
    return min(target, max(1, n // 4))


def plot_proximity(
    proximity_df: pd.DataFrame,
    blocks: List[SessionBlock],
    output_path: Path,
    frame_rate: Optional[float] = None,
) -> None:
    """Figure 1: Torso proximity — boxplot comparison + per-block time series.

    Args:
        proximity_df: Per-frame proximity with 'block' column.
        blocks: Session block definitions.
        output_path: Base path for output (without extension).
        frame_rate: Optional analysis FPS for time-based rolling window
            (inferred from timestamps when omitted).
    """
    present = set(proximity_df["block"].unique())
    shown = [b for b in blocks if b.name in present]
    block_names = [b.name for b in shown]
    n_blocks = len(block_names)
    if n_blocks == 0:
        return

    fig, axes = plt.subplots(
        1,
        n_blocks + 1,
        figsize=(4 + 3.5 * n_blocks, 4),
        gridspec_kw={"width_ratios": [1.2] + [1] * n_blocks},
    )

    # Left panel: boxplot comparison
    ax_box = axes[0]
    box_data = [
        proximity_df[proximity_df["block"] == name]["torso_distance_px"].values
        for name in block_names
    ]
    colors = [_block_color(b) for b in shown]
    bp = ax_box.boxplot(
        box_data, tick_labels=block_names, patch_artist=True, widths=0.6
    )
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)
    ax_box.set_ylabel("Torso distance (px)")
    ax_box.set_title("Per-block comparison")

    # Right panels: per-block time series
    y_max = proximity_df["torso_distance_px"].quantile(0.99)
    for i, block in enumerate(shown):
        name = block.name
        ax = axes[i + 1]
        block_data = proximity_df[proximity_df["block"] == name].sort_values(
            "timestamp_s"
        )
        color = _block_color(block)

        # Plot relative time (seconds into block)
        t_rel = block_data["timestamp_s"] - block.start_s

        ax.plot(
            t_rel,
            block_data["torso_distance_px"],
            color=color,
            alpha=0.3,
            linewidth=0.5,
        )
        # FPS-scaled rolling mean (~3 s window) for readability
        window = _rolling_window_frames(
            block_data["timestamp_s"], window_s=3.0, frame_rate=frame_rate
        )
        if window > 1:
            rolling = (
                block_data["torso_distance_px"].rolling(window, center=True).mean()
            )
            ax.plot(t_rel, rolling, color=color, linewidth=1.5)
        ax.set_ylim(0, y_max * 1.05)
        ax.set_xlabel("Time in block (s)")
        ax.set_title(name.capitalize())
        if i > 0:
            ax.set_yticklabels([])

    fig.suptitle("Parent-Child Torso Proximity", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(str(output_path) + ".png", dpi=300, bbox_inches="tight")
    fig.savefig(str(output_path) + ".svg", bbox_inches="tight")
    plt.close(fig)
    print(f"[pose-metrics] saved {output_path}.png/.svg")


def plot_synchrony(
    sync_df: pd.DataFrame,
    block_stats: List[Dict[str, Any]],
    blocks: List[SessionBlock],
    output_path: Path,
) -> None:
    """Figure 2: whole-body movement synchrony per block, against chance.

    Left: each block's mean synchrony (bar) next to its chance level (black
    line), with every 20 s window as a dot (windows overlap by half, so no
    error bars are drawn). Blocks
    with fewer than ``MIN_SYNC_WINDOWS`` windows are drawn faded and labelled,
    matching the report. Right: every window over session time, so gaps and
    drifts are visible.

    Args:
        sync_df: Per-window synchrony (``pose_metrics_sync.csv``): block,
            window_start_s, window_end_s, sync_r.
        block_stats: Per-block summaries with sync_mean, sync_chance_mean and
            sync_n_windows.
        blocks: Session block definitions (sets the order).
        output_path: Base path for output (without extension).
    """
    if sync_df.empty:
        return
    present = set(sync_df["block"].unique())
    shown = [b for b in blocks if b.name in present]
    if not shown:
        return
    stats_by_block = {s["block"]: s for s in block_stats}
    rng = np.random.default_rng(0)

    fig, (ax_bar, ax_time) = plt.subplots(
        1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1, 1.6]}
    )
    for i, block in enumerate(shown):
        color = _block_color(block)
        r = sync_df.loc[sync_df["block"] == block.name, "sync_r"].to_numpy()
        enough = len(r) >= MIN_SYNC_WINDOWS
        alpha = 0.75 if enough else 0.25
        mean = float(np.mean(r))
        # No error bars: windows overlap by half and are autocorrelated, so
        # SD / sqrt(n) would overstate the precision. The dots show the spread.
        ax_bar.bar(
            i,
            mean,
            color=color,
            alpha=alpha,
            edgecolor="black",
            linewidth=0.5,
            width=0.6,
        )
        ax_bar.scatter(
            i + rng.uniform(-0.18, 0.18, len(r)),
            r,
            s=9,
            color="black",
            alpha=0.35 if enough else 0.15,
            zorder=3,
            linewidths=0,
        )
        chance = stats_by_block.get(block.name, {}).get("sync_chance_mean")
        if chance is not None and not pd.isna(chance):
            ax_bar.hlines(
                chance, i - 0.36, i + 0.36, color="black", linewidth=2.2, zorder=4
            )
        label = f"n={len(r)}" if enough else f"n={len(r)}\ntoo few"
        ax_bar.text(
            i,
            1.02,
            label,
            ha="center",
            va="bottom",
            fontsize=9,
            transform=ax_bar.get_xaxis_transform(),
        )
        windows = sync_df[sync_df["block"] == block.name]
        mid_min = (windows["window_start_s"] + windows["window_end_s"]) / 2 / 60
        ax_time.scatter(
            mid_min,
            windows["sync_r"],
            s=14,
            color=color,
            alpha=alpha,
            label=block.name.replace("_", " "),
            linewidths=0,
        )
    ax_bar.axhline(0, color="black", linewidth=0.5)
    ax_bar.set_xticks(range(len(shown)))
    ax_bar.set_xticklabels(
        [b.name.replace("_", " ").capitalize() for b in shown],
        rotation=20 if len(shown) > 3 else 0,
    )
    ax_bar.set_ylabel("Movement synchrony (r)")
    ax_bar.set_ylim(-1, 1)
    ax_bar.set_title(
        "Per block: bar = mean, line = chance,\ndots = 20 s windows (overlapping)",
        pad=26,
        fontsize=11,
    )
    ax_time.axhline(0, color="black", linewidth=0.5)
    ax_time.set_ylim(-1, 1)
    ax_time.set_xlabel("Time in video (min)")
    ax_time.set_ylabel("Synchrony per 20 s window (r)")
    ax_time.set_title("Every window over time", pad=26, fontsize=11)
    ax_time.legend(fontsize=8, frameon=False, loc="lower right", ncol=2)
    for ax in (ax_bar, ax_time):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.suptitle(
        "Parent-child movement synchrony (whole-body movement, 20 s windows)",
        fontsize=13,
        fontweight="bold",
        y=1.03,
    )
    fig.tight_layout()
    fig.savefig(str(output_path) + ".png", dpi=300, bbox_inches="tight")
    fig.savefig(str(output_path) + ".svg", bbox_inches="tight")
    plt.close(fig)
    print(f"[pose-metrics] saved {output_path}.png/.svg")


PROXIMITY_TABLE_COLUMNS = [
    "frame_idx",
    "timestamp_s",
    "torso_distance_px",
    "parent_torso_px",
    "child_torso_px",
    "block",
]
SYNC_TABLE_COLUMNS = ["segment_id", "window_start_s", "window_end_s", "sync_r", "block"]


def save_sync_outputs(
    camera_dir: Path,
    sync_df: pd.DataFrame,
    block_stats: List[Dict[str, Any]],
    blocks: List[SessionBlock],
) -> None:
    """Write ``pose_metrics_sync.csv`` and ``pose_synchrony.png/.svg``.

    The table is always written (header only when there are no windows), so
    a rerun never leaves an earlier run's windows behind and the dashboard
    can tell a current run from an old one by the file being there. With no
    windows, an earlier synchrony figure is removed rather than left stale.

    Args:
        camera_dir: Camera output folder.
        sync_df: Per-window synchrony (may be empty).
        block_stats: Per-block summaries.
        blocks: Session blocks.
    """
    camera_dir = Path(camera_dir)
    table = sync_df if not sync_df.empty else pd.DataFrame(columns=SYNC_TABLE_COLUMNS)
    sync_path = camera_dir / "pose_metrics_sync.csv"
    table.to_csv(sync_path, index=False)
    print(f"[pose-metrics] wrote {sync_path} ({len(table)} rows)")
    if sync_df.empty:
        for suffix in (".png", ".svg"):
            (camera_dir / f"pose_synchrony{suffix}").unlink(missing_ok=True)
        return
    plot_synchrony(sync_df, block_stats, blocks, camera_dir / "pose_synchrony")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="video-pose-metrics",
        description="Compute per-block torso proximity and movement synchrony.",
    )
    parser.add_argument("--camera-dir", required=True, type=str)
    parser.add_argument("--session-config", required=True, type=str)
    parser.add_argument("--camera-id", default="camera_a", type=str)
    parser.add_argument("--pose-input", default="pose_3d_smooth.csv", type=str)
    parser.add_argument(
        "--xcorr-window",
        default=5.0,
        type=float,
        help="Cross-correlation window size in seconds.",
    )
    parser.add_argument(
        "--xcorr-max-lag", default=2.0, type=float, help="Max lag to search in seconds."
    )
    return parser


def main(argv: Optional[List[str]] = None) -> None:
    """CLI entry point."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    camera_dir = Path(args.camera_dir)
    config = load_session_config(args.session_config)
    mapping = config.get_camera_mapping(args.camera_id)
    blocks = config.blocks_for_camera(args.camera_id)

    pose_df = pd.read_csv(camera_dir / args.pose_input)
    print(f"[pose-metrics] loaded {len(pose_df)} pose rows from {args.pose_input}")

    results = compute_per_block_metrics(
        pose_df,
        blocks,
        parent_id=mapping.parent_track_id,
        child_id=mapping.child_track_id,
        xcorr_window_s=args.xcorr_window,
        xcorr_max_lag_s=args.xcorr_max_lag,
        frame_rate=config.frame_rate,
    )

    # Save CSVs (always, header-only when empty, so reruns leave nothing stale)
    prox_path = camera_dir / "pose_metrics_proximity.csv"
    prox_out = results["proximity_df"]
    if prox_out.empty:
        prox_out = pd.DataFrame(columns=PROXIMITY_TABLE_COLUMNS)
    prox_out.to_csv(prox_path, index=False)
    print(f"[pose-metrics] wrote {prox_path} ({len(prox_out)} rows)")

    xcorr_path = camera_dir / "pose_metrics_xcorr.csv"
    xcorr_out = results["xcorr_df"]
    if xcorr_out.empty:
        xcorr_out = pd.DataFrame(columns=[*XCORR_COLUMNS, "block"])
    xcorr_out.to_csv(xcorr_path, index=False)

    # Save summary JSON
    summary_path = camera_dir / "pose_metrics_summary.json"
    summary_path.write_text(
        json.dumps(results["block_stats"], indent=2), encoding="utf-8"
    )
    print(f"[pose-metrics] wrote {summary_path}")

    # Print summary table
    for stats in results["block_stats"]:
        block = stats["block"]
        prox_mean = stats.get("proximity_mean", 0)
        prox_std = stats.get("proximity_std", 0)
        sync_mean = stats.get("sync_mean", float("nan"))
        sync_chance = stats.get("sync_chance_mean", float("nan"))
        print(
            f"  {block:12s}: proximity={prox_mean:.1f} +/- {prox_std:.1f} px, "
            f"movement synchrony={sync_mean:.2f} (chance {sync_chance:.2f}), "
            f"both people tracked in {stats['coverage_both']:.0%} of the block"
            + (" (LOW: interpret with care)" if stats["low_coverage"] else "")
        )

    # Generate plots
    if not results["proximity_df"].empty:
        plot_proximity(
            results["proximity_df"],
            blocks,
            camera_dir / "pose_proximity",
            frame_rate=config.frame_rate,
        )
    else:
        for suffix in (".png", ".svg"):
            (camera_dir / f"pose_proximity{suffix}").unlink(missing_ok=True)

    save_sync_outputs(camera_dir, results["sync_df"], results["block_stats"], blocks)
    save_task_sync_chance(camera_dir, results["task_sync_chance"])


if __name__ == "__main__":
    main()

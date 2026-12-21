"""Temporal EMA smoothing and confidence-gated keypoint infill."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

try:
    import polars as pl
except Exception:  # pragma: no cover - optional fast CSV path (ImportError/CPU flags)
    pl = None  # type: ignore[assignment]

POSE_POSITION_COLUMNS = ["x_m", "y_m", "z_m"]
TRACK_POSITION_COLUMNS = ["bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2"]


def fast_read_csv(path: str | Path) -> pd.DataFrame:
    """Read a CSV via Polars when installed (12x faster, no pyarrow needed), else pandas."""
    csv_path = Path(path)
    if pl is None:
        return pd.read_csv(csv_path)
    try:
        pl_df = pl.read_csv(csv_path, infer_schema_length=10_000)
        if pl_df.height == 0:
            return pd.read_csv(csv_path)
        cols: dict[str, Any] = {}
        for col in pl_df.columns:
            series = pl_df[col]
            if series.dtype == pl.Null:
                cols[col] = np.full(pl_df.height, np.nan, dtype=np.float64)
            else:
                cols[col] = series.to_numpy()
        return pd.DataFrame(cols)
    except Exception:
        return pd.read_csv(csv_path)


def fast_write_csv(df: pd.DataFrame, path: str | Path) -> None:
    """Write a DataFrame to CSV via Polars when installed (43x faster), else pandas."""
    csv_path = Path(path)
    if pl is None or df.empty:
        df.to_csv(csv_path, index=False)
        return
    try:
        cols: dict[str, Any] = {}
        for col in df.columns:
            ser = df[col]
            arr = ser.to_numpy()
            if not isinstance(arr, np.ndarray):
                df.to_csv(csv_path, index=False)
                return
            if arr.dtype == object or pd.api.types.is_string_dtype(ser.dtype):
                if ser.isna().any():
                    vals = [None if pd.isna(v) else str(v) for v in arr.tolist()]
                    cols[col] = pl.Series(col, vals, dtype=pl.Utf8)
                else:
                    cols[col] = pl.Series(col, arr.astype(str))
            elif np.issubdtype(arr.dtype, np.floating):
                cols[col] = pl.Series(col, arr).fill_nan(None)
            else:
                cols[col] = arr
        pl.DataFrame(cols).write_csv(csv_path, null_value="")
    except Exception:
        df.to_csv(csv_path, index=False)


@dataclass
class SmoothingConfig:
    """Configuration for temporal smoothing on one camera output directory."""

    camera_dir: str
    tau: float = 0.15
    conf_threshold: float = 0.3
    conf_gate: float = 0.3
    # Longest run of low-confidence frames to infill, in seconds (time-based so
    # it is independent of the sampling rate). Converted to a frame count from
    # the observed timestamp spacing. Infilled rows are flagged in the
    # ``interpolated`` column.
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
    """Apply causal (forward-only) time-aware EMA to a 1-D array."""
    out = np.empty_like(values, dtype=float)
    out[0] = values[0]
    for i in range(1, len(values)):
        if (
            max_gap > 0
            and timestamps is not None
            and abs(timestamps[i] - timestamps[i - 1]) > max_gap
        ):
            out[i] = values[i]
        else:
            dt = (
                abs(float(timestamps[i] - timestamps[i - 1]))
                if timestamps is not None
                else 1.0
            )
            alpha = 1.0 - np.exp(-dt / tau) if tau > 0 else 1.0
            out[i] = alpha * values[i] + (1.0 - alpha) * out[i - 1]
    return out


def _apply_ema(
    values: np.ndarray,
    tau: float,
    timestamps: np.ndarray | None = None,
    max_gap: float = 0.0,
) -> np.ndarray:
    """Apply zero-phase bidirectional EMA to a 1-D array.

    Runs a forward EMA and a backward EMA, then averages the two. This
    eliminates the temporal lag inherent in causal filtering, making it
    ideal for offline post-processing.

    Uses a time constant ``tau`` (seconds) so that the effective smoothing
    adapts to the actual frame rate:

        effective_alpha = 1 - exp(-dt / tau)

    Args:
        values: Raw signal values.
        tau: Time constant in seconds. Controls smoothing strength.
            Smaller = more responsive, larger = heavier smoothing.
        timestamps: Timestamps for each value. Required for time-aware
            smoothing; if None, assumes dt=1 for every step.
        max_gap: If > 0, reset EMA when consecutive timestamp gap exceeds this.

    Returns:
        Smoothed array of same length with zero phase lag.
    """
    fwd = _apply_ema_forward(values, tau, timestamps, max_gap)
    ts_rev = timestamps[::-1].copy() if timestamps is not None else None
    bwd = _apply_ema_forward(values[::-1].copy(), tau, ts_rev, max_gap)[::-1]
    return (fwd + bwd) / 2.0


def _apply_weighted_ema_forward(
    values: np.ndarray,
    weights: np.ndarray,
    tau: float,
    timestamps: np.ndarray | None = None,
    max_gap: float = 0.0,
) -> np.ndarray:
    """Apply causal time-aware visibility-weighted EMA with zero bleed for ``w == 0``."""
    n = len(values)
    out = np.empty(n, dtype=float)
    has_state = False
    state = 0.0
    last_t = 0.0
    for i in range(n):
        val = float(values[i])
        w = float(weights[i])
        if not (np.isfinite(val) and np.isfinite(w)) or w <= 0.0:
            out[i] = val
            continue
        t_i = float(timestamps[i]) if timestamps is not None else float(i)
        if not has_state or (
            max_gap > 0
            and timestamps is not None
            and abs(t_i - last_t) > max_gap + 1e-9
        ):
            state = val
            has_state = True
        else:
            dt = abs(t_i - last_t) if timestamps is not None else 1.0
            alpha_base = 1.0 - np.exp(-dt / tau) if tau > 0 else 1.0
            alpha = min(1.0, alpha_base * w)
            state = alpha * val + (1.0 - alpha) * state
        last_t = t_i
        out[i] = state
    return out


def _apply_weighted_ema(
    values: np.ndarray,
    weights: np.ndarray,
    tau: float,
    timestamps: np.ndarray | None = None,
    max_gap: float = 0.0,
) -> np.ndarray:
    """Apply zero-phase bidirectional visibility-weighted EMA to a 1-D array."""
    if tau <= 0 or len(values) <= 1:
        return values.astype(float, copy=True)
    fwd = _apply_weighted_ema_forward(values, weights, tau, timestamps, max_gap)
    ts_rev = timestamps[::-1].copy() if timestamps is not None else None
    bwd = _apply_weighted_ema_forward(
        values[::-1].copy(), weights[::-1].copy(), tau, ts_rev, max_gap
    )[::-1]
    return (fwd + bwd) / 2.0


def _apply_weighted_ema_batched(
    values: np.ndarray,
    weights: np.ndarray,
    breaks: np.ndarray,
    tau: float,
    timestamps: np.ndarray,
) -> np.ndarray:
    """Apply zero-phase bidirectional visibility-weighted EMA across ``(T, C)`` channels.

    Mathematically identical (``0.0`` diff) to calling :func:`_apply_weighted_ema`
    independently on each segment of each channel, while vectorizing across all
    channels and precomputing ``1 - exp(-dt / tau)`` once per timestamp step.
    """
    n, c_dim = values.shape
    if tau <= 0.0 or n <= 1 or c_dim == 0:
        return values.astype(np.float64, copy=True)

    dt = np.abs(np.diff(timestamps))
    alpha_base = 1.0 - np.exp(-dt / float(tau))
    safe_vals = np.where(np.isfinite(values), values, 0.0)

    fwd = np.empty((n, c_dim), dtype=np.float64)
    state = safe_vals[0].copy()
    fwd[0] = state
    for i in range(1, n):
        v_i = safe_vals[i]
        a_i = np.minimum(1.0, alpha_base[i - 1] * weights[i])
        state = np.where(breaks[i - 1], v_i, a_i * v_i + (1.0 - a_i) * state)
        fwd[i] = state

    bwd = np.empty((n, c_dim), dtype=np.float64)
    state = safe_vals[n - 1].copy()
    bwd[n - 1] = state
    for i in range(n - 2, -1, -1):
        v_i = safe_vals[i]
        a_i = np.minimum(1.0, alpha_base[i] * weights[i])
        state = np.where(breaks[i], v_i, a_i * v_i + (1.0 - a_i) * state)
        bwd[i] = state

    return (fwd + bwd) / 2.0


def _visibility_scores(df: pd.DataFrame) -> np.ndarray:
    """Return finite visibility score array (``visibility_score`` if present else ``keypoint_confidence``)."""
    col = (
        "visibility_score"
        if "visibility_score" in df.columns
        else "keypoint_confidence"
    )
    raw = df[col].to_numpy(dtype=float)
    return np.where(np.isfinite(raw), raw, 0.0)


def _build_bbox_height_lookup(
    tracks_df: pd.DataFrame | None,
) -> Dict[int, tuple[np.ndarray, np.ndarray, float]]:
    """Build per-track sorted ``(timestamps, bbox_heights, median_height)`` lookup."""
    if tracks_df is None or tracks_df.empty:
        return {}
    required = {"track_id", "timestamp_s", "bbox_y1", "bbox_y2"}
    if not required.issubset(tracks_df.columns):
        return {}
    lookup: Dict[int, tuple[np.ndarray, np.ndarray, float]] = {}
    for track_id, tgroup in tracks_df.groupby("track_id", sort=False):
        ts = np.round(tgroup["timestamp_s"].to_numpy(dtype=float), 6)
        bh = np.maximum(
            tgroup["bbox_y2"].to_numpy(dtype=float)
            - tgroup["bbox_y1"].to_numpy(dtype=float),
            1.0,
        )
        valid = np.isfinite(ts) & np.isfinite(bh)
        if not valid.any():
            continue
        ts_v = ts[valid]
        bh_v = bh[valid]
        order = np.argsort(ts_v, kind="mergesort")
        ts_sorted = ts_v[order]
        bh_sorted = bh_v[order]
        lookup[int(track_id)] = (ts_sorted, bh_sorted, float(np.median(bh_sorted)))
    return lookup


def _lookup_bbox_heights(
    track_id: int,
    times: np.ndarray,
    lookup: Dict[int, tuple[np.ndarray, np.ndarray, float]],
    max_dt: float = 0.05,
) -> np.ndarray | None:
    """Resolve per-timestamp bbox height for ``track_id``, or None if unavailable."""
    entry = lookup.get(int(track_id))
    if entry is None or len(times) == 0:
        return None
    ts_sorted, bh_sorted, med_bh = entry
    n_tr = len(ts_sorted)
    if n_tr == 0:
        return np.full(len(times), med_bh, dtype=float)
    rounded = np.round(np.asarray(times, dtype=float), 6)
    pos = np.searchsorted(ts_sorted, rounded)
    thresh = float(max_dt) + 1e-9

    p_r = np.minimum(pos, n_tr - 1)
    dt_r = np.where(pos < n_tr, np.abs(ts_sorted[p_r] - rounded), np.inf)

    p_l = np.maximum(pos - 1, 0)
    dt_l = np.where(pos > 0, np.abs(rounded - ts_sorted[p_l]), np.inf)

    # Exact tie-breaking: right candidate wins ties, left wins only when strictly closer.
    use_l = (dt_l < dt_r) & (dt_l < thresh)
    use_r = (~use_l) & (dt_r < thresh)
    out = np.full(len(rounded), med_bh, dtype=float)
    if np.any(use_r):
        out[use_r] = bh_sorted[p_r[use_r]]
    if np.any(use_l):
        out[use_l] = bh_sorted[p_l[use_l]]
    return out


def _pose_jump_breaks(
    coords: np.ndarray,
    timestamps: np.ndarray,
    max_gap: float,
    bbox_h: np.ndarray | None = None,
    max_jump_frac: float = 0.35,
    max_jump_px: float = 90.0,
) -> np.ndarray:
    """Return boolean break mask of length ``len(coords) - 1`` between consecutive rows.

    Resets EMA on time gaps (``dt > max_gap``), non-finite coordinates, or
    abrupt spatial keypoint jumps exceeding ``max_jump_frac * bbox_h`` (when
    track scale is available) or ``max_jump_px`` fallback.
    """
    n = len(coords)
    if n < 2:
        return np.zeros(0, dtype=bool)
    breaks = np.zeros(n - 1, dtype=bool)
    if max_gap > 0:
        dt = np.abs(np.diff(timestamps))
        breaks |= dt > max_gap + 1e-9
    finite = np.all(np.isfinite(coords), axis=1)
    breaks |= (~finite[:-1]) | (~finite[1:])
    valid_pair = finite[:-1] & finite[1:]
    if valid_pair.any():
        vi = np.flatnonzero(valid_pair)
        dxy = np.hypot(
            coords[vi + 1, 0] - coords[vi, 0],
            coords[vi + 1, 1] - coords[vi, 1],
        )
        if bbox_h is not None and max_jump_frac > 0:
            ref_scale = np.maximum(np.minimum(bbox_h[vi], bbox_h[vi + 1]), 1.0)
            breaks[vi] |= dxy > max_jump_frac * ref_scale
        elif max_jump_px > 0:
            breaks[vi] |= dxy > max_jump_px
    return breaks


def smooth_pose_3d(
    pose_df: pd.DataFrame,
    tau: float = 0.15,
    max_gap: float = 1.0,
    conf_gate: float = 0.0,
    tracks_df: pd.DataFrame | None = None,
    max_jump_frac: float = 0.35,
    max_jump_px: float = 90.0,
) -> pd.DataFrame:
    """Apply zero-bleed visibility-weighted bidirectional EMA to pose positions.

    Smooths x_m, y_m, z_m independently for each (track_id, keypoint_name)
    group. Does NOT smooth confidence or visibility columns. Resets EMA state
    across time gaps (> ``max_gap``), un-infilled occluded spans, and abrupt
    spatial jumps.

    When ``conf_gate`` > 0 (using ``visibility_score`` if present, else
    ``keypoint_confidence``):
    - Visible observed rows (``score >= conf_gate`` and not ``interpolated``)
      contribute weight ``1.0`` and keep their raw positions.
    - Un-infilled occluded rows (``score < conf_gate`` and not ``interpolated``,
      or ``vis_state`` in ``{"occluded", "out_of_frame"}``) receive weight
      ``0.0``, split the EMA so they have 0.0 px influence on adjacent frames,
      and retain their original finite coordinates untouched.
    - Bridged rows (``interpolated=True`` and not occluded) are smoothly
      filtered using only valid neighbors within the same unbroken segment.

    Args:
        pose_df: DataFrame with pose_3d schema columns.
        tau: EMA time constant in seconds. Smaller = more responsive.
        max_gap: Reset EMA when timestamp gap exceeds this (seconds).
        conf_gate: Visibility/confidence threshold for gating. 0 disables gating.
        tracks_df: Optional tracks_2d DataFrame providing per-frame bbox height
            for scale-aware jump-break gating.
        max_jump_frac: Reset EMA when keypoint step exceeds this fraction of
            ``bbox_h`` (when ``tracks_df`` is provided).
        max_jump_px: Fallback spatial jump-break threshold in pixels when
            ``tracks_df`` is unavailable.

    Returns:
        Smoothed DataFrame with identical columns and row count.
    """
    if pose_df.empty:
        return pose_df.copy()

    bbox_lookup = _build_bbox_height_lookup(tracks_df)
    n_total = len(pose_df)
    ts_all = pose_df["timestamp_s"].to_numpy(dtype=np.float64)
    coords_all = pose_df[POSE_POSITION_COLUMNS].to_numpy(dtype=np.float64)
    scores_all = _visibility_scores(pose_df)
    if "interpolated" in pose_df.columns:
        is_interp_all = pose_df["interpolated"].fillna(False).astype(bool).to_numpy()
    else:
        is_interp_all = np.zeros(n_total, dtype=bool)
    if "vis_state" in pose_df.columns:
        vis_state_occ_all = (
            pose_df["vis_state"]
            .astype(str)
            .isin({"occluded", "out_of_frame"})
            .to_numpy()
        )
    else:
        vis_state_occ_all = np.zeros(n_total, dtype=bool)

    # Preserve exact groupby(["track_id", "keypoint_name"], sort=False) order,
    # sorting each group by timestamp_s.
    grouped_indices = pose_df.groupby(["track_id", "keypoint_name"], sort=False).indices
    sorted_row_chunks: list[np.ndarray] = []
    out_coords = np.empty((n_total, 3), dtype=np.float64)

    # Cache bbox height lookups per track when keypoints share identical timestamps.
    bh_cache: dict[int, tuple[np.ndarray, np.ndarray | None]] = {}
    # Batch active groups sharing the exact same timestamp vector for multi-channel EMA.
    pending_batches: list[
        tuple[
            np.ndarray,  # shared ts (T,)
            list[
                tuple[
                    int,  # out_offset
                    np.ndarray,  # coords (T, 3)
                    np.ndarray,  # weights (T,)
                    np.ndarray,  # breaks (T - 1,)
                    np.ndarray,  # write_mask (T,)
                ]
            ],
        ]
    ] = []

    cursor = 0
    for (track_id, _), raw_idx in grouped_indices.items():
        idx_arr = np.asarray(raw_idx, dtype=np.int64)
        n = len(idx_arr)
        if n > 1:
            order = np.argsort(ts_all[idx_arr], kind="mergesort")
            idx_arr = idx_arr[order]
        sorted_row_chunks.append(idx_arr)

        coords = coords_all[idx_arr]
        out_coords[cursor : cursor + n] = coords

        if n > 1 and tau > 0:
            ts = ts_all[idx_arr]
            finite_coords = np.all(np.isfinite(coords), axis=1)
            scores = scores_all[idx_arr]
            is_interp = is_interp_all[idx_arr]
            vis_state_occ = vis_state_occ_all[idx_arr]

            if conf_gate > 0:
                occluded = (
                    (~finite_coords)
                    | vis_state_occ
                    | ((scores < conf_gate) & (~is_interp))
                )
                visible = (~occluded) & (~is_interp) & (scores >= conf_gate)
                bridged = (~occluded) & is_interp
                weights = np.where(visible, 1.0, np.where(bridged, 0.25, 0.0))
            else:
                occluded = ~finite_coords
                visible = np.zeros(n, dtype=bool)
                bridged = finite_coords
                weights = np.where(finite_coords, 1.0, 0.0)

            tid_int = int(track_id)
            cached_bh = bh_cache.get(tid_int)
            if cached_bh is not None and np.array_equal(cached_bh[0], ts):
                bbox_h = cached_bh[1]
            else:
                bbox_h = _lookup_bbox_heights(tid_int, ts, bbox_lookup)
                bh_cache[tid_int] = (ts, bbox_h)

            jump_breaks = _pose_jump_breaks(
                coords,
                ts,
                max_gap=max_gap,
                bbox_h=bbox_h,
                max_jump_frac=max_jump_frac,
                max_jump_px=max_jump_px,
            )
            # Isolate every occluded frame so its coordinates never enter or
            # split-bias adjacent valid EMA segments (exact 0.0 px bleed).
            breaks = occluded[:-1] | occluded[1:]
            non_occ_pair = (~occluded[:-1]) & (~occluded[1:])
            breaks |= non_occ_pair & jump_breaks

            cut_points = [0, *(np.flatnonzero(breaks) + 1).tolist(), n]
            write_mask = np.zeros(n, dtype=bool)
            for seg_start, seg_end in zip(cut_points[:-1], cut_points[1:]):
                if seg_end - seg_start <= 1:
                    continue
                if conf_gate > 0:
                    if not visible[seg_start:seg_end].any():
                        continue
                    if not bridged[seg_start:seg_end].any():
                        continue
                    write_mask[seg_start:seg_end] = (~visible[seg_start:seg_end]) & (
                        ~occluded[seg_start:seg_end]
                    )
                else:
                    write_mask[seg_start:seg_end] = ~occluded[seg_start:seg_end]

            if write_mask.any():
                item = (cursor, coords, weights, breaks, write_mask)
                matched_batch = False
                for b_ts, b_items in pending_batches:
                    if len(b_ts) == n and np.array_equal(b_ts, ts):
                        b_items.append(item)
                        matched_batch = True
                        break
                if not matched_batch:
                    pending_batches.append((ts, [item]))

        cursor += n

    # Execute multi-channel batched EMA per shared timestamp grid.
    for b_ts, b_items in pending_batches:
        n_t = len(b_ts)
        n_grp = len(b_items)
        vals_2d = np.empty((n_t, n_grp * 3), dtype=np.float64)
        w_2d = np.empty((n_t, n_grp * 3), dtype=np.float64)
        br_2d = np.empty((n_t - 1, n_grp * 3), dtype=bool)
        for g_i, (_, coords, weights, breaks, _) in enumerate(b_items):
            c0 = g_i * 3
            vals_2d[:, c0 : c0 + 3] = coords
            w_2d[:, c0 : c0 + 3] = weights[:, None]
            br_2d[:, c0 : c0 + 3] = breaks[:, None]

        sm_2d = _apply_weighted_ema_batched(vals_2d, w_2d, br_2d, tau, b_ts)

        for g_i, (off, _, _, _, write_mask) in enumerate(b_items):
            c0 = g_i * 3
            w_idx = np.flatnonzero(write_mask)
            out_coords[off + w_idx] = sm_2d[w_idx, c0 : c0 + 3]

    all_rows = np.concatenate(sorted_row_chunks)
    result = pose_df.iloc[all_rows].reset_index(drop=True)
    result[POSE_POSITION_COLUMNS] = out_coords
    return result[pose_df.columns.tolist()]


def _bbox_jump_breaks(
    group: pd.DataFrame,
    timestamps: np.ndarray,
    max_gap: float,
    max_jump_frac: float,
) -> np.ndarray:
    """Return boolean break mask of length ``len(group) - 1`` between consecutive rows.

    A break resets bidirectional EMA on time gaps (``dt > max_gap``) or sudden
    bounding-box center/size jumps exceeding ``max_jump_frac * max(w, h)``,
    preventing smoothed bboxes from lagging behind raw high-confidence keypoints.
    """
    n = len(group)
    if n < 2:
        return np.zeros(0, dtype=bool)
    breaks = np.zeros(n - 1, dtype=bool)
    if max_gap > 0:
        dt = np.abs(np.diff(timestamps))
        breaks |= dt > max_gap + 1e-9
    if max_jump_frac > 0:
        x1 = group["bbox_x1"].to_numpy(dtype=float)
        y1 = group["bbox_y1"].to_numpy(dtype=float)
        x2 = group["bbox_x2"].to_numpy(dtype=float)
        y2 = group["bbox_y2"].to_numpy(dtype=float)
        w = np.maximum(x2 - x1, 0.0)
        h = np.maximum(y2 - y1, 0.0)
        cx = 0.5 * (x1 + x2)
        cy = 0.5 * (y1 + y2)
        ref_scale = np.maximum(
            np.minimum(np.maximum(w[:-1], h[:-1]), np.maximum(w[1:], h[1:])),
            1.0,
        )
        center_jump = np.hypot(np.diff(cx), np.diff(cy))
        size_jump = np.maximum(np.abs(np.diff(w)), np.abs(np.diff(h)))
        thresh = max_jump_frac * ref_scale
        breaks |= (center_jump > thresh) | (size_jump > thresh)
    return breaks


def smooth_tracks_2d(
    tracks_df: pd.DataFrame,
    tau: float = 0.15,
    max_gap: float = 1.0,
    max_jump_frac: float = 0.25,
) -> pd.DataFrame:
    """Apply per-track time-aware EMA smoothing to bounding box position columns.

    Smooths bbox_x1, bbox_y1, bbox_x2, bbox_y2 independently for each
    track_id group. Does NOT smooth track_confidence. Resets EMA state
    when consecutive observations are separated by more than ``max_gap``
    seconds or when the box center or dimensions jump by more than
    ``max_jump_frac * max(w, h)``.

    Args:
        tracks_df: DataFrame with tracks_2d schema columns.
        tau: EMA time constant in seconds. Smaller = more responsive.
        max_gap: Reset EMA when timestamp gap exceeds this (seconds).
        max_jump_frac: Reset EMA when bbox center or size jump exceeds this
            fraction of ``max(w, h)``. Set <= 0 to disable jump gating.

    Returns:
        Smoothed DataFrame with identical columns and row count.
    """
    if tracks_df.empty:
        return tracks_df.copy()

    groups: List[pd.DataFrame] = []
    for _, group in tracks_df.groupby("track_id", sort=False):
        group = group.copy()
        group = group.sort_values("timestamp_s").reset_index(drop=True)
        n = len(group)
        if n > 1:
            ts = group["timestamp_s"].to_numpy(dtype=float)
            breaks = _bbox_jump_breaks(group, ts, max_gap, max_jump_frac)
            cut_points = [0, *(np.flatnonzero(breaks) + 1).tolist(), n]
            for col in TRACK_POSITION_COLUMNS:
                vals = group[col].to_numpy(dtype=float, copy=True)
                out = vals.copy()
                for seg_start, seg_end in zip(cut_points[:-1], cut_points[1:]):
                    if seg_end - seg_start > 1:
                        out[seg_start:seg_end] = _apply_ema(
                            vals[seg_start:seg_end],
                            tau,
                            ts[seg_start:seg_end],
                            max_gap=0.0,
                        )
                group[col] = out
        groups.append(group)

    result = pd.concat(groups, ignore_index=True)
    return result[tracks_df.columns.tolist()]


def _run_lengths(mask: np.ndarray) -> List[int]:
    """Return lengths of consecutive True runs in a boolean array."""
    if mask.size == 0:
        return []
    runs: List[int] = []
    current = 0
    for val in mask:
        if val:
            current += 1
        else:
            if current > 0:
                runs.append(current)
            current = 0
    if current > 0:
        runs.append(current)
    return runs


def _short_run_mask(mask: np.ndarray, max_run: int) -> np.ndarray:
    """Return a mask that is True only where ``mask`` has runs <= max_run."""
    out = np.zeros_like(mask, dtype=bool)
    i = 0
    n = len(mask)
    while i < n:
        if mask[i]:
            start = i
            while i < n and mask[i]:
                i += 1
            length = i - start
            if length <= max_run:
                out[start:i] = True
        else:
            i += 1
    return out


def _despike_isolated_high_blips(
    part_times: np.ndarray,
    xy: np.ndarray,
    high_mask: np.ndarray,
    bbox_h: np.ndarray | None = None,
    blip_jump_frac: float = 0.35,
    blip_jump_px: float = 45.0,
) -> np.ndarray:
    """Demote isolated 1-frame high-score blips that jump wildly from neighbors.

    An interior frame ``k`` surrounded on both sides by low-score frames is
    rejected from ``high_mask`` if it jumps farther than ``blip_jump_frac *
    bbox_h`` (when track scale is available) or ``blip_jump_px`` from
    neighboring high-score frames (preferring non-isolated high-score anchors).
    This prevents short-run infill from stitching phantom bridges through
    sporadic 0.31 hallucinations inside long occlusions.
    """
    n_part = len(high_mask)
    if n_part < 3:
        return high_mask

    isolated = np.zeros(n_part, dtype=bool)
    for k in range(1, n_part - 1):
        if high_mask[k] and (not high_mask[k - 1]) and (not high_mask[k + 1]):
            isolated[k] = True
    if not isolated.any():
        return high_mask

    out_high = high_mask.copy()
    stable_high = high_mask & (~isolated)
    all_idx = np.arange(n_part)

    for k in np.flatnonzero(isolated):
        if stable_high.any():
            ref_idx = np.flatnonzero(stable_high)
        else:
            ref_idx = np.flatnonzero(high_mask & (all_idx != k))
        if ref_idx.size == 0:
            continue

        left_refs = ref_idx[ref_idx < k]
        right_refs = ref_idx[ref_idx > k]
        prev_ref = int(left_refs[-1]) if left_refs.size > 0 else -1
        next_ref = int(right_refs[0]) if right_refs.size > 0 else -1

        thresh = (
            float(blip_jump_frac * bbox_h[k])
            if bbox_h is not None
            else float(blip_jump_px)
        )
        xk, yk = float(xy[k, 0]), float(xy[k, 1])

        if prev_ref >= 0 and next_ref >= 0:
            d_prev = float(np.hypot(xk - xy[prev_ref, 0], yk - xy[prev_ref, 1]))
            d_next = float(np.hypot(xk - xy[next_ref, 0], yk - xy[next_ref, 1]))
            span = float(part_times[next_ref] - part_times[prev_ref])
            alpha = (
                float(part_times[k] - part_times[prev_ref]) / span
                if span > 1e-9
                else 0.5
            )
            lin_x = (1.0 - alpha) * float(xy[prev_ref, 0]) + alpha * float(
                xy[next_ref, 0]
            )
            lin_y = (1.0 - alpha) * float(xy[prev_ref, 1]) + alpha * float(
                xy[next_ref, 1]
            )
            d_lin = float(np.hypot(xk - lin_x, yk - lin_y))
            if d_prev > thresh and d_next > thresh and d_lin > thresh:
                out_high[k] = False
        elif prev_ref >= 0:
            d_prev = float(np.hypot(xk - xy[prev_ref, 0], yk - xy[prev_ref, 1]))
            if d_prev > thresh:
                out_high[k] = False
        elif next_ref >= 0:
            d_next = float(np.hypot(xk - xy[next_ref, 0], yk - xy[next_ref, 1]))
            if d_next > thresh:
                out_high[k] = False

    return out_high


def infill_low_confidence_keypoints(
    pose_df: pd.DataFrame,
    conf_threshold: float = 0.3,
    max_infill_run: int = 3,
    max_infill_gap_s: float | None = None,
    tracks_df: pd.DataFrame | None = None,
    min_edge_hold_conf: float = 0.50,
    blip_jump_frac: float = 0.35,
    blip_jump_px: float = 45.0,
    max_infill_disp_frac: float = 0.50,
    max_infill_disp_px: float | None = None,
) -> pd.DataFrame:
    """Replace low-confidence keypoint positions with interpolated neighbors.

    For each (track_id, keypoint_name) time series, rows where visibility
    (``visibility_score`` if present, else ``keypoint_confidence``) is below
    ``conf_threshold`` have their x_m, y_m, z_m replaced by linear interior
    interpolation between bracketing high-score observations, plus at most a
    1-frame adjacent edge hold when the adjacent frame has score >=
    ``min_edge_hold_conf``. Isolated 1-frame high-score blips that jump wildly
    from neighboring anchors are despiked before infill, and interior bridges
    are gated by endpoint spatial displacement. Runs longer than
    ``max_infill_run`` or exceeding ``max_infill_gap_s`` in elapsed time are
    left unchanged. Infilled rows never inflate confidence above their original
    value (always kept ``<= min(orig_conf, conf_threshold - 1e-3)``).

    Args:
        pose_df: DataFrame with pose_3d schema columns.
        conf_threshold: Visibility/confidence below which keypoints are eligible
            for infill.
        max_infill_run: Maximum consecutive low-score frames to infill.
            Runs longer than this are left as-is.
        max_infill_gap_s: Optional maximum elapsed gap (in seconds) allowed
            for an infilled run or edge hold. When supplied, stretches also
            split on any timestamp jump exceeding ``max_infill_gap_s``.
        tracks_df: Optional tracks_2d DataFrame providing per-frame bbox height
            for scale-aware blip despiking and displacement gating.
        min_edge_hold_conf: Minimum score required on the adjacent valid frame
            to allow a 1-frame boundary edge hold.
        blip_jump_frac: Blip jump rejection threshold as fraction of ``bbox_h``.
        blip_jump_px: Fallback blip jump rejection threshold in pixels.
        max_infill_disp_frac: Max endpoint displacement as fraction of
            ``bbox_h`` for interior infill.
        max_infill_disp_px: Optional explicit pixel cap on interior infill
            endpoint displacement when ``tracks_df`` is unavailable.

    Returns:
        DataFrame with infilled positions and non-inflated confidence.
    """
    if pose_df.empty:
        return pose_df.copy()

    # Always report an ``interpolated`` flag, even when the input predates the
    # interpolation stage (e.g. a direct unit-test call).
    out_columns = list(pose_df.columns)
    if "interpolated" not in out_columns:
        out_columns.append("interpolated")

    if max_infill_run <= 0 or (max_infill_gap_s is not None and max_infill_gap_s <= 0):
        unchanged = pose_df.copy()
        if "interpolated" not in unchanged.columns:
            unchanged["interpolated"] = False
        return unchanged[out_columns]

    bbox_lookup = _build_bbox_height_lookup(tracks_df)
    n_total = len(pose_df)
    ts_all = pose_df["timestamp_s"].to_numpy(dtype=np.float64)
    coords_all = pose_df[POSE_POSITION_COLUMNS].to_numpy(dtype=np.float64)
    scores_all = _visibility_scores(pose_df)
    conf_all = pose_df["keypoint_confidence"].to_numpy(dtype=np.float64)
    has_vis_score = "visibility_score" in pose_df.columns
    vis_all = (
        pose_df["visibility_score"].to_numpy(dtype=np.float64)
        if has_vis_score
        else None
    )
    has_vis_state = "vis_state" in pose_df.columns
    state_all = pose_df["vis_state"].to_numpy(dtype=object) if has_vis_state else None
    interp_all = (
        pose_df["interpolated"].fillna(False).astype(bool).to_numpy()
        if "interpolated" in pose_df.columns
        else np.zeros(n_total, dtype=bool)
    )

    out_coords = np.empty((n_total, 3), dtype=np.float64)
    out_conf = np.empty(n_total, dtype=np.float64)
    out_vis = np.empty(n_total, dtype=np.float64) if has_vis_score else None
    out_state = np.empty(n_total, dtype=object) if has_vis_state else None
    out_interp = np.empty(n_total, dtype=bool)
    sorted_row_chunks: list[np.ndarray] = []

    bh_cache: dict[int, tuple[np.ndarray, np.ndarray | None]] = {}
    capped_conf = max(0.0, conf_threshold - 1e-3)
    grouped_indices = pose_df.groupby(["track_id", "keypoint_name"], sort=False).indices

    cursor = 0
    for (track_id, _), raw_idx in grouped_indices.items():
        idx_arr = np.asarray(raw_idx, dtype=np.int64)
        n = len(idx_arr)
        if n > 1:
            order = np.argsort(ts_all[idx_arr], kind="mergesort")
            idx_arr = idx_arr[order]
        sorted_row_chunks.append(idx_arr)

        g_coords = coords_all[idx_arr].copy()
        g_conf = conf_all[idx_arr].copy()
        g_vis = vis_all[idx_arr].copy() if vis_all is not None else None
        g_state = state_all[idx_arr].copy() if state_all is not None else None
        g_interp = interp_all[idx_arr].copy()
        g_scores = scores_all[idx_arr]

        # Infill within unbroken stretches only, interpolating in time, so a
        # low-confidence keypoint is never pulled toward where the person was
        # after a gap (another block, or minutes later).
        times = ts_all[idx_arr]
        diffs = np.diff(times)
        step = float(np.median(diffs[diffs > 0])) if (diffs > 0).any() else 0.0
        gap_breaks = (
            diffs > 1.5 * step if step > 0 else np.zeros(len(diffs), dtype=bool)
        )
        if max_infill_gap_s is not None:
            gap_breaks = gap_breaks | (diffs > max_infill_gap_s + 1e-6)
        cut_pts = [0, *(np.flatnonzero(gap_breaks) + 1).tolist(), n]

        tid_int = int(track_id)
        cached_bh = bh_cache.get(tid_int)
        if cached_bh is not None and np.array_equal(cached_bh[0], times):
            group_bbox_h = cached_bh[1]
        else:
            group_bbox_h = _lookup_bbox_heights(tid_int, times, bbox_lookup)
            bh_cache[tid_int] = (times, group_bbox_h)

        for st_s, st_e in zip(cut_pts[:-1], cut_pts[1:]):
            n_part = st_e - st_s
            if n_part <= 1:
                continue
            part_times = times[st_s:st_e]
            scores = g_scores[st_s:st_e]
            coords = g_coords[st_s:st_e]
            finite_coords = np.all(np.isfinite(coords), axis=1)
            part_bbox_h = group_bbox_h[st_s:st_e] if group_bbox_h is not None else None

            high_mask = (scores >= conf_threshold) & finite_coords
            high_mask = _despike_isolated_high_blips(
                part_times,
                coords[:, :2],
                high_mask,
                bbox_h=part_bbox_h,
                blip_jump_frac=blip_jump_frac,
                blip_jump_px=blip_jump_px,
            )
            low_mask = ~high_mask
            if not (low_mask.any() and high_mask.any()):
                continue

            interior_mask = np.zeros(n_part, dtype=bool)
            edge_holds: List[tuple[int, int]] = []  # (target_pos, source_pos)
            i = 0
            while i < n_part:
                if not low_mask[i]:
                    i += 1
                    continue
                start = i
                while i < n_part and low_mask[i]:
                    i += 1
                end = i
                run_len = end - start
                if run_len > max_infill_run:
                    continue
                if start > 0 and end < n_part:
                    gap_s = float(part_times[end] - part_times[start - 1])
                    if max_infill_gap_s is not None:
                        missing_span = gap_s - step if step > 0 else gap_s
                        if missing_span > max_infill_gap_s + 1e-6:
                            continue
                    disp = float(
                        np.hypot(
                            coords[end, 0] - coords[start - 1, 0],
                            coords[end, 1] - coords[start - 1, 1],
                        )
                    )
                    if part_bbox_h is not None and max_infill_disp_frac > 0:
                        ref_bh = min(
                            float(part_bbox_h[start - 1]), float(part_bbox_h[end])
                        )
                        max_disp = max_infill_disp_frac * ref_bh
                    elif max_infill_disp_px is not None:
                        max_disp = float(max_infill_disp_px)
                    else:
                        max_disp = max(100.0, 120.0 * gap_s)
                    if disp > max_disp + 1e-6:
                        continue
                    interior_mask[start:end] = True
                elif run_len == 1 and n_part > 1:
                    src = 1 if start == 0 else n_part - 2
                    dt = abs(float(part_times[start] - part_times[src]))
                    if (
                        high_mask[src]
                        and float(scores[src]) >= min_edge_hold_conf
                        and (max_infill_gap_s is None or dt <= max_infill_gap_s + 1e-6)
                    ):
                        edge_holds.append((start, src))

            filled_mask = interior_mask.copy()
            for tgt, _ in edge_holds:
                filled_mask[tgt] = True
            if not filled_mask.any():
                continue

            for col_idx in range(3):
                raw_vals = coords[:, col_idx].copy()
                if interior_mask.any():
                    anchors = high_mask & np.isfinite(raw_vals)
                    if anchors.sum() >= 2:
                        interp_vals = np.interp(
                            part_times, part_times[anchors], raw_vals[anchors]
                        )
                        g_coords[st_s:st_e, col_idx][interior_mask] = interp_vals[
                            interior_mask
                        ]
                if edge_holds:
                    tgt_positions = [tgt for tgt, _ in edge_holds]
                    src_positions = [src for _, src in edge_holds]
                    g_coords[st_s:st_e, col_idx][tgt_positions] = raw_vals[
                        src_positions
                    ]

            # Never inflate confidence on infilled rows (0.0 stays 0.0; low-conf
            # stays <= orig_conf and always strictly below conf_threshold).
            orig_conf = g_conf[st_s:st_e][filled_mask]
            safe_conf = np.where(
                np.isfinite(orig_conf), np.maximum(0.0, orig_conf), 0.0
            )
            g_conf[st_s:st_e][filled_mask] = np.minimum(safe_conf, capped_conf)
            if g_vis is not None:
                orig_vis = g_vis[st_s:st_e][filled_mask]
                safe_vis = np.where(
                    np.isfinite(orig_vis), np.maximum(0.0, orig_vis), 0.0
                )
                g_vis[st_s:st_e][filled_mask] = np.minimum(safe_vis, capped_conf)
            if g_state is not None:
                g_state[st_s:st_e][filled_mask] = "inferred"
            g_interp[st_s:st_e][filled_mask] = True

        out_coords[cursor : cursor + n] = g_coords
        out_conf[cursor : cursor + n] = g_conf
        if out_vis is not None and g_vis is not None:
            out_vis[cursor : cursor + n] = g_vis
        if out_state is not None and g_state is not None:
            out_state[cursor : cursor + n] = g_state
        out_interp[cursor : cursor + n] = g_interp
        cursor += n

    all_rows = np.concatenate(sorted_row_chunks)
    result = pose_df.iloc[all_rows].reset_index(drop=True)
    result[POSE_POSITION_COLUMNS] = out_coords
    result["keypoint_confidence"] = out_conf
    if out_vis is not None:
        result["visibility_score"] = out_vis
    if out_state is not None:
        result["vis_state"] = out_state
    result["interpolated"] = out_interp
    return result[out_columns]


def smooth_camera_outputs(config: SmoothingConfig) -> Dict[str, object]:
    """Run infill + smoothing on a camera output directory.

    Args:
        config: Smoothing configuration.

    Returns:
        Summary dict with row counts and settings.
    """
    camera_dir = Path(config.camera_dir)
    if not camera_dir.exists():
        raise FileNotFoundError(f"camera_dir does not exist: {camera_dir}")

    pose_path = camera_dir / config.pose_input
    tracks_path = camera_dir / config.tracks_input
    if not pose_path.exists():
        raise FileNotFoundError(f"pose input not found: {pose_path}")
    if not tracks_path.exists():
        raise FileNotFoundError(f"tracks input not found: {tracks_path}")

    pose_df = fast_read_csv(pose_path)
    tracks_df = fast_read_csv(tracks_path)

    # Convert the time-based infill gap to a frame count using the observed
    # timestamp spacing, so the same wall-clock gap applies at any frame rate.
    unique_ts = np.sort(pose_df["timestamp_s"].astype(float).unique())
    median_dt = float(np.median(np.diff(unique_ts))) if unique_ts.size > 1 else 0.0
    if config.max_infill_gap_s <= 0:
        max_infill_run = 0
    elif median_dt > 0:
        max_infill_run = max(1, int(round(config.max_infill_gap_s / median_dt)))
    else:
        max_infill_run = 3

    # Infill low-confidence keypoints first, then smooth.
    pose_df = infill_low_confidence_keypoints(
        pose_df,
        config.conf_threshold,
        max_infill_run,
        max_infill_gap_s=config.max_infill_gap_s,
        tracks_df=tracks_df,
    )
    pose_smooth = smooth_pose_3d(
        pose_df,
        config.tau,
        conf_gate=config.conf_gate,
        tracks_df=tracks_df,
    )
    tracks_smooth = smooth_tracks_2d(tracks_df, config.tau)

    fast_write_csv(pose_smooth, camera_dir / config.pose_output)
    fast_write_csv(tracks_smooth, camera_dir / config.tracks_output)

    summary: Dict[str, object] = {
        "config": asdict(config),
        "tau": config.tau,
        "conf_threshold": config.conf_threshold,
        "conf_gate": config.conf_gate,
        "pose_rows": len(pose_smooth),
        "tracks_rows": len(tracks_smooth),
    }
    (camera_dir / config.summary_output).write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for video-smooth."""
    parser = argparse.ArgumentParser(
        prog="video-smooth",
        description="Apply temporal EMA smoothing and confidence-gated infill.",
    )
    parser.add_argument("--camera-dir", required=True, type=str)
    parser.add_argument("--tau", default=0.15, type=float)
    parser.add_argument("--conf-threshold", default=0.3, type=float)
    parser.add_argument(
        "--conf-gate",
        default=0.3,
        type=float,
        help="Only smooth keypoints below this confidence; high-confidence "
        "positions pass through unchanged. 0 disables gating.",
    )
    parser.add_argument(
        "--max-infill-gap-s",
        default=1.0,
        type=float,
        help="Longest run of low-confidence frames to infill, in seconds.",
    )
    parser.add_argument("--pose-input", default="pose_3d_interpolated.csv", type=str)
    parser.add_argument(
        "--tracks-input", default="tracks_2d_interpolated.csv", type=str
    )
    parser.add_argument("--pose-output", default="pose_3d_smooth.csv", type=str)
    parser.add_argument("--tracks-output", default="tracks_2d_smooth.csv", type=str)
    parser.add_argument("--summary-output", default="smoothing_summary.json", type=str)
    return parser


def main() -> None:
    """CLI entry point for video-smooth."""
    parser = build_arg_parser()
    args = parser.parse_args()
    cfg = SmoothingConfig(
        camera_dir=args.camera_dir,
        tau=args.tau,
        conf_threshold=args.conf_threshold,
        conf_gate=args.conf_gate,
        max_infill_gap_s=args.max_infill_gap_s,
        pose_input=args.pose_input,
        tracks_input=args.tracks_input,
        pose_output=args.pose_output,
        tracks_output=args.tracks_output,
        summary_output=args.summary_output,
    )
    smooth_camera_outputs(cfg)


if __name__ == "__main__":
    main()

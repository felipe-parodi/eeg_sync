"""Parent-child synchrony metrics: proximity, movement sync/xcorr, gaze categories & overlap."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator

import numpy as np
import pandas as pd

from gaze_analysis.config import (
    SessionConfig,
    add_time_range_args,
    filter_by_time_range,
    filter_heatmaps_by_time_range,
    frame_image_size,
    load_session_config,
    resolve_time_range,
)
from gaze_analysis.gaze_categories import (
    INOUT_THRESHOLD,
    MIN_CHANCE_SHIFT_S,
    build_frame_table,
    gaze_categories,
    heatmap_overlap_batch,
)
from gaze_analysis.head_bbox import extract_head_bboxes

_TORSO_KEYPOINTS = ["kp_005", "kp_006", "kp_011", "kp_012"]
TORSO_RULER_CONF_MIN = 0.5
XCORR_COLUMNS = [
    "segment_id",
    "window_start_s",
    "window_end_s",
    "peak_xcorr",
    "peak_lag_s",
]
RUN_GAP_FACTOR = 1.5
XCORR_CHANCE_SHIFT_S = 60.0
SYNC_COLUMNS = ["segment_id", "window_start_s", "window_end_s", "sync_r"]
SYNC_WINDOW_S = 20.0
SYNC_CONF_MIN = 0.3
SYNC_SHIFT_STEP_S = 10.0
SYNC_MIN_SHIFTS = 3


def _torso_subset(
    pose_df: pd.DataFrame, track_id: int, conf_min: float
) -> pd.DataFrame:
    sub = pose_df[
        (pose_df["track_id"] == track_id)
        & pose_df["keypoint_name"].isin(_TORSO_KEYPOINTS)
    ]
    if "keypoint_confidence" in sub.columns:
        sub = sub[sub["keypoint_confidence"] >= conf_min]
    finite = np.isfinite(sub["x_m"].to_numpy(float)) & np.isfinite(
        sub["y_m"].to_numpy(float)
    )
    return sub.loc[finite]


def _torso_centroid(pose_df: pd.DataFrame, track_id: int) -> pd.DataFrame:
    """Per-frame torso centroid for one person (confidence-gated)."""
    sub = _torso_subset(pose_df, track_id, SYNC_CONF_MIN)
    if sub.empty:
        return pd.DataFrame(columns=["frame_idx", "timestamp_s", "cx", "cy"])
    return (
        sub.groupby("frame_idx", sort=True)
        .agg(
            timestamp_s=("timestamp_s", "first"), cx=("x_m", "mean"), cy=("y_m", "mean")
        )
        .reset_index()
    )


def _torso_length(pose_df: pd.DataFrame, track_id: int) -> pd.DataFrame:
    """Per-frame mid-shoulder to mid-hip length when all 4 torso joints pass conf."""
    sub = _torso_subset(pose_df, track_id, TORSO_RULER_CONF_MIN)
    wide = sub.pivot_table(
        index="frame_idx", columns="keypoint_name", values=["x_m", "y_m"]
    ).dropna()
    if wide.empty or len(wide.columns) < 8:
        return pd.DataFrame({"frame_idx": [], "torso_length_px": []})
    x, y = wide["x_m"], wide["y_m"]
    dx = (x["kp_005"] + x["kp_006"] - x["kp_011"] - x["kp_012"]) / 2
    dy = (y["kp_005"] + y["kp_006"] - y["kp_011"] - y["kp_012"]) / 2
    return pd.DataFrame(
        {"frame_idx": wide.index, "torso_length_px": np.hypot(dx, dy).to_numpy()}
    )


def compute_torso_proximity(
    pose_df: pd.DataFrame, parent_track_id: int = 0, child_track_id: int = 1
) -> pd.DataFrame:
    """Per-frame Euclidean distance between parent and child torso centroids."""
    merged = _torso_centroid(pose_df, parent_track_id).merge(
        _torso_centroid(pose_df, child_track_id), on="frame_idx", suffixes=("_p", "_c")
    )
    merged["torso_distance_px"] = np.hypot(
        merged["cx_p"] - merged["cx_c"], merged["cy_p"] - merged["cy_c"]
    )
    lengths = _torso_length(pose_df, parent_track_id).merge(
        _torso_length(pose_df, child_track_id),
        on="frame_idx",
        how="outer",
        suffixes=("_p", "_c"),
    )
    merged = merged.merge(lengths, on="frame_idx", how="left")
    cols = [
        "frame_idx",
        "timestamp_s_p",
        "torso_distance_px",
        "torso_length_px_p",
        "torso_length_px_c",
    ]
    return merged[cols].rename(
        columns={
            "timestamp_s_p": "timestamp_s",
            "torso_length_px_p": "parent_torso_px",
            "torso_length_px_c": "child_torso_px",
        }
    )


def _compute_velocity(centroid_df: pd.DataFrame) -> pd.DataFrame:
    df = centroid_df.sort_values("timestamp_s").reset_index(drop=True)
    if len(df) < 3:
        return df.assign(vx=0.0, vy=0.0, speed=0.0)
    ts = df["timestamp_s"].to_numpy(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        vx = np.nan_to_num(
            np.gradient(df["cx"].to_numpy(float), ts), nan=0.0, posinf=0.0, neginf=0.0
        )
        vy = np.nan_to_num(
            np.gradient(df["cy"].to_numpy(float), ts), nan=0.0, posinf=0.0, neginf=0.0
        )
    return df.assign(vx=vx, vy=vy, speed=np.hypot(vx, vy))


def _frame_interval(pose_df: pd.DataFrame) -> float:
    diffs = np.diff(np.unique(pose_df["timestamp_s"].to_numpy(float)))
    diffs = diffs[diffs > 0]
    return float(np.median(diffs)) if len(diffs) else 0.2


def contiguous_runs(timestamps: np.ndarray, dt: float) -> np.ndarray:
    """Label contiguous runs of frames, splitting wherever a gap exceeds 1.5*dt."""
    if len(timestamps) == 0:
        return np.zeros(0, dtype=int)
    return np.concatenate(
        [[0], np.cumsum(np.diff(timestamps) > RUN_GAP_FACTOR * dt)]
    ).astype(int)


def _iter_windows(
    run_ids: list[int],
    times: list[np.ndarray],
    parent: list[np.ndarray],
    child: list[np.ndarray],
    window_frames: int,
) -> Iterator[tuple[int, float, float, np.ndarray, np.ndarray]]:
    step = max(1, window_frames // 2)
    for run_id, ts, p, c in zip(run_ids, times, parent, child):
        for s in range(0, len(ts) - window_frames + 1, step):
            e = s + window_frames
            yield run_id, float(ts[s]), float(ts[e - 1]), p[s:e], c[s:e]


def _shift_runs(series: list[np.ndarray], shift: int) -> list[np.ndarray]:
    bounds = np.cumsum([len(s) for s in series])[:-1]
    return list(np.split(np.roll(np.concatenate(series), -shift), bounds))


def _window_xcorr(
    p_win: np.ndarray, c_win: np.ndarray, max_lag_frames: int
) -> tuple[float, int]:
    pn, cn = p_win - p_win.mean(), c_win - c_win.mean()
    if np.std(pn) < 1e-8 or np.std(cn) < 1e-8:
        return 0.0, 0
    best_r, best_lag = -1.0, 0
    for lag in range(-max_lag_frames, max_lag_frames + 1):
        ps, cs = (
            (pn[: len(pn) - lag], cn[lag:])
            if lag >= 0
            else (pn[-lag:], cn[: len(cn) + lag])
        )
        if len(ps) < 2:
            continue
        r = float(np.dot(ps, cs)) / (
            np.sqrt(np.dot(ps, ps)) * np.sqrt(np.dot(cs, cs)) + 1e-12
        )
        if r > best_r:
            best_r, best_lag = r, lag
    return max(0.0, best_r), best_lag


@dataclass
class _SpeedRuns:
    run_ids: list[int]
    timestamps: list[np.ndarray]
    parent_speed: list[np.ndarray]
    child_speed: list[np.ndarray]
    dt: float
    window_frames: int
    max_lag_frames: int


def _speed_runs(
    pose_df: pd.DataFrame,
    parent_id: int,
    child_id: int,
    window_s: float,
    max_lag_s: float,
) -> _SpeedRuns | None:
    if pose_df.empty:
        return None
    both = (
        _torso_centroid(pose_df, parent_id)
        .merge(
            _torso_centroid(pose_df, child_id), on="frame_idx", suffixes=("_p", "_c")
        )
        .sort_values("timestamp_s_p")
        .reset_index(drop=True)
    )
    if both.empty:
        return None
    dt = _frame_interval(pose_df)
    max_lag = max(1, int(np.floor(max_lag_s / dt + 1e-9)))
    win = max(2 * max_lag + 1, int(round(window_s / dt)))
    runs = _SpeedRuns([], [], [], [], dt, win, max_lag)
    labels = contiguous_runs(both["timestamp_s_p"].to_numpy(float), dt)
    cols = ["frame_idx", "timestamp_s", "cx", "cy"]
    for rid in np.unique(labels):
        run = both[labels == rid]
        if len(run) < win:
            continue
        pv = _compute_velocity(
            run[["frame_idx", "timestamp_s_p", "cx_p", "cy_p"]].set_axis(cols, axis=1)
        )
        cv = _compute_velocity(
            run[["frame_idx", "timestamp_s_p", "cx_c", "cy_c"]].set_axis(cols, axis=1)
        )
        runs.run_ids.append(int(rid))
        runs.timestamps.append(pv["timestamp_s"].to_numpy(float))
        runs.parent_speed.append(pv["speed"].to_numpy(float))
        runs.child_speed.append(cv["speed"].to_numpy(float))
    return runs


def _windowed_xcorr(runs: _SpeedRuns, child_speed: list[np.ndarray]) -> pd.DataFrame:
    rows = []
    for rid, t0, t1, pw, cw in _iter_windows(
        runs.run_ids,
        runs.timestamps,
        runs.parent_speed,
        child_speed,
        runs.window_frames,
    ):
        r, lag = _window_xcorr(pw, cw, runs.max_lag_frames)
        rows.append(
            {
                "segment_id": rid,
                "window_start_s": t0,
                "window_end_s": t1,
                "peak_xcorr": r,
                "peak_lag_s": lag * runs.dt,
            }
        )
    return pd.DataFrame(rows, columns=XCORR_COLUMNS)


def compute_movement_xcorr(
    pose_df: pd.DataFrame,
    parent_track_id: int = 0,
    child_track_id: int = 1,
    window_s: float = 5.0,
    max_lag_s: float = 2.0,
) -> pd.DataFrame:
    """Compute windowed normalized cross-correlation of torso movement speed."""
    runs = _speed_runs(pose_df, parent_track_id, child_track_id, window_s, max_lag_s)
    return (
        pd.DataFrame(columns=XCORR_COLUMNS)
        if runs is None
        else _windowed_xcorr(runs, runs.child_speed)
    )


def compute_movement_xcorr_chance(
    pose_df: pd.DataFrame,
    parent_track_id: int = 0,
    child_track_id: int = 1,
    window_s: float = 5.0,
    max_lag_s: float = 2.0,
    shift_s: float = XCORR_CHANCE_SHIFT_S,
) -> pd.DataFrame:
    """Movement cross-correlation expected by chance (child speed shifted)."""
    runs = _speed_runs(pose_df, parent_track_id, child_track_id, window_s, max_lag_s)
    if runs is None or not runs.run_ids:
        return pd.DataFrame(columns=XCORR_COLUMNS)
    shift = min(
        int(round(shift_s / runs.dt)), sum(len(s) for s in runs.child_speed) // 2
    )
    return _windowed_xcorr(runs, _shift_runs(runs.child_speed, shift))


def _keypoint_arrays(
    pose_df: pd.DataFrame, track_id: int, frames: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    sub = pose_df[pose_df["track_id"] == track_id]
    names = sorted(pose_df["keypoint_name"].unique())
    return tuple(
        sub.pivot_table(
            index="frame_idx", columns="keypoint_name", values=c, aggfunc="first"
        )
        .reindex(index=frames, columns=names)
        .to_numpy(dtype=float)
        for c in ("x_m", "y_m", "keypoint_confidence")
    )


def _body_energy(
    x: np.ndarray, y: np.ndarray, conf: np.ndarray, t: np.ndarray, conf_min: float
) -> np.ndarray:
    """Mean keypoint speed per frame over confidently tracked keypoints."""
    if len(t) < 2:
        return np.full(len(t), np.nan)
    bad = ~(conf >= conf_min)
    speed = np.hypot(
        np.gradient(np.where(bad, np.nan, x), t, axis=0),
        np.gradient(np.where(bad, np.nan, y), t, axis=0),
    )
    valid = ~bad & np.isfinite(speed)
    counts = valid.sum(axis=1)
    energy = np.where(
        counts > 0,
        np.where(valid, speed, 0.0).sum(axis=1) / np.maximum(counts, 1),
        np.nan,
    )
    if not np.isfinite(energy).any():
        return np.full(len(t), np.nan)
    return np.where(
        np.isfinite(energy), energy, float(energy[np.isfinite(energy)].mean())
    )


def _lag0_windows(
    run_ids: list[int],
    times: list[np.ndarray],
    parent: list[np.ndarray],
    child: list[np.ndarray],
    window_frames: int,
) -> pd.DataFrame:
    rows = []
    for rid, t0, t1, pr, cr in _iter_windows(
        run_ids, times, parent, child, window_frames
    ):
        pw, cw = pr - pr.mean(), cr - cr.mean()
        pn, cn = float(np.sqrt(pw @ pw)), float(np.sqrt(cw @ cw))
        if not (np.isfinite(pn) and np.isfinite(cn)) or pn < 1e-6 or cn < 1e-6:
            continue
        rows.append(
            {
                "segment_id": rid,
                "window_start_s": t0,
                "window_end_s": t1,
                "sync_r": float(pw @ cw / (pn * cn)),
            }
        )
    return pd.DataFrame(rows, columns=SYNC_COLUMNS)


def _chance_shifts(n: int, dt: float, step_s: float, max_shifts: int) -> list[int]:
    """Circular shifts (in frames) >= 20 s from 0 and full turn, thinned evenly."""
    lo = int(np.ceil(MIN_CHANCE_SHIFT_S / dt - 1e-9))
    shifts = list(range(lo, n - lo + 1, max(1, int(round(step_s / dt)))))
    if len(shifts) < SYNC_MIN_SHIFTS:
        return []
    if len(shifts) > max_shifts:
        keep = np.linspace(0, len(shifts) - 1, max_shifts).round().astype(int)
        shifts = [shifts[i] for i in sorted(set(keep))]
    return shifts if len(shifts) >= SYNC_MIN_SHIFTS else []


def compute_movement_sync(
    pose_df: pd.DataFrame,
    parent_track_id: int = 0,
    child_track_id: int = 1,
    window_s: float = SYNC_WINDOW_S,
    conf_min: float = SYNC_CONF_MIN,
    shift_step_s: float = SYNC_SHIFT_STEP_S,
    max_shifts: int = 10,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Whole-body movement synchrony (20 s lag-0 r) and multi-shift chance level."""
    empty = pd.DataFrame(columns=SYNC_COLUMNS)
    if pose_df.empty:
        return empty, empty.copy()
    tracked = pose_df.groupby("track_id")["frame_idx"].apply(set)
    if parent_track_id not in tracked or child_track_id not in tracked:
        return empty, empty.copy()
    frames = np.array(sorted(tracked[parent_track_id] & tracked[child_track_id]))
    if len(frames) == 0:
        return empty, empty.copy()
    t_all = (
        pose_df.groupby("frame_idx")["timestamp_s"]
        .first()
        .reindex(frames)
        .to_numpy(float)
    )
    order = np.argsort(t_all)
    frames, t_all = frames[order], t_all[order]

    dt = _frame_interval(pose_df)
    win = max(3, int(round(window_s / dt)))
    px, py, pc = _keypoint_arrays(pose_df, parent_track_id, frames)
    cx, cy, cc = _keypoint_arrays(pose_df, child_track_id, frames)

    run_ids, times, parent, child = [], [], [], []
    labels = contiguous_runs(t_all, dt)
    for rid in np.unique(labels):
        sel = labels == rid
        if sel.sum() < win:
            continue
        ts = t_all[sel]
        run_ids.append(int(rid))
        times.append(ts)
        parent.append(_body_energy(px[sel], py[sel], pc[sel], ts, conf_min))
        child.append(_body_energy(cx[sel], cy[sel], cc[sel], ts, conf_min))
    if not run_ids:
        return empty, empty.copy()

    real = _lag0_windows(run_ids, times, parent, child, win)
    if real.empty:
        return real, empty.copy()
    real_keys = real[["segment_id", "window_start_s"]]
    chance_tables = []
    for shift in _chance_shifts(
        sum(len(c) for c in child), dt, shift_step_s, max_shifts
    ):
        tbl = _lag0_windows(
            run_ids, times, parent, _shift_runs(child, shift), win
        ).merge(real_keys, on=["segment_id", "window_start_s"])
        if len(tbl) == len(real_keys):
            chance_tables.append(tbl.assign(shift_s=round(shift * dt, 6)))
    return real, (
        pd.concat(chance_tables, ignore_index=True) if chance_tables else empty.copy()
    )


def chance_summary(chance: pd.DataFrame) -> dict:
    """Reference level from shifted windows (each shift counted equally)."""
    if chance.empty:
        return {}
    per_shift = chance.groupby("shift_s")["sync_r"].mean().dropna()
    if len(per_shift) < SYNC_MIN_SHIFTS:
        return {}
    return {
        "sync_chance_mean": float(per_shift.mean()),
        "sync_chance_sd": float(per_shift.std()),
        "sync_chance_n_shifts": int(len(per_shift)),
    }


def compute_gaze_categories(
    gaze_df: pd.DataFrame,
    head_boxes_df: pd.DataFrame,
    tracks_df: pd.DataFrame,
    image_size: tuple[int, int],
    parent_track_id: int = 0,
    child_track_id: int = 1,
) -> pd.DataFrame:
    """Classify each frame's parent-child gaze pattern."""
    frames = build_frame_table(
        gaze_df, head_boxes_df, tracks_df, image_size, parent_track_id, child_track_id
    )
    if frames.empty:
        return pd.DataFrame(columns=["frame_idx", "timestamp_s", "gaze_category"])
    return gaze_categories(frames)


def compute_gaze_convergence(
    heatmaps: np.ndarray,
    keys: list[str],
    parent_track_id: int = 0,
    child_track_id: int = 1,
    gaze_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Vectorized parent-child gaze heatmap overlap per frame (optional inout gating)."""
    p_suf, c_suf = f"_t{parent_track_id}", f"_t{child_track_id}"
    pf, cf = {}, {}
    for i, k in enumerate(keys):
        if k.endswith(p_suf):
            pf[int(k[1 : -len(p_suf)])] = i
        elif k.endswith(c_suf):
            cf[int(k[1 : -len(c_suf)])] = i
    common = sorted(set(pf) & set(cf))
    if gaze_df is not None and "inout_score" in gaze_df.columns and common:
        in_ok = {
            (int(r.frame_idx), int(r.track_id)): bool(
                np.isfinite(r.inout_score) and r.inout_score >= INOUT_THRESHOLD
            )
            for r in gaze_df[["frame_idx", "track_id", "inout_score"]].itertuples(
                index=False
            )
        }
        common = [
            f
            for f in common
            if in_ok.get((f, parent_track_id), False)
            and in_ok.get((f, child_track_id), False)
        ]
    if not common:
        return pd.DataFrame(columns=["frame_idx", "gaze_convergence_score"])
    scores = heatmap_overlap_batch(
        heatmaps[[pf[f] for f in common]], heatmaps[[cf[f] for f in common]]
    )
    return pd.DataFrame({"frame_idx": common, "gaze_convergence_score": scores})


def compute_block_summary(
    metrics_df: pd.DataFrame,
    session_config: SessionConfig,
    metric_column: str,
    camera_id: str | None = None,
) -> pd.DataFrame:
    """Compute per-block summary statistics for a metric column."""
    blocks = (
        session_config.blocks_for_camera(camera_id)
        if camera_id
        else session_config.session_blocks
    )
    rows = []
    for b in blocks:
        vals = metrics_df.loc[
            (metrics_df["timestamp_s"] >= b.start_s)
            & (metrics_df["timestamp_s"] <= b.end_s),
            metric_column,
        ].dropna()
        rows.append(
            {
                "block_name": b.name,
                "block_color": b.color,
                "mean": float(vals.mean()) if len(vals) > 0 else 0.0,
                "std": float(vals.std()) if len(vals) > 1 else 0.0,
                "median": float(vals.median()) if len(vals) > 0 else 0.0,
                "count": int(len(vals)),
            }
        )
    return pd.DataFrame(rows)


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for gaze-synchrony."""
    p = argparse.ArgumentParser(
        prog="gaze-synchrony", description="Compute parent-child synchrony metrics."
    )
    for flag, kw in (
        ("--camera-dir", {"required": True, "type": str}),
        ("--session-config", {"required": True, "type": str}),
        ("--camera-id", {"default": "camera_a", "type": str}),
        ("--pose-input", {"default": "pose_3d.csv", "type": str}),
        ("--tracks-input", {"default": "tracks_2d.csv", "type": str}),
        ("--gaze-csv", {"default": "gaze_heatmap.csv", "type": str}),
        ("--gaze-npz", {"default": "gaze_heatmaps.npz", "type": str}),
        ("--output-csv", {"default": "synchrony_metrics.csv", "type": str}),
        ("--output-json", {"default": "synchrony_summary.json", "type": str}),
    ):
        p.add_argument(flag, **kw)
    add_time_range_args(p)
    return p


def main() -> None:
    """CLI entry point for gaze-synchrony."""
    args = build_arg_parser().parse_args()
    cam_dir = Path(args.camera_dir)
    cfg = load_session_config(args.session_config)
    m = cfg.get_camera_mapping(args.camera_id)
    pid, cid = m.parent_track_id, m.child_track_id

    t0, t1 = resolve_time_range(
        cfg, args.start_s, args.end_s, args.time_block, camera_id=args.camera_id
    )
    pose_df = filter_by_time_range(pd.read_csv(cam_dir / args.pose_input), t0, t1)
    gaze_df = filter_by_time_range(pd.read_csv(cam_dir / args.gaze_csv), t0, t1)
    tracks_df = filter_by_time_range(pd.read_csv(cam_dir / args.tracks_input), t0, t1)

    npz_path = cam_dir / args.gaze_npz
    if npz_path.exists():
        npz = np.load(npz_path)
        heatmaps, hm_keys = npz["heatmaps"], list(npz["keys"])
        if (t0 > 0.0 or t1 < float("inf")) and heatmaps.size > 0:
            ts_src = pd.concat(
                [
                    pose_df[["frame_idx", "timestamp_s"]],
                    gaze_df[["frame_idx", "timestamp_s"]],
                ]
            ).drop_duplicates("frame_idx")
            heatmaps, hm_keys = filter_heatmaps_by_time_range(
                heatmaps,
                hm_keys,
                dict(zip(ts_src["frame_idx"], ts_src["timestamp_s"])),
                t0,
                t1,
            )
    else:
        heatmaps, hm_keys = np.array([]), []

    prox_df = compute_torso_proximity(pose_df, pid, cid)
    xcorr_df = compute_movement_xcorr(pose_df, pid, cid)
    xcorr_df.to_csv(cam_dir / "movement_xcorr.csv", index=False)

    img_size = frame_image_size(cam_dir, (cfg.image_width, cfg.image_height))
    gaze_cat_df = compute_gaze_categories(
        gaze_df,
        extract_head_bboxes(pose_df, tracks_df, *img_size),
        tracks_df,
        img_size,
        pid,
        cid,
    )
    conv_df = (
        compute_gaze_convergence(heatmaps, hm_keys, pid, cid, gaze_df=gaze_df)
        if heatmaps.size > 0
        else pd.DataFrame(columns=["frame_idx", "gaze_convergence_score"])
    )

    metrics = prox_df.merge(
        gaze_cat_df[["frame_idx", "timestamp_s", "gaze_category"]],
        on="frame_idx",
        how="outer",
        suffixes=("", "_g"),
    )
    metrics["timestamp_s"] = metrics["timestamp_s"].combine_first(
        metrics.pop("timestamp_s_g")
    )
    if not conv_df.empty:
        metrics = metrics.merge(conv_df, on="frame_idx", how="outer")
        metrics["timestamp_s"] = metrics["timestamp_s"].fillna(
            metrics["frame_idx"].map(
                dict(zip(gaze_df["frame_idx"], gaze_df["timestamp_s"]))
            )
        )
    metrics = metrics.sort_values("frame_idx").reset_index(drop=True)
    metrics.to_csv(cam_dir / args.output_csv, index=False)

    summary: Dict[str, Any] = {"camera_id": args.camera_id}
    if not prox_df.empty:
        summary["torso_proximity_blocks"] = compute_block_summary(
            prox_df, cfg, "torso_distance_px", args.camera_id
        ).to_dict(orient="records")
    if not xcorr_df.empty:
        summary.update(
            {
                "xcorr_windows": len(xcorr_df),
                "mean_peak_xcorr": float(xcorr_df["peak_xcorr"].mean()),
            }
        )
    if not gaze_cat_df.empty:
        summary["gaze_category_counts"] = (
            gaze_cat_df["gaze_category"].value_counts().to_dict()
        )
    if not conv_df.empty:
        summary["mean_gaze_convergence"] = float(
            conv_df["gaze_convergence_score"].mean()
        )
    (cam_dir / args.output_json).write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(f"Wrote {len(metrics)} metric rows to {cam_dir / args.output_csv}")


if __name__ == "__main__":
    main()

"""Per-block pose metrics: torso proximity and movement synchrony."""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from gaze_analysis.config import SessionBlock, load_session_config
from gaze_analysis.synchrony import (
    SYNC_COLUMNS,
    SYNC_CONF_MIN,
    SYNC_SHIFT_STEP_S,
    SYNC_WINDOW_S,
    XCORR_COLUMNS,
    _body_energy,
    _chance_shifts,
    _frame_interval,
    _keypoint_arrays,
    _lag0_windows,
    chance_summary,
    compute_movement_xcorr,
    compute_movement_xcorr_chance,
    compute_torso_proximity,
    contiguous_runs,
)
from video_analysis._common import (
    BLOCK_COLORS,
    JOURNAL_STYLE,
    block_color,
    build_cli_parser,
    plot_block_boxplot_and_timeseries,
    save_figure,
    slice_time,
    write_csv_or_empty,
    write_json,
)

LOW_COVERAGE_THRESHOLD = 0.5
MIN_VALID_SECONDS = 120.0
MIN_SYNC_WINDOWS = 10
MIN_RULER_FRAMES = 50
METRICS_VERSION = "2026-12-17"

TASK_SYNC_CHANCE_CSV = "pose_metrics_task_sync_chance.csv"
TASK_SYNC_CHANCE_COLUMNS = [
    "task",
    "parts",
    "sync_n_windows",
    "sync_chance_mean",
    "sync_chance_sd",
    "sync_chance_n_shifts",
]
PROXIMITY_TABLE_COLUMNS = [
    "frame_idx",
    "timestamp_s",
    "torso_distance_px",
    "parent_torso_px",
    "child_torso_px",
    "block",
]
SYNC_TABLE_COLUMNS = ["segment_id", "window_start_s", "window_end_s", "sync_r", "block"]
_PART_SUFFIX = re.compile(r"_part\d+$")


def task_name(block: str) -> str:
    """Task a block belongs to: the block name without a ``_partN`` suffix."""
    return _PART_SUFFIX.sub("", str(block))


def block_coverage(
    block_pose: pd.DataFrame,
    block: SessionBlock,
    frame_rate: float,
    parent_id: int = 0,
    child_id: int = 1,
) -> Dict[str, Any]:
    """Count frames in a block with parent, child, and both tracked."""
    n_blk = int(round((block.end_s - block.start_s) * frame_rate)) + 1
    times = block_pose.groupby("track_id")["timestamp_s"].apply(
        lambda t: set(np.round(t.to_numpy(float) * frame_rate).astype(int))
    )
    p_set, c_set = times.get(parent_id, set()), times.get(child_id, set())
    both_f = np.array(sorted(p_set & c_set))
    both = len(both_f)
    cov = min(1.0, both / n_blk) if n_blk > 0 else 0.0
    if both:
        runs = np.diff(np.flatnonzero(np.diff(np.r_[-10, both_f, both_f[-1] + 10]) > 1))
        n_seg, longest = int(len(runs)), float(runs.max()) / frame_rate
    else:
        n_seg, longest = 0, 0.0
    return {
        "block_start_s": block.start_s,
        "block_end_s": block.end_s,
        "block_frames": n_blk,
        "frames_with_parent": len(p_set),
        "frames_with_child": len(c_set),
        "frames_with_both": both,
        "coverage_both": round(cov, 4),
        "low_coverage": bool(cov < LOW_COVERAGE_THRESHOLD),
        "valid_seconds_both": round(both / frame_rate, 2),
        "n_segments": n_seg,
        "longest_segment_s": round(longest, 2),
    }


def _finite_or_none(value: Any) -> Optional[float]:
    try:
        n = float(value)
    except (TypeError, ValueError):
        return None
    return n if np.isfinite(n) else None


def quality_verdict(stats: Dict[str, Any]) -> Tuple[str, str]:
    """Return ``(verdict, reasons)`` for one block or task."""
    secs = _finite_or_none(stats.get("valid_seconds_both"))
    cov = _finite_or_none(stats.get("coverage_both"))
    wins = int(_finite_or_none(stats.get("sync_n_windows")) or 0)
    if secs is None or cov is None:
        return "insufficient", "how long both people were tracked is unknown"
    if secs < MIN_VALID_SECONDS:
        msg = f"both people tracked for only {secs:.0f} s (less than {MIN_VALID_SECONDS:.0f} s)"
        return "insufficient", msg
    reasons = []
    if cov < LOW_COVERAGE_THRESHOLD:
        reasons.append(f"both people tracked in only {cov:.0%} of the time")
    if wins < MIN_SYNC_WINDOWS:
        reasons.append(
            "too few unbroken 20-second stretches to measure movement synchrony"
        )
    return ("check" if reasons else "usable"), "; ".join(reasons)


def body_scaled_proximity(
    prox: pd.DataFrame, ruler_frames: Optional[pd.DataFrame] = None
) -> Dict[str, float]:
    """Torso-normalized distance: torso distance divided by camera-wide torso ruler."""
    ruler = prox if ruler_frames is None else ruler_frames
    if not {"parent_torso_px", "child_torso_px"} <= set(ruler.columns):
        return {}
    sup = int(
        min(
            ruler["parent_torso_px"].notna().sum(),
            ruler["child_torso_px"].notna().sum(),
        )
    )
    if sup < MIN_RULER_FRAMES:
        return {}
    p_med, c_med = ruler["parent_torso_px"].median(), ruler["child_torso_px"].median()
    if not (np.isfinite(p_med) and np.isfinite(c_med)) or p_med <= 0 or c_med <= 0:
        return {}
    scale = float((p_med + c_med) / 2)
    dist = prox["torso_distance_px"]
    return {
        "body_scale_px": scale,
        "body_scale_n_frames": sup,
        "proximity_scaled_mean": float(dist.mean()) / scale,
        "proximity_scaled_median": float(dist.median()) / scale,
    }


@dataclass
class _PieceSyncRuns:
    times: List[np.ndarray]
    parent: List[np.ndarray]
    child: List[np.ndarray]
    dt: float
    window_frames: int


def _extract_piece_sync_runs(
    block_pose: pd.DataFrame,
    parent_id: int,
    child_id: int,
    window_s: float = SYNC_WINDOW_S,
    conf_min: float = SYNC_CONF_MIN,
) -> Optional[_PieceSyncRuns]:
    if block_pose.empty:
        return None
    tracked = block_pose.groupby("track_id")["frame_idx"].apply(set)
    if parent_id not in tracked or child_id not in tracked:
        return None
    frames = np.array(sorted(tracked[parent_id] & tracked[child_id]))
    if len(frames) == 0:
        return None
    t_ser = block_pose.groupby("frame_idx")["timestamp_s"].first()
    t_all = t_ser.reindex(frames).to_numpy(float)
    order = np.argsort(t_all)
    frames, t_all = frames[order], t_all[order]

    dt = _frame_interval(block_pose)
    win_f = max(3, int(round(window_s / dt)))
    px, py, pc = _keypoint_arrays(block_pose, parent_id, frames)
    cx, cy, cc = _keypoint_arrays(block_pose, child_id, frames)

    times, parent, child = [], [], []
    labels = contiguous_runs(t_all, dt)
    for rid in np.unique(labels):
        sel = labels == rid
        if sel.sum() < win_f:
            continue
        ts = t_all[sel]
        times.append(ts)
        parent.append(_body_energy(px[sel], py[sel], pc[sel], ts, conf_min))
        child.append(_body_energy(cx[sel], cy[sel], cc[sel], ts, conf_min))
    return _PieceSyncRuns(times, parent, child, dt, win_f) if times else None


def _sync_from_runs(
    pieces: Sequence[Optional[_PieceSyncRuns]],
    shift_step_s: float = SYNC_SHIFT_STEP_S,
    max_shifts: int = 10,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    empty = pd.DataFrame(columns=SYNC_COLUMNS)
    valid = [p for p in pieces if p is not None and p.times]
    if not valid:
        return empty, empty.copy()
    times = [t for p in valid for t in p.times]
    parent = [a for p in valid for a in p.parent]
    child = [a for p in valid for a in p.child]
    run_ids = list(range(len(times)))
    dt, win_f = float(np.median([p.dt for p in valid])), valid[0].window_frames

    real = _lag0_windows(run_ids, times, parent, child, win_f)
    if real.empty:
        return real, empty.copy()
    keys = real[["segment_id", "window_start_s"]]
    child_all = np.concatenate(child)
    bounds = np.cumsum([len(c) for c in child])[:-1]
    tables = []
    for sh in _chance_shifts(len(child_all), dt, shift_step_s, max_shifts):
        shifted = np.split(np.roll(child_all, -sh), bounds)
        tbl = _lag0_windows(run_ids, times, parent, shifted, win_f)
        tbl = tbl.merge(keys, on=["segment_id", "window_start_s"])
        if len(tbl) == len(keys):
            tables.append(tbl.assign(shift_s=round(sh * dt, 6)))
    return (
        (real, pd.concat(tables, ignore_index=True)) if tables else (real, empty.copy())
    )


def _window_keys(windows: pd.DataFrame) -> List[float]:
    if windows.empty or "window_start_s" not in windows:
        return []
    return sorted(round(float(t), 6) for t in windows["window_start_s"])


def compute_task_sync_chance(
    pose_df: pd.DataFrame,
    blocks: List[SessionBlock],
    sync_df: pd.DataFrame,
    parent_id: int = 0,
    child_id: int = 1,
    piece_runs: Optional[Dict[str, Optional[_PieceSyncRuns]]] = None,
    piece_chances: Optional[Dict[str, Tuple[pd.DataFrame, pd.DataFrame]]] = None,
) -> pd.DataFrame:
    """Compute synchrony chance per task over all pieces without merging across boundaries."""
    tasks: Dict[str, List[SessionBlock]] = {}
    for blk in blocks:
        tasks.setdefault(task_name(blk.name), []).append(blk)
    rows: List[Dict[str, Any]] = []
    for task, parts in tasks.items():
        names = [b.name for b in parts]
        if sync_df.empty or "block" not in sync_df:
            continue
        p_win = sync_df[sync_df["block"].isin(names)]
        if p_win.empty:
            continue
        if len(parts) == 1 and piece_chances is not None and names[0] in piece_chances:
            real, chance = piece_chances[names[0]]
        else:
            runs_list = [
                (
                    piece_runs[b.name]
                    if piece_runs is not None and b.name in piece_runs
                    else _extract_piece_sync_runs(
                        slice_time(pose_df, b.start_s, b.end_s), parent_id, child_id
                    )
                )
                for b in parts
            ]
            real, chance = _sync_from_runs(runs_list)
        row: Dict[str, Any] = {
            "task": task,
            "parts": ";".join(names),
            "sync_n_windows": len(p_win),
            "sync_chance_mean": float("nan"),
            "sync_chance_sd": float("nan"),
            "sync_chance_n_shifts": 0,
        }
        if _window_keys(real) == _window_keys(p_win):
            row.update(chance_summary(chance))
        rows.append(row)
    return pd.DataFrame(rows, columns=TASK_SYNC_CHANCE_COLUMNS)


def compute_per_block_metrics(
    pose_df: pd.DataFrame,
    blocks: List[SessionBlock],
    parent_id: int = 0,
    child_id: int = 1,
    xcorr_window_s: float = 5.0,
    xcorr_max_lag_s: float = 2.0,
    frame_rate: float = 6.0,
) -> Dict[str, Any]:
    """Compute torso proximity, movement xcorr, and whole-body synchrony per block."""
    all_prox, all_xc, all_sync, stats_list = [], [], [], []
    p_runs: Dict[str, Optional[_PieceSyncRuns]] = {}
    p_ch: Dict[str, Tuple[pd.DataFrame, pd.DataFrame]] = {}

    for blk in blocks:
        bp = slice_time(pose_df, blk.start_s, blk.end_s).copy()
        st: Dict[str, Any] = {
            "block": blk.name,
            **block_coverage(bp, blk, frame_rate, parent_id, child_id),
        }
        if not bp.empty:
            prox = compute_torso_proximity(bp, parent_id, child_id)
            if not prox.empty:
                all_prox.append(prox.assign(block=blk.name))
                d = prox["torso_distance_px"]
                st["proximity_mean"] = float(d.mean())
                st["proximity_std"] = _finite_or_none(d.std())
                st["proximity_median"] = float(d.median())
                st["proximity_n_frames"] = len(d)
            xc = compute_movement_xcorr(
                bp, parent_id, child_id, xcorr_window_s, xcorr_max_lag_s
            )
            if not xc.empty:
                all_xc.append(xc.assign(block=blk.name))
                st["xcorr_mean"] = float(xc["peak_xcorr"].mean())
                st["xcorr_std"] = _finite_or_none(xc["peak_xcorr"].std())
                st["lag_mean_s"] = float(xc["peak_lag_s"].mean())
                st["lag_std_s"] = _finite_or_none(xc["peak_lag_s"].std())
                st["xcorr_n_windows"] = len(xc)
                c_xc = compute_movement_xcorr_chance(
                    bp, parent_id, child_id, xcorr_window_s, xcorr_max_lag_s
                )
                if not c_xc.empty:
                    st["xcorr_chance_mean"] = float(c_xc["peak_xcorr"].mean())
                    st["xcorr_minus_chance"] = (
                        st["xcorr_mean"] - st["xcorr_chance_mean"]
                    )
            runs = _extract_piece_sync_runs(bp, parent_id, child_id)
            p_runs[blk.name] = runs
            sync, s_ch = _sync_from_runs([runs])
            p_ch[blk.name] = (sync, s_ch)
            if not sync.empty:
                all_sync.append(sync.assign(block=blk.name))
                st["sync_mean"] = float(sync["sync_r"].mean())
                st["sync_std"] = _finite_or_none(sync["sync_r"].std())
                st["sync_n_windows"] = len(sync)
                if ref := chance_summary(s_ch):
                    st.update(ref)
                    st["sync_minus_chance"] = st["sync_mean"] - st["sync_chance_mean"]
        else:
            p_runs[blk.name] = None
        st["quality_verdict"], st["quality_reasons"] = quality_verdict(st)
        st["metrics_version"] = METRICS_VERSION
        stats_list.append(st)

    prox_df = pd.concat(all_prox, ignore_index=True) if all_prox else pd.DataFrame()
    for st in stats_list:
        if "proximity_n_frames" in st:
            sub = prox_df[prox_df["block"] == st["block"]]
            st.update(body_scaled_proximity(sub, ruler_frames=prox_df))
    xc_df = pd.concat(all_xc, ignore_index=True) if all_xc else pd.DataFrame()
    sync_df = pd.concat(all_sync, ignore_index=True) if all_sync else pd.DataFrame()
    t_ch = compute_task_sync_chance(
        pose_df, blocks, sync_df, parent_id, child_id, p_runs, p_ch
    )
    return {
        "proximity_df": prox_df,
        "xcorr_df": xc_df,
        "sync_df": sync_df,
        "block_stats": stats_list,
        "task_sync_chance": t_ch,
    }


def save_task_sync_chance(camera_dir: Path, table: pd.DataFrame) -> Path:
    """Write ``pose_metrics_task_sync_chance.csv`` (header only when empty)."""
    path = Path(camera_dir) / TASK_SYNC_CHANCE_CSV
    write_csv_or_empty(table, path, TASK_SYNC_CHANCE_COLUMNS)
    return path


def plot_proximity(
    proximity_df: pd.DataFrame, blocks: List[SessionBlock], output_path: Path
) -> None:
    """Figure 1: Torso proximity — boxplot comparison + per-block time series."""
    plot_block_boxplot_and_timeseries(
        proximity_df,
        blocks,
        "torso_distance_px",
        "Torso distance (px)",
        "Parent-Child Torso Proximity",
        output_path,
        "pose-metrics",
        rolling_s=3.0,
    )


def plot_synchrony(
    sync_df: pd.DataFrame,
    block_stats: List[Dict[str, Any]],
    blocks: List[SessionBlock],
    output_path: Path,
) -> None:
    """Figure 2: whole-body movement synchrony per block, against chance."""
    if sync_df.empty:
        return
    present = set(sync_df["block"].unique())
    shown = [b for b in blocks if b.name in present]
    if not shown:
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    by_blk = {s["block"]: s for s in block_stats}
    rng = np.random.default_rng(0)
    with plt.rc_context(JOURNAL_STYLE):
        kw = {"width_ratios": [1, 1.6]}
        fig, (ax_b, ax_t) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw=kw)
        for i, blk in enumerate(shown):
            col = block_color(blk)
            r = sync_df.loc[sync_df["block"] == blk.name, "sync_r"].to_numpy()
            ok = len(r) >= MIN_SYNC_WINDOWS
            al = 0.75 if ok else 0.25
            ax_b.bar(
                i,
                float(np.mean(r)),
                color=col,
                alpha=al,
                edgecolor="black",
                linewidth=0.5,
                width=0.6,
            )
            jit = i + rng.uniform(-0.18, 0.18, len(r))
            ax_b.scatter(
                jit,
                r,
                s=9,
                color="black",
                alpha=0.35 if ok else 0.15,
                zorder=3,
                linewidths=0,
            )
            ch = by_blk.get(blk.name, {}).get("sync_chance_mean")
            if ch is not None and not pd.isna(ch):
                ax_b.hlines(
                    ch, i - 0.36, i + 0.36, color="black", linewidth=2.2, zorder=4
                )
            lbl = f"n={len(r)}" if ok else f"n={len(r)}\ntoo few"
            ax_b.text(
                i,
                1.02,
                lbl,
                ha="center",
                va="bottom",
                fontsize=9,
                transform=ax_b.get_xaxis_transform(),
            )
            win = sync_df[sync_df["block"] == blk.name]
            mid = (win["window_start_s"] + win["window_end_s"]) / 120.0
            ax_t.scatter(
                mid,
                win["sync_r"],
                s=14,
                color=col,
                alpha=al,
                label=blk.name.replace("_", " "),
                linewidths=0,
            )

        ax_b.axhline(0, color="black", linewidth=0.5)
        ax_b.set_xticks(range(len(shown)))
        xlabels = [b.name.replace("_", " ").capitalize() for b in shown]
        ax_b.set_xticklabels(xlabels, rotation=20 if len(shown) > 3 else 0)
        ax_b.set(ylabel="Movement synchrony (r)", ylim=(-1, 1))
        ax_b.set_title(
            "Per block: bar = mean, line = chance,\ndots = 20 s windows (overlapping)",
            pad=26,
            fontsize=11,
        )
        ax_t.axhline(0, color="black", linewidth=0.5)
        ax_t.set(
            ylim=(-1, 1),
            xlabel="Time in video (min)",
            ylabel="Synchrony per 20 s window (r)",
        )
        ax_t.set_title("Every window over time", pad=26, fontsize=11)
        ax_t.legend(fontsize=8, frameon=False, loc="lower right", ncol=2)
        title = "Parent-child movement synchrony (whole-body movement, 20 s windows)"
        fig.suptitle(title, fontsize=13, fontweight="bold", y=1.03)
        fig.tight_layout()
        save_figure(fig, output_path, "pose-metrics")


def save_sync_outputs(
    camera_dir: Path,
    sync_df: pd.DataFrame,
    block_stats: List[Dict[str, Any]],
    blocks: List[SessionBlock],
) -> None:
    """Write ``pose_metrics_sync.csv`` and ``pose_synchrony.png/.svg`` (cleaning stale files)."""
    cdir = Path(camera_dir)
    write_csv_or_empty(sync_df, cdir / "pose_metrics_sync.csv", SYNC_TABLE_COLUMNS)
    if sync_df.empty:
        for suf in (".png", ".svg"):
            (cdir / f"pose_synchrony{suf}").unlink(missing_ok=True)
    else:
        plot_synchrony(sync_df, block_stats, blocks, cdir / "pose_synchrony")


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser."""
    specs = [
        ("--camera-dir", str),
        ("--session-config", str),
        ("--camera-id", "camera_a", str),
        ("--pose-input", "pose_3d_smooth.csv", str),
        ("--xcorr-window", 5.0, float),
        ("--xcorr-max-lag", 2.0, float),
    ]
    return build_cli_parser(
        "video-pose-metrics", "Compute per-block pose metrics.", specs
    )


def main() -> None:
    """CLI entry point."""
    a = build_arg_parser().parse_args()
    cdir = Path(a.camera_dir)
    cfg = load_session_config(a.session_config)
    mp, blocks = cfg.get_camera_mapping(a.camera_id), cfg.blocks_for_camera(a.camera_id)
    res = compute_per_block_metrics(
        pd.read_csv(cdir / a.pose_input),
        blocks,
        mp.parent_track_id,
        mp.child_track_id,
        a.xcorr_window,
        a.xcorr_max_lag,
        cfg.frame_rate,
    )
    prox = res["proximity_df"]
    write_csv_or_empty(
        prox, cdir / "pose_metrics_proximity.csv", PROXIMITY_TABLE_COLUMNS
    )
    write_csv_or_empty(
        res["xcorr_df"], cdir / "pose_metrics_xcorr.csv", [*XCORR_COLUMNS, "block"]
    )
    write_json(cdir / "pose_metrics_summary.json", res["block_stats"])
    if not prox.empty:
        plot_proximity(prox, blocks, cdir / "pose_proximity")
    else:
        for suf in (".png", ".svg"):
            (cdir / f"pose_proximity{suf}").unlink(missing_ok=True)
    save_sync_outputs(cdir, res["sync_df"], res["block_stats"], blocks)
    save_task_sync_chance(cdir, res["task_sync_chance"])


__all__ = [
    "BLOCK_COLORS",
    "LOW_COVERAGE_THRESHOLD",
    "METRICS_VERSION",
    "MIN_RULER_FRAMES",
    "MIN_SYNC_WINDOWS",
    "MIN_VALID_SECONDS",
    "PROXIMITY_TABLE_COLUMNS",
    "SYNC_TABLE_COLUMNS",
    "TASK_SYNC_CHANCE_COLUMNS",
    "TASK_SYNC_CHANCE_CSV",
    "block_coverage",
    "body_scaled_proximity",
    "build_arg_parser",
    "compute_per_block_metrics",
    "compute_task_sync_chance",
    "main",
    "plot_proximity",
    "plot_synchrony",
    "quality_verdict",
    "save_sync_outputs",
    "save_task_sync_chance",
    "task_name",
]

if __name__ == "__main__":
    main()

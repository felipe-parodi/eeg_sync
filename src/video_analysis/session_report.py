"""Per-session metrics table and one-page HTML report.

Gathers the per-camera summaries written by the metrics steps
(``pose_metrics_summary.json``, ``gaze_metrics_summary.json``,
``two_person_summary.json``) into one tidy table with one row per camera and
analysis block, and renders a self-contained ``report.html`` next to it.
``build_all_sessions_table`` stacks every session's table so a whole study can
be loaded into stats software as a single file.

CLI:
    python -m video_analysis.session_report --session-dir data/output/1010 \\
        --all-sessions-root data/output
"""

from __future__ import annotations

import argparse
import html
import json
import os
import re
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from gaze_analysis.config import SessionConfig, load_session_config
from video_analysis.pose_metrics import (  # noqa: F401 (re-exported names)
    METRICS_VERSION,
    MIN_SYNC_WINDOWS,
    TASK_SYNC_CHANCE_CSV,
    VIS_DIAGNOSTIC_COLUMNS,
    body_scaled_proximity,
    quality_verdict,
    task_name,
)

SESSION_METRICS_CSV = "session_metrics.csv"
ALL_SESSIONS_CSV = "all_sessions_metrics.csv"
REPORT_HTML = "report.html"
TASK_METRICS_CSV = "task_metrics.csv"
# The version is defined in pose_metrics and stored with each block's metrics;
# summaries written before it was stored carry UNSTAMPED_METRICS_VERSION.
UNSTAMPED_METRICS_VERSION = "2026-11-16 or earlier"
LEGACY_METRICS_VERSION = "before-2026-11-16"
ALL_SESSIONS_TASK_CSV = "all_sessions_task_metrics.csv"
TASK_LEAD_COLUMNS = ["session_id", "camera_id", "task"]

# Leading columns, in order; any other metric columns follow.
LEAD_COLUMNS = [
    "session_id",
    "camera_id",
    "block",
    "block_start_s",
    "block_end_s",
    "block_frames",
    "coverage_both",
    "low_coverage",
]

FIGURES = [
    ("pose_proximity.png", "Distance between parent and child over time"),
    ("pose_synchrony.png", "Movement synchrony over time"),
    ("synchrony_dashboard.png", "Gaze and synchrony dashboard"),
    ("gaze_categories.png", "Gaze categories per block"),
    ("gaze_convergence.png", "Gaze convergence per block"),
]


def _read_json(path: Path) -> Any:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _camera_dirs(session_dir: Path) -> list[Path]:
    return sorted(
        p
        for p in session_dir.glob("camera_*")
        if p.is_dir() and (p / "pose_metrics_summary.json").exists()
    )


def collect_session_rows(session_dir: Path) -> pd.DataFrame:
    """Build the tidy metrics table for one session.

    Args:
        session_dir: ``data/output/<session_id>``.

    Returns:
        One row per camera and analysis block. Pose metrics keep their names,
        gaze metrics are prefixed ``gaze_`` and whole-camera tracking stats
        ``tracking_``.
    """
    session_dir = Path(session_dir)
    rows: list[dict[str, Any]] = []
    for camera_dir in _camera_dirs(session_dir):
        pose_blocks = _read_json(camera_dir / "pose_metrics_summary.json") or []
        gaze_blocks = {
            item["block"]: item
            for item in _read_json(camera_dir / "gaze_metrics_summary.json") or []
        }
        tracking = _read_json(camera_dir / "two_person_summary.json") or {}
        # Guard against legacy summaries that recorded duplicate entries for
        # the same block name (e.g. 4-block summaries with a duplicated block):
        # keep one row per (camera_id, block), preferring the entry with more
        # both-tracked frames (ties keep the later entry, matching gaze_blocks).
        dedup_pose_blocks: dict[str, dict[str, Any]] = {}
        for block_stats in pose_blocks:
            bname = str(block_stats["block"])
            prev = dedup_pose_blocks.get(bname)
            if prev is None:
                dedup_pose_blocks[bname] = block_stats
            else:
                prev_both = int(prev.get("frames_with_both") or 0)
                curr_both = int(block_stats.get("frames_with_both") or 0)
                if curr_both >= prev_both:
                    dedup_pose_blocks[bname] = block_stats
        for block_stats in dedup_pose_blocks.values():
            row: dict[str, Any] = {
                "session_id": session_dir.name,
                "camera_id": camera_dir.name,
            }
            row.update(block_stats)
            for key, value in gaze_blocks.get(block_stats["block"], {}).items():
                if key != "block":
                    row[f"gaze_{key}"] = value
            for key, value in tracking.items():
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    row[f"tracking_{key}"] = value
            rows.append(row)
    table = pd.DataFrame(rows)
    if table.empty:
        return table
    lead = [c for c in LEAD_COLUMNS if c in table.columns]
    return table[lead + [c for c in table.columns if c not in lead]]


def _task_chance(
    table: pd.DataFrame, task: str, names: list[str], n_windows: int
) -> dict[str, Any] | None:
    """The task's own chance level from ``pose_metrics_task_sync_chance.csv``.

    Used only when the row was made from exactly these pieces and windows
    (a file from an earlier run with other pieces is ignored).

    Args:
        table: The camera's task chance table (may be empty).
        task: Task name.
        names: The task's pieces, in order.
        n_windows: The task's pooled window count.

    Returns:
        ``sync_chance_mean``, ``sync_chance_sd`` and ``sync_chance_n_shifts``,
        or None when there is no matching, finite chance level.
    """
    if table.empty or not {"task", "parts", "sync_chance_mean"} <= set(table):
        return None
    match = table[(table["task"].astype(str) == task)]
    match = match[match["parts"].astype(str) == ";".join(names)]
    if "sync_n_windows" in match:
        n_win = pd.to_numeric(match["sync_n_windows"], errors="coerce")
        match = match[n_win == n_windows]
    if len(match) != 1:
        return None
    row = match.iloc[0]
    chance = pd.to_numeric(pd.Series([row["sync_chance_mean"]]), errors="coerce")[0]
    if _is_missing(chance):
        return None
    found: dict[str, Any] = {"sync_chance_mean": float(chance)}
    if "sync_chance_sd" in row and pd.notna(row["sync_chance_sd"]):
        found["sync_chance_sd"] = float(row["sync_chance_sd"])
    if "sync_chance_n_shifts" in row and pd.notna(row["sync_chance_n_shifts"]):
        found["sync_chance_n_shifts"] = int(row["sync_chance_n_shifts"])
    return found


def _weighted_mean(values: pd.Series, weights: pd.Series) -> float:
    vals = pd.to_numeric(values, errors="coerce")
    wts = pd.to_numeric(weights, errors="coerce")
    keep = vals.notna() & np.isfinite(vals) & wts.notna() & np.isfinite(wts) & (wts > 0)
    if not keep.any():
        return float("nan")
    return float((vals[keep] * wts[keep]).sum() / wts[keep].sum())


def _read_csv(path: Path, **kwargs: Any) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    try:
        return pd.read_csv(path, **kwargs)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def _merge_intervals(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Merge overlapping or touching ``(start, end)`` intervals."""
    clean = sorted((s, e) for s, e in intervals if e > s)
    if not clean:
        return []
    merged: list[tuple[float, float]] = [clean[0]]
    for s, e in clean[1:]:
        prev_s, prev_e = merged[-1]
        if s <= prev_e:
            merged[-1] = (prev_s, max(prev_e, e))
        else:
            merged.append((s, e))
    return merged


def _interval_overlap(
    a_list: list[tuple[float, float]], b_list: list[tuple[float, float]]
) -> float:
    """Total overlap duration between two lists of disjoint intervals."""
    total = 0.0
    for a_s, a_e in a_list:
        for b_s, b_e in b_list:
            lo = max(a_s, b_s)
            hi = min(a_e, b_e)
            if hi > lo:
                total += hi - lo
    return total


def _load_optional_session_config(
    session_dir: Path, session_config_path: Path | None = None
) -> SessionConfig | None:
    """Load session_config.json when present next to the session or passed in."""
    path = (
        Path(session_config_path)
        if session_config_path is not None
        else Path(session_dir) / "session_config.json"
    )
    if not path.is_file():
        return None
    try:
        return load_session_config(path)
    except Exception:
        return None


def _excluded_seconds_for_task(
    session_config: SessionConfig | None,
    camera_id: str,
    task: str,
    task_start_s: float,
    task_end_s: float,
    active_duration_s: float,
) -> float | None:
    """Compute seconds cut out of a task by extra-person exclusions, if stored."""
    if session_config is None:
        return None
    input_blocks = session_config.input_blocks_for_camera(camera_id)
    exclusions = session_config.extra_person_windows_for_camera(camera_id)
    if not input_blocks and not exclusions:
        return None
    matching_inputs = [
        (float(b.start_s), float(b.end_s))
        for b in input_blocks
        if task_name(b.name) == task
    ]
    if matching_inputs:
        task_intervals = _merge_intervals(matching_inputs)
    else:
        task_intervals = _merge_intervals([(task_start_s, task_end_s)])
    if exclusions:
        excl_intervals = _merge_intervals(
            [(float(w.start_s), float(w.end_s)) for w in exclusions]
        )
        excluded = _interval_overlap(task_intervals, excl_intervals)
    elif matching_inputs:
        original_s = sum(e - s for s, e in task_intervals)
        excluded = max(0.0, original_s - active_duration_s)
    else:
        excluded = 0.0
    return round(float(excluded), 2)


def collect_task_rows(
    session_dir: Path,
    session_config_path: Path | None = None,
) -> pd.DataFrame:
    """One row per camera and task, rejoining blocks split by extra-person windows.

    Parts ``<task>_part1``, ``<task>_part2``, ... are pooled, not averaged:

    - distance: mean, median and sd recomputed from the per-frame file
      (``pose_metrics_proximity.csv``), so a median is never an average of
      part medians;
    - movement synchrony: the 20 s windows of all parts pooled
      (``pose_metrics_sync.csv``); windows never cross the gaps between
      parts. The chance level is the task's own, computed over all parts at
      once (``pose_metrics_task_sync_chance.csv``). Outputs made before that
      file existed fall back to the parts' chance levels weighted by their
      window counts, left missing when a part with windows has none;
    - gaze shares, their chance levels and convergence: weighted by each
      part's gaze frame count;
    - coverage: frame counts summed.

    Args:
        session_dir: ``data/output/<session_id>``.
        session_config_path: Optional path to ``session_config.json`` (defaults
            to ``<session_dir>/session_config.json`` when present) used to
            report ``excluded_seconds`` from ``input_blocks_by_camera`` and
            ``extra_person_windows_by_camera``.

    Returns:
        Task table (empty with schema headers if the session has no metrics).
    """
    session_dir = Path(session_dir)
    blocks = collect_session_rows(session_dir)
    if blocks.empty:
        return pd.DataFrame(columns=TASK_LEAD_COLUMNS)
    session_config = _load_optional_session_config(session_dir, session_config_path)
    blocks = blocks.assign(task=blocks["block"].map(task_name))
    rows: list[dict[str, Any]] = []
    for (camera_id, task), parts in blocks.groupby(["camera_id", "task"], sort=False):
        camera_dir = session_dir / str(camera_id)
        names = list(parts["block"])
        task_start_s = float(parts["block_start_s"].min())
        task_end_s = float(parts["block_end_s"].max())
        duration_s = float((parts["block_end_s"] - parts["block_start_s"]).sum())
        row: dict[str, Any] = {
            "session_id": session_dir.name,
            "camera_id": camera_id,
            "task": task,
            "n_parts": len(names),
            "parts": ";".join(names),
            "task_start_s": task_start_s,
            "task_end_s": task_end_s,
            "duration_s": duration_s,
        }
        excluded_s = _excluded_seconds_for_task(
            session_config,
            str(camera_id),
            str(task),
            task_start_s,
            task_end_s,
            duration_s,
        )
        if excluded_s is not None:
            row["excluded_seconds"] = excluded_s
        for col in ("block_frames", "frames_with_both", "n_segments"):
            if col in parts:
                row[col] = int(parts[col].fillna(0).sum())
        if row.get("block_frames"):
            row["coverage_both"] = min(
                1.0, row.get("frames_with_both", 0) / row["block_frames"]
            )
        if "valid_seconds_both" in parts:
            row["valid_seconds_both"] = float(
                parts["valid_seconds_both"].fillna(0).sum()
            )
        if "longest_segment_s" in parts:
            row["longest_segment_s"] = float(parts["longest_segment_s"].max())

        # Pool additive per-region visibility diagnostics weighted by both-tracked frames.
        if "frames_with_both" in parts:
            vis_weight = pd.to_numeric(parts["frames_with_both"], errors="coerce")
        elif "block_frames" in parts:
            vis_weight = pd.to_numeric(parts["block_frames"], errors="coerce")
        else:
            vis_weight = pd.Series(1.0, index=parts.index)
        if not (vis_weight.fillna(0) > 0).any():
            vis_weight = pd.Series(1.0, index=parts.index)
        for col in VIS_DIAGNOSTIC_COLUMNS:
            if col in parts.columns and parts[col].notna().any():
                val = _weighted_mean(
                    pd.to_numeric(parts[col], errors="coerce"), vis_weight
                )
                if not _is_missing(val):
                    row[col] = round(float(val), 4)

        prox = _read_csv(
            camera_dir / "pose_metrics_proximity.csv", dtype={"block": str}
        )
        if not prox.empty and "block" in prox:
            task_prox = prox.loc[prox["block"].isin(names)]
            dist = task_prox["torso_distance_px"]
            if len(dist):
                row["proximity_mean"] = float(dist.mean())
                row["proximity_median"] = float(dist.median())
                row["proximity_std"] = float(dist.std())
                row["proximity_n_frames"] = int(len(dist))
                # One ruler per camera (all its frames), as in pose_metrics.
                row.update(body_scaled_proximity(task_prox, ruler_frames=prox))

        sync = _read_csv(camera_dir / "pose_metrics_sync.csv", dtype={"block": str})
        if not sync.empty and "block" in sync:
            windows = sync.loc[sync["block"].isin(names), "sync_r"]
            if len(windows):
                row["sync_mean"] = float(windows.mean())
                row["sync_std"] = float(windows.std())
                row["sync_n_windows"] = int(len(windows))
                row["sync_chance_mean"] = float("nan")
                row["sync_minus_chance"] = float("nan")
                own = _task_chance(
                    _read_csv(camera_dir / TASK_SYNC_CHANCE_CSV, dtype={"block": str}),
                    str(task),
                    names,
                    row["sync_n_windows"],
                )
                if own is not None:
                    row.update(own)
                    row["sync_minus_chance"] = (
                        row["sync_mean"] - own["sync_chance_mean"]
                    )
                # Older outputs: chance weighted by each part's windows, only
                # when every part with windows has one; otherwise the
                # subtraction would mix supports, so leave it missing.
                elif {"sync_chance_mean", "sync_n_windows"} <= set(parts.columns):
                    n_win = pd.to_numeric(parts["sync_n_windows"], errors="coerce")
                    with_windows = parts[n_win.fillna(0) > 0]
                    if with_windows["sync_chance_mean"].notna().all():
                        chance = _weighted_mean(
                            with_windows["sync_chance_mean"],
                            with_windows["sync_n_windows"],
                        )
                        row["sync_chance_mean"] = chance
                        row["sync_minus_chance"] = row["sync_mean"] - chance

        if "gaze_n_frames" in parts:
            weight = pd.to_numeric(parts["gaze_n_frames"], errors="coerce")
            row["gaze_n_frames"] = int(weight.fillna(0).sum())
            chance_weight_base = (
                pd.to_numeric(parts["gaze_chance_n_frames"], errors="coerce")
                if "gaze_chance_n_frames" in parts
                else weight
            )
            chance_cols = [
                col
                for col in parts.columns
                if col.startswith("gaze_") and col.endswith("_chance_pct")
            ]
            obs_cols = [
                col
                for col in parts.columns
                if col.startswith("gaze_")
                and col.endswith("_pct")
                and not col.endswith("_chance_pct")
            ]
            for col in obs_cols:
                row[col] = _weighted_mean(parts[col], weight)
            if chance_cols:
                # Short parts (< 40 s) have no gaze chance baseline; pool
                # chance shares strictly over parts with finite chance values
                # weighted by their valid chance frames, and record that support.
                valid_chance_any = pd.Series(False, index=parts.index)
                for col in chance_cols:
                    vals = pd.to_numeric(parts[col], errors="coerce")
                    col_valid = vals.notna() & np.isfinite(vals)
                    valid_chance_any |= col_valid
                    eff_w = chance_weight_base.where(col_valid, 0.0)
                    row[col] = _weighted_mean(vals, eff_w)
                row["gaze_chance_n_frames"] = int(
                    chance_weight_base.where(valid_chance_any, 0.0).fillna(0).sum()
                )
        if "gaze_convergence_n_frames" in parts:
            weight = pd.to_numeric(parts["gaze_convergence_n_frames"], errors="coerce")
            row["gaze_convergence_n_frames"] = int(weight.fillna(0).sum())
            if "gaze_convergence_mean" in parts:
                row["gaze_convergence_mean"] = _weighted_mean(
                    parts["gaze_convergence_mean"], weight
                )
            if "gaze_convergence_chance" in parts:
                conv_chance_base = (
                    pd.to_numeric(
                        parts["gaze_convergence_chance_n_frames"], errors="coerce"
                    )
                    if "gaze_convergence_chance_n_frames" in parts
                    else weight
                )
                vals = pd.to_numeric(parts["gaze_convergence_chance"], errors="coerce")
                valid_conv_chance = vals.notna() & np.isfinite(vals)
                eff_w = conv_chance_base.where(valid_conv_chance, 0.0)
                row["gaze_convergence_chance"] = _weighted_mean(vals, eff_w)
                row["gaze_convergence_chance_n_frames"] = int(eff_w.fillna(0).sum())
        row["quality_verdict"], row["quality_reasons"] = quality_verdict(row)
        rows.append(row)
    if not rows:
        return pd.DataFrame(columns=TASK_LEAD_COLUMNS)
    return pd.DataFrame(rows)


def _mark_legacy(table: pd.DataFrame) -> pd.DataFrame:
    """Label rows written before metrics versions existed."""
    if "metrics_version" not in table.columns:
        table["metrics_version"] = LEGACY_METRICS_VERSION
    table["metrics_version"] = table["metrics_version"].fillna(LEGACY_METRICS_VERSION)
    return table


_PARTICIPANT_VERSION_RE = re.compile(
    r"^(?P<base>.+?)(?:[_\-]?v(?P<ver>\d+))$", re.IGNORECASE
)


def _parse_participant_version(session_id: str) -> tuple[str, int]:
    """Split ``session_id`` into ``(normalized_participant_base, version_num)``.

    Examples:
        ``"1011v3"`` -> ``("1011", 3)``
        ``"1020_v4"`` -> ``("1020", 4)``
        ``"P001c"`` -> ``("p001c", 0)``
    """
    text = str(session_id).strip()
    match = _PARTICIPANT_VERSION_RE.match(text)
    if match:
        return match.group("base").lower(), int(match.group("ver"))
    return text.lower(), 0


def _metrics_version_rank(values: pd.Series) -> tuple[int, str]:
    """Rank a session's metrics_version (modern stamped > unstamped/legacy)."""
    if values.empty:
        return (0, "")
    clean = [
        str(v)
        for v in values.dropna().tolist()
        if str(v) not in {LEGACY_METRICS_VERSION, UNSTAMPED_METRICS_VERSION, ""}
    ]
    if not clean:
        return (0, "")
    return (1, max(clean))


def deduplicate_latest_participant_sessions(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only the latest revision per participant in a study-wide table.

    Identifies superseded runs such as ``1011v3`` vs ``1011v4`` (or
    ``1020v3`` vs ``1020_v4``) by parsing an optional ``[_-]v<N>`` suffix,
    selecting the highest numeric revision for each participant (breaking ties
    by modern ``metrics_version``, then deterministically by ``session_id``).
    Unversioned sessions (e.g. ``P001c``) are kept untouched.

    Args:
        df: Study-wide metrics DataFrame containing a ``session_id`` column.

    Returns:
        Filtered DataFrame containing only rows from each participant's latest
        session revision, preserving row order and columns.
    """
    if df.empty or "session_id" not in df.columns:
        return df.copy()

    has_mv = "metrics_version" in df.columns
    best_by_participant: dict[str, tuple[tuple[int, tuple[int, str], str], str]] = {}
    for sid in df["session_id"].astype(str).unique():
        participant, version = _parse_participant_version(sid)
        mv_rank = (
            _metrics_version_rank(
                df.loc[df["session_id"].astype(str) == sid, "metrics_version"]
            )
            if has_mv
            else (0, "")
        )
        rank = (version, mv_rank, sid)
        prev = best_by_participant.get(participant)
        if prev is None or rank > prev[0]:
            best_by_participant[participant] = (rank, sid)

    keep_sessions = {sid for _, sid in best_by_participant.values()}
    mask = df["session_id"].astype(str).isin(keep_sessions)
    return df.loc[mask].reset_index(drop=True)


def build_all_sessions_task_table(
    output_root: Path, *, latest_only: bool = False
) -> pd.DataFrame:
    """Stack every session's ``task_metrics.csv`` under ``output_root``.

    Args:
        output_root: Directory holding one folder per session.
        latest_only: When True, drop superseded participant revisions (e.g.
            keep ``1011v4`` over ``1011v3``) via
            :func:`deduplicate_latest_participant_sessions`.

    Returns:
        Combined task table (empty if no session has one yet).
    """
    tables = []
    for path in sorted(Path(output_root).glob(f"*/{TASK_METRICS_CSV}")):
        if path.parent.name.startswith("_"):
            continue
        df = _read_csv(path, dtype={"session_id": str, "camera_id": str, "task": str})
        if not df.empty:
            tables.append(df)
    if not tables:
        return pd.DataFrame(columns=TASK_LEAD_COLUMNS)
    combined = _mark_legacy(pd.concat(tables, ignore_index=True, sort=False))
    if latest_only:
        combined = deduplicate_latest_participant_sessions(combined)
    return combined


def build_all_sessions_table(
    output_root: Path, *, latest_only: bool = False
) -> pd.DataFrame:
    """Stack every session's ``session_metrics.csv`` under ``output_root``.

    Args:
        output_root: Directory holding one folder per session. Folders whose
            name starts with ``_`` (such as ``_archive``) are skipped.
        latest_only: When True, drop superseded participant revisions (e.g.
            keep ``1011v4`` over ``1011v3``) via
            :func:`deduplicate_latest_participant_sessions`.

    Returns:
        Combined table (empty if no session has metrics yet).
    """
    # Folders starting with "_" (the portal's ``_archive`` of replaced runs)
    # are not sessions.
    tables = []
    for path in sorted(Path(output_root).glob(f"*/{SESSION_METRICS_CSV}")):
        if path.parent.name.startswith("_"):
            continue
        df = _read_csv(path, dtype={"session_id": str, "camera_id": str, "block": str})
        if not df.empty:
            tables.append(df)
    if not tables:
        return pd.DataFrame(columns=LEAD_COLUMNS)
    combined = _mark_legacy(pd.concat(tables, ignore_index=True, sort=False))
    if latest_only:
        combined = deduplicate_latest_participant_sessions(combined)
    return combined


def _fmt_time(seconds: Any) -> str:
    if _is_missing(seconds):
        return "–"
    total = int(round(float(seconds)))
    sign = "-" if total < 0 else ""
    minutes, secs = divmod(abs(total), 60)
    return f"{sign}{minutes}:{secs:02d}"


def _fmt(value: Any, digits: int = 1, suffix: str = "") -> str:
    if _is_missing(value):
        return "–"
    return f"{float(value):.{digits}f}{suffix}"


def _chance(row: pd.Series, column: str) -> str:
    chance = row.get(column.replace("_pct", "_chance_pct"))
    if _is_missing(chance):
        return ""
    if column.endswith("unknown_pct"):
        return ""
    return f' <span class="muted">(chance {float(chance):.0f})</span>'


def _sync_cell(row: pd.Series) -> str:
    windows = row.get("sync_n_windows")
    if _is_missing(windows) or int(windows) < MIN_SYNC_WINDOWS:
        return (
            '<span class="muted">too few unbroken 20-second stretches '
            "to measure</span>"
        )
    return f"{_fmt(row.get('sync_mean'), 2)}{_sync_chance(row)}"


def _sync_chance(row: pd.Series) -> str:
    chance = row.get("sync_chance_mean")
    if _is_missing(chance):
        return ""
    return f' <span class="muted">(chance {float(chance):.2f})</span>'


def _distance_cell(row: pd.Series) -> str:
    """Body-scaled distance, falling back to pixels for older runs."""
    scaled = row.get("proximity_scaled_median")
    if not _is_missing(scaled):
        return _fmt(scaled, 2)
    pixels = row.get("proximity_median")
    if _is_missing(pixels):
        return "–"
    return f'{_fmt(pixels)} <span class="muted">px</span>'


def _coverage_cell(row: pd.Series) -> str:
    raw_share = row.get("coverage_both")
    if _is_missing(raw_share):
        return "–"
    share = max(0.0, min(1.0, float(raw_share)))
    raw_low = row.get("low_coverage")
    low = (share < 0.5) if _is_missing(raw_low) else bool(raw_low)
    color = "var(--bad)" if low else "var(--good)"
    flag = ' <span class="flag">Low coverage</span>' if low else ""
    return (
        f'<div class="bar"><span style="width:{share * 100:.0f}%;background:{color}">'
        f"</span></div>{share:.0%}{flag}"
    )


# Styling copied from portal/static/portal.css (same tokens), inlined because
# report.html must work offline from the results zip.
REPORT_CSS = """
:root { color-scheme: light;
  --color-bg:#f7f7f5; --color-surface:#ffffff; --color-surface-muted:#fafaf8;
  --color-border:#e2e4e8; --color-border-strong:#c6cad1;
  --color-text:#1b2430; --color-text-muted:#5a6472;
  --color-accent:#0072b2; --color-accent-strong:#005a8c;
  --color-ok-text:#00704f; --color-ok-bg:#e6f4ef; --color-ok-edge:#009e73;
  --color-warn-text:#8a5a00; --color-warn-bg:#fdf3da; --color-warn-edge:#e69f00;
  --color-bad-text:#a63f00; --color-bad-bg:#fbeae0; --color-bad-edge:#d55e00;
  --color-neutral-text:#4b5563; --color-neutral-bg:#f0f1f3; --color-neutral-edge:#9aa1ab;
  --good:var(--color-ok-edge); --bad:var(--color-bad-edge);
  --space-1:4px; --space-2:8px; --space-3:12px; --space-4:16px; --space-5:24px;
  --space-6:32px; --radius-sm:4px; --radius-md:8px; --radius-lg:12px;
  --font-sans:system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
  --text-xs:0.75rem; --text-sm:0.875rem; --text-lg:1.25rem; --text-xl:1.5rem;
  --text-2xl:1.875rem; }
*, *::before, *::after { box-sizing:border-box; }
body { margin:0 auto; max-width:1040px; padding:var(--space-6) var(--space-5);
  font-family:var(--font-sans); line-height:1.5; color:var(--color-text);
  background:var(--color-bg); -webkit-font-smoothing:antialiased; }
h1, h2, h3, h4 { line-height:1.25; margin:0 0 var(--space-3); }
h1 { font-size:var(--text-2xl); letter-spacing:-0.01em; }
h2 { font-size:var(--text-lg); }
h4 { font-size:var(--text-sm); margin:var(--space-4) 0 var(--space-2); }
p { margin:0 0 var(--space-3); }
a { color:var(--color-accent-strong); text-underline-offset:2px; }
code { font-size:0.9em; }
.card { background:var(--color-surface); border:1px solid var(--color-border);
  border-radius:var(--radius-lg); box-shadow:0 1px 2px rgba(27,36,48,.06);
  padding:var(--space-5); margin-bottom:var(--space-5); }
.muted, figcaption { color:var(--color-text-muted); font-size:var(--text-sm); }
.camera-tag { display:inline-block; padding:0 6px; border-radius:var(--radius-sm);
  background:var(--color-neutral-bg); color:var(--color-neutral-text);
  font-size:var(--text-xs); font-weight:700; margin-right:var(--space-1); }
.table-wrap { overflow-x:auto; margin-bottom:var(--space-3); }
table { width:100%; border-collapse:collapse; font-size:var(--text-sm);
  background:var(--color-surface); }
th, td { border-bottom:1px solid var(--color-border); padding:var(--space-2) var(--space-3);
  text-align:left; vertical-align:top; }
th { font-size:var(--text-xs); font-weight:600; text-transform:uppercase;
  letter-spacing:0.04em; color:var(--color-text-muted);
  background:var(--color-surface-muted); }
.chip { display:inline-flex; align-items:center; gap:6px; padding:2px 10px 2px 6px;
  border-radius:999px; border:1px solid; font-size:var(--text-xs); font-weight:600;
  line-height:1.6; white-space:nowrap; }
.chip__icon { display:inline-flex; align-items:center; justify-content:center;
  width:15px; height:15px; border-radius:50%; font-size:10px; line-height:1;
  font-weight:800; color:#fff; }
.chip--ok { color:var(--color-ok-text); background:var(--color-ok-bg); border-color:var(--color-ok-edge); }
.chip--ok .chip__icon { background:var(--color-ok-text); }
.chip--check { color:var(--color-warn-text); background:var(--color-warn-bg); border-color:var(--color-warn-edge); }
.chip--check .chip__icon { background:var(--color-warn-text); }
.chip--insufficient, .chip--unknown { color:var(--color-neutral-text);
  background:var(--color-neutral-bg); border-color:var(--color-neutral-edge); }
.chip--insufficient .chip__icon, .chip--unknown .chip__icon { background:var(--color-neutral-text); }
.reasons { margin-top:var(--space-1); color:var(--color-text-muted);
  font-size:var(--text-xs); max-width:28em; }
.task-table td[data-label="Data check"] { min-width:14em; }
.task-table td[data-label="Movement synchrony"] { min-width:11em; }
.task-table td[data-label="Task"], .task-table td[data-label="Usable time"] {
  white-space:nowrap; }
.bar { display:inline-block; width:64px; height:8px; background:var(--color-border);
  border-radius:4px; margin-right:6px; vertical-align:middle; }
.bar span { display:block; height:100%; border-radius:4px; }
.flag { color:var(--color-bad-text); font-weight:600; }
details.pieces > summary { cursor:pointer; font-weight:600; padding:var(--space-2) 0; }
details.pieces[open] > summary { margin-bottom:var(--space-3); }
.notes { padding-left:1.2em; }
.notes li { margin-bottom:var(--space-2); }
.clips { display:grid; grid-template-columns:repeat(auto-fill, minmax(min(100%, 260px), 1fr));
  gap:var(--space-3); }
figure { margin:0; }
.clip video { display:block; width:100%; aspect-ratio:16/9; background:#1b2430;
  border-radius:var(--radius-md); }
.figs { display:grid; grid-template-columns:repeat(auto-fit, minmax(min(100%, 300px), 1fr));
  gap:var(--space-3); margin-top:var(--space-4); }
.figs img { width:100%; height:auto; border:1px solid var(--color-border);
  border-radius:var(--radius-md); }
@media (max-width:640px) {
  body { padding:var(--space-5) var(--space-4); }
  h1 { font-size:var(--text-xl); }
  .card { padding:var(--space-4); }
  /* The task table becomes one stacked card per row. */
  .task-table thead { display:none; }
  .task-table tr { display:block; padding:var(--space-3) 0;
    border-bottom:1px solid var(--color-border-strong); }
  .task-table td[data-label] { min-width:0; white-space:normal; }
  .task-table td { display:grid; grid-template-columns:8.5em minmax(0, 1fr);
    gap:var(--space-2); border:0; padding:2px 0; }
  .task-table td::before { content:attr(data-label); font-size:var(--text-xs);
    color:var(--color-text-muted); font-weight:600; }
}
"""

# quality_verdict value -> (chip kind, glyph, label). The glyphs match the
# portal's chips, so the verdict never relies on color alone.
VERDICT_CHIPS = {
    "usable": ("ok", "✓", "Usable"),
    "check": ("check", "!", "Check"),
    "insufficient": ("insufficient", "–", "Not enough data"),
}

GAZE_COLUMNS = [
    ("gaze_mutual_gaze_pct", "Looking at each other"),
    ("gaze_joint_attention_pct", "Joint attention"),
    ("gaze_parent_watching_pct", "Parent watching child"),
    ("gaze_child_watching_pct", "Child watching parent"),
    ("gaze_both_watching_pct", "Both watching"),
    ("gaze_unknown_pct", "Gaze unknown"),
]


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, (bool, np.bool_)):
        return False
    if isinstance(value, (int, float, np.number)):
        return not bool(np.isfinite(float(value)))
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _fmt_duration(seconds: Any) -> str:
    """Format seconds as "3 min 12 s" ("45 s" under a minute)."""
    if _is_missing(seconds):
        return "–"
    total = int(round(float(seconds)))
    minutes, secs = divmod(total, 60)
    if not minutes:
        return f"{secs} s"
    return f"{minutes} min {secs} s" if secs else f"{minutes} min"


def _visibility_note(row: pd.Series) -> str:
    """Calm muted note for hidden lower limbs, or rare warning if upper body is hidden."""
    up_p = row.get("upper_body_vis_parent")
    up_c = row.get("upper_body_vis_child")
    lo_p = row.get("lower_body_vis_parent")
    lo_c = row.get("lower_body_vis_child")

    avail_up = [float(v) for v in (up_p, up_c) if not _is_missing(v)]
    if not avail_up:
        return ""
    upper_both = min(avail_up)
    if upper_both < 0.70:
        pct = int(round((1.0 - max(0.0, upper_both)) * 100))
        return (
            f"Upper body was partly hidden for {pct}% of this task — "
            "watch the clips to check that the torso is tracked cleanly."
        )
    if upper_both < 0.80:
        return ""

    child_low = (not _is_missing(lo_c)) and (float(lo_c) < 0.50)
    parent_low = (not _is_missing(lo_p)) and (float(lo_p) < 0.50)
    if child_low and parent_low:
        return (
            "Lower bodies were out of view for much of this task "
            "(normal when seated or behind furniture). Distance, movement, "
            "and gaze still use visible body parts."
        )
    if child_low:
        pct = int(round((1.0 - max(0.0, float(lo_c))) * 100))
        return (
            f"Child's lower body was out of view for {pct}% of this task "
            "(normal when seated or behind furniture). Distance, movement, "
            "and gaze still use visible body parts."
        )
    if parent_low:
        pct = int(round((1.0 - max(0.0, float(lo_p))) * 100))
        return (
            f"Parent's lower body was out of view for {pct}% of this task "
            "(normal when seated or behind furniture). Distance, movement, "
            "and gaze still use visible body parts."
        )
    return ""


def _verdict_cell(row: pd.Series) -> str:
    """Verdict chip (text and symbol) with its reasons as plain sentences."""
    verdict = row.get("quality_verdict")
    kind, glyph, label = VERDICT_CHIPS.get(
        "" if _is_missing(verdict) else str(verdict), ("unknown", "?", "Not checked")
    )
    chip = (
        f'<span class="chip chip--{kind}"><span class="chip__icon" '
        f'aria-hidden="true">{glyph}</span>{label}</span>'
    )
    parts = [chip]
    reasons = row.get("quality_reasons")
    if not _is_missing(reasons) and str(reasons).strip():
        sentences = [r.strip() for r in str(reasons).split(";") if r.strip()]
        text = " ".join(f"{s[0].upper()}{s[1:]}." for s in sentences)
        parts.append(f'<div class="reasons">{html.escape(text)}</div>')
    vis_note = _visibility_note(row)
    if vis_note:
        parts.append(f'<div class="reasons">{html.escape(vis_note)}</div>')
    return "".join(parts)


def _clip_groups(camera_dir: Path, blocks: list[str]) -> list[tuple[str, list[Path]]]:
    """Group a camera's overlay clips by block, in table order.

    ``overlay_<block>.mp4`` is the start of the block and
    ``overlay_<block>_end.mp4`` its end.
    """
    groups: dict[str, list[Path]] = {}
    for path in sorted(camera_dir.glob("overlay_*.mp4")):
        block = path.stem[len("overlay_") :]
        if block.endswith("_end"):
            block = block[: -len("_end")]
        groups.setdefault(block, []).append(path)
    order = [b for b in blocks if b in groups] + [b for b in groups if b not in blocks]
    return [
        (b, sorted(groups[b], key=lambda p: p.stem.endswith("_end"))) for b in order
    ]


def _clips_html(camera_dir: Path, blocks: list[str]) -> str:
    """Playable overlay clips for one camera, one group per block."""
    cam = html.escape(camera_dir.name)
    groups = []
    for block, paths in _clip_groups(camera_dir, blocks):
        figures = []
        for path in paths:
            src = f"{cam}/{html.escape(path.name)}"
            which = "End" if path.stem.endswith("_end") else "Start"
            figures.append(
                f'<figure class="clip"><video controls preload="none" src="{src}">'
                f"</video><figcaption>{which} · "
                f'<a href="{src}" download>Download</a></figcaption></figure>'
            )
        groups.append(
            f'<div class="clip-group" data-block="{html.escape(block)}">'
            f"<h4>{html.escape(block)}</h4>"
            f'<div class="clips">{"".join(figures)}</div></div>'
        )
    return "".join(groups) or '<p class="muted">No overlay clips.</p>'


def _task_table_html(tasks: pd.DataFrame) -> str:
    """One row per camera and task, with verdict, usable time and key numbers."""
    if tasks.empty:
        return '<p class="muted">No tasks were measured in this session.</p>'
    gaze_cols = [(c, label) for c, label in GAZE_COLUMNS if c in tasks.columns]
    labels = [
        "Camera",
        "Task",
        "Data check",
        "Usable time",
        "Both people tracked",
        "Distance (median, body sizes)",
        "Movement synchrony",
    ] + [f"{label} (%)" for _, label in gaze_cols]
    head = "".join(f'<th scope="col">{label}</th>' for label in labels)
    body = []
    for _, row in tasks.iterrows():
        n_parts = row.get("n_parts")
        pieces = (
            f'<div class="muted">{int(n_parts)} pieces joined</div>'
            if not _is_missing(n_parts) and int(n_parts) > 1
            else ""
        )
        span = ""
        if not _is_missing(row.get("task_start_s")):
            span = (
                f'<div class="muted">{_fmt_time(row["task_start_s"])}–'
                f"{_fmt_time(row['task_end_s'])}</div>"
            )
        excluded = row.get("excluded_seconds")
        excluded_html = (
            f'<div class="muted">{_fmt_duration(excluded)} excluded</div>'
            if not _is_missing(excluded) and float(excluded) > 0
            else ""
        )
        cells = [
            html.escape(str(row["camera_id"])),
            f"<strong>{html.escape(str(row['task']))}</strong>{span}{pieces}{excluded_html}",
            _verdict_cell(row),
            _fmt_duration(row.get("valid_seconds_both")),
            _coverage_cell(row),
            _distance_cell(row),
            _sync_cell(row),
        ] + [f"{_fmt(row.get(c))}{_chance(row, c)}" for c, _ in gaze_cols]
        body.append(
            "<tr>"
            + "".join(
                f'<td data-label="{html.escape(label)}"><div>{cell}</div></td>'
                for label, cell in zip(labels, cells)
            )
            + "</tr>"
        )
    return (
        '<div class="table-wrap"><table class="task-table">'
        f"<thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table></div>"
    )


def render_report_html(
    session_dir: Path, rows: pd.DataFrame, tasks: pd.DataFrame | None = None
) -> str:
    """Render the one-page session report (the portal's results page).

    The task table (one row per camera and task, pieces joined) comes first,
    then the per-piece table collapsed, then the overlay clips playable in the
    page and the figures. Links (figures, clips) are relative to the session
    folder and the styling is inlined, so the report works offline after the
    results zip is extracted.

    Args:
        session_dir: Session output folder.
        rows: Table from :func:`collect_session_rows`.
        tasks: Table from :func:`collect_task_rows`; built from
            ``session_dir`` when omitted.

    Returns:
        HTML document text.
    """
    session_dir = Path(session_dir)
    if tasks is None:
        tasks = collect_task_rows(session_dir)
    sid = html.escape(session_dir.name)
    has_gaze = any(c.startswith("gaze_") for c in rows.columns)
    gaze_cols = [(c, label) for c, label in GAZE_COLUMNS if c in rows.columns]
    camera_dirs = _camera_dirs(session_dir)
    cameras = (
        "".join(
            f'<span class="camera-tag">{html.escape(p.name)}</span>'
            for p in camera_dirs
        )
        or '<span class="muted">none</span>'
    )

    head = (
        "<tr><th>Camera</th><th>Piece</th><th>Time in video</th>"
        "<th>Both people tracked</th><th>Mean distance (px)</th>"
        "<th>Movement synchrony</th>"
        + "".join(f"<th>{label} (%)</th>" for _, label in gaze_cols)
        + "</tr>"
    )
    body = []
    for _, row in rows.iterrows():
        body.append(
            "<tr>"
            f"<td>{html.escape(str(row['camera_id']))}</td>"
            f"<td>{html.escape(str(row['block']))}</td>"
            f"<td>{_fmt_time(row.get('block_start_s', 0))}–"
            f"{_fmt_time(row.get('block_end_s', 0))}</td>"
            f"<td>{_coverage_cell(row)}</td>"
            f"<td>{_fmt(row.get('proximity_mean'))}</td>"
            f"<td>{_sync_cell(row)}</td>"
            + "".join(
                f"<td>{_fmt(row.get(c))}{_chance(row, c)}</td>" for c, _ in gaze_cols
            )
            + "</tr>"
        )

    media = []
    for camera_dir in camera_dirs:
        cam = html.escape(camera_dir.name)
        blocks = (
            [str(b) for b in rows.loc[rows["camera_id"] == camera_dir.name, "block"]]
            if {"camera_id", "block"} <= set(rows.columns)
            else []
        )
        figures = "".join(
            f'<figure><img src="{cam}/{name}" alt="{html.escape(caption)}">'
            f"<figcaption>{html.escape(caption)}</figcaption></figure>"
            for name, caption in FIGURES
            if (camera_dir / name).exists()
        )
        media.append(
            f'<section class="card"><h2>{cam}: clips and figures</h2>'
            '<p class="muted">Overlay clips show the video with boxes and '
            "skeletons drawn. Check that the boxes follow the parent and the "
            "child, not someone else or an object. Body parts hidden behind "
            "furniture, another person, or the edge of the frame are left "
            "undrawn on purpose — that is normal and does not mean tracking "
            "failed.</p>"
            f"{_clips_html(camera_dir, blocks)}"
            f'<div class="figs">{figures}</div></section>'
        )

    gaze_note = (
        "<li><strong>Gaze columns</strong>: share of frames (with both people "
        "tracked) in each gaze category, from where each person's estimated "
        "gaze lands relative to the other person. <em>Chance</em> is the same "
        "share with the child's gaze shifted 60 s in time: what seating "
        "position alone would produce. A category is meaningful only when it "
        "clearly exceeds its chance level. <em>Gaze unknown</em> = the model "
        "judged someone to be looking out of view.</li>"
        if has_gaze
        else ""
    )
    generated = datetime.now().strftime("%Y-%m-%d %H:%M")
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{sid} session report</title>
<style>{REPORT_CSS}</style></head><body>
<h1>Session {sid}</h1>
<p>Cameras: {cameras}</p>
<p class="muted">Generated {generated}. The same numbers are in
<code>{TASK_METRICS_CSV}</code> (one row per camera and task) and
<code>{SESSION_METRICS_CSV}</code> (one row per camera and piece).</p>
<section class="card">
<h2>Results per task</h2>
{_task_table_html(tasks)}
<p class="muted">When extra-person windows cut a task into pieces, the pieces
are joined here: distances and synchrony windows are pooled across them. The
data check says whether there is enough data behind the numbers and which
clips to watch. <strong>Recommended rule:</strong> for each task use the camera
with more usable time; include distance and gaze when both people are tracked
for at least 2 minutes, and movement synchrony only with at least 10 windows
(both together give "Usable"); exclude any task whose clips show the wrong
person or an object.</p>
<details class="pieces"><summary>Per piece ({len(rows)} rows)</summary>
<div class="table-wrap"><table>{head}{"".join(body)}</table></div>
</details>
<ul class="muted notes">
<li><strong>Usable time</strong>: time with both the parent and the child
found. <strong>Both people tracked</strong>: the same as a share of the task.
Every other number uses only those frames.</li>
<li><strong>Distance</strong>: distance between the parent's and the child's
torso centers, divided by the pair's typical torso length on this camera
(torso-normalized; not a physical distance). This reduces the zoom difference
between cameras, but each camera is a flat picture: it sees distance across
the image, not toward or away from it, so the two cameras can still disagree.
Compare tasks within one camera.</li>
<li><strong>Movement synchrony</strong>: how closely the amount of whole-body
movement of the two people rises and falls together, as a correlation in
20-second windows (0 = unrelated, 1 = identical). <em>Chance</em> is the same
measure with the child's movement taken from other moments. A value above
chance means more synchrony than that reference; it is not a significance
test. It is not shown when there are fewer
than {MIN_SYNC_WINDOWS} unbroken 20-second stretches.</li>
<li><strong>Hidden body parts</strong>: When arms, legs, or feet are blocked by
furniture, toys, or the edge of the camera view, those parts are left out of
the overlay and out of movement measurements automatically. Distance, movement
synchrony, and gaze rely on the visible parts of the body, so a seated child
whose legs are hidden still gives usable data.</li>
{gaze_note}
</ul>
</section>
{"".join(media)}
</body></html>
"""


def _stamp_version(rows: pd.DataFrame) -> pd.DataFrame:
    """Keep the version stored with each block's metrics (never restamp)."""
    if rows.empty:
        return rows.assign(metrics_version=pd.Series(dtype=str))
    if "metrics_version" not in rows.columns:
        rows["metrics_version"] = UNSTAMPED_METRICS_VERSION
    rows["metrics_version"] = rows["metrics_version"].fillna(UNSTAMPED_METRICS_VERSION)
    return rows


def _joined_version(versions: pd.Series, camera_id: str, parts: list[str]) -> str:
    """One version for a task, or "mixed: a; b" when its parts differ."""
    found = sorted(
        {
            str(versions.get((camera_id, part), UNSTAMPED_METRICS_VERSION))
            for part in parts
        }
    )
    return found[0] if len(found) == 1 else "mixed: " + "; ".join(found)


def write_session_outputs(
    session_dir: Path,
    session_config_path: Path | None = None,
) -> pd.DataFrame:
    """Write ``session_metrics.csv``, ``task_metrics.csv`` and ``report.html``.

    Args:
        session_dir: Session output folder.
        session_config_path: Optional path to ``session_config.json``.

    Returns:
        The session table.
    """
    session_dir = Path(session_dir)
    rows = _stamp_version(collect_session_rows(session_dir))
    rows_out = (
        rows
        if not rows.empty
        else pd.DataFrame(columns=[*LEAD_COLUMNS, "metrics_version"])
    )
    rows_out.to_csv(session_dir / SESSION_METRICS_CSV, index=False)
    tasks = collect_task_rows(session_dir, session_config_path=session_config_path)
    if not tasks.empty:
        versions = rows.groupby(["camera_id", "block"])["metrics_version"].first()
        tasks["metrics_version"] = [
            _joined_version(versions, cam, parts.split(";"))
            for cam, parts in zip(tasks["camera_id"], tasks["parts"])
        ]
        tasks_out = tasks
    else:
        tasks_out = pd.DataFrame(columns=[*TASK_LEAD_COLUMNS, "metrics_version"])
    tasks_out.to_csv(session_dir / TASK_METRICS_CSV, index=False)
    (session_dir / REPORT_HTML).write_text(
        render_report_html(session_dir, rows, tasks), encoding="utf-8"
    )
    return rows


def atomic_write_csv(df: pd.DataFrame, path: Path) -> None:
    """Write a DataFrame to CSV atomically via a temp file + ``os.replace``.

    Retries briefly on Windows ``PermissionError`` when a concurrent reader
    (for example a browser downloading the study table) holds the target open.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / (
        f".{path.name}.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:8]}.tmp"
    )
    try:
        df.to_csv(tmp, index=False)
        for attempt in range(5):
            try:
                os.replace(tmp, path)
                return
            except PermissionError:
                if attempt == 4:
                    raise
                time.sleep(0.02 * (attempt + 1))
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def write_all_sessions_tables(
    output_root: Path, *, latest_only: bool = False
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Rebuild ``all_sessions_metrics.csv`` and ``all_sessions_task_metrics.csv`` atomically."""
    output_root = Path(output_root)
    table = build_all_sessions_table(output_root, latest_only=latest_only)
    atomic_write_csv(table, output_root / ALL_SESSIONS_CSV)
    tasks = build_all_sessions_task_table(output_root, latest_only=latest_only)
    atomic_write_csv(tasks, output_root / ALL_SESSIONS_TASK_CSV)
    return table, tasks


def main(argv: list[str] | None = None) -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--session-dir", required=True, type=Path)
    parser.add_argument(
        "--session-config",
        type=Path,
        default=None,
        help="Optional session_config.json path (defaults to <session-dir>/session_config.json).",
    )
    parser.add_argument(
        "--all-sessions-root",
        type=Path,
        default=None,
        help=f"Also rebuild <root>/{ALL_SESSIONS_CSV} from every session.",
    )
    parser.add_argument(
        "--latest-only",
        action="store_true",
        default=False,
        help="Keep only the latest participant revision (e.g. v4 over v3) in study tables.",
    )
    args = parser.parse_args(argv)
    rows = write_session_outputs(
        args.session_dir, session_config_path=args.session_config
    )
    print(f"[session-report] {len(rows)} camera/block rows -> {args.session_dir}")
    if args.all_sessions_root is not None:
        table, tasks = write_all_sessions_tables(
            args.all_sessions_root, latest_only=args.latest_only
        )
        out = args.all_sessions_root / ALL_SESSIONS_CSV
        tasks_out = args.all_sessions_root / ALL_SESSIONS_TASK_CSV
        print(f"[session-report] {len(table)} rows across sessions -> {out}")
        print(f"[session-report] {len(tasks)} task rows across sessions -> {tasks_out}")


if __name__ == "__main__":
    main()

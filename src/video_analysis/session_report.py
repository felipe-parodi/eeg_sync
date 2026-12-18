"""Per-session metrics table and one-page HTML report."""

from __future__ import annotations

import argparse
import html
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
from urllib.parse import quote

import numpy as np
import pandas as pd

from video_analysis._common import write_csv_or_empty
from video_analysis.pose_metrics import (  # noqa: F401
    METRICS_VERSION,
    MIN_SYNC_WINDOWS,
    TASK_SYNC_CHANCE_CSV,
    body_scaled_proximity,
    quality_verdict,
    task_name,
)

SESSION_METRICS_CSV = "session_metrics.csv"
ALL_SESSIONS_CSV = "all_sessions_metrics.csv"
REPORT_HTML = "report.html"
TASK_METRICS_CSV = "task_metrics.csv"
UNSTAMPED_METRICS_VERSION = "2026-11-16 or earlier"
LEGACY_METRICS_VERSION = "before-2026-11-16"
ALL_SESSIONS_TASK_CSV = "all_sessions_task_metrics.csv"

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
TASK_LEAD_COLUMNS = ["session_id", "camera_id", "task"]
FIGURES = [
    ("pose_proximity.png", "Distance between parent and child over time"),
    ("pose_synchrony.png", "Movement synchrony over time"),
    ("synchrony_dashboard.png", "Gaze and synchrony dashboard"),
    ("gaze_categories.png", "Gaze categories per block"),
    ("gaze_convergence.png", "Gaze convergence per block"),
]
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
    ("gaze_unknown_pct", "Gaze unknown"),
]

# Portal tokens inlined so report.html works offline from the results zip.
REPORT_CSS = """
:root{color-scheme:light;--color-bg:#f7f7f5;--color-surface:#ffffff;--color-surface-muted:#fafaf8;--color-border:#e2e4e8;--color-border-strong:#c6cad1;--color-text:#1b2430;--color-text-muted:#5a6472;--color-accent:#0072b2;--color-accent-strong:#005a8c;--color-ok-text:#00704f;--color-ok-bg:#e6f4ef;--color-ok-edge:#009e73;--color-warn-text:#8a5a00;--color-warn-bg:#fdf3da;--color-warn-edge:#e69f00;--color-bad-text:#a63f00;--color-bad-bg:#fbeae0;--color-bad-edge:#d55e00;--color-neutral-text:#4b5563;--color-neutral-bg:#f0f1f3;--color-neutral-edge:#9aa1ab;--good:var(--color-ok-edge);--bad:var(--color-bad-edge);--space-1:4px;--space-2:8px;--space-3:12px;--space-4:16px;--space-5:24px;--space-6:32px;--radius-sm:4px;--radius-md:8px;--radius-lg:12px;--font-sans:system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;--text-xs:0.75rem;--text-sm:0.875rem;--text-lg:1.25rem;--text-xl:1.5rem;--text-2xl:1.875rem;}
*,*::before,*::after{box-sizing:border-box;}
body{margin:0 auto;max-width:1040px;padding:var(--space-6) var(--space-5);font-family:var(--font-sans);line-height:1.5;color:var(--color-text);background:var(--color-bg);-webkit-font-smoothing:antialiased;}
h1,h2,h3,h4{line-height:1.25;margin:0 0 var(--space-3);}h1{font-size:var(--text-2xl);letter-spacing:-0.01em;}h2{font-size:var(--text-lg);}h4{font-size:var(--text-sm);margin:var(--space-4) 0 var(--space-2);}p{margin:0 0 var(--space-3);}a{color:var(--color-accent-strong);text-underline-offset:2px;}code{font-size:0.9em;}
.card{background:var(--color-surface);border:1px solid var(--color-border);border-radius:var(--radius-lg);box-shadow:0 1px 2px rgba(27,36,48,.06);padding:var(--space-5);margin-bottom:var(--space-5);}
.muted,figcaption{color:var(--color-text-muted);font-size:var(--text-sm);}
.camera-tag{display:inline-block;padding:0 6px;border-radius:var(--radius-sm);background:var(--color-neutral-bg);color:var(--color-neutral-text);font-size:var(--text-xs);font-weight:700;margin-right:var(--space-1);}
.table-wrap{overflow-x:auto;margin-bottom:var(--space-3);}table{width:100%;border-collapse:collapse;font-size:var(--text-sm);background:var(--color-surface);}th,td{border-bottom:1px solid var(--color-border);padding:var(--space-2) var(--space-3);text-align:left;vertical-align:top;}th{font-size:var(--text-xs);font-weight:600;text-transform:uppercase;letter-spacing:0.04em;color:var(--color-text-muted);background:var(--color-surface-muted);}
.chip{display:inline-flex;align-items:center;gap:6px;padding:2px 10px 2px 6px;border-radius:999px;border:1px solid;font-size:var(--text-xs);font-weight:600;line-height:1.6;white-space:nowrap;}.chip__icon{display:inline-flex;align-items:center;justify-content:center;width:15px;height:15px;border-radius:50%;font-size:10px;line-height:1;font-weight:800;color:#fff;}
.chip--ok{color:var(--color-ok-text);background:var(--color-ok-bg);border-color:var(--color-ok-edge);}.chip--ok .chip__icon{background:var(--color-ok-text);}
.chip--check{color:var(--color-warn-text);background:var(--color-warn-bg);border-color:var(--color-warn-edge);}.chip--check .chip__icon{background:var(--color-warn-text);}
.chip--insufficient,.chip--unknown{color:var(--color-neutral-text);background:var(--color-neutral-bg);border-color:var(--color-neutral-edge);}.chip--insufficient .chip__icon,.chip--unknown .chip__icon{background:var(--color-neutral-text);}
.reasons{margin-top:var(--space-1);color:var(--color-text-muted);font-size:var(--text-xs);max-width:28em;}
.task-table td[data-label="Data check"]{min-width:14em;}.task-table td[data-label="Movement synchrony"]{min-width:11em;}.task-table td[data-label="Task"],.task-table td[data-label="Usable time"]{white-space:nowrap;}
.bar{display:inline-block;width:64px;height:8px;background:var(--color-border);border-radius:4px;margin-right:6px;vertical-align:middle;}.bar span{display:block;height:100%;border-radius:4px;}.flag{color:var(--color-bad-text);font-weight:600;}
details.pieces>summary{cursor:pointer;font-weight:600;padding:var(--space-2) 0;}details.pieces[open]>summary{margin-bottom:var(--space-3);}.notes{padding-left:1.2em;}.notes li{margin-bottom:var(--space-2);}
.clips{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(100%,260px),1fr));gap:var(--space-3);}figure{margin:0;}.clip video{display:block;width:100%;aspect-ratio:16/9;background:#1b2430;border-radius:var(--radius-md);}
.figs{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,300px),1fr));gap:var(--space-3);margin-top:var(--space-4);}.figs img{width:100%;height:auto;border:1px solid var(--color-border);border-radius:var(--radius-md);}
@media(max-width:640px){body{padding:var(--space-5) var(--space-4);}h1{font-size:var(--text-xl);}.card{padding:var(--space-4);}.task-table thead{display:none;}.task-table tr{display:block;padding:var(--space-3) 0;border-bottom:1px solid var(--color-border-strong);}.task-table td[data-label]{min-width:0;white-space:normal;}.task-table td{display:grid;grid-template-columns:8.5em minmax(0,1fr);gap:var(--space-2);border:0;padding:2px 0;}.task-table td::before{content:attr(data-label);font-size:var(--text-xs);color:var(--color-text-muted);font-weight:600;}}
""".strip()


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    try:
        if bool(pd.isna(value)):
            return True
    except (TypeError, ValueError):
        pass
    if isinstance(value, (int, float, np.number)) and not isinstance(value, bool):
        return not bool(np.isfinite(float(value)))
    return False


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _read_csv(path: Path, dtype: Optional[Dict[str, Any]] = None) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    try:
        return pd.read_csv(path, dtype=dtype or {"block": str})
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def _camera_dirs(session_dir: Path) -> List[Path]:
    return sorted(
        p
        for p in session_dir.glob("camera_*")
        if p.is_dir() and (p / "pose_metrics_summary.json").exists()
    )


def collect_session_rows(session_dir: Path) -> pd.DataFrame:
    """Build the tidy metrics table for one session (one row per camera x block)."""
    sdir = Path(session_dir)
    rows: List[Dict[str, Any]] = []
    for cam in _camera_dirs(sdir):
        pose_blocks = _read_json(cam / "pose_metrics_summary.json") or []
        gaze_raw = _read_json(cam / "gaze_metrics_summary.json") or []
        gaze_map = {item["block"]: item for item in gaze_raw}
        trk = _read_json(cam / "two_person_summary.json") or {}
        trk_num = {
            f"tracking_{k}": v
            for k, v in trk.items()
            if isinstance(v, (int, float)) and not isinstance(v, bool)
        }
        for bs in pose_blocks:
            g = {
                f"gaze_{k}": v
                for k, v in gaze_map.get(bs["block"], {}).items()
                if k != "block"
            }
            rows.append(
                {"session_id": sdir.name, "camera_id": cam.name, **bs, **g, **trk_num}
            )
    table = pd.DataFrame(rows)
    if table.empty:
        return table
    lead = [c for c in LEAD_COLUMNS if c in table.columns]
    return table[lead + [c for c in table.columns if c not in lead]]


def _task_chance(
    table: pd.DataFrame, task: str, names: List[str], n_windows: int
) -> Tuple[bool, Optional[Dict[str, Any]]]:
    if table.empty or not {"task", "parts", "sync_chance_mean"} <= set(table):
        return False, None
    m = (table["task"].astype(str) == task) & (
        table["parts"].astype(str) == ";".join(names)
    )
    match = table[m]
    if "sync_n_windows" in match:
        match = match[
            pd.to_numeric(match["sync_n_windows"], errors="coerce") == n_windows
        ]
    if len(match) != 1:
        return False, None
    row = match.iloc[0]
    ch = pd.to_numeric(pd.Series([row["sync_chance_mean"]]), errors="coerce").iloc[0]
    if pd.isna(ch) or not np.isfinite(float(ch)):
        return True, None
    found: Dict[str, Any] = {"sync_chance_mean": float(ch)}
    for col, cast in (("sync_chance_sd", float), ("sync_chance_n_shifts", int)):
        if col in row and not _is_missing(row[col]):
            found[col] = cast(row[col])
    return True, found


def _weighted_mean(
    values: pd.Series, weights: pd.Series, require_all_supported: bool = False
) -> float:
    w, v = pd.to_numeric(weights, errors="coerce"), pd.to_numeric(
        values, errors="coerce"
    )
    sup = w.notna() & (w > 0)
    if not sup.any():
        return float("nan")
    fin = v.notna() & np.isfinite(v.to_numpy(dtype=float))
    if require_all_supported and not fin[sup].all():
        return float("nan")
    keep = sup & fin
    return (
        float((v[keep] * w[keep]).sum() / w[keep].sum()) if keep.any() else float("nan")
    )


def collect_task_rows(
    session_dir: Path, blocks: Optional[pd.DataFrame] = None
) -> pd.DataFrame:
    """One row per camera and task, pooling split ``<task>_partN`` blocks."""
    sdir = Path(session_dir)
    blocks = collect_session_rows(sdir) if blocks is None else blocks
    if blocks.empty:
        return pd.DataFrame()
    blocks = blocks.assign(task=blocks["block"].map(task_name))
    cache: Dict[Tuple[Path, str], pd.DataFrame] = {}

    def _csv(cdir: Path, name: str) -> pd.DataFrame:
        key = (cdir, name)
        if key not in cache:
            cache[key] = _read_csv(cdir / name)
        return cache[key]

    rows: List[Dict[str, Any]] = []
    for (cam_id, task), parts in blocks.groupby(["camera_id", "task"], sort=False):
        cdir, names = sdir / str(cam_id), list(parts["block"])
        row: Dict[str, Any] = {
            "session_id": sdir.name,
            "camera_id": cam_id,
            "task": task,
            "n_parts": len(names),
            "parts": ";".join(names),
            "task_start_s": float(parts["block_start_s"].min()),
            "task_end_s": float(parts["block_end_s"].max()),
            "duration_s": float((parts["block_end_s"] - parts["block_start_s"]).sum()),
        }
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

        prox = _csv(cdir, "pose_metrics_proximity.csv")
        if not prox.empty and "block" in prox:
            tp = prox.loc[prox["block"].isin(names)]
            if len(d := tp["torso_distance_px"]):
                row["proximity_mean"] = float(d.mean())
                row["proximity_median"] = float(d.median())
                row["proximity_std"] = float(d.std())
                row["proximity_n_frames"] = len(d)
                row.update(body_scaled_proximity(tp, ruler_frames=prox))

        sync = _csv(cdir, "pose_metrics_sync.csv")
        if not sync.empty and "block" in sync:
            if len(win := sync.loc[sync["block"].isin(names), "sync_r"]):
                row["sync_mean"] = float(win.mean())
                row["sync_std"] = float(win.std())
                row["sync_n_windows"] = len(win)
                row["sync_chance_mean"] = float("nan")
                row["sync_minus_chance"] = float("nan")
                tc_df = _csv(cdir, TASK_SYNC_CHANCE_CSV)
                matched, own = _task_chance(tc_df, str(task), names, len(win))
                if matched:
                    if own is not None:
                        row.update(own)
                        row["sync_minus_chance"] = (
                            row["sync_mean"] - own["sync_chance_mean"]
                        )
                elif {"sync_chance_mean", "sync_n_windows"} <= set(parts.columns):
                    ch = _weighted_mean(
                        parts["sync_chance_mean"], parts["sync_n_windows"], True
                    )
                    if np.isfinite(ch):
                        row["sync_chance_mean"] = ch
                        row["sync_minus_chance"] = row["sync_mean"] - ch

        if "gaze_n_frames" in parts:
            w = parts["gaze_n_frames"]
            row["gaze_n_frames"] = int(w.fillna(0).sum())
            for col in parts.columns:
                if col.startswith("gaze_") and col.endswith("_pct"):
                    row[col] = _weighted_mean(
                        parts[col], w, col.endswith("_chance_pct")
                    )
        if "gaze_convergence_n_frames" in parts:
            w = parts["gaze_convergence_n_frames"]
            row["gaze_convergence_n_frames"] = int(w.fillna(0).sum())
            for col in ("gaze_convergence_mean", "gaze_convergence_chance"):
                if col in parts:
                    row[col] = _weighted_mean(
                        parts[col], w, col == "gaze_convergence_chance"
                    )
        row["quality_verdict"], row["quality_reasons"] = quality_verdict(row)
        rows.append(row)
    return pd.DataFrame(rows)


def _stack_session_csvs(
    output_root: Path, filename: str, dtype: Dict[str, Any], empty_cols: Sequence[str]
) -> pd.DataFrame:
    tables = []
    for p in sorted(Path(output_root).glob(f"*/{filename}")):
        if not p.parent.name.startswith("_") and not (df := _read_csv(p, dtype)).empty:
            tables.append(df)
    if not tables:
        return pd.DataFrame(columns=list(empty_cols))
    comb = pd.concat(tables, ignore_index=True, sort=False)
    if "metrics_version" not in comb.columns:
        comb["metrics_version"] = LEGACY_METRICS_VERSION
    comb["metrics_version"] = comb["metrics_version"].fillna(LEGACY_METRICS_VERSION)
    return comb


def build_all_sessions_task_table(output_root: Path) -> pd.DataFrame:
    """Stack every session's ``task_metrics.csv`` under ``output_root``."""
    dt = {"session_id": str, "camera_id": str, "task": str}
    return _stack_session_csvs(output_root, TASK_METRICS_CSV, dt, TASK_LEAD_COLUMNS)


def build_all_sessions_table(output_root: Path) -> pd.DataFrame:
    """Stack every session's ``session_metrics.csv`` under ``output_root``."""
    dt = {"session_id": str, "camera_id": str, "block": str}
    return _stack_session_csvs(output_root, SESSION_METRICS_CSV, dt, LEAD_COLUMNS)


def _fmt_time(seconds: Any) -> str:
    if _is_missing(seconds):
        return "–"
    m, s = divmod(int(round(float(seconds))), 60)
    return f"{m}:{s:02d}"


def _fmt(value: Any, digits: int = 1, suffix: str = "") -> str:
    return "–" if _is_missing(value) else f"{float(value):.{digits}f}{suffix}"


def _fmt_duration(seconds: Any) -> str:
    if _is_missing(seconds):
        return "–"
    m, s = divmod(int(round(float(seconds))), 60)
    return f"{s} s" if not m else (f"{m} min {s} s" if s else f"{m} min")


def _chance(row: pd.Series, column: str) -> str:
    val = (
        None
        if column.endswith("unknown_pct")
        else row.get(column.replace("_pct", "_chance_pct"))
    )
    return (
        ""
        if _is_missing(val)
        else f' <span class="muted">(chance {float(val):.0f})</span>'
    )


def _sync_cell(row: pd.Series) -> str:
    win = row.get("sync_n_windows")
    if _is_missing(win) or int(win) < MIN_SYNC_WINDOWS:
        return (
            '<span class="muted">too few unbroken 20-second stretches to measure</span>'
        )
    ch = row.get("sync_chance_mean")
    c_html = (
        ""
        if _is_missing(ch)
        else f' <span class="muted">(chance {float(ch):.2f})</span>'
    )
    return f"{_fmt(row.get('sync_mean'), 2)}{c_html}"


def _distance_cell(row: pd.Series) -> str:
    if not _is_missing(scaled := row.get("proximity_scaled_median")):
        return _fmt(scaled, 2)
    px = row.get("proximity_median")
    return "–" if _is_missing(px) else f'{_fmt(px)} <span class="muted">px</span>'


def _coverage_cell(row: pd.Series) -> str:
    if _is_missing(raw := row.get("coverage_both")):
        return "–"
    share = max(0.0, min(1.0, float(raw)))
    low_v = row.get("low_coverage")
    low = share < 0.5 if _is_missing(low_v) else bool(low_v)
    col = "var(--bad)" if low else "var(--good)"
    flag = ' <span class="flag">Low coverage</span>' if low else ""
    bar = f'<div class="bar"><span style="width:{share * 100:.0f}%;background:{col}"></span></div>'
    return f"{bar}{share:.0%}{flag}"


def _verdict_cell(row: pd.Series) -> str:
    v = row.get("quality_verdict")
    key = "" if _is_missing(v) else str(v)
    kind, glyph, lbl = VERDICT_CHIPS.get(key, ("unknown", "?", "Not checked"))
    icon = f'<span class="chip__icon" aria-hidden="true">{glyph}</span>'
    chip = f'<span class="chip chip--{kind}">{icon}{lbl}</span>'
    reasons = row.get("quality_reasons")
    if _is_missing(reasons) or not str(reasons).strip():
        return chip
    sents = [
        f"{s[0].upper()}{s[1:]}." for r in str(reasons).split(";") if (s := r.strip())
    ]
    return f'{chip}<div class="reasons">{html.escape(" ".join(sents))}</div>'


def _media_url(*parts: str) -> str:
    return html.escape("/".join(quote(p, safe="") for p in parts))


def _clips_html(camera_dir: Path, blocks: List[str]) -> str:
    groups: Dict[str, List[Path]] = {}
    for p in sorted(camera_dir.glob("overlay_*.mp4")):
        blk = p.stem[len("overlay_") :]
        groups.setdefault(blk[:-4] if blk.endswith("_end") else blk, []).append(p)
    order = [b for b in blocks if b in groups] + [b for b in groups if b not in blocks]
    out = []
    for blk in order:
        figs = []
        for p in sorted(groups[blk], key=lambda x: x.stem.endswith("_end")):
            src = _media_url(camera_dir.name, p.name)
            which = "End" if p.stem.endswith("_end") else "Start"
            figs.append(
                f'<figure class="clip"><video controls preload="none" src="{src}"></video>'
                f'<figcaption>{which} · <a href="{src}" download>Download</a></figcaption></figure>'
            )
        eb = html.escape(blk)
        out.append(
            f'<div class="clip-group" data-block="{eb}"><h4>{eb}</h4><div class="clips">{"".join(figs)}</div></div>'
        )
    return "".join(out) or '<p class="muted">No overlay clips.</p>'


def _render_html_table(
    labels: List[str],
    row_cells: List[List[str]],
    table_class: str = "",
    data_labels: bool = False,
) -> str:
    head = "".join(f'<th scope="col">{lbl}</th>' for lbl in labels)
    rows_html = []
    for cells in row_cells:
        if data_labels:
            tds = "".join(
                f'<td data-label="{html.escape(lbl)}"><div>{c}</div></td>'
                for lbl, c in zip(labels, cells)
            )
        else:
            tds = "".join(f"<td>{c}</td>" for c in cells)
        rows_html.append(f"<tr>{tds}</tr>")
    cls = f' class="{table_class}"' if table_class else ""
    return f'<div class="table-wrap"><table{cls}><thead><tr>{head}</tr></thead><tbody>{"".join(rows_html)}</tbody></table></div>'


def _task_table_html(tasks: pd.DataFrame) -> str:
    if tasks.empty:
        return '<p class="muted">No tasks were measured in this session.</p>'
    gcols = [(c, lbl) for c, lbl in GAZE_COLUMNS if c in tasks.columns]
    labels = [
        "Camera",
        "Task",
        "Data check",
        "Usable time",
        "Both people tracked",
        "Distance (median, body sizes)",
        "Movement synchrony",
        *[f"{lbl} (%)" for _, lbl in gcols],
    ]
    row_cells = []
    for _, r in tasks.iterrows():
        n_p = r.get("n_parts")
        pcs = (
            f'<div class="muted">{int(n_p)} pieces joined</div>'
            if not _is_missing(n_p) and int(n_p) > 1
            else ""
        )
        t0, t1 = r.get("task_start_s"), r.get("task_end_s")
        span = (
            ""
            if _is_missing(t0)
            else f'<div class="muted">{_fmt_time(t0)}–{_fmt_time(t1)}</div>'
        )
        row_cells.append(
            [
                html.escape(str(r["camera_id"])),
                f"<strong>{html.escape(str(r['task']))}</strong>{span}{pcs}",
                _verdict_cell(r),
                _fmt_duration(r.get("valid_seconds_both")),
                _coverage_cell(r),
                _distance_cell(r),
                _sync_cell(r),
                *[f"{_fmt(r.get(c))}{_chance(r, c)}" for c, _ in gcols],
            ]
        )
    return _render_html_table(
        labels, row_cells, table_class="task-table", data_labels=True
    )


def render_report_html(
    session_dir: Path, rows: pd.DataFrame, tasks: Optional[pd.DataFrame] = None
) -> str:
    """Render the self-contained one-page HTML report."""
    sdir = Path(session_dir)
    tasks = collect_task_rows(sdir, blocks=rows) if tasks is None else tasks
    sid = html.escape(sdir.name)
    has_gaze = any(c.startswith("gaze_") for c in rows.columns)
    gcols = [(c, lbl) for c, lbl in GAZE_COLUMNS if c in rows.columns]
    cam_dirs = _camera_dirs(sdir)
    cams = (
        "".join(
            f'<span class="camera-tag">{html.escape(p.name)}</span>' for p in cam_dirs
        )
        or '<span class="muted">none</span>'
    )

    p_labels = [
        "Camera",
        "Piece",
        "Time in video",
        "Both people tracked",
        "Mean distance (px)",
        "Movement synchrony",
        *[f"{lbl} (%)" for _, lbl in gcols],
    ]
    p_cells = [
        [
            html.escape(str(r["camera_id"])),
            html.escape(str(r["block"])),
            f"{_fmt_time(r.get('block_start_s'))}–{_fmt_time(r.get('block_end_s'))}",
            _coverage_cell(r),
            _fmt(r.get("proximity_mean")),
            _sync_cell(r),
            *[f"{_fmt(r.get(c))}{_chance(r, c)}" for c, _ in gcols],
        ]
        for _, r in rows.iterrows()
    ]
    media = []
    for cdir in cam_dirs:
        has_cb = {"camera_id", "block"} <= set(rows.columns)
        cblks = (
            [str(b) for b in rows.loc[rows["camera_id"] == cdir.name, "block"]]
            if has_cb
            else []
        )
        figs = "".join(
            f'<figure><img src="{_media_url(cdir.name, n)}" alt="{html.escape(cap)}">'
            f"<figcaption>{html.escape(cap)}</figcaption></figure>"
            for n, cap in FIGURES
            if (cdir / n).exists()
        )
        media.append(
            f'<section class="card"><h2>{html.escape(cdir.name)}: clips and figures</h2>'
            '<p class="muted">Overlay clips show the video with skeletons drawn. '
            "Check that the boxes follow the parent and the child, not someone else or an object.</p>"
            f'{_clips_html(cdir, cblks)}<div class="figs">{figs}</div></section>'
        )

    gaze_note = (
        "<li><strong>Gaze columns</strong>: share of frames (with both people tracked) in each gaze category, "
        "from where each person's estimated gaze lands relative to the other person. <em>Chance</em> is the same "
        "share with the child's gaze shifted 60 s in time: what seating position alone would produce. A category "
        "is meaningful only when it clearly exceeds its chance level. <em>Gaze unknown</em> = the model judged "
        "someone to be looking out of view.</li>"
        if has_gaze
        else ""
    )
    gen = datetime.now().strftime("%Y-%m-%d %H:%M")
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{sid} session report</title><style>{REPORT_CSS}</style></head><body>
<h1>Session {sid}</h1><p>Cameras: {cams}</p>
<p class="muted">Generated {gen}. The same numbers are in <code>{TASK_METRICS_CSV}</code> (one row per camera and task) and <code>{SESSION_METRICS_CSV}</code> (one row per camera and piece).</p>
<section class="card"><h2>Results per task</h2>{_task_table_html(tasks)}
<p class="muted">When extra-person windows cut a task into pieces, the pieces are joined here: distances and synchrony windows are pooled across them. The data check says whether there is enough data behind the numbers and which clips to watch. <strong>Recommended rule:</strong> for each task use the camera with more usable time; include distance and gaze when both people are tracked for at least 2 minutes, and movement synchrony only with at least 10 windows (both together give "Usable"); exclude any task whose clips show the wrong person or an object.</p>
<details class="pieces"><summary>Per piece ({len(rows)} rows)</summary>{_render_html_table(p_labels, p_cells)}</details>
<ul class="muted notes">
<li><strong>Usable time</strong>: time with both the parent and the child found. <strong>Both people tracked</strong>: the same as a share of the task. Every other number uses only those frames.</li>
<li><strong>Distance</strong>: distance between the parent's and the child's torso centers, divided by the pair's typical torso length on this camera (torso-normalized; not a physical distance). This reduces the zoom difference between cameras, but each camera is a flat picture: it sees distance across the image, not toward or away from it, so the two cameras can still disagree. Compare tasks within one camera.</li>
<li><strong>Movement synchrony</strong>: how closely the amount of whole-body movement of the two people rises and falls together, as a correlation in 20-second windows (0 = unrelated, 1 = identical). <em>Chance</em> is the same measure with the child's movement taken from other moments. A value above chance means more synchrony than that reference; it is not a significance test. It is not shown when there are fewer than {MIN_SYNC_WINDOWS} unbroken 20-second stretches.</li>
{gaze_note}</ul></section>{"".join(media)}</body></html>
"""


def _stamp_version(rows: pd.DataFrame) -> pd.DataFrame:
    if rows.empty:
        return pd.DataFrame(columns=[*LEAD_COLUMNS, "metrics_version"])
    if "metrics_version" not in rows.columns:
        rows["metrics_version"] = UNSTAMPED_METRICS_VERSION
    rows["metrics_version"] = rows["metrics_version"].fillna(UNSTAMPED_METRICS_VERSION)
    return rows


def _joined_version(versions: pd.Series, cam: str, parts: List[str]) -> str:
    found = sorted(
        {str(versions.get((cam, p), UNSTAMPED_METRICS_VERSION)) for p in parts}
    )
    return found[0] if len(found) == 1 else "mixed: " + "; ".join(found)


def write_session_outputs(session_dir: Path) -> pd.DataFrame:
    """Write ``session_metrics.csv``, ``task_metrics.csv`` and ``report.html``."""
    sdir = Path(session_dir)
    rows = _stamp_version(collect_session_rows(sdir))
    rows.to_csv(sdir / SESSION_METRICS_CSV, index=False)
    tasks = collect_task_rows(sdir, blocks=rows)
    if not tasks.empty:
        versions = rows.groupby(["camera_id", "block"])["metrics_version"].first()
        tasks["metrics_version"] = [
            _joined_version(versions, cam, parts.split(";"))
            for cam, parts in zip(tasks["camera_id"], tasks["parts"])
        ]
    write_csv_or_empty(
        tasks, sdir / TASK_METRICS_CSV, [*TASK_LEAD_COLUMNS, "metrics_version"]
    )
    (sdir / REPORT_HTML).write_text(
        render_report_html(sdir, rows, tasks), encoding="utf-8"
    )
    return rows


def main(argv: Optional[List[str]] = None) -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--session-dir", required=True, type=Path)
    parser.add_argument("--all-sessions-root", type=Path, default=None)
    args = parser.parse_args(argv)
    rows = write_session_outputs(args.session_dir)
    print(f"[session-report] {len(rows)} camera/block rows -> {args.session_dir}")
    if args.all_sessions_root is not None:
        root = args.all_sessions_root
        build_all_sessions_table(root).to_csv(root / ALL_SESSIONS_CSV, index=False)
        build_all_sessions_task_table(root).to_csv(
            root / ALL_SESSIONS_TASK_CSV, index=False
        )


if __name__ == "__main__":
    main()

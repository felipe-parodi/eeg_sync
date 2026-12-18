"""Recalculate finished sessions' numbers when ``METRICS_VERSION`` changes."""

from __future__ import annotations

import contextlib
import sys
import threading
from datetime import date
from pathlib import Path
from typing import Callable

from portal.jobs import (
    CommandStep,
    _py_step,
    add_job_note,
    atomic_write_text,
    bundle_result_zip,
    job_session_id,
    read_status,
    run_command_step,
    write_status,
)
from video_analysis.pose_metrics import METRICS_VERSION

MARKER_NAME = "metrics_version.txt"
_refreshing = threading.Event()


def is_refreshing() -> bool:
    """True while finished sessions are being recalculated."""
    return _refreshing.is_set()


def write_marker(job_dir: Path) -> None:
    """Record that this job's results use the current metric definitions."""
    atomic_write_text(Path(job_dir) / MARKER_NAME, METRICS_VERSION + "\n")


def _camera_dirs(session_dir: Path) -> list[Path]:
    if not session_dir.is_dir():
        return []
    return sorted(
        d
        for d in session_dir.iterdir()
        if d.is_dir()
        and d.name.startswith("camera_")
        and (d / "pose_3d_smooth.csv").exists()
    )


def needs_refresh(job_dir: Path, output_root: Path) -> bool:
    """True for a completed job whose results predate ``METRICS_VERSION``."""
    job_dir = Path(job_dir)
    if read_status(job_dir).get("state") != "complete":
        return False
    session_id = job_session_id(job_dir)
    if session_id is None or not (job_dir / "session_config.json").exists():
        return False
    if not _camera_dirs(Path(output_root) / session_id):
        return False
    marker = job_dir / MARKER_NAME
    current = marker.read_text(encoding="utf-8").strip() if marker.exists() else ""
    return current != METRICS_VERSION


def refresh_steps(
    job_dir: Path,
    output_root: Path,
    python: str = sys.executable,
    include_all_sessions: bool = True,
) -> list[CommandStep]:
    """Numbers-only steps for one job, using current folder locations."""
    job_dir, output_root = Path(job_dir), Path(output_root)
    session_dir = output_root / str(job_session_id(job_dir))
    config_path = str(job_dir / "session_config.json")
    steps: list[CommandStep] = []
    for cam_dir in _camera_dirs(session_dir):
        cam = cam_dir.name
        common = (
            "--camera-dir",
            str(cam_dir),
            "--session-config",
            config_path,
            "--camera-id",
            cam,
        )
        smooth = (
            "--pose-input",
            "pose_3d_smooth.csv",
            "--tracks-input",
            "tracks_2d_smooth.csv",
        )
        steps.append(
            _py_step(
                f"pose metrics {cam}",
                "video_analysis.pose_metrics",
                *common,
                "--pose-input",
                "pose_3d_smooth.csv",
                python=python,
            )
        )
        has_heatmap = (cam_dir / "gaze_heatmap.csv").exists()
        if has_heatmap:
            steps.append(
                _py_step(
                    f"gaze synchrony {cam}",
                    "gaze_analysis.synchrony",
                    *common,
                    *smooth,
                    python=python,
                )
            )
            steps.append(
                _py_step(
                    f"gaze metrics {cam}",
                    "video_analysis.gaze_metrics",
                    *common,
                    *smooth,
                    python=python,
                )
            )
        if has_heatmap or (cam_dir / "synchrony_metrics.csv").exists():
            steps.append(
                _py_step(
                    f"gaze dashboard {cam}",
                    "gaze_analysis.plotting",
                    *common,
                    python=python,
                )
            )
    report_args = ["--session-dir", str(session_dir)]
    if include_all_sessions:
        report_args.extend(["--all-sessions-root", str(output_root)])
    steps.append(
        _py_step(
            "session report",
            "video_analysis.session_report",
            *report_args,
            python=python,
        )
    )
    return steps


def refresh_job(
    job_dir: Path,
    output_root: Path,
    repo_root: Path,
    include_all_sessions: bool = True,
) -> None:
    """Recalculate one finished job's numbers and rebuild its results zip."""
    job_dir = Path(job_dir)
    session_id = str(job_session_id(job_dir))
    log_path = job_dir / "job.log"
    with log_path.open("a", encoding="utf-8") as log:
        log.write(
            f"\n=== Recalculating numbers with metric definitions "
            f"{METRICS_VERSION} (no video processing) ===\n"
        )
    for step in refresh_steps(
        job_dir, output_root, include_all_sessions=include_all_sessions
    ):
        run_command_step(step, cwd=repo_root, log_path=log_path)
    zip_path = bundle_result_zip(job_dir, session_id, Path(output_root) / session_id)
    status = read_status(job_dir)
    status["result_zip"] = str(zip_path)
    write_status(job_dir, status)
    write_marker(job_dir)
    add_job_note(
        job_dir,
        f"Numbers recalculated on {date.today().isoformat()} with the updated "
        f"metric definitions ({METRICS_VERSION}). Download the results again "
        "to get them; tracking and video clips are unchanged.",
    )


def _rebuild_study_tables(output_root: Path) -> None:
    """Atomically rebuild ``all_sessions_metrics.csv`` and task table once."""
    from video_analysis.session_report import (
        ALL_SESSIONS_CSV,
        ALL_SESSIONS_TASK_CSV,
        build_all_sessions_table,
        build_all_sessions_task_table,
    )

    output_root = Path(output_root)
    atomic_write_text(
        output_root / ALL_SESSIONS_CSV,
        build_all_sessions_table(output_root).to_csv(index=False),
    )
    atomic_write_text(
        output_root / ALL_SESSIONS_TASK_CSV,
        build_all_sessions_task_table(output_root).to_csv(index=False),
    )


def refresh_outdated_jobs(
    job_root: Path,
    output_root: Path,
    repo_root: Path,
    lock: threading.Lock | None = None,
    log: Callable[[str], None] = print,
) -> dict[str, int]:
    """Recalculate only the newest outdated job per ``session_id``."""
    summary = {"refreshed": 0, "failed": 0}
    job_root, output_root = Path(job_root), Path(output_root)
    if not job_root.is_dir():
        return summary
    # Deduplicate newest-first by session_id so replaced older jobs never
    # overwrite a newer session's outputs with stale session_config.json.
    seen_sessions: set[str] = set()
    jobs: list[Path] = []
    for d in sorted(job_root.iterdir(), reverse=True):
        if not d.is_dir():
            continue
        sid = job_session_id(d)
        if sid is None or sid.lower() in seen_sessions:
            continue
        seen_sessions.add(sid.lower())
        if needs_refresh(d, output_root):
            jobs.append(d)
    if not jobs:
        return summary
    _refreshing.set()
    guard = lock if lock is not None else contextlib.nullcontext()
    try:
        for job_dir in reversed(jobs):
            with guard:
                try:
                    refresh_job(
                        job_dir, output_root, repo_root, include_all_sessions=False
                    )
                    summary["refreshed"] += 1
                    log(f"Recalculated numbers for {job_dir.name}.")
                except Exception as error:  # noqa: BLE001
                    summary["failed"] += 1
                    log(
                        f"Could not recalculate {job_dir.name} ({error}); "
                        "its earlier results are kept and it is retried next start."
                    )
        if summary["refreshed"] > 0:
            with guard:
                try:
                    _rebuild_study_tables(output_root)
                except Exception as error:  # noqa: BLE001
                    log(f"Could not rebuild study tables ({error}).")
    finally:
        _refreshing.clear()
    return summary

"""Recalculate finished sessions' numbers when the metric definitions change.

When the portal starts, every finished job whose results were made with older
metric definitions (``METRICS_VERSION``) gets its numbers recalculated from
the tracking it already has: pose metrics, the gaze dashboard, the session
report and study tables, and the results zip. Nothing is re-run from the
video (no inference, tracking or overlay clips), so this takes seconds per
session, and the colleague only has to download the results again.

Each job records the version its results were made with in
``metrics_version.txt``; the job page shows a note when numbers were
recalculated. A failed recalculation leaves the job as it was (still
finished, still marked outdated) and is retried at the next start.
"""

from __future__ import annotations

import inspect
import json
import os
import sys
import threading
import uuid
from datetime import date
from pathlib import Path
from typing import Any, Callable

from portal.jobs import (
    CommandStep,
    add_job_note,
    bundle_result_zip,
    read_status,
    result_zip_path,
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
    (Path(job_dir) / MARKER_NAME).write_text(METRICS_VERSION + "\n", encoding="utf-8")


def _session_id(job_dir: Path) -> str | None:
    try:
        config = json.loads((job_dir / "job_config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    session_id = config.get("session_id")
    return str(session_id) if session_id else None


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
    """True for a finished job whose results predate the current definitions.

    Args:
        job_dir: Portal job folder.
        output_root: Folder holding one folder per session.

    Returns:
        Whether the job's numbers should be recalculated.
    """
    job_dir = Path(job_dir)
    if read_status(job_dir).get("state") != "complete":
        return False
    session_id = _session_id(job_dir)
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
    *,
    include_all_sessions: bool = True,
) -> list[CommandStep]:
    """The numbers-only steps for one job, using current folder locations.

    Paths stored in an old ``job_config.json`` may point at an earlier folder
    layout, so everything is derived from where the job and session are now.

    Args:
        job_dir: Portal job folder.
        output_root: Folder holding one folder per session.
        python: Python interpreter to run the steps with.
        include_all_sessions: Pass ``--all-sessions-root`` to ``session_report``
            so study-wide CSVs are rebuilt. Batch refresh passes ``False`` and
            rebuilds the study tables atomically once at the end.

    Returns:
        Pose metrics (and gaze metrics/dashboard when gaze was run) per camera,
        then the session report.
    """
    job_dir = Path(job_dir)
    output_root = Path(output_root)
    session_dir = output_root / str(_session_id(job_dir))
    config_path = str(job_dir / "session_config.json")
    steps: list[CommandStep] = []
    for camera_dir in _camera_dirs(session_dir):
        camera_id = camera_dir.name
        common = [
            "--camera-dir",
            str(camera_dir),
            "--session-config",
            config_path,
            "--camera-id",
            camera_id,
        ]
        steps.append(
            CommandStep(
                name=f"pose metrics {camera_id}",
                argv=[
                    python,
                    "-m",
                    "video_analysis.pose_metrics",
                    *common,
                    "--pose-input",
                    "pose_3d_smooth.csv",
                ],
            )
        )
        has_gaze_heatmap = (camera_dir / "gaze_heatmap.csv").exists()
        if has_gaze_heatmap:
            gaze_inputs = [
                "--pose-input",
                "pose_3d_smooth.csv",
                "--tracks-input",
                "tracks_2d_smooth.csv",
            ]
            steps.append(
                CommandStep(
                    name=f"gaze synchrony {camera_id}",
                    argv=[
                        python,
                        "-m",
                        "gaze_analysis.synchrony",
                        *common,
                        *gaze_inputs,
                    ],
                )
            )
            steps.append(
                CommandStep(
                    name=f"gaze metrics {camera_id}",
                    argv=[
                        python,
                        "-m",
                        "video_analysis.gaze_metrics",
                        *common,
                        *gaze_inputs,
                    ],
                )
            )
        if has_gaze_heatmap or (camera_dir / "synchrony_metrics.csv").exists():
            steps.append(
                CommandStep(
                    name=f"gaze dashboard {camera_id}",
                    argv=[python, "-m", "gaze_analysis.plotting", *common],
                )
            )
    report_argv = [
        python,
        "-m",
        "video_analysis.session_report",
        "--session-dir",
        str(session_dir),
        "--session-config",
        config_path,
    ]
    if include_all_sessions:
        report_argv.extend(["--all-sessions-root", str(output_root)])
    steps.append(CommandStep(name="session report", argv=report_argv))
    return steps


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write a JSON dict atomically via temp file + ``os.replace``."""
    path = Path(path)
    tmp = path.parent / (
        f".{path.name}.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:8]}.tmp"
    )
    try:
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def backfill_session_config_exclusions(job_dir: Path) -> bool:
    """Backfill input blocks and extra-person windows into ``session_config.json``.

    Older portal jobs wrote ``input_analysis_blocks_by_camera`` and
    ``extra_person_windows_by_camera`` into ``submission_metadata.json`` but
    predated writing ``input_blocks_by_camera`` and
    ``extra_person_windows_by_camera`` into ``session_config.json``. When those
    fields are missing on refresh, copy them across atomically while preserving
    every existing key in ``session_config.json`` so ``session_report`` can
    populate ``excluded_seconds``.

    Args:
        job_dir: Portal job folder.

    Returns:
        True if ``session_config.json`` was updated, False otherwise.
    """
    job_dir = Path(job_dir)
    config_path = job_dir / "session_config.json"
    meta_path = job_dir / "submission_metadata.json"
    if not config_path.is_file() or not meta_path.is_file():
        return False
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(config, dict) or not isinstance(meta, dict):
        return False

    camera_ids: list[str] = []
    for mapping in config.get("camera_mappings") or []:
        if isinstance(mapping, dict) and mapping.get("camera_id"):
            camera_ids.append(str(mapping["camera_id"]))
    if not camera_ids and isinstance(config.get("session_blocks_by_camera"), dict):
        camera_ids = [str(k) for k in config["session_blocks_by_camera"]]
    if not camera_ids and isinstance(meta.get("videos"), dict):
        camera_ids = [str(k) for k in meta["videos"]]

    changed = False
    if not config.get("input_blocks_by_camera"):
        raw_input_blocks = meta.get("input_blocks_by_camera") or meta.get(
            "input_analysis_blocks_by_camera"
        )
        if isinstance(raw_input_blocks, dict) and raw_input_blocks:
            config["input_blocks_by_camera"] = raw_input_blocks
            changed = True
        else:
            legacy_blocks = meta.get("input_analysis_blocks")
            if isinstance(legacy_blocks, list) and legacy_blocks and camera_ids:
                config["input_blocks_by_camera"] = {
                    cam: list(legacy_blocks) for cam in camera_ids
                }
                changed = True

    if not config.get("extra_person_windows_by_camera"):
        raw_exclusions = meta.get("extra_person_windows_by_camera")
        if isinstance(raw_exclusions, dict) and raw_exclusions:
            config["extra_person_windows_by_camera"] = raw_exclusions
            changed = True
        else:
            legacy_exclusions = meta.get("extra_person_windows")
            if isinstance(legacy_exclusions, list) and legacy_exclusions and camera_ids:
                config["extra_person_windows_by_camera"] = {
                    cam: list(legacy_exclusions) for cam in camera_ids
                }
                changed = True

    if changed:
        _atomic_write_json(config_path, config)
    return changed


def refresh_job(
    job_dir: Path,
    output_root: Path,
    repo_root: Path,
    *,
    include_all_sessions: bool = True,
    rebuild_zip: bool = True,
) -> None:
    """Recalculate one finished job's numbers and optionally rebuild its zip.

    Args:
        job_dir: Portal job folder.
        output_root: Folder holding one folder per session.
        repo_root: Working directory for the steps.
        include_all_sessions: Whether the session-report step should also
            rebuild study-wide CSVs.
        rebuild_zip: When True (default), rebuild ``<session_id>_results.zip``
            immediately. When False, remove any stale zip and clear
            ``result_zip`` in ``status.json`` so the zip is rebuilt lazily on
            the next download.

    Raises:
        Exception: Whatever a step raised; the job is then left unmarked.
    """
    job_dir = Path(job_dir)
    session_id = str(_session_id(job_dir))
    backfill_session_config_exclusions(job_dir)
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
    status = read_status(job_dir)
    if rebuild_zip:
        zip_path = bundle_result_zip(
            job_dir, session_id, Path(output_root) / session_id
        )
        # Keep the stored path in step with the rebuilt zip (an older folder
        # layout may have left it pointing somewhere that no longer exists).
        status["result_zip"] = str(zip_path)
    else:
        stale_candidates = {job_dir / f"{session_id}_results.zip"}
        existing_zip = result_zip_path(job_dir)
        if existing_zip is not None:
            stale_candidates.add(existing_zip)
        for stale_zip in stale_candidates:
            try:
                stale_zip.unlink(missing_ok=True)
            except OSError:
                pass
        status.pop("result_zip", None)
    write_status(job_dir, status)
    write_marker(job_dir)
    add_job_note(
        job_dir,
        f"Numbers recalculated on {date.today().isoformat()} with the updated "
        f"metric definitions ({METRICS_VERSION}). Download the results again "
        "to get them; tracking and video clips are unchanged.",
    )


def _newest_outdated_jobs(job_root: Path, output_root: Path) -> list[Path]:
    """Return outdated jobs deduplicated to the newest job per ``session_id``.

    Walks job folders newest-first so an older superseded job for a replaced
    session is never refreshed on top of the newer run's outputs.
    """
    seen_sessions: set[str] = set()
    selected: list[Path] = []
    for job_dir in sorted(job_root.iterdir(), reverse=True):
        if not job_dir.is_dir():
            continue
        session_id = _session_id(job_dir)
        if session_id is None:
            continue
        key = session_id.lower()
        if key in seen_sessions:
            continue
        seen_sessions.add(key)
        if needs_refresh(job_dir, output_root):
            selected.append(job_dir)
    selected.reverse()
    return selected


def refresh_outdated_jobs(
    job_root: Path,
    output_root: Path,
    repo_root: Path,
    lock: threading.Lock | None = None,
    log: Callable[[str], None] = print,
) -> dict[str, int]:
    """Recalculate every finished job made with older metric definitions.

    Deduplicates to the newest job per ``session_id`` and rebuilds the
    study-wide CSV tables atomically once at the end.

    Args:
        job_root: Folder holding the portal job folders.
        output_root: Folder holding one folder per session.
        repo_root: Working directory for the steps.
        lock: Held around each job, so recalculation never overlaps a real
            processing job.
        log: Where to print one line per job.

    Returns:
        Counts of jobs ``refreshed`` and ``failed``.
    """
    summary = {"refreshed": 0, "failed": 0}
    job_root = Path(job_root)
    output_root = Path(output_root)
    if not job_root.is_dir():
        return summary
    jobs = _newest_outdated_jobs(job_root, output_root)
    if not jobs:
        return summary
    _refreshing.set()
    try:
        for job_dir in jobs:
            if lock is not None:
                lock.acquire()
            try:
                refresh_job(
                    job_dir,
                    output_root,
                    repo_root,
                    include_all_sessions=False,
                    rebuild_zip=False,
                )
                summary["refreshed"] += 1
                log(f"Recalculated numbers for {job_dir.name}.")
            except Exception as error:  # noqa: BLE001 - one job must not stop the rest
                summary["failed"] += 1
                log(
                    f"Could not recalculate {job_dir.name} ({error}); "
                    "its earlier results are kept and it is retried next start."
                )
            finally:
                if lock is not None:
                    lock.release()
        if summary["refreshed"] > 0:
            from video_analysis.session_report import write_all_sessions_tables

            if lock is not None:
                lock.acquire()
            try:
                params = inspect.signature(write_all_sessions_tables).parameters
                if "latest_only" in params or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
                ):
                    write_all_sessions_tables(output_root, latest_only=True)
                else:
                    write_all_sessions_tables(output_root)
            except Exception as error:  # noqa: BLE001
                log(f"Could not rebuild all-sessions tables ({error}).")
            finally:
                if lock is not None:
                    lock.release()
    finally:
        _refreshing.clear()
    return summary

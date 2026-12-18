"""Per-job run records (``run_info.json`` and ``portal_runs.jsonl``)."""

from __future__ import annotations

import json
import subprocess
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from portal.jobs import read_json, tail_lines, write_json
from portal.update import git_run
from video_inference.paths import REPO_ROOT

STEP_TIMINGS = "step_timings.jsonl"
RUN_INFO = "run_info.json"
RUNS_JSONL = "portal_runs.jsonl"
RECORD_VERSION = 1
LOG_TAIL_LINES = 30
PHASE1_PREFIXES = ("compression", "pose inference", "extract anchors")

_LOCK = threading.Lock()


def record_step(
    job_dir: Path,
    step: str,
    camera: str | None,
    started: float,
    ended: float,
    ok: bool,
) -> None:
    """Append one step's timing to ``step_timings.jsonl`` (never raises)."""
    try:
        line = json.dumps(
            {
                "step": step,
                "camera": camera,
                "started": started,
                "ended": ended,
                "seconds": round(ended - started, 3),
                "ok": ok,
            }
        )
        with _LOCK, (Path(job_dir) / STEP_TIMINGS).open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")
    except Exception:  # noqa: BLE001
        pass


def _read_timings(job_dir: Path) -> list[dict]:
    path = job_dir / STEP_TIMINGS
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except ValueError:
            continue
    return sorted(rows, key=lambda r: r.get("started", 0))


def _git_commit() -> str | None:
    return git_run(REPO_ROOT, "rev-parse", "--short", "HEAD", timeout=5.0)


def _gpu_names() -> list[str]:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        return [line.strip() for line in out.stdout.splitlines() if line.strip()]
    except (OSError, subprocess.SubprocessError):
        return []


def _seconds_between(a: str | None, b: str | None) -> float | None:
    try:
        return (
            datetime.fromisoformat(str(b)) - datetime.fromisoformat(str(a))
        ).total_seconds()
    except (TypeError, ValueError):
        return None


def _phase_durations(timings: list[dict]) -> dict[str, float | None]:
    p1 = [t for t in timings if str(t.get("step", "")).startswith(PHASE1_PREFIXES)]
    p2 = [t for t in timings if t not in p1]
    span = lambda rows: (  # noqa: E731
        max(r["ended"] for r in rows) - min(r["started"] for r in rows)
        if rows
        else None
    )
    s1, s2 = span(p1), span(p2)
    wait = (
        max(0.0, min(r["started"] for r in p2) - max(r["ended"] for r in p1))
        if p1 and p2
        else None
    )
    busy = [s for s in (s1, s2) if s is not None]
    return {
        "phase1": s1,
        "label_wait": wait,
        "phase2": s2,
        "processing": sum(busy) if busy else None,
    }


def _video_info(config: Any, meta: dict) -> dict[str, dict]:
    videos: dict[str, dict] = {}
    for cam, info in (meta.get("videos") or {}).items():
        frames = Path(config.session_output_dir) / cam / "frames"
        ext = read_json(frames / "extraction_info.json")
        entry: dict[str, Any] = {
            "file_name": info.get("original_filename"),
            "size_mb": round(float(info.get("size_bytes", 0)) / 1e6, 2),
            "duration_s": info.get("duration_s"),
            "source_fps": ext.get("source_fps"),
            "achieved_frame_rate": ext.get("achieved_frame_rate"),
        }
        index = frames / "frame_index.csv"
        if index.exists():
            with index.open(encoding="utf-8") as fh:
                entry["frames_extracted"] = max(0, sum(1 for _ in fh) - 1)
        videos[cam] = entry
    return videos


def _task_results(config: Any) -> list[dict]:
    path = Path(config.session_output_dir) / "task_metrics.csv"
    if not path.exists():
        return []
    import pandas as pd

    table = pd.read_csv(path)
    cols = [
        c
        for c in ("camera_id", "task", "valid_seconds_both", "quality_verdict")
        if c in table.columns
    ]
    records: list[dict] = table[cols].to_dict(orient="records")
    return records


def _build_record(config: Any, state: str, error: BaseException | None) -> dict:
    job_dir = Path(config.job_dir)
    meta = read_json(job_dir / "submission_metadata.json")
    timings = _read_timings(job_dir)
    from video_analysis.session_report import METRICS_VERSION

    record: dict[str, Any] = {
        "record_version": RECORD_VERSION,
        "job_id": config.job_id,
        "session_id": config.session_id,
        "state": state,
        "created_at": meta.get("created_at"),
        "upload_finished_at": meta.get("upload_finished_at"),
        "finished_at": datetime.now().isoformat(timespec="seconds"),
        "code": {
            "git_commit": _git_commit(),
            "metrics_version": METRICS_VERSION,
            "pose_model": Path(str(config.model_path)).name,
            "gaze_model": config.gaze_model if config.include_gaze else None,
            "frame_rate": config.frame_rate,
        },
        "machine": {"gpus": _gpu_names()},
        "videos": _video_info(config, meta),
        "tasks_submitted": {
            cam: [b["name"] for b in blocks]
            for cam, blocks in (meta.get("analysis_blocks_by_camera") or {}).items()
        },
        "dropped_parts": meta.get("dropped_parts_by_camera"),
        "durations_s": {
            "upload": _seconds_between(
                meta.get("created_at"), meta.get("upload_finished_at")
            ),
            **_phase_durations(timings),
        },
        "steps": [
            {k: r.get(k) for k in ("step", "camera", "seconds", "ok")} for r in timings
        ],
        "results": _task_results(config) if state == "complete" else [],
    }
    if error is not None:
        record["failed_step"] = getattr(error, "portal_step_name", None)
        record["error"] = f"{type(error).__name__}: {error}"[-2000:]
        record["log_tail"] = tail_lines(job_dir / "job.log", LOG_TAIL_LINES)
    return record


def write_run_record(
    config: Any, state: str, error: BaseException | None = None
) -> dict[str, Any]:
    """Write ``run_info.json`` and append to ``portal_runs.jsonl`` (never raises)."""
    try:
        record = _build_record(config, state, error)
        write_json(Path(config.job_dir) / RUN_INFO, record)
        session_dir = Path(config.session_output_dir)
        if session_dir.is_dir():
            write_json(session_dir / RUN_INFO, record)
        output_root = Path(config.output_root)
        output_root.mkdir(parents=True, exist_ok=True)
        with _LOCK, (output_root / RUNS_JSONL).open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, default=str) + "\n")
        return record
    except Exception:  # noqa: BLE001
        return {}


def now() -> float:
    """Current epoch seconds (wrapped for tests)."""
    return time.time()

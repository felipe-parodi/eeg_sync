"""FastAPI web app for the local processing portal."""

from __future__ import annotations

import asyncio
import hmac
import json
import math
import mimetypes
import os
import re
import secrets
import shutil
import threading
import time
import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any

from fastapi import (
    BackgroundTasks,
    Depends,
    FastAPI,
    File,
    Form,
    HTTPException,
    Request,
    UploadFile,
)
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from jinja2 import Environment, FileSystemLoader, select_autoescape
from markupsafe import Markup
from starlette.responses import Response
from starlette.types import Scope

from video_inference.paths import OUTPUT_DIR, REPO_ROOT, UPLOAD_DIR

from .code_version import CodeVersion, read_code_version, update_waiting
from .jobs import (
    JOB_STAGES,
    MIN_PART_S,
    PORTAL_DEFAULT_FRAME_RATE,
    PORTAL_DEFAULT_MAX_PERSONS,
    PORTAL_DEFAULT_MODEL_PATH,
    PORTAL_TRACKER_BACKEND,
    PORTAL_TRACKER_NAME,
    VIDEO_EXTENSIONS,
    CompressionSettings,
    ExclusionWindow,
    PortalJobConfig,
    SessionBlock,
    atomic_write_text,
    describe_step,
    failed_status,
    final_upload_path_for,
    format_clock,
    job_session_id,
    mark_chunk_received,
    parse_timecode,
    probe_video_duration,
    read_job_notes,
    read_json,
    read_status,
    result_zip_path,
    resume_portal_job_phase2,
    run_portal_job,
    split_blocks_with_min_part,
    tail_lines,
    validate_direct_chunked_upload,
    write_json,
    write_status,
)

PORTAL_DISPLAY_NAME = "Video Processing Portal"
UPLOAD_ROOT = UPLOAD_DIR
JOB_ROOT = OUTPUT_DIR / "portal_jobs"
OUTPUT_ROOT = OUTPUT_DIR
CHUNK_SIZE_BYTES = 8 * 1024 * 1024
DEFAULT_MAX_JOB_UPLOAD_BYTES = 10 * 1024 * 1024 * 1024
DEFAULT_SESSION_TTL_SECONDS = 8 * 60 * 60
LOGIN_RATE_LIMIT_ATTEMPTS = 5
LOGIN_RATE_LIMIT_WINDOW_SECONDS = 5 * 60
ACTIVE_STATES = frozenset({"uploading", "queued", "running"})
ACTIVE_JOB_STATES = frozenset({"uploading", "queued", "running", "awaiting_annotation"})
POLLING_JOB_STATES = frozenset({"uploading", "queued", "running"})
FINISHED_STATES = frozenset({"complete", "failed"})
STALE_UPLOAD_S = 30 * 60
RESTART_EXIT_CODE = 3
RESTART_FLAG_NAME = ".restart_requested"
RESTART_POLL_S = 10.0
CODE_CHECK_S = 60.0
FAILURE_LOG_LINES = 30
VIDEO_LABELS = {"camera_a": "Video A", "camera_b": "Video B"}
TASK_NAME_SUGGESTIONS = ("grocery", "storybook", "synchrony")
SESSION_METRICS_CSV = "session_metrics.csv"
SESSION_REPORT_HTML = "report.html"
LOW_COVERAGE_THRESHOLD = 0.5
SESSION_FILE_SUFFIXES = frozenset(
    {".png", ".svg", ".jpg", ".mp4", ".csv", ".json", ".html"}
)
ARCHIVE_DIR_NAME = "_archive"
VIDEO_END_TOLERANCE_S = 1.0
JOB_STATE_CHIPS: dict[str, tuple[str, str]] = {
    "uploading": ("running", "Uploading"),
    "queued": ("running", "Waiting its turn"),
    "running": ("running", "Running"),
    "awaiting_annotation": ("waiting", "Waiting for you"),
    "complete": ("done", "Done"),
    "failed": ("failed", "Failed"),
}


@dataclass
class SessionState:
    """Server-side cache entry for one authenticated portal session."""

    expires_at: float
    csrf_token: str


SESSION_TOKENS: dict[str, SessionState] = {}
REVOKED_TOKENS: dict[str, float] = {}
LOGIN_FAILURES: dict[str, list[float]] = {}
JOB_RUN_LOCK = threading.Lock()
ANNOTATION_SUBMIT_LOCK = threading.Lock()
UPLOAD_STATE_LOCK = threading.Lock()


class SessionIdInUseError(ValueError):
    """The session ID already has results or an active job (HTTP 409)."""


# ---- Startup, lifecycle, and auto-restart ---------------------------------


def validate_startup_configuration() -> None:
    """Fail startup if required portal secrets are missing."""
    portal_password()
    portal_secret_key()


def restart_flag_path() -> Path:
    """File whose presence asks the portal to restart when idle."""
    return JOB_ROOT / RESTART_FLAG_NAME


def request_restart() -> Path:
    """Write the restart request marker."""
    flag = restart_flag_path()
    atomic_write_text(flag, datetime.now().isoformat(timespec="seconds"))
    return flag


def clear_restart_request() -> None:
    """Remove any leftover restart request."""
    restart_flag_path().unlink(missing_ok=True)


def auto_restart_enabled() -> bool:
    """False when ``PORTAL_AUTO_RESTART`` is disabled."""
    return os.environ.get("PORTAL_AUTO_RESTART", "").strip().lower() not in {
        "0",
        "false",
        "no",
        "off",
    }


def _job_dirs() -> list[Path]:
    if not JOB_ROOT.exists():
        return []
    return [
        d for d in JOB_ROOT.iterdir() if d.is_dir() and (d / "status.json").exists()
    ]


def _upload_last_activity(job_dir: Path) -> float:
    """Latest mtime across ``status.json`` and received chunk receipts."""
    latest = 0.0
    try:
        latest = (job_dir / "status.json").stat().st_mtime
    except OSError:
        pass
    receipts = UPLOAD_ROOT / job_dir.name / "chunk_receipts"
    if receipts.is_dir():
        for p in receipts.rglob("*.json"):
            try:
                latest = max(latest, p.stat().st_mtime)
            except OSError:
                continue
    return latest


def _is_stale_upload(job_dir: Path, now: float) -> bool:
    last = _upload_last_activity(job_dir)
    return last <= 0.0 or (now - last) > STALE_UPLOAD_S


def portal_is_idle(now: float | None = None) -> bool:
    """True when no job is actively uploading, queued, running, or refreshing."""
    from portal import refresh

    if refresh.is_refreshing():
        return False
    now = time.time() if now is None else now
    for job_dir in _job_dirs():
        state = str(read_status(job_dir).get("state", ""))
        if state not in ACTIVE_STATES:
            continue
        if state == "uploading" and _is_stale_upload(job_dir, now):
            continue
        return False
    return True


def restart_due() -> bool:
    """Consume a pending restart request if the portal is idle."""
    flag = restart_flag_path()
    if not flag.exists() or not portal_is_idle():
        return False
    flag.unlink(missing_ok=True)
    return True


def tidy_jobs_on_startup() -> dict[str, int]:
    """Keep job history across restarts, fail interrupted jobs, purge stale uploads."""
    summary = {"kept": 0, "interrupted": 0, "uploads_removed": 0}
    keep_uploads: set[str] = set()
    for job_dir in _job_dirs():
        summary["kept"] += 1
        status = read_status(job_dir)
        state = str(status.get("state", ""))
        if state in ACTIVE_STATES or state == "finalizing":
            write_status(
                job_dir,
                {
                    **status,
                    "state": "failed",
                    "message": (
                        "The portal was restarted while this job was in progress, "
                        "so it stopped. Please submit the session again."
                    ),
                    "error": f"Interrupted by a portal restart (state was {state}).",
                },
            )
            summary["interrupted"] += 1
        elif state == "awaiting_annotation":
            keep_uploads.add(job_dir.name)
    if UPLOAD_ROOT.exists():
        for upload_dir in UPLOAD_ROOT.iterdir():
            if upload_dir.is_dir() and upload_dir.name not in keep_uploads:
                shutil.rmtree(upload_dir, ignore_errors=True)
                summary["uploads_removed"] += 1
    return summary


def check_for_code_update(
    started: CodeVersion | None, repo_root: Path = REPO_ROOT
) -> bool:
    """Request a restart when newer code is checked out on ``master``."""
    if not auto_restart_enabled() or restart_flag_path().exists():
        return False
    current = read_code_version(repo_root)
    if current is None or not update_waiting(started, current):
        return False
    request_restart()
    print(
        f"New code on {current.branch} ({current.commit[:7]}): the portal will "
        "restart as soon as no job is running.",
        flush=True,
    )
    return True


async def _restart_when_idle_loop(started: CodeVersion | None = None) -> None:
    """Exit with ``RESTART_EXIT_CODE`` once a restart is requested and idle."""
    last_code_check = time.monotonic()
    while True:
        await asyncio.sleep(RESTART_POLL_S)
        if started is not None and time.monotonic() - last_code_check >= CODE_CHECK_S:
            last_code_check = time.monotonic()
            try:
                await asyncio.to_thread(check_for_code_update, started, REPO_ROOT)
            except (OSError, ValueError):
                pass
        try:
            due = False
            if JOB_RUN_LOCK.acquire(blocking=False):
                try:
                    due = restart_due()
                finally:
                    JOB_RUN_LOCK.release()
        except (OSError, ValueError):
            due = False
        if due:
            print(
                "Restart requested and no job is running: restarting now.", flush=True
            )
            os._exit(RESTART_EXIT_CODE)


def start_metrics_refresh() -> threading.Thread:
    """Recalculate outdated finished sessions in the background under ``JOB_RUN_LOCK``."""
    from portal import refresh

    def run() -> None:
        summary = refresh.refresh_outdated_jobs(
            JOB_ROOT, OUTPUT_ROOT, REPO_ROOT, lock=JOB_RUN_LOCK
        )
        if summary["refreshed"] or summary["failed"]:
            print(
                f"Recalculated numbers for {summary['refreshed']} finished "
                f"session(s); {summary['failed']} could not be recalculated.",
                flush=True,
            )

    thread = threading.Thread(target=run, name="metrics-refresh", daemon=True)
    thread.start()
    return thread


@asynccontextmanager
async def portal_lifespan(_: FastAPI) -> AsyncIterator[None]:
    """Validate secrets, tidy jobs, start metrics refresh, and watch for restarts."""
    validate_startup_configuration()
    clear_restart_request()
    started = read_code_version(REPO_ROOT)
    if started is not None:
        mode = (
            "; restarts by itself when master gets new commits."
            if auto_restart_enabled()
            else " (automatic restart on new code is off)."
        )
        print(
            f"Portal code: {started.branch} at {started.commit[:7]}{mode}", flush=True
        )
    summary = tidy_jobs_on_startup()
    if summary["interrupted"]:
        print(
            f"Marked {summary['interrupted']} job(s) interrupted by the restart.",
            flush=True,
        )
    start_metrics_refresh()
    watcher = asyncio.create_task(_restart_when_idle_loop(started))
    try:
        yield
    finally:
        watcher.cancel()


# ---- Templates, static files, and FastAPI app -----------------------------

PORTAL_PACKAGE_DIR = Path(__file__).resolve().parent
TEMPLATE_DIR = PORTAL_PACKAGE_DIR / "templates"
STATIC_DIR = PORTAL_PACKAGE_DIR / "static"
STATIC_SUFFIXES = frozenset({".css", ".js"})


def script_json(value: Any) -> Markup:
    """Serialize ``value`` as JSON safe inside a ``<script>`` tag."""
    text = (
        json.dumps(value)
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
    )
    return Markup(text)


TEMPLATES = Environment(
    loader=FileSystemLoader(TEMPLATE_DIR),
    autoescape=select_autoescape(enabled_extensions=("html",), default=True),
)
TEMPLATES.filters["script_json"] = script_json

for _mime, _ext in (
    ("text/javascript", ".js"),
    ("text/css", ".css"),
    ("video/mp4", ".mp4"),
    ("image/svg+xml", ".svg"),
    ("text/csv", ".csv"),
):
    mimetypes.add_type(_mime, _ext)


class PortalStaticFiles(StaticFiles):
    """Static mount serving only ``.css`` and ``.js`` files."""

    async def get_response(self, path: str, scope: Scope) -> Response:
        if Path(path).suffix.lower() not in STATIC_SUFFIXES:
            raise HTTPException(status_code=404, detail="Not Found")
        return await super().get_response(path, scope)


app = FastAPI(title=PORTAL_DISPLAY_NAME, lifespan=portal_lifespan)
app.mount("/static", PortalStaticFiles(directory=STATIC_DIR), name="static")


@app.middleware("http")
async def _security_headers_middleware(request: Request, call_next: Any) -> Response:
    response: Response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "same-origin")
    if "/files/" in request.url.path and Path(request.url.path).suffix.lower() in {
        ".html",
        ".svg",
    }:
        response.headers.setdefault(
            "Content-Security-Policy",
            "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; media-src 'self'; script-src 'none'; frame-ancestors 'none'",
        )
    return response


# ---- Config, signed stateless sessions, and CSRF --------------------------


def _env_secret(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(f"{name} must be set")
    return value


def _env_int(name: str, default: int) -> int:
    return int(os.environ.get(name, default))


def portal_password() -> str:
    """Return the configured shared portal password."""
    return _env_secret("PORTAL_PASSWORD")


def portal_secret_key() -> str:
    """Return the configured secret key used to sign session cookies."""
    return _env_secret("PORTAL_SECRET_KEY")


def session_ttl_seconds() -> int:
    """Return the session lifetime in seconds."""
    return _env_int("PORTAL_SESSION_TTL_SECONDS", DEFAULT_SESSION_TTL_SECONDS)


def cookie_secure() -> bool:
    """Return whether session cookies require HTTPS."""
    return os.environ.get("PORTAL_COOKIE_SECURE", "true").lower() not in {
        "0",
        "false",
        "no",
    }


def max_job_upload_bytes() -> int:
    """Return the per-job upload byte cap."""
    return _env_int("PORTAL_MAX_JOB_UPLOAD_BYTES", DEFAULT_MAX_JOB_UPLOAD_BYTES)


def max_chunk_upload_bytes() -> int:
    """Return the per-chunk upload byte cap."""
    return _env_int("PORTAL_MAX_CHUNK_BYTES", CHUNK_SIZE_BYTES)


def validate_upload_size_limits(video_a_size: int, video_b_size: int) -> None:
    """Validate declared upload sizes against configured caps."""
    if video_a_size < 0 or video_b_size < 0:
        raise ValueError("Uploaded video sizes must be non-negative")
    total_size = video_a_size + video_b_size
    max_total = max_job_upload_bytes()
    if total_size > max_total:
        raise ValueError(
            f"Upload is {total_size} bytes, above the per-job limit of {max_total} bytes"
        )
    if max_chunk_upload_bytes() > CHUNK_SIZE_BYTES:
        raise ValueError(
            f"PORTAL_MAX_CHUNK_BYTES cannot exceed the browser chunk size ({CHUNK_SIZE_BYTES} bytes)"
        )


def _hmac_hex(message: str) -> str:
    return hmac.new(
        portal_secret_key().encode("utf-8"), message.encode("utf-8"), "sha256"
    ).hexdigest()


def _derive_csrf(token: str) -> str:
    return _hmac_hex(f"csrf:{token}")


def _verify_signed_token(token: str) -> float | None:
    """Verify an HMAC-signed stateless token and return its expiry timestamp, or None."""
    parts = token.split(".")
    if len(parts) != 3:
        return None
    exp_s, nonce, sig = parts
    try:
        exp = float(int(exp_s))
    except ValueError:
        return None
    if exp < time.time():
        return None
    try:
        expected = _hmac_hex(f"{exp_s}.{nonce}")
    except RuntimeError:
        return None
    return exp if secrets.compare_digest(sig, expected) else None


def create_session_token() -> str:
    """Create an HMAC-signed session token (survives restarts) and cache it in ``SESSION_TOKENS``."""
    exp = int(time.time()) + session_ttl_seconds()
    nonce = secrets.token_urlsafe(16)
    body = f"{exp}.{nonce}"
    token = f"{body}.{_hmac_hex(body)}"
    SESSION_TOKENS[token] = SessionState(
        expires_at=float(exp), csrf_token=_derive_csrf(token)
    )
    return token


def validate_session_token(token: str) -> bool:
    """Return whether a session token is valid (in-memory or HMAC-signed) and unexpired."""
    if not token or token in REVOKED_TOKENS:
        return False
    state = SESSION_TOKENS.get(token)
    if state is not None:
        if state.expires_at < time.time():
            SESSION_TOKENS.pop(token, None)
            return False
        return True
    return _verify_signed_token(token) is not None


def csrf_token_for_session(token: str) -> str:
    """Return the deterministic CSRF token tied to an authenticated session."""
    state = SESSION_TOKENS.get(token)
    if state is not None and state.expires_at >= time.time():
        return state.csrf_token
    if validate_session_token(token):
        return _derive_csrf(token)
    raise HTTPException(status_code=401, detail="Login required")


def _is_json_or_upload_request(request: Request) -> bool:
    """True when failed auth must return HTTP 401 instead of a 303 redirect to ``/login``."""
    path = request.url.path
    headers = request.headers
    return (
        path.startswith("/uploads/")
        or path.endswith(("/annotations", "/gaze-labels", "/status.json"))
        or "application/json" in headers.get("accept", "").lower()
        or "application/json" in headers.get("content-type", "").lower()
        or bool(headers.get("x-csrf-token"))
    )


def require_auth(request: Request) -> str:
    """Require a valid ``portal_session`` cookie and return its token."""
    cookie = str(request.cookies.get("portal_session", ""))
    if not validate_session_token(cookie):
        if _is_json_or_upload_request(request):
            raise HTTPException(status_code=401, detail="Login required")
        raise HTTPException(status_code=303, headers={"Location": "/login"})
    return cookie


def require_csrf(request: Request) -> str:
    """Require an authenticated session plus a matching ``X-CSRF-Token`` header."""
    session_token = require_auth(request)
    expected = csrf_token_for_session(session_token)
    supplied = request.headers.get("x-csrf-token", "")
    if not supplied or not secrets.compare_digest(supplied, expected):
        raise HTTPException(status_code=403, detail="Invalid CSRF token")
    return session_token


def _render_page(
    template_name: str, title: str, session_token: str | None = None, **context: Any
) -> HTMLResponse:
    header_csrf = csrf_token_for_session(session_token) if session_token else None
    return HTMLResponse(
        TEMPLATES.get_template(template_name).render(
            title=title,
            portal_name=PORTAL_DISPLAY_NAME,
            header_csrf=header_csrf,
            **context,
        )
    )


# ---- Slugs, job lookup, blocks, and submission metadata -------------------


def _slug(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", value.strip()).strip("_")
    if not cleaned:
        raise ValueError("name cannot be empty")
    return cleaned


def _require_job_dir(job_id: str, must_exist: bool = True) -> tuple[str, Path]:
    try:
        safe_id = _slug(job_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail="Job not found") from exc
    job_dir = JOB_ROOT / safe_id
    if must_exist and not job_dir.exists():
        raise HTTPException(status_code=404, detail="Job not found")
    return safe_id, job_dir


def _parse_time_range(start_raw: str, end_raw: str, what: str) -> tuple[float, float]:
    times = []
    for raw, field_name in ((start_raw, "start"), (end_raw, "end")):
        try:
            times.append(parse_timecode(raw))
        except ValueError as error:
            raise ValueError(f"{what} has a bad {field_name} time. {error}") from error
    if times[1] <= times[0]:
        raise ValueError(
            f"{what} must end after it starts (start {start_raw}, end {end_raw})."
        )
    return times[0], times[1]


def _parse_blocks_text(text: str, video: str = "Video A") -> list[SessionBlock]:
    """Parse one camera's task lines (``name,start,end[,color]``)."""
    blocks: list[SessionBlock] = []
    raw_names: dict[str, str] = {}
    for line_no, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) not in {3, 4}:
            raise ValueError(f"{video} task line {line_no} must be: name,start,end")
        name, start_raw, end_raw = parts[:3]
        try:
            safe_name = _slug(name)
        except ValueError as error:
            msg = (
                f'{video} task {line_no} name "{name}" has no letters or numbers.'
                if name
                else f"{video} task {line_no} has no name."
            )
            raise ValueError(msg) from error
        what = f'{video} task "{name}"'
        start_s, end_s = _parse_time_range(start_raw, end_raw, what)
        if end_s - start_s < MIN_PART_S:
            raise ValueError(
                f"{what} is only {end_s - start_s:g} s long. "
                f"Tasks must be at least {MIN_PART_S:g} s."
            )
        if safe_name in raw_names:
            other = raw_names[safe_name]
            if other == name:
                raise ValueError(
                    f'{video} has two tasks named "{name}". Give each task a different name.'
                )
            raise ValueError(
                f'{video} task names "{other}" and "{name}" both become '
                f'"{safe_name}" in file names. Give each task a different name.'
            )
        raw_names[safe_name] = name
        blocks.append(
            SessionBlock(
                safe_name,
                start_s,
                end_s,
                parts[3] if len(parts) == 4 and parts[3] else "gray",
            )
        )
    if not blocks:
        raise ValueError(f"{video} needs at least one task.")
    return blocks


def _parse_exclusions_text(text: str, video: str = "Video A") -> list[ExclusionWindow]:
    """Parse one camera's extra-person windows (``start,end[,reason]``)."""
    exclusions: list[ExclusionWindow] = []
    for line_no, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",", maxsplit=2)]
        if len(parts) < 2:
            raise ValueError(
                f"{video} extra-person window line {line_no} must be: start,end,reason"
            )
        start_s, end_s = _parse_time_range(
            parts[0], parts[1], f"{video} extra-person window {line_no}"
        )
        exclusions.append(
            ExclusionWindow(start_s, end_s, parts[2] if len(parts) == 3 else "")
        )
    return exclusions


def _part_number(name: str) -> int:
    tail = name.rsplit("_part", 1)[-1]
    return int(tail) if "_part" in name and tail.isdigit() else 0


def plan_camera_blocks(
    blocks: list[SessionBlock],
    exclusions: list[ExclusionWindow],
    video: str = "Video A",
) -> tuple[list[SessionBlock], list[SessionBlock]]:
    """Split one camera's tasks around extra-person windows and check for clashes."""
    kept: list[SessionBlock] = []
    dropped: list[SessionBlock] = []
    generated_by: dict[str, tuple[str, list[str]]] = {}
    for block in blocks:
        b_kept, b_dropped = split_blocks_with_min_part([block], exclusions)
        if not b_kept and not b_dropped:
            raise ValueError(
                f'{video} task "{block.name}" ({format_clock(block.start_s)} to '
                f"{format_clock(block.end_s)}) is entirely inside an extra-person "
                "window, so none of it can be analysed. Remove the task or correct the window."
            )
        if not b_kept:
            raise ValueError(
                f"After removing extra-person windows, every piece of {video} task "
                f'"{block.name}" is shorter than {MIN_PART_S:g} s. Remove the task or correct the windows.'
            )
        part_names = sorted((p.name for p in b_kept + b_dropped), key=_part_number)
        if part_names != [block.name]:
            for part_name in part_names:
                generated_by[part_name] = (block.name, part_names)
        kept.extend(b_kept)
        dropped.extend(b_dropped)
    for block in blocks:
        if block.name in generated_by:
            owner, part_names = generated_by[block.name]
            listed = ", ".join(part_names[:-1]) + f" and {part_names[-1]}"
            raise ValueError(
                f'{video} task name "{block.name}" clashes with a piece of task '
                f'"{owner}", which an extra-person window splits into {listed}. '
                f'Rename "{block.name}".'
            )
    return kept, dropped


def build_submission_metadata(
    job_id: str,
    created_at: str,
    safe_session_id: str,
    blocks_text: str,
    exclusions_text: str,
    video_a_name: str,
    video_b_name: str,
    video_a_size: int,
    video_b_size: int,
    include_gaze: bool,
    blocks_text_b: str | None = None,
    exclusions_text_b: str | None = None,
    replace_existing: bool = False,
) -> dict[str, Any]:
    """Validate and build the durable metadata record for a submitted job."""
    cam_inputs = [
        ("camera_a", video_a_name, video_a_size, blocks_text, exclusions_text),
        (
            "camera_b",
            video_b_name,
            video_b_size,
            blocks_text if blocks_text_b is None else blocks_text_b,
            exclusions_text if exclusions_text_b is None else exclusions_text_b,
        ),
    ]
    for _, name, size, _, _ in cam_inputs:
        if name and size <= 0:
            raise ValueError("Uploaded videos must be non-empty")
    active = [(cid, n, sz, bt, et) for cid, n, sz, bt, et in cam_inputs if n and sz > 0]
    if not active:
        raise ValueError("At least one GoPro video is required.")
    for _, name, _, _, _ in active:
        if Path(name).suffix.lower() not in VIDEO_EXTENSIONS:
            raise ValueError(f"Unsupported video extension: {name}")
    validate_upload_size_limits(video_a_size, video_b_size)

    exclusions_by_camera = {
        cid: _parse_exclusions_text(et, VIDEO_LABELS[cid])
        for cid, _, _, _, et in cam_inputs
    }
    in_blocks: dict[str, list[SessionBlock]] = {}
    out_blocks: dict[str, list[SessionBlock]] = {}
    dropped_by_cam: dict[str, list[dict[str, Any]]] = {}
    videos: dict[str, dict[str, Any]] = {}
    for cid, name, size, bt, _ in active:
        video = VIDEO_LABELS[cid]
        parsed = _parse_blocks_text(bt, video)
        kept, dropped = plan_camera_blocks(parsed, exclusions_by_camera[cid], video)
        in_blocks[cid], out_blocks[cid] = parsed, kept
        dropped_by_cam[cid] = [
            {
                "name": p.name,
                "start_s": p.start_s,
                "end_s": p.end_s,
                "duration_s": round(p.end_s - p.start_s, 3),
                "reason": f"shorter than {MIN_PART_S:g} s after removing extra-person windows",
            }
            for p in dropped
        ]
        videos[cid] = {
            "original_filename": name,
            "size_bytes": size,
            "chunk_count": math.ceil(size / CHUNK_SIZE_BYTES),
        }

    first_cam = next(iter(in_blocks))
    legacy_blocks = out_blocks[first_cam]
    comp = CompressionSettings()
    return {
        "schema_version": "1.0.0",
        "portal_name": PORTAL_DISPLAY_NAME,
        "job_id": job_id,
        "created_at": created_at,
        "session_id": safe_session_id,
        "raw_inputs": {
            "analysis_blocks_text": blocks_text,
            "analysis_blocks_text_a": cam_inputs[0][3],
            "analysis_blocks_text_b": cam_inputs[1][3],
            "extra_person_windows_text": exclusions_text,
            "extra_person_windows_text_a": cam_inputs[0][4],
            "extra_person_windows_text_b": cam_inputs[1][4],
        },
        "input_analysis_blocks": [asdict(b) for b in in_blocks[first_cam]],
        "input_analysis_blocks_by_camera": {
            c: [asdict(b) for b in bs] for c, bs in in_blocks.items()
        },
        "extra_person_windows": [asdict(e) for e in exclusions_by_camera[first_cam]],
        "extra_person_windows_by_camera": {
            c: [asdict(e) for e in exclusions_by_camera[c]] for c in in_blocks
        },
        "analysis_blocks": [asdict(b) for b in legacy_blocks],
        "analysis_blocks_by_camera": {
            c: [asdict(b) for b in bs] for c, bs in out_blocks.items()
        },
        "blocks": [asdict(b) for b in legacy_blocks],
        "min_part_s": MIN_PART_S,
        "dropped_parts_by_camera": dropped_by_cam,
        "replace_existing": replace_existing,
        "videos": videos,
        "video_a_name": video_a_name,
        "video_b_name": video_b_name,
        "video_a_size": video_a_size,
        "video_b_size": video_b_size,
        "video_a_chunks": videos.get("camera_a", {}).get("chunk_count", 0),
        "video_b_chunks": videos.get("camera_b", {}).get("chunk_count", 0),
        "upload": {"protocol": "browser_chunked", "chunk_size_bytes": CHUNK_SIZE_BYTES},
        "processing": {
            "include_gaze": include_gaze,
            "analysis_window_only": True,
            "inference_backend": "ultralytics",
            "pose_model": PORTAL_DEFAULT_MODEL_PATH,
            "tracker_backend": PORTAL_TRACKER_BACKEND,
            "tracker_name": PORTAL_TRACKER_NAME,
            "frame_rate": PORTAL_DEFAULT_FRAME_RATE,
            "max_persons": PORTAL_DEFAULT_MAX_PERSONS,
            "compression_size_threshold_mb": comp.size_threshold_mb,
            "compression_target_fps": comp.target_fps,
            "compression_max_width": comp.max_width,
            "compression_quality": comp.quality,
            "compression_encoders": list(comp.encoder_order),
        },
        "include_gaze": include_gaze,
    }


def _write_submission_metadata(job_dir: Path, metadata: dict[str, Any]) -> None:
    for filename in ("upload_meta.json", "submission_metadata.json"):
        write_json(job_dir / filename, metadata)


def _read_upload_meta(job_dir: Path) -> dict:
    meta_path = job_dir / "upload_meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"Upload metadata not found for job {job_dir.name}")
    payload = json.loads(meta_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Upload metadata must be a JSON object: {meta_path}")
    return payload


def _blocks_by_camera_from_meta(meta: dict) -> dict[str, list[SessionBlock]]:
    by_cam = meta.get("analysis_blocks_by_camera")
    if by_cam:
        return {c: [SessionBlock(**b) for b in bs] for c, bs in by_cam.items()}
    legacy = [SessionBlock(**b) for b in meta.get("analysis_blocks", meta["blocks"])]
    return {c: legacy for c in meta.get("videos", {"camera_a": {}, "camera_b": {}})}


def _config_from_chunked_upload(
    safe_job_id: str,
    upload_dir: Path,
    job_dir: Path,
    meta: dict,
    *,
    probe: bool = True,
) -> PortalJobConfig:
    ffprobe_bin = os.environ.get("PORTAL_FFPROBE_BIN", "ffprobe")
    paths: dict[str, Path | None] = {"camera_a": None, "camera_b": None}
    for cid, cam in meta["videos"].items():
        if probe:
            paths[cid] = validate_direct_chunked_upload(
                upload_dir=upload_dir,
                camera_id=cid,
                original_filename=cam["original_filename"],
                total_chunks=int(cam["chunk_count"]),
                expected_size_bytes=int(cam["size_bytes"]),
                probe=True,
                ffprobe_bin=ffprobe_bin,
            )
        else:
            paths[cid] = final_upload_path_for(
                upload_dir, cid, cam["original_filename"]
            )
    blocks_by_camera = _blocks_by_camera_from_meta(meta)
    return PortalJobConfig(
        job_id=safe_job_id,
        session_id=meta["session_id"],
        video_a=paths["camera_a"],
        video_b=paths["camera_b"],
        job_dir=job_dir,
        output_root=OUTPUT_ROOT,
        session_config_path=job_dir / "session_config.json",
        blocks=next(iter(blocks_by_camera.values())),
        blocks_by_camera=blocks_by_camera,
        include_gaze=bool(meta.get("include_gaze", False)),
    )


# ---- Background job runners -----------------------------------------------


def _run_with_job_lock(job_dir: Path, action: Callable[[], None]) -> None:
    """Run one processing action under the in-process GPU job lock."""
    if not JOB_RUN_LOCK.acquire(blocking=False):
        stage = read_status(job_dir).get("stage") or "upload"
        write_status(
            job_dir,
            {
                "state": "queued",
                "message": "Waiting for another job to finish first.",
                "stage": stage,
                "current_step": "queued",
            },
        )
        JOB_RUN_LOCK.acquire()
    try:
        action()
    finally:
        JOB_RUN_LOCK.release()


def _record_background_failure(job_dir: Path, error: BaseException, phase: int) -> None:
    status = read_status(job_dir)
    if status.get("state") == "failed" and status.get("error"):
        return
    write_status(job_dir, failed_status(status.get("current_step"), error, phase=phase))


def _run_background_phase(
    safe_job_id: str, job_dir: Path, phase: int, action: Callable[[], None]
) -> None:
    try:
        _run_with_job_lock(job_dir, action)
    except Exception as error:  # noqa: BLE001
        _record_background_failure(job_dir, error, phase=phase)
        label = "phase 2 " if phase == 2 else ""
        print(
            f"Job {safe_job_id} {label}failed. See {job_dir / 'job.log'} for the full subprocess log.",
            flush=True,
        )


def run_chunked_portal_job(safe_job_id: str, upload_dir: Path, job_dir: Path) -> None:
    """Assemble chunked uploads and run Phase 1."""

    def action() -> None:
        meta = _read_upload_meta(job_dir)
        write_status(
            job_dir,
            {
                "state": "running",
                "message": "Finalizing uploaded video chunks.",
                "current_step": "finalize uploads",
            },
        )
        config = _config_from_chunked_upload(
            safe_job_id, upload_dir, job_dir, meta, probe=True
        )
        run_portal_job(config, REPO_ROOT)

    _run_background_phase(safe_job_id, job_dir, phase=1, action=action)


def resume_portal_job_phase2_background(safe_job_id: str, job_dir: Path) -> None:
    """Continue a portal job after annotations arrive (Phase 2)."""

    def action() -> None:
        meta = _read_upload_meta(job_dir)
        config = _config_from_chunked_upload(
            safe_job_id, UPLOAD_ROOT / safe_job_id, job_dir, meta, probe=False
        )
        resume_portal_job_phase2(config, REPO_ROOT)

    _run_background_phase(safe_job_id, job_dir, phase=2, action=action)


# ---- Home, sessions, and status views -------------------------------------


def job_state_chip(state: str) -> tuple[str, str]:
    """Return ``(chip_kind, label)`` for a raw job state."""
    return JOB_STATE_CHIPS.get(state, ("unknown", state or "Unknown"))


def _format_when(moment: datetime) -> str:
    return f"{moment.day} {moment:%b %Y, %H:%M}"


def job_times(job_dir: Path, state: str) -> dict[str, str]:
    """Return formatted submission and last-update timestamps for a job."""
    try:
        submitted = _format_when(
            datetime.strptime("_".join(job_dir.name.split("_")[:2]), "%Y%m%d_%H%M%S")
        )
    except ValueError:
        submitted = ""
    try:
        updated = _format_when(
            datetime.fromtimestamp((job_dir / "status.json").stat().st_mtime)
        )
    except OSError:
        updated = ""
    return {
        "submitted": submitted,
        "updated": updated,
        "updated_label": "Finished" if state in FINISHED_STATES else "Last update",
    }


def _job_rows() -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    if not JOB_ROOT.is_dir():
        return rows
    for status_path in sorted(JOB_ROOT.glob("*/status.json"), reverse=True):
        job_dir = status_path.parent
        status = read_status(job_dir)
        state = str(status.get("state", "unknown"))
        kind, label = job_state_chip(state)
        rows.append(
            {
                "job_id": job_dir.name,
                "state": state,
                "message": str(status.get("message", "")),
                "chip_kind": kind,
                "chip_label": label,
                **job_times(job_dir, state),
            }
        )
    rows.sort(key=lambda row: row["state"] not in ACTIVE_JOB_STATES)
    return rows


def overall_session_verdict(table: Any) -> tuple[str, str]:
    """Summarize a session's blocks/tasks as one verdict chip."""
    import pandas as pd

    if len(table) == 0:
        return ("insufficient", "Not enough data")
    if "quality_verdict" in table.columns:
        verdicts = {str(v).strip().lower() for v in table["quality_verdict"].dropna()}
        if "insufficient" in verdicts:
            return ("insufficient", "Not enough data")
        if "check" in verdicts:
            return ("check", "Check")
        return ("ok", "Looks OK")
    if "coverage_both" not in table.columns:
        return ("insufficient", "Not enough data")
    coverage = pd.to_numeric(table["coverage_both"], errors="coerce")
    n_low = int((coverage.isna() | (coverage < LOW_COVERAGE_THRESHOLD)).sum())
    return (
        ("ok", "Looks OK")
        if n_low == 0
        else ("check", f"Check {n_low} block{'' if n_low == 1 else 's'}")
    )


def _session_dir_is_addressable(name: str) -> bool:
    try:
        return _slug(name) == name
    except ValueError:
        return False


def format_file_size(path: Path) -> str:
    """Describe a file's size in plain units (``"125 MB"``, ``"1.2 GB"``)."""
    try:
        size = Path(path).stat().st_size
    except OSError:
        return ""
    if size >= 1e9:
        return f"{size / 1e9:.1f} GB"
    if size >= 1e8:
        return f"{size / 1e6:.0f} MB"
    return f"{max(size / 1e6, 0.1):.1f} MB"


def session_result_zips() -> dict[str, Path]:
    """Map each session ID to the results zip of its newest finished job."""
    found: dict[str, Path] = {}
    seen: set[str] = set()
    if not JOB_ROOT.is_dir():
        return found
    for job_dir in sorted(JOB_ROOT.iterdir(), reverse=True):
        if not job_dir.is_dir():
            continue
        sid = job_session_id(job_dir)
        if not sid or sid in seen:
            continue
        seen.add(sid)
        if read_status(job_dir).get("state") != "complete":
            continue
        zip_path = result_zip_path(job_dir)
        if zip_path is not None:
            found[sid] = zip_path
    return found


def _is_latest_job_for_session(job_dir: Path, session_id: str) -> bool:
    """True when no newer job folder under ``JOB_ROOT`` targets ``session_id``."""
    if not JOB_ROOT.is_dir():
        return True
    target = session_id.lower()
    for other in sorted(JOB_ROOT.iterdir(), reverse=True):
        if not other.is_dir():
            continue
        if other.name == job_dir.name:
            return True
        other_sid = job_session_id(other)
        if other_sid and other_sid.lower() == target:
            return False
    return True


def session_rows() -> list[dict[str, Any]]:
    """List every processed session under ``OUTPUT_ROOT``, newest first."""
    import pandas as pd

    if not OUTPUT_ROOT.is_dir():
        return []
    found: list[tuple[float, dict[str, Any]]] = []
    zips = session_result_zips()
    for session_dir in OUTPUT_ROOT.iterdir():
        if session_dir.name.startswith("_") or not session_dir.is_dir():
            continue
        metrics_path = session_dir / SESSION_METRICS_CSV
        if not metrics_path.is_file():
            continue
        mtime = metrics_path.stat().st_mtime
        tasks_path = session_dir / "task_metrics.csv"
        verdict_path = tasks_path if tasks_path.is_file() else metrics_path
        try:
            kind, label = overall_session_verdict(pd.read_csv(verdict_path))
        except (OSError, ValueError):
            kind, label = ("unknown", "Could not read results")
        cameras = sorted(
            c.name.removeprefix("camera_").upper()
            for c in session_dir.glob("camera_*")
            if c.is_dir()
        )
        name = session_dir.name
        routable = _session_dir_is_addressable(name)
        zip_path = zips.get(name)
        found.append(
            (
                mtime,
                {
                    "session_id": name,
                    "cameras": cameras,
                    "processed": datetime.fromtimestamp(mtime).strftime(
                        "%d %b %Y, %H:%M"
                    ),
                    "verdict_kind": kind,
                    "verdict_label": label,
                    "link": f"/sessions/{name}" if routable else None,
                    "download": (
                        f"/sessions/{name}/download" if routable and zip_path else None
                    ),
                    "download_size": format_file_size(zip_path) if zip_path else "",
                },
            )
        )
    found.sort(key=lambda item: item[0], reverse=True)
    return [row for _, row in found]


def _session_dir(session_id: str) -> Path:
    try:
        safe_id = _slug(session_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail="Session not found") from exc
    session_dir = OUTPUT_ROOT / safe_id
    if not (session_dir / SESSION_METRICS_CSV).is_file():
        raise HTTPException(status_code=404, detail="Session not found")
    return session_dir


PORTAL_BAR_CSS = (
    ".portal-bar{display:flex;flex-wrap:wrap;align-items:center;gap:.75rem 1.25rem;"
    "margin:0 0 1.25rem;padding:.75rem 1rem;border:1px solid #c6cad1;border-radius:8px;background:#fff;font:inherit}"
    ".portal-bar a{color:#005a8c;font-weight:600}"
    ".portal-bar .portal-bar__download{background:#0072b2;color:#fff;padding:.45rem .9rem;border-radius:6px;text-decoration:none}"
    ".portal-bar .portal-bar__download:hover{background:#005a8c}"
    ".portal-bar .portal-bar__hint{color:#5a6472}"
    "@media print{.portal-bar{display:none}}"
)
_BODY_TAG = re.compile(r"<body\b[^>]*>", re.IGNORECASE)


def with_portal_bar(html: str, session_id: str, zip_path: Path | None) -> str:
    """Inject the portal navigation and download bar into a served ``report.html``."""
    parts = ['<a href="/">&larr; All sessions</a>']
    if zip_path is not None:
        size = format_file_size(zip_path)
        size_text = f" ({size})" if size else ""
        parts.append(
            f'<a class="portal-bar__download" href="/sessions/{session_id}/download"'
            f" download>Download results zip{size_text}</a>"
            '<span class="portal-bar__hint">Per-frame tables, figures, clips and this report, for this session.</span>'
        )
    else:
        parts.append(
            '<span class="portal-bar__hint">No results zip for this session yet. '
            "Open its job page to check on it.</span>"
        )
    bar = f'<style>{PORTAL_BAR_CSS}</style><nav class="portal-bar" aria-label="Portal">{"".join(parts)}</nav>'
    match = _BODY_TAG.search(html)
    return (
        bar + html if match is None else html[: match.end()] + bar + html[match.end() :]
    )


# ---- Session ID checks, archiving, video length check, file confinement ---


def _reserved_session_ids() -> set[str]:
    return {JOB_ROOT.name.lower(), ARCHIVE_DIR_NAME}


def _active_job_for_session(safe_id: str, ignore_job_id: str = "") -> str | None:
    """Return an active (non-stale) job for ``safe_id``, or None."""
    if not JOB_ROOT.is_dir():
        return None
    now = time.time()
    for meta_path in JOB_ROOT.glob("*/upload_meta.json"):
        job_dir = meta_path.parent
        if job_dir.name == ignore_job_id:
            continue
        state = str(read_status(job_dir).get("state", ""))
        if state not in ACTIVE_JOB_STATES and state != "finalizing":
            continue
        if state == "uploading" and _is_stale_upload(job_dir, now):
            continue
        meta = read_json(meta_path)
        if (
            isinstance(meta, dict)
            and str(meta.get("session_id", "")).lower() == safe_id.lower()
        ):
            return job_dir.name
    return None


def session_id_status(session_id: str, ignore_job_id: str = "") -> dict[str, Any]:
    """Describe whether a session ID is valid, exists, or has an active job."""
    try:
        safe_id = _slug(session_id)
    except ValueError:
        return {
            "session_id": "",
            "valid": False,
            "exists": False,
            "active_job": False,
            "message": "The session ID needs at least one letter or number.",
        }
    if safe_id.lower() in _reserved_session_ids():
        return {
            "session_id": safe_id,
            "valid": False,
            "exists": False,
            "active_job": False,
            "message": f'"{safe_id}" is used by the portal itself. Choose another session ID.',
        }
    return {
        "session_id": safe_id,
        "valid": True,
        "exists": (OUTPUT_ROOT / safe_id).exists(),
        "active_job": _active_job_for_session(safe_id, ignore_job_id) is not None,
        "message": "",
    }


def check_session_id_free(
    safe_id: str, replace_existing: bool, ignore_job_id: str = ""
) -> bool:
    """Enforce session ID availability; returns True when earlier results should be archived."""
    info = session_id_status(safe_id, ignore_job_id=ignore_job_id)
    if not info["valid"]:
        raise ValueError(info["message"])
    if info["active_job"]:
        raise SessionIdInUseError(
            f'Session "{safe_id}" is already being processed. Wait for that job '
            "to finish, or choose a new session ID."
        )
    if info["exists"] and not replace_existing:
        raise SessionIdInUseError(
            f'Session "{safe_id}" already has results. Choose a new session ID, '
            'or tick "Replace the earlier results" to move the old results to '
            "the archive folder."
        )
    return bool(info["exists"])


def archive_session_dir(safe_id: str, stamp: str | None = None) -> Path | None:
    """Move an existing session folder into ``OUTPUT_ROOT/_archive`` without overwriting."""
    source = OUTPUT_ROOT / safe_id
    if not source.exists():
        return None
    stamp = stamp or datetime.now().strftime("%Y%m%d_%H%M%S")
    archive_root = OUTPUT_ROOT / ARCHIVE_DIR_NAME
    archive_root.mkdir(parents=True, exist_ok=True)
    target = archive_root / f"{safe_id}_{stamp}"
    suffix = 2
    while target.exists():
        target = archive_root / f"{safe_id}_{stamp}_{suffix}"
        suffix += 1
    shutil.move(str(source), str(target))
    return target


def _plural(count: int, unit: str) -> str:
    return f"{count} {unit}{'' if count == 1 else 's'}"


def check_uploaded_video_lengths(upload_dir: Path, meta: dict) -> dict[str, float]:
    """Run ffprobe on each uploaded video and ensure no task runs past the video end."""
    ffprobe_bin = os.environ.get("PORTAL_FFPROBE_BIN", "ffprobe")
    tasks_by_camera = meta.get("input_analysis_blocks_by_camera", {})
    durations: dict[str, float] = {}
    for cid, video_meta in meta["videos"].items():
        path = validate_direct_chunked_upload(
            upload_dir=upload_dir,
            camera_id=cid,
            original_filename=video_meta["original_filename"],
            total_chunks=int(video_meta["chunk_count"]),
            expected_size_bytes=int(video_meta["size_bytes"]),
            probe=True,
            ffprobe_bin=ffprobe_bin,
        )
        duration_s = probe_video_duration(path, ffprobe_bin)
        durations[cid] = duration_s
        video = VIDEO_LABELS.get(cid, cid)
        for task in tasks_by_camera.get(cid, []):
            end_s = float(task["end_s"])
            if end_s <= duration_s + VIDEO_END_TOLERANCE_S:
                continue
            msg = (
                f'{video} task "{task["name"]}" ends at {format_clock(end_s)}, '
                f"but {video} is only {format_clock(duration_s)} long. Check the task times."
            )
            hours, rest = divmod(int(end_s), 3600)
            minutes, seconds = divmod(rest, 60)
            if hours and seconds == 0 and end_s == int(end_s):
                msg += f" For {_plural(hours, 'minute')} {_plural(minutes, 'second')}, type {hours}:{minutes:02d}."
            raise ValueError(msg)
    return durations


def resolve_session_file(session_dir: Path, relative_path: str) -> Path:
    """Resolve a report-linked file strictly inside ``session_dir``."""
    not_found = HTTPException(status_code=404, detail="File not found")
    normalized = relative_path.replace("\\", "/")
    parts = normalized.split("/")
    if (
        not normalized
        or normalized.startswith("/")
        or ":" in normalized
        or any(part in ("", ".", "..") for part in parts)
        or Path(normalized).suffix.lower() not in SESSION_FILE_SUFFIXES
    ):
        raise not_found
    root = session_dir.resolve()
    candidate = (root / normalized).resolve()
    if not candidate.is_relative_to(root) or not candidate.is_file():
        raise not_found
    return candidate


# ---- Tunnel-aware login rate limiting & auth routes -----------------------


def _client_host(request: Request) -> str:
    """Return a tunnel-aware rate-limit key for one client."""
    client = getattr(request, "client", None)
    host = str(client.host) if client is not None else "unknown"
    headers = getattr(request, "headers", None) or {}
    if host in {"127.0.0.1", "::1", "testclient"}:
        cf_ip = headers.get("cf-connecting-ip") or headers.get("CF-Connecting-IP")
        if cf_ip and str(cf_ip).strip():
            return str(cf_ip).strip()
        xff = headers.get("x-forwarded-for") or headers.get("X-Forwarded-For")
        if xff:
            first = str(xff).split(",", 1)[0].strip()
            if first:
                return first
    return host


def _prune_login_failures(client_host: str) -> list[float]:
    now = time.time()
    recent = [
        t
        for t in LOGIN_FAILURES.get(client_host, [])
        if now - t < LOGIN_RATE_LIMIT_WINDOW_SECONDS
    ]
    LOGIN_FAILURES[client_host] = recent
    return recent


def _record_failed_login(client_host: str) -> None:
    failures = _prune_login_failures(client_host)
    failures.append(time.time())


def _login_is_rate_limited(client_host: str) -> bool:
    return len(_prune_login_failures(client_host)) >= LOGIN_RATE_LIMIT_ATTEMPTS


@app.get("/login", response_class=HTMLResponse)
def login_page(error: str | None = None) -> HTMLResponse:
    """Render the login page."""
    msg = "Incorrect password. Please try again." if error else None
    return _render_page("login.html", "Login", error=msg)


@app.post("/login")
def login(request: Request, password: Annotated[str, Form()]) -> RedirectResponse:
    """Validate the shared password and set the signed session cookie."""
    client_host = _client_host(request)
    if _login_is_rate_limited(client_host):
        raise HTTPException(status_code=429, detail="Too many failed login attempts")
    if not secrets.compare_digest(password, portal_password()):
        _record_failed_login(client_host)
        return RedirectResponse("/login?error=1", status_code=303)
    LOGIN_FAILURES.pop(client_host, None)
    token = create_session_token()
    response = RedirectResponse("/", status_code=303)
    response.set_cookie(
        "portal_session",
        token,
        max_age=session_ttl_seconds(),
        httponly=True,
        samesite="strict",
        secure=cookie_secure(),
    )
    return response


@app.post("/logout")
def logout(session_token: Annotated[str, Depends(require_csrf)]) -> RedirectResponse:
    """Clear and revoke the current portal session."""
    SESSION_TOKENS.pop(session_token, None)
    now = time.time()
    for tok, exp in list(REVOKED_TOKENS.items()):
        if exp < now:
            REVOKED_TOKENS.pop(tok, None)
    REVOKED_TOKENS[session_token] = now + session_ttl_seconds()
    response = RedirectResponse("/login", status_code=303)
    response.delete_cookie(
        "portal_session", httponly=True, samesite="strict", secure=cookie_secure()
    )
    return response


# ---- Pages & session routes -----------------------------------------------


@app.get("/", response_class=HTMLResponse)
def index(session_token: Annotated[str, Depends(require_auth)]) -> HTMLResponse:
    """Render the Sessions home page."""
    return _render_page(
        "index.html",
        "Sessions",
        session_token=session_token,
        jobs=_job_rows(),
        sessions=session_rows(),
    )


@app.get("/new", response_class=HTMLResponse)
def new_session(session_token: Annotated[str, Depends(require_auth)]) -> HTMLResponse:
    """Render the new-session upload form."""
    return _render_page(
        "new_session.html",
        "New session",
        session_token=session_token,
        chunk_size=CHUNK_SIZE_BYTES,
        csrf_token=csrf_token_for_session(session_token),
        min_part_s=MIN_PART_S,
        video_end_tolerance_s=VIDEO_END_TOLERANCE_S,
        task_suggestions=TASK_NAME_SUGGESTIONS,
    )


@app.get("/sessions/{session_id}")
def session_report(
    session_id: str, _: Annotated[None, Depends(require_auth)]
) -> RedirectResponse:
    """Redirect to a session's ``report.html``."""
    session_dir = _session_dir(session_id)
    if not (session_dir / SESSION_REPORT_HTML).is_file():
        raise HTTPException(status_code=404, detail="This session has no report yet")
    return RedirectResponse(
        f"/sessions/{session_dir.name}/files/{SESSION_REPORT_HTML}", status_code=303
    )


@app.get("/sessions/{session_id}/exists")
def session_exists(
    session_id: str, _: Annotated[None, Depends(require_auth)]
) -> JSONResponse:
    """Check whether a session ID is valid, exists, or has an active job."""
    return JSONResponse(session_id_status(session_id))


@app.get("/sessions/{session_id}/files/{file_path:path}")
def session_file(
    session_id: str, file_path: str, _: Annotated[None, Depends(require_auth)]
) -> Response:
    """Serve one confined file from a session folder (adding the portal bar to ``report.html``)."""
    session_dir = _session_dir(session_id)
    path = resolve_session_file(session_dir, file_path)
    if path == (session_dir / SESSION_REPORT_HTML).resolve():
        html = path.read_text(encoding="utf-8")
        return HTMLResponse(
            with_portal_bar(
                html, session_dir.name, session_result_zips().get(session_dir.name)
            )
        )
    return FileResponse(path, content_disposition_type="inline")


@app.get("/sessions/{session_id}/download")
def session_download(
    session_id: str, _: Annotated[None, Depends(require_auth)]
) -> FileResponse:
    """Download the session's newest finished results zip."""
    session_dir = _session_dir(session_id)
    zip_path = session_result_zips().get(session_dir.name)
    if zip_path is None:
        raise HTTPException(
            status_code=404,
            detail="This session has no results zip. Open its job page to check on it.",
        )
    return FileResponse(zip_path, filename=f"{session_dir.name}_results.zip")


# ---- Chunked upload routes ------------------------------------------------


@app.post("/uploads/init")
async def init_chunked_upload(
    _: Annotated[str, Depends(require_csrf)],
    session_id: Annotated[str, Form()],
    video_a_name: Annotated[str, Form()] = "",
    video_b_name: Annotated[str, Form()] = "",
    video_a_size: Annotated[int, Form()] = 0,
    video_b_size: Annotated[int, Form()] = 0,
    blocks_text: Annotated[str | None, Form()] = None,
    blocks_text_a: Annotated[str | None, Form()] = None,
    blocks_text_b: Annotated[str | None, Form()] = None,
    exclusions_text: Annotated[str, Form()] = "",
    exclusions_text_a: Annotated[str | None, Form()] = None,
    exclusions_text_b: Annotated[str | None, Form()] = None,
    include_gaze: Annotated[str | None, Form()] = None,
    replace_existing: Annotated[str | None, Form()] = None,
) -> JSONResponse:
    """Initialize a chunked upload job and reserve its session ID."""
    try:
        try:
            safe_session_id = _slug(session_id)
        except ValueError as error:
            raise ValueError(
                "The session ID needs at least one letter or number."
            ) from error
        replace = replace_existing == "yes"
        resolved_a = blocks_text_a if blocks_text_a is not None else (blocks_text or "")
        resolved_b = (
            blocks_text_b
            if blocks_text_b is not None
            else (blocks_text if blocks_text is not None else resolved_a)
        )
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        job_id = f"{stamp}_{safe_session_id}_{uuid.uuid4().hex[:8]}"
        upload_dir, job_dir = UPLOAD_ROOT / job_id, JOB_ROOT / job_id
        metadata = build_submission_metadata(
            job_id=job_id,
            created_at=datetime.now().isoformat(timespec="seconds"),
            safe_session_id=safe_session_id,
            blocks_text=resolved_a,
            blocks_text_b=resolved_b,
            exclusions_text=(
                exclusions_text if exclusions_text_a is None else exclusions_text_a
            ),
            exclusions_text_b=(
                exclusions_text if exclusions_text_b is None else exclusions_text_b
            ),
            video_a_name=video_a_name,
            video_b_name=video_b_name,
            video_a_size=video_a_size,
            video_b_size=video_b_size,
            include_gaze=include_gaze == "yes",
            replace_existing=replace,
        )
        with UPLOAD_STATE_LOCK:
            check_session_id_free(safe_session_id, replace)
            upload_dir.mkdir(parents=True, exist_ok=True)
            job_dir.mkdir(parents=True, exist_ok=True)
            for cid, cam in metadata["videos"].items():
                final_upload_path_for(upload_dir, cid, cam["original_filename"]).touch()
            _write_submission_metadata(job_dir, metadata)
            write_status(
                job_dir,
                {
                    "state": "uploading",
                    "message": "Receiving the videos.",
                    "stage": "upload",
                    "current_step": "uploading",
                },
            )
        return JSONResponse(
            {
                "job_id": job_id,
                "chunk_size": CHUNK_SIZE_BYTES,
                "status_url": f"/jobs/{job_id}",
            }
        )
    except SessionIdInUseError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    except Exception as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


@app.post("/uploads/{job_id}/chunk")
async def upload_chunk(
    job_id: str,
    _: Annotated[str, Depends(require_csrf)],
    camera_id: Annotated[str, Form()],
    chunk_index: Annotated[int, Form()],
    total_chunks: Annotated[int, Form()],
    chunk: Annotated[UploadFile, File()],
) -> JSONResponse:
    """Write one uploaded chunk at its exact byte offset without truncating."""
    safe_job_id, job_dir = _require_job_dir(job_id, must_exist=False)
    try:
        upload_dir = UPLOAD_ROOT / safe_job_id
        if not (job_dir / "upload_meta.json").exists():
            raise FileNotFoundError(f"Unknown upload job: {safe_job_id}")
        state = str(read_status(job_dir).get("state", ""))
        if state != "uploading":
            raise HTTPException(
                status_code=409,
                detail=f"Upload job {safe_job_id} is not accepting chunks (state: {state}).",
            )
        meta = _read_upload_meta(job_dir)
        if camera_id not in meta["videos"]:
            raise ValueError(f"{camera_id} was not included in this upload job")
        cam = meta["videos"][camera_id]
        expected_chunks = int(cam["chunk_count"])
        if total_chunks < 1 or total_chunks != expected_chunks:
            raise ValueError(
                f"{camera_id} expected {expected_chunks} chunks, got {total_chunks}"
            )
        if chunk_index < 0 or chunk_index >= expected_chunks:
            raise ValueError(
                f"chunk_index {chunk_index} out of range for {expected_chunks} chunks"
            )
        expected_size = min(
            CHUNK_SIZE_BYTES,
            max(0, int(cam["size_bytes"]) - chunk_index * CHUNK_SIZE_BYTES),
        )
        if expected_size <= 0:
            raise ValueError(f"chunk_index {chunk_index} exceeds expected file size")

        output_path = final_upload_path_for(
            upload_dir, camera_id, cam["original_filename"]
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        payload = await chunk.read()
        if len(payload) > max_chunk_upload_bytes():
            raise ValueError(f"Upload chunk exceeds {max_chunk_upload_bytes()} bytes")
        if len(payload) != expected_size:
            raise ValueError(
                f"{camera_id} chunk {chunk_index} size mismatch: expected {expected_size} bytes, received {len(payload)} bytes"
            )
        # Open with O_RDWR | O_CREAT (never O_TRUNC) so concurrent chunks cannot wipe each other.
        fd = os.open(output_path, os.O_RDWR | os.O_CREAT, 0o666)
        with os.fdopen(fd, "r+b") as out_fh:
            out_fh.seek(chunk_index * CHUNK_SIZE_BYTES)
            out_fh.write(payload)
        mark_chunk_received(upload_dir, camera_id, chunk_index, len(payload))
        try:
            os.utime(job_dir / "status.json", None)
        except OSError:
            pass
        return JSONResponse(
            {
                "job_id": safe_job_id,
                "camera_id": camera_id,
                "chunk_index": chunk_index,
                "received": len(payload),
            }
        )
    except HTTPException:
        raise
    except Exception as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


@app.post("/uploads/{job_id}/abort")
def abort_chunked_upload(
    job_id: str, _: Annotated[str, Depends(require_csrf)]
) -> JSONResponse:
    """Cancel an in-progress upload and delete its partial files so ``session_id`` is freed."""
    safe_job_id, job_dir = _require_job_dir(job_id)
    with UPLOAD_STATE_LOCK:
        status = read_status(job_dir)
        state = str(status.get("state", ""))
        if state == "uploading":
            write_status(
                job_dir,
                {
                    **status,
                    "state": "failed",
                    "message": "The upload was interrupted before finishing. You can try again.",
                    "stage": "upload",
                    "current_step": None,
                    "error": "Upload aborted by client.",
                },
            )
            shutil.rmtree(UPLOAD_ROOT / safe_job_id, ignore_errors=True)
            return JSONResponse({"job_id": safe_job_id, "aborted": True})
    return JSONResponse({"job_id": safe_job_id, "aborted": False, "state": state})


@app.post("/uploads/{job_id}/finish")
def finish_chunked_upload(
    job_id: str,
    background_tasks: BackgroundTasks,
    _: Annotated[str, Depends(require_csrf)],
) -> JSONResponse:
    """Verify assembled uploads, optionally archive prior results, and queue Phase 1."""
    safe_job_id, job_dir = _require_job_dir(job_id, must_exist=False)
    try:
        upload_dir = UPLOAD_ROOT / safe_job_id
        with UPLOAD_STATE_LOCK:
            meta = _read_upload_meta(job_dir)
            status = read_status(job_dir)
            state = str(status.get("state", ""))
            if state != "uploading":
                raise SessionIdInUseError(
                    f"Upload job {safe_job_id} has already finished or stopped (state: {state})."
                )
            write_status(
                job_dir,
                {**status, "state": "finalizing", "current_step": "finalize uploads"},
            )
        try:
            durations = check_uploaded_video_lengths(upload_dir, meta)
            must_archive = check_session_id_free(
                str(meta["session_id"]),
                bool(meta.get("replace_existing", False)),
                ignore_job_id=safe_job_id,
            )
        except Exception as error:
            write_status(
                job_dir,
                {
                    "state": "failed",
                    "message": str(error),
                    "stage": "upload",
                    "current_step": None,
                },
            )
            raise
        for cid, duration_s in durations.items():
            meta["videos"][cid]["duration_s"] = duration_s
        meta["upload_finished_at"] = datetime.now().isoformat(timespec="seconds")
        if must_archive:
            with JOB_RUN_LOCK:
                archived = archive_session_dir(str(meta["session_id"]))
            meta["archived_previous_results"] = str(archived) if archived else None
        _write_submission_metadata(job_dir, meta)
        write_status(
            job_dir,
            {
                "state": "queued",
                "message": "Upload complete. Processing starts shortly.",
                "stage": "upload",
                "current_step": "queued",
            },
        )
        background_tasks.add_task(
            run_chunked_portal_job, safe_job_id, upload_dir, job_dir
        )
        return JSONResponse(
            {"job_id": safe_job_id, "status_url": f"/jobs/{safe_job_id}"}
        )
    except SessionIdInUseError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    except HTTPException:
        raise
    except Exception as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


# ---- Job pages, metrics tables, gaze labeling, and anchor annotation ------


def job_stage_rows(status: dict[str, Any]) -> list[dict[str, str]]:
    """Build the stage list shown on the job page."""
    state = str(status.get("state", ""))
    stage = str(
        status.get("stage") or describe_step(status.get("current_step"))["stage"]
    )
    if state == "awaiting_annotation":
        stage = "label_parent"
    keys = [k for k, _ in JOB_STAGES]
    current = keys.index(stage) if stage in keys else -1
    return [
        {
            "key": key,
            "label": label,
            "status": (
                "done"
                if state == "complete" or idx < current
                else (
                    ("failed" if state == "failed" else "current")
                    if idx == current
                    else "todo"
                )
            ),
        }
        for idx, (key, label) in enumerate(JOB_STAGES)
    ]


def job_status_view(job_id: str, job_dir: Path) -> dict[str, Any]:
    """Build the JSON status view for a job page and polling endpoint."""
    status = read_status(job_dir)
    state = str(status.get("state", "unknown"))
    kind, label = job_state_chip(state)
    cameras = status.get("cameras") if state == "running" else None
    message = (
        "Working on both videos at the same time."
        if cameras and len(cameras) > 1
        else str(status.get("message", ""))
    )
    view: dict[str, Any] = {
        "job_id": job_id,
        **job_times(job_dir, state),
        "state": state,
        "chip_kind": kind,
        "chip_label": label,
        "message": message,
        "stage": str(status.get("stage") or ""),
        "stages": job_stage_rows(status),
        "cameras": [
            {"video": VIDEO_LABELS.get(str(cid), str(cid)), "message": str(msg)}
            for cid, msg in (cameras or {}).items()
        ],
        "notes": read_job_notes(job_dir),
        "polling": state in POLLING_JOB_STATES,
        "annotate_url": (
            f"/jobs/{job_id}/annotate" if state == "awaiting_annotation" else None
        ),
    }
    if state == "failed":
        view["error"] = str(status.get("error", ""))
        view["log_tail"] = "\n".join(tail_lines(job_dir / "job.log", FAILURE_LOG_LINES))
    return view


@app.get("/jobs/{job_id}/status.json")
def job_status_json(
    job_id: str, _: Annotated[None, Depends(require_auth)]
) -> JSONResponse:
    """Return the job's current status for polling."""
    safe_id, job_dir = _require_job_dir(job_id)
    return JSONResponse(job_status_view(safe_id, job_dir))


def _results_url(job_dir: Path) -> str | None:
    sid = job_session_id(job_dir)
    if (
        not sid
        or not _session_dir_is_addressable(sid)
        or not _is_latest_job_for_session(job_dir, sid)
        or not (OUTPUT_ROOT / sid / SESSION_REPORT_HTML).is_file()
    ):
        return None
    return f"/sessions/{sid}"


def _dropped_part_rows(job_dir: Path) -> list[dict[str, str]]:
    meta = read_json(job_dir / "upload_meta.json")
    if not isinstance(meta, dict):
        return []
    return [
        {
            "video": VIDEO_LABELS.get(cid, cid),
            "name": str(part.get("name", "")),
            "start": format_clock(float(part["start_s"])),
            "end": format_clock(float(part["end_s"])),
            "duration": f"{float(part['duration_s']):g} s",
        }
        for cid, parts in (meta.get("dropped_parts_by_camera") or {}).items()
        for part in parts
    ]


def _coverage_rows(job_dir: Path) -> list[dict[str, Any]] | None:
    import pandas as pd

    sid = job_session_id(job_dir)
    if not sid or not _is_latest_job_for_session(job_dir, sid):
        return None
    metrics_path = OUTPUT_ROOT / sid / SESSION_METRICS_CSV
    if not metrics_path.is_file():
        return None
    try:
        table = pd.read_csv(metrics_path, dtype={"camera_id": str, "block": str})
    except (OSError, ValueError):
        return None
    rows: list[dict[str, Any]] = []
    for row in table.itertuples():
        raw = getattr(row, "coverage_both", 0)
        share = float(raw) if raw is not None and not pd.isna(raw) else 0.0
        rows.append(
            {
                "camera_id": str(row.camera_id),
                "block": str(row.block),
                "coverage": f"{share:.0%}",
                "low": bool(getattr(row, "low_coverage", share < 0.5)),
            }
        )
    return rows


@app.get("/jobs/{job_id}", response_class=HTMLResponse)
def job_detail(
    job_id: str, session_token: Annotated[str, Depends(require_auth)]
) -> HTMLResponse:
    """Render one job status page."""
    safe_id, job_dir = _require_job_dir(job_id)
    view = job_status_view(safe_id, job_dir)
    result_zip = result_zip_path(job_dir)
    is_complete = view["state"] == "complete"
    return _render_page(
        "job_detail.html",
        f"Job {safe_id}",
        session_token=session_token,
        job=view,
        job_id=safe_id,
        show_annotate=view["annotate_url"] is not None,
        show_download=result_zip is not None,
        download_size=format_file_size(result_zip) if result_zip else "",
        results_url=_results_url(job_dir) if is_complete else None,
        coverage_rows=_coverage_rows(job_dir) if is_complete else None,
        dropped_parts=_dropped_part_rows(job_dir),
        min_part_s=f"{MIN_PART_S:g}",
        show_log_link=(job_dir / "job.log").exists(),
    )


@app.get("/metrics/all_sessions.csv")
def download_all_sessions_table(
    _: Annotated[None, Depends(require_auth)],
) -> FileResponse:
    """Atomically rebuild and download the combined metrics table across all sessions."""
    from video_analysis.session_report import ALL_SESSIONS_CSV, build_all_sessions_table

    out = OUTPUT_ROOT / ALL_SESSIONS_CSV
    atomic_write_text(out, build_all_sessions_table(OUTPUT_ROOT).to_csv(index=False))
    return FileResponse(out, filename=ALL_SESSIONS_CSV, media_type="text/csv")


@app.get("/metrics/all_sessions_task_metrics.csv")
def download_study_task_table(
    _: Annotated[None, Depends(require_auth)],
) -> FileResponse:
    """Download the study task table (rebuilt after every finished job)."""
    from video_analysis.session_report import ALL_SESSIONS_TASK_CSV

    path = OUTPUT_ROOT / ALL_SESSIONS_TASK_CSV
    if not path.is_file():
        raise HTTPException(
            status_code=404, detail="No study task table yet: finish a session first"
        )
    return FileResponse(path, filename=ALL_SESSIONS_TASK_CSV, media_type="text/csv")


def _gaze_label_context(job_id: str) -> tuple[str, Path, dict[str, list], float]:
    safe_id, job_dir = _require_job_dir(job_id)
    config = read_json(job_dir / "job_config.json")
    if not isinstance(config, dict) or not config.get("session_id"):
        raise HTTPException(status_code=404, detail="Job not found")
    try:
        session_dir = OUTPUT_ROOT / _slug(str(config["session_id"]))
    except ValueError as exc:
        raise HTTPException(status_code=404, detail="Job not found") from exc
    blocks = {
        cid: [SessionBlock(**b) for b in items]
        for cid, items in (config.get("blocks_by_camera") or {}).items()
        if (session_dir / cid / "tracks_2d_smooth.csv").exists()
    }
    if not blocks:
        raise HTTPException(
            status_code=404, detail="This job has no results to label yet"
        )
    return (
        safe_id,
        session_dir,
        blocks,
        float(config.get("frame_rate", PORTAL_DEFAULT_FRAME_RATE)),
    )


def _gaze_label_items(job_id: str) -> tuple[str, Path, dict[str, list[dict]]]:
    from portal.gaze_labels import sample_gaze_label_frames

    safe_id, session_dir, blocks, frame_rate = _gaze_label_context(job_id)
    cache = JOB_ROOT / safe_id / "gaze_label_frames.json"
    if cache.exists():
        cached = read_json(cache)
        if isinstance(cached, dict):
            return safe_id, session_dir, cached
    items = {
        cid: sample_gaze_label_frames(
            session_dir / cid, cam_blocks, frame_rate=frame_rate
        )
        for cid, cam_blocks in blocks.items()
    }
    write_json(cache, items)
    return safe_id, session_dir, items


@app.get("/jobs/{job_id}/gaze-label", response_class=HTMLResponse)
def gaze_label_page(
    job_id: str, session_token: Annotated[str, Depends(require_auth)]
) -> HTMLResponse:
    """Render the optional gaze labeling page for a finished job."""
    from portal.gaze_labels import GAZE_TARGETS, load_gaze_label_file, load_gaze_labels

    safe_id, session_dir, items = _gaze_label_items(job_id)
    existing = {cid: load_gaze_labels(session_dir / cid) for cid in items}
    labeler = next(
        (
            str(load_gaze_label_file(session_dir / cid).get("labeler", ""))
            for cid in items
            if load_gaze_label_file(session_dir / cid).get("labeler")
        ),
        "",
    )
    payload = {
        "job": safe_id,
        "csrf": csrf_token_for_session(session_token),
        "frames_url": f"/jobs/{safe_id}/gaze-frames/",
        "save_url": f"/jobs/{safe_id}/gaze-labels",
        "items": items,
        "existing": existing,
        "labeler": labeler,
        "targets": GAZE_TARGETS,
    }
    return _render_page(
        "gaze_label.html",
        f"Gaze labels {safe_id}",
        session_token=session_token,
        job_id=safe_id,
        payload=payload,
    )


@app.get("/jobs/{job_id}/gaze-frames/{camera_id}/{image_name}")
def gaze_label_frame(
    job_id: str,
    camera_id: str,
    image_name: str,
    _: Annotated[None, Depends(require_auth)],
) -> FileResponse:
    """Serve one frame image offered on the gaze labeling page."""
    _safe_id, session_dir, items = _gaze_label_items(job_id)
    if image_name not in {it["image_name"] for it in items.get(camera_id, [])}:
        raise HTTPException(status_code=404, detail="Frame not found")
    return FileResponse(session_dir / camera_id / "frames" / image_name)


def _save_gaze_label_submission(job_id: str, payload: dict) -> dict[str, int]:
    from portal.gaze_labels import save_gaze_labels

    _, session_dir, items = _gaze_label_items(job_id)
    labels = payload.get("labels") if isinstance(payload, dict) else None
    labels = labels or {}
    if not isinstance(labels, dict):
        raise HTTPException(status_code=400, detail="labels must be a JSON object")
    saved: dict[str, int] = {}
    for cid, entries in labels.items():
        if cid not in items:
            raise HTTPException(status_code=400, detail=f"Unknown camera: {cid}")
        try:
            save_gaze_labels(
                session_dir / cid, entries, labeler=str(payload.get("labeler", ""))[:40]
            )
        except (ValueError, KeyError, TypeError) as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        saved[cid] = len(entries)
    return saved


@app.post("/jobs/{job_id}/gaze-labels")
async def submit_gaze_labels(
    job_id: str, request: Request, _csrf: Annotated[str, Depends(require_csrf)]
) -> JSONResponse:
    """Save gaze labels next to the session outputs."""
    try:
        payload = await request.json()
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Invalid JSON body") from exc
    return JSONResponse({"saved": _save_gaze_label_submission(job_id, payload)})


@app.get("/jobs/{job_id}/download")
def download_job(
    job_id: str, _: Annotated[None, Depends(require_auth)]
) -> FileResponse:
    """Download a completed result archive."""
    _safe_id, job_dir = _require_job_dir(job_id)
    result_zip = result_zip_path(job_dir)
    if result_zip is None:
        raise HTTPException(status_code=404, detail="Result archive not available")
    return FileResponse(result_zip, filename=result_zip.name)


@app.get("/jobs/{job_id}/log", response_class=HTMLResponse)
def job_log(
    job_id: str, session_token: Annotated[str, Depends(require_auth)]
) -> HTMLResponse:
    """Render the plain-text job log."""
    _, job_dir = _require_job_dir(job_id)
    log_path = job_dir / "job.log"
    if not log_path.exists():
        raise HTTPException(status_code=404, detail="Log not available")
    return _render_page(
        "job_log.html",
        "Job Log",
        session_token=session_token,
        log_text=log_path.read_text(encoding="utf-8", errors="replace"),
    )


def _read_anchor_manifests(job_dir: Path) -> dict[str, list[dict[str, Any]]]:
    anchors_root = job_dir / "anchors"
    if not anchors_root.is_dir():
        return {}
    manifests: dict[str, list[dict[str, Any]]] = {}
    for cam_dir in sorted(anchors_root.iterdir()):
        if not cam_dir.is_dir():
            continue
        payload = read_json(cam_dir / "manifest.json", default=None)
        if isinstance(payload, list):
            manifests[cam_dir.name] = payload
    return manifests


def _convert_anchor_submission_to_filter_format(
    submission_entries: list[dict[str, Any]], manifest: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    manifest_by_idx = {int(m["anchor_idx"]): m for m in manifest}
    out: list[dict[str, Any]] = []
    for entry in submission_entries:
        anchor_idx = int(entry["anchor_idx"])
        if anchor_idx not in manifest_by_idx:
            raise HTTPException(
                status_code=400, detail=f"Unknown anchor_idx {anchor_idx}"
            )
        meta = manifest_by_idx[anchor_idx]
        frame_idx = int(meta["frame_idx"])
        if entry.get("skipped"):
            out.append({"frame_idx": frame_idx, "skipped": True})
            continue
        if "parent_track_id" not in entry or "child_track_id" not in entry:
            raise HTTPException(
                status_code=400,
                detail=f"anchor_idx {anchor_idx}: missing parent/child track ids",
            )
        parent_tid, child_tid = int(entry["parent_track_id"]), int(
            entry["child_track_id"]
        )
        valid_tids = {int(t["track_id"]) for t in meta["tracks"]}
        if parent_tid not in valid_tids or child_tid not in valid_tids:
            raise HTTPException(
                status_code=400,
                detail=f"anchor_idx {anchor_idx}: track id not in this frame's tracks",
            )
        if parent_tid == child_tid:
            raise HTTPException(
                status_code=400,
                detail=f"anchor_idx {anchor_idx}: parent and child must differ",
            )
        out.append(
            {
                "frame_idx": frame_idx,
                "parent_track_id": parent_tid,
                "child_track_id": child_tid,
            }
        )
    return out


@app.get("/jobs/{job_id}/anchors/{camera_id}/{filename}")
def anchor_image(
    job_id: str,
    camera_id: str,
    filename: str,
    _: Annotated[None, Depends(require_auth)],
) -> FileResponse:
    """Serve one rendered anchor JPEG."""
    _safe_id, job_dir = _require_job_dir(job_id)
    try:
        safe_cam = _slug(camera_id)
        safe_file = _slug(filename.replace(".jpg", "")) + ".jpg"
    except ValueError as exc:
        raise HTTPException(status_code=404, detail="Anchor image not found") from exc
    candidate = job_dir / "anchors" / safe_cam / safe_file
    if not candidate.is_file():
        raise HTTPException(status_code=404, detail="Anchor image not found")
    return FileResponse(candidate, media_type="image/jpeg")


@app.get("/jobs/{job_id}/annotate", response_class=HTMLResponse)
def annotate_job(
    job_id: str, session_token: Annotated[str, Depends(require_auth)]
) -> HTMLResponse:
    """Render the parent/child annotation page for a job."""
    safe_id, job_dir = _require_job_dir(job_id)
    manifests = _read_anchor_manifests(job_dir)
    if not manifests:
        raise HTTPException(
            status_code=404, detail="No anchor frames available for this job"
        )
    cameras: list[dict[str, Any]] = []
    for cid, manifest in manifests.items():
        cards = []
        for entry in manifest:
            tracks = []
            for track in entry.get("tracks", []):
                bgr = track.get("color_bgr", [0, 0, 0])
                box = track.get("bbox_xyxy")
                bbox = (
                    ",".join(f"{float(v):g}" for v in box)
                    if isinstance(box, list) and len(box) == 4
                    else ""
                )
                tracks.append(
                    {
                        "track_id": int(track["track_id"]),
                        "rgb": f"{int(bgr[2])},{int(bgr[1])},{int(bgr[0])}",
                        "bbox": bbox,
                    }
                )
            cards.append(
                {
                    "anchor_idx": int(entry["anchor_idx"]),
                    "image_filename": str(entry["image_filename"]),
                    "frame_idx": entry["frame_idx"],
                    "timestamp": f"{float(entry.get('timestamp_s', 0.0)):.2f}",
                    "tracks": tracks,
                }
            )
        cameras.append(
            {"camera_id": cid, "label": VIDEO_LABELS.get(cid, cid), "cards": cards}
        )
    return _render_page(
        "annotate.html",
        f"Annotate {safe_id}",
        session_token=session_token,
        job_id=safe_id,
        cameras=cameras,
        total_cards=sum(len(c["cards"]) for c in cameras),
        csrf_token=csrf_token_for_session(session_token),
    )


def _not_waiting_for_labels_message(state: str) -> str:
    reasons = {
        "queued": "Labels for this job were already received.",
        "running": "This job is already running with the labels it received.",
        "complete": "This job is already finished.",
        "failed": "This job stopped with an error.",
        "uploading": "This job is still uploading.",
    }
    return f"{reasons.get(state, 'This job is not waiting for labels.')} Nothing was changed. Go back to the job page to see where it is."


@app.post("/jobs/{job_id}/annotations")
async def submit_annotations(
    job_id: str,
    background_tasks: BackgroundTasks,
    request: Request,
    _csrf: Annotated[str, Depends(require_csrf)],
) -> JSONResponse:
    """Accept anchor labels while waiting and queue Phase 2 once."""
    safe_id, job_dir = _require_job_dir(job_id)
    manifests = _read_anchor_manifests(job_dir)
    if not manifests:
        raise HTTPException(
            status_code=400, detail="No anchor frames to label for this job"
        )
    try:
        body = await request.json()
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Invalid JSON body") from exc
    annotations = (body.get("annotations") if isinstance(body, dict) else None) or {}
    if not isinstance(annotations, dict):
        raise HTTPException(status_code=400, detail="annotations must be a JSON object")
    if not any(isinstance(v, list) and v for v in annotations.values()):
        raise HTTPException(
            status_code=409,
            detail="No frames were labeled. Mark the parent (or skip) on at least one frame, then submit again.",
        )
    with ANNOTATION_SUBMIT_LOCK:
        state = str(read_status(job_dir).get("state", ""))
        if state != "awaiting_annotation":
            raise HTTPException(
                status_code=409, detail=_not_waiting_for_labels_message(state)
            )
        converted_by_cam: dict[str, list[dict[str, Any]]] = {}
        for cid, entries in annotations.items():
            if cid not in manifests:
                raise HTTPException(status_code=400, detail=f"Unknown camera: {cid}")
            if not isinstance(entries, list):
                raise HTTPException(
                    status_code=400, detail=f"{cid} annotations must be a list"
                )
            converted_by_cam[cid] = _convert_anchor_submission_to_filter_format(
                entries, manifests[cid]
            )
        for cid, converted in converted_by_cam.items():
            write_json(job_dir / "anchors" / _slug(cid) / "anchors.json", converted)
        write_status(
            job_dir,
            {
                "state": "queued",
                "message": describe_step("phase 2 queued")["message"],
                "stage": "track_refine",
                "current_step": "phase 2 queued",
                "phase": 2,
            },
        )
    background_tasks.add_task(resume_portal_job_phase2_background, safe_id, job_dir)
    return JSONResponse({"job_id": safe_id, "status_url": f"/jobs/{safe_id}"})


def main() -> None:
    """Run the portal with uvicorn (bound to 127.0.0.1 by default)."""
    import uvicorn

    host = os.environ.get("PORTAL_HOST", "127.0.0.1")
    port = int(os.environ.get("PORTAL_PORT", "8080"))
    uvicorn.run("portal.app:app", host=host, port=port)


if __name__ == "__main__":
    main()

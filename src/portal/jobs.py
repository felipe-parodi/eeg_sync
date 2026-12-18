"""Job planning and execution for the local processing portal."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

from video_inference.paths import COMPRESSED_DIR, MODELS_DIR

VIDEO_EXTENSIONS = {".avi", ".m4v", ".mkv", ".mov", ".mp4"}
CHUNK_CAMERA_IDS = {"camera_a", "camera_b"}
PORTAL_DEFAULT_FRAME_RATE = 5.0
PORTAL_DEFAULT_IMAGE_WIDTH = 854
PORTAL_DEFAULT_IMAGE_HEIGHT = 480
PORTAL_DEFAULT_MAX_PERSONS = 2
MIN_PART_S = 10.0
_PORTAL_POSE_WEIGHTS = (
    MODELS_DIR / "yolo11l-pose-dense.pt",
    MODELS_DIR / "yolo11l-pose-fused3.pt",
)
PORTAL_DEFAULT_MODEL_PATH = next(
    (str(path) for path in _PORTAL_POSE_WEIGHTS if path.exists()),
    "yolo11l-pose.pt",
)
PORTAL_DEFAULT_INFER_IMGSZ = 960
PORTAL_DEFAULT_OVERLAY_SECONDS = 30.0
DEFAULT_SUPPORT_CONTACT = "Felipe"
PORTAL_TRACKER_BACKEND = "offline"
PORTAL_TRACKER_NAME = "two_person_offline"
DETECTION_CACHE_RELPATH = Path("intermediate") / "detections.npz"
PORTAL_ANCHOR_FRAMES_PER_CAMERA = 10
JOB_NOTES_FILENAME = "notes.json"
RESULT_ZIP_EXCLUDED_DIRS = frozenset({"frames", "intermediate"})
STORED_ZIP_SUFFIXES = frozenset({".mp4", ".png", ".jpg", ".jpeg", ".npz", ".zip"})
CAMERA_LABELS = {"camera_a": "Video A", "camera_b": "Video B"}
GAZE_RUNNER_MODULES = {
    "page": "gaze_analysis.page_runner",
    "gazelle": "gaze_analysis.gazelle_runner",
}


@dataclass
class SessionBlock:
    """A named analysis window in video time."""

    name: str
    start_s: float
    end_s: float
    color: str = "gray"


@dataclass
class ExclusionWindow:
    """A time window excluded because an extra person is visible."""

    start_s: float
    end_s: float
    reason: str = ""


@dataclass
class CompressionSettings:
    """Compression settings used before inference."""

    target_fps: float = 10.0
    max_width: int = 854
    quality: int = 34
    cpu_preset: str = "ultrafast"
    size_threshold_mb: float = 50.0
    ffmpeg_bin: str = "ffmpeg"
    encoder_order: tuple[str, ...] = ("h264_nvenc",)


@dataclass
class CommandStep:
    """One subprocess command in a portal job."""

    name: str
    argv: list[str]
    camera_id: str | None = None
    gpu_heavy: bool = False
    optional: bool = False
    device: str | None = None
    env: dict[str, str] | None = None


@dataclass
class PortalJobConfig:
    """Configuration for a submitted portal processing job."""

    job_id: str
    session_id: str
    video_a: Path | None
    video_b: Path | None
    job_dir: Path
    output_root: Path
    session_config_path: Path
    blocks: list[SessionBlock]
    blocks_by_camera: dict[str, list[SessionBlock]] = field(default_factory=dict)
    include_gaze: bool = False
    frame_rate: float = PORTAL_DEFAULT_FRAME_RATE
    image_width: int = PORTAL_DEFAULT_IMAGE_WIDTH
    image_height: int = PORTAL_DEFAULT_IMAGE_HEIGHT
    max_persons: int = PORTAL_DEFAULT_MAX_PERSONS
    device: str = "cuda"
    model_path: str = PORTAL_DEFAULT_MODEL_PATH
    infer_imgsz: int = PORTAL_DEFAULT_INFER_IMGSZ
    overlay_seconds: float = PORTAL_DEFAULT_OVERLAY_SECONDS
    refine_keypoints: bool = True
    gaze_model: str = "page"
    parallel_cameras: bool = True

    @property
    def session_output_dir(self) -> Path:
        """Pipeline output directory for this session."""
        return self.output_root / self.session_id


# ---- Shared file & JSON helpers -------------------------------------------


def atomic_write_text(path: Path, text: str) -> None:
    """Write ``text`` atomically via a temp file + ``os.replace`` (Windows-safe)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        tmp.write_text(text, encoding="utf-8")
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
            tmp.unlink(missing_ok=True)


_MISSING = object()


def read_json(path: Path, default: Any = _MISSING) -> Any:
    """Read a JSON file, returning ``default`` (``{}`` if omitted) on error."""
    fallback = {} if default is _MISSING else default
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return fallback


def write_json(path: Path, payload: Any) -> None:
    """Atomically serialize ``payload`` as indented UTF-8 JSON."""
    atomic_write_text(Path(path), json.dumps(payload, indent=2, default=str))


def job_session_id(job_dir: Path) -> str | None:
    """Return a job folder's ``session_id`` from ``job_config.json`` or ``upload_meta.json``."""
    job_dir = Path(job_dir)
    for name in ("job_config.json", "upload_meta.json"):
        data = read_json(job_dir / name)
        if isinstance(data, dict) and data.get("session_id"):
            return str(data["session_id"])
    return None


def tail_lines(path: Path, n: int = 30) -> list[str]:
    """Return the last ``n`` lines of a text file (empty list if missing)."""
    path = Path(path)
    if not path.exists():
        return []
    return path.read_text(encoding="utf-8", errors="replace").rstrip().splitlines()[-n:]


# ---- Timecodes & blocks ---------------------------------------------------

_TIME_FORMS_HINT = "Use seconds (90), M:SS (1:30) or H:MM:SS (1:01:30)."
_SECONDS_RE = re.compile(r"^\d+(?:\.\d+)?$")
_CLOCK_RE = re.compile(r"^(?:(\d+):)?(\d+):(\d+(?:\.\d+)?)$")


def parse_timecode(value: str) -> float:
    """Parse seconds, M:SS, or H:MM:SS into seconds."""
    text = value.strip()
    if not text:
        raise ValueError("Time is empty.")
    if text.startswith("-") and (
        _SECONDS_RE.match(text[1:]) or _CLOCK_RE.match(text[1:])
    ):
        raise ValueError(
            f'"{text}" is negative. Times count from the start of the video.'
        )
    if _SECONDS_RE.match(text):
        return float(text)
    match = _CLOCK_RE.match(text)
    if not match:
        raise ValueError(f'"{text}" is not a time. {_TIME_FORMS_HINT}')
    hours_raw, minutes_raw, seconds_raw = match.groups()
    seconds, minutes = float(seconds_raw), int(minutes_raw)
    if seconds >= 60:
        raise ValueError(
            f'"{text}" has {seconds_raw.lstrip("0") or "0"} seconds. '
            "Seconds must be under 60."
        )
    if hours_raw is None:
        return minutes * 60 + seconds
    if minutes >= 60:
        raise ValueError(f'"{text}" has {minutes} minutes. Minutes must be under 60.')
    return int(hours_raw) * 3600 + minutes * 60 + seconds


def format_clock(seconds: float) -> str:
    """Format seconds as M:SS, or H:MM:SS from one hour on."""
    total = round(float(seconds), 1)
    whole = int(total)
    fraction = round(total - whole, 1)
    hours, rest = divmod(whole, 3600)
    minutes, secs = divmod(rest, 60)
    sec_text = f"{secs:02d}" if fraction == 0 else f"{secs + fraction:04.1f}"
    return f"{hours}:{minutes:02d}:{sec_text}" if hours else f"{minutes}:{sec_text}"


def format_seconds_for_cli(seconds: float) -> str:
    """Format seconds as a MM:SS string accepted by downstream CLIs."""
    if seconds < 0:
        raise ValueError("seconds must be non-negative")
    if abs(seconds - round(seconds)) < 1e-6:
        whole_minutes, secs = divmod(int(round(seconds)), 60)
        return f"{whole_minutes}:{secs:02d}"
    whole_minutes = int(seconds // 60)
    sec = seconds - whole_minutes * 60
    return f"{whole_minutes}:{sec:05.2f}"


def split_blocks_for_exclusions(
    blocks: Sequence[SessionBlock],
    exclusions: Sequence[ExclusionWindow],
    min_duration_s: float = 0.1,
) -> list[SessionBlock]:
    """Remove exclusion windows from analysis blocks."""
    result: list[SessionBlock] = []
    sorted_exclusions = sorted(exclusions, key=lambda item: item.start_s)
    for block in blocks:
        fragments = [(block.start_s, block.end_s)]
        for exc in sorted_exclusions:
            next_frags: list[tuple[float, float]] = []
            for start_s, end_s in fragments:
                ov_s, ov_e = max(start_s, exc.start_s), min(end_s, exc.end_s)
                if ov_s >= ov_e:
                    next_frags.append((start_s, end_s))
                    continue
                if ov_s - start_s >= min_duration_s:
                    next_frags.append((start_s, ov_s))
                if end_s - ov_e >= min_duration_s:
                    next_frags.append((ov_e, end_s))
            fragments = next_frags
        if len(fragments) == 1:
            s, e = fragments[0]
            result.append(SessionBlock(block.name, s, e, block.color))
        else:
            for idx, (s, e) in enumerate(fragments, start=1):
                result.append(
                    SessionBlock(f"{block.name}_part{idx}", s, e, block.color)
                )
    return result


def split_blocks_with_min_part(
    blocks: Sequence[SessionBlock],
    exclusions: Sequence[ExclusionWindow],
    min_part_s: float = MIN_PART_S,
) -> tuple[list[SessionBlock], list[SessionBlock]]:
    """Remove exclusion windows, then split parts into ``(kept, dropped)``."""
    kept: list[SessionBlock] = []
    dropped: list[SessionBlock] = []
    for part in split_blocks_for_exclusions(blocks, exclusions, min_duration_s=1e-9):
        (kept if part.end_s - part.start_s >= min_part_s else dropped).append(part)
    return kept, dropped


def build_blocks_arg(blocks: Sequence[SessionBlock]) -> str:
    """Build the semicolon-delimited block string for downstream CLIs."""
    return ";".join(
        f"{b.name},{format_seconds_for_cli(b.start_s)},{format_seconds_for_cli(b.end_s)}"
        for b in blocks
    )


def achieved_session_frame_rate(config: PortalJobConfig) -> float:
    """Return the frame rate achieved by extraction, verifying both cameras match."""
    from video_inference.frames import read_achieved_frame_rate

    rates = {
        cam: read_achieved_frame_rate(
            config.session_output_dir / cam / "frames", config.frame_rate
        )
        for cam in active_camera_ids(config)
    }
    distinct = sorted({round(r, 6) for r in rates.values()})
    if len(distinct) > 1:
        detail = ", ".join(f"Video {c[-1].upper()} {r:g}" for c, r in rates.items())
        raise ValueError(
            "The two videos ended up at different frames per second "
            f"({detail}). Compress both videos with the portal compressor "
            "(10 frames per second) and submit the session again."
        )
    return float(distinct[0]) if distinct else config.frame_rate


def active_camera_ids(config: PortalJobConfig) -> list[str]:
    """Return active camera IDs in stable A/B order."""
    cams = [
        cid
        for cid, vid in (("camera_a", config.video_a), ("camera_b", config.video_b))
        if vid is not None
    ]
    if not cams:
        raise ValueError("At least one GoPro video is required.")
    return cams


def blocks_for_camera(config: PortalJobConfig, camera_id: str) -> list[SessionBlock]:
    """Return camera-specific analysis blocks or the legacy shared list."""
    cam_blocks = config.blocks_by_camera.get(camera_id)
    return cam_blocks if cam_blocks is not None else config.blocks


def _all_config_blocks(config: PortalJobConfig) -> list[SessionBlock]:
    blocks: list[SessionBlock] = []
    seen: set[tuple[str, float, float, str]] = set()
    for cam in active_camera_ids(config):
        for b in blocks_for_camera(config, cam):
            key = (b.name, b.start_s, b.end_s, b.color)
            if key not in seen:
                seen.add(key)
                blocks.append(b)
    return blocks


# ---- Video probing, chunk validation, and compression ---------------------


def _run_ffprobe(
    path: Path,
    entries: str,
    ffprobe_bin: str = "ffprobe",
    extra_args: Sequence[str] = (),
) -> dict[str, Any]:
    cmd = [
        ffprobe_bin,
        "-v",
        "error",
        *extra_args,
        "-show_entries",
        entries,
        "-of",
        "json",
        str(path),
    ]
    try:
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
    except FileNotFoundError as error:
        raise RuntimeError(
            f"'{ffprobe_bin}' not found. Install ffmpeg/ffprobe or set PORTAL_FFPROBE_BIN."
        ) from error
    except subprocess.CalledProcessError as error:
        stderr = error.stderr.strip() if error.stderr else "no stderr"
        raise RuntimeError(f"ffprobe could not parse {path.name}: {stderr}") from error
    try:
        payload = json.loads(result.stdout or "{}")
    except json.JSONDecodeError as error:
        raise RuntimeError(f"ffprobe returned invalid JSON for {path.name}") from error
    return payload if isinstance(payload, dict) else {}


def probe_video_path(path: Path, ffprobe_bin: str = "ffprobe") -> None:
    """Validate that ffprobe can parse at least one video stream."""
    payload = _run_ffprobe(
        path, "stream=codec_type", ffprobe_bin, ("-select_streams", "v:0")
    )
    if not payload.get("streams"):
        raise ValueError(f"No video stream found in uploaded file: {path.name}")


def probe_video_duration(path: Path, ffprobe_bin: str = "ffprobe") -> float:
    """Return a video's duration in seconds via ffprobe."""
    payload = _run_ffprobe(path, "format=duration", ffprobe_bin)
    try:
        duration = float(payload["format"]["duration"])
    except (KeyError, TypeError, ValueError) as error:
        raise RuntimeError(f"Could not read the length of {path.name}.") from error
    if not duration > 0 or duration == float("inf"):
        raise RuntimeError(f"Could not read the length of {path.name}.")
    return duration


def validate_video_path(
    path: Path, *, probe: bool = False, ffprobe_bin: str = "ffprobe"
) -> None:
    """Validate an uploaded video path (existence, extension, non-empty, optional ffprobe)."""
    if not path.exists():
        raise FileNotFoundError(f"Video file not found: {path}")
    if path.suffix.lower() not in VIDEO_EXTENSIONS:
        raise ValueError(
            f"Unsupported video extension for {path.name}. "
            f"Supported: {sorted(VIDEO_EXTENSIONS)}"
        )
    if path.stat().st_size <= 0:
        raise ValueError(f"Video file is empty: {path.name}")
    if probe:
        probe_video_path(path, ffprobe_bin=ffprobe_bin)


def final_upload_path_for(
    upload_dir: Path, camera_id: str, original_filename: str
) -> Path:
    """Return the assembled video path for direct chunk writes."""
    if camera_id not in CHUNK_CAMERA_IDS:
        raise ValueError("camera_id must be 'camera_a' or 'camera_b'")
    suffix = Path(original_filename).suffix.lower()
    if suffix not in VIDEO_EXTENSIONS:
        raise ValueError(
            f"Unsupported video extension for {original_filename}. "
            f"Supported: {sorted(VIDEO_EXTENSIONS)}"
        )
    return upload_dir / f"{camera_id}{suffix}"


def chunk_receipt_path_for(upload_dir: Path, camera_id: str, chunk_index: int) -> Path:
    """Return the receipt marker path for one upload chunk."""
    if camera_id not in CHUNK_CAMERA_IDS:
        raise ValueError("camera_id must be 'camera_a' or 'camera_b'")
    if chunk_index < 0:
        raise ValueError("chunk_index must be non-negative")
    return upload_dir / "chunk_receipts" / camera_id / f"chunk_{chunk_index:06d}.json"


def mark_chunk_received(
    upload_dir: Path, camera_id: str, chunk_index: int, byte_count: int
) -> Path:
    """Write a chunk receipt marker."""
    receipt = chunk_receipt_path_for(upload_dir, camera_id, chunk_index)
    write_json(receipt, {"chunk_index": chunk_index, "byte_count": byte_count})
    return receipt


def validate_direct_chunked_upload(
    upload_dir: Path,
    camera_id: str,
    original_filename: str,
    total_chunks: int,
    expected_size_bytes: int,
    probe: bool = False,
    ffprobe_bin: str = "ffprobe",
) -> Path:
    """Validate chunk receipts, final size, and optional ffprobe for one camera."""
    if total_chunks < 1:
        raise ValueError("total_chunks must be at least 1")
    output_path = final_upload_path_for(upload_dir, camera_id, original_filename)
    for idx in range(total_chunks):
        receipt = chunk_receipt_path_for(upload_dir, camera_id, idx)
        if not receipt.exists():
            raise FileNotFoundError(f"Missing upload chunk receipt: {receipt}")
    validate_video_path(output_path, probe=probe, ffprobe_bin=ffprobe_bin)
    actual_size = output_path.stat().st_size
    if actual_size != expected_size_bytes:
        raise ValueError(
            f"Uploaded {camera_id} size mismatch: expected "
            f"{expected_size_bytes} bytes, found {actual_size} bytes"
        )
    return output_path


def write_session_config(config: PortalJobConfig) -> None:
    """Write ``session_config.json`` consumed by downstream CLIs."""
    cams = active_camera_ids(config)
    write_json(
        config.session_config_path,
        {
            "session_id": config.session_id,
            "output_dir": str(config.session_output_dir),
            "image_width": config.image_width,
            "image_height": config.image_height,
            "frame_rate": config.frame_rate,
            "camera_mappings": [
                {"camera_id": c, "parent_track_id": 0, "child_track_id": 1}
                for c in cams
            ],
            "session_blocks": [asdict(b) for b in _all_config_blocks(config)],
            "session_blocks_by_camera": {
                c: [asdict(b) for b in blocks_for_camera(config, c)] for c in cams
            },
        },
    )


def build_ffmpeg_compression_command(
    input_path: Path,
    output_path: Path,
    settings: CompressionSettings,
    encoder: str,
) -> list[str]:
    """Build an ffmpeg compression command for one H.264 encoder."""
    q = str(settings.quality)
    encoder_args: dict[str, list[str]] = {
        "libx264": ["-preset", settings.cpu_preset, "-crf", q],
        "h264_nvenc": ["-preset", "p1", "-cq", q, "-b:v", "0"],
        "h264_qsv": ["-global_quality", q],
        "h264_amf": ["-quality", "speed", "-qp_i", q, "-qp_p", q],
    }
    vf = f"fps={settings.target_fps},scale='min({settings.max_width},iw)':-2"
    cmd = [settings.ffmpeg_bin, "-hide_banner", "-loglevel", "error", "-y"]
    if encoder != "libx264":
        cmd.extend(["-hwaccel", "auto"])
    cmd.extend(["-i", str(input_path), "-vf", vf, "-c:v", encoder])
    cmd.extend(encoder_args.get(encoder, ["-crf", q]))
    cmd.extend(
        ["-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an", str(output_path)]
    )
    return cmd


def compress_video_if_needed(
    input_path: Path,
    output_path: Path,
    settings: CompressionSettings,
    force: bool = False,
) -> dict[str, Any]:
    """Compress a video when it exceeds ``settings.size_threshold_mb``."""
    validate_video_path(input_path)
    input_mb = input_path.stat().st_size / (1024 * 1024)
    if not (force or input_mb > settings.size_threshold_mb):
        return {
            "input_path": str(input_path),
            "output_path": str(input_path),
            "input_size_mb": input_mb,
            "output_size_mb": input_mb,
            "executed": False,
            "encoder": None,
            "command": [],
            "warning": None,
        }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    errors: list[str] = []
    for encoder in settings.encoder_order:
        cmd = build_ffmpeg_compression_command(
            input_path, output_path, settings, encoder
        )
        try:
            subprocess.run(cmd, check=True, capture_output=True, text=True)
        except FileNotFoundError as error:
            raise RuntimeError(
                f"'{settings.ffmpeg_bin}' not found. Install ffmpeg or set PORTAL_FFMPEG_BIN."
            ) from error
        except subprocess.CalledProcessError as error:
            errors.append(f"{encoder}: {(error.stderr or 'no stderr').strip()}")
            output_path.unlink(missing_ok=True)
            continue
        out_mb = output_path.stat().st_size / (1024 * 1024)
        warning = (
            f"Compressed file is {out_mb:.1f} MB, above the {settings.size_threshold_mb:.1f} MB target."
            if out_mb > settings.size_threshold_mb
            else None
        )
        return {
            "input_path": str(input_path),
            "output_path": str(output_path),
            "input_size_mb": input_mb,
            "output_size_mb": out_mb,
            "executed": True,
            "encoder": encoder,
            "command": cmd,
            "warning": warning,
        }
    raise RuntimeError("All ffmpeg encoders failed: " + " | ".join(errors))


# ---- Multi-GPU camera pinning & step builders -----------------------------


def _cuda_device_count() -> int:
    """Return available CUDA GPU count (0 when torch/CUDA is unavailable)."""
    try:
        import torch

        return int(torch.cuda.device_count()) if torch.cuda.is_available() else 0
    except Exception:  # noqa: BLE001
        return 0


def camera_device(config: PortalJobConfig, camera_id: str) -> str:
    """Pin ``camera_a -> cuda:0`` and ``camera_b -> cuda:1`` on >=2-GPU hosts."""
    if (
        config.device == "cuda"
        and len(active_camera_ids(config)) >= 2
        and _cuda_device_count() >= 2
    ):
        return "cuda:0" if camera_id == "camera_a" else "cuda:1"
    return config.device


def _py_step(
    name: str,
    module: str,
    *args: str,
    python: str | None = None,
    camera_id: str | None = None,
    gpu_heavy: bool = False,
    optional: bool = False,
    device: str | None = None,
    env: dict[str, str] | None = None,
) -> CommandStep:
    return CommandStep(
        name=name,
        argv=[python or sys.executable, "-m", module, *args],
        camera_id=camera_id,
        gpu_heavy=gpu_heavy,
        optional=optional,
        device=device,
        env=env,
    )


def build_processing_steps(
    config: PortalJobConfig,
    anchors_json_by_camera: dict[str, Path] | None = None,
) -> list[CommandStep]:
    """Return phase 1 steps followed by phase 2 steps."""
    return build_phase1_steps(config) + build_phase2_steps(
        config, anchors_json_by_camera=anchors_json_by_camera
    )


def _phase1_common_args(config: PortalJobConfig) -> list[str]:
    args = [
        "run",
        "--inference-backend",
        "ultralytics",
        "--ultralytics-model-path",
        config.model_path,
        "--tracker-backend",
        PORTAL_TRACKER_BACKEND,
        "--max-persons",
        str(config.max_persons),
        "--frame-rate",
        str(config.frame_rate),
        "--imgsz",
        str(config.infer_imgsz),
        "--device",
        config.device,
        "--skip-compress",
        "--output-dir",
        str(config.output_root),
        "--session-id",
        config.session_id,
    ]
    ffmpeg_bin = os.environ.get("PORTAL_FFMPEG_BIN", "").strip()
    if ffmpeg_bin:
        args.extend(["--ffmpeg-bin", ffmpeg_bin])
    return args


def build_phase1_steps(config: PortalJobConfig) -> list[CommandStep]:
    """Build pre-annotation pose inference step(s) with automatic multi-GPU pinning."""
    camera_ids = active_camera_ids(config)
    common = _phase1_common_args(config)
    cam_args: dict[str, list[str]] = {}
    for cid in camera_ids:
        blocks = blocks_for_camera(config, cid)
        if not blocks:
            raise ValueError(f"{cid} needs at least one analysis block.")
        vid = config.video_a if cid == "camera_a" else config.video_b
        letter = "a" if cid == "camera_a" else "b"
        cam_args[cid] = [
            f"--video-{letter}",
            str(vid),
            f"--analysis-windows-camera-{letter}",
            build_blocks_arg(blocks),
        ]
    # On >=2-GPU machines, run camera A on GPU 0 and camera B on GPU 1 in
    # separate processes with CUDA_VISIBLE_DEVICES to eliminate GPU contention.
    if (
        config.device == "cuda"
        and config.parallel_cameras
        and len(camera_ids) == 2
        and _cuda_device_count() >= 2
    ):
        return [
            _py_step(
                f"pose inference {cid}",
                "video_inference.pipeline",
                *common,
                *cam_args[cid],
                camera_id=cid,
                gpu_heavy=True,
                device=f"cuda:{idx}",
                env={"CUDA_VISIBLE_DEVICES": str(idx)},
            )
            for idx, cid in enumerate(camera_ids)
        ]
    argv = list(common)
    for cid in camera_ids:
        argv.extend(cam_args[cid])
    if config.parallel_cameras:
        argv.append("--parallel-cameras")
    return [_py_step("pose inference", "video_inference.pipeline", *argv)]


def build_phase2_steps(
    config: PortalJobConfig,
    anchors_json_by_camera: dict[str, Path] | None = None,
) -> list[CommandStep]:
    """Build post-annotation steps per camera (roles -> refine -> interp -> smooth -> metrics -> overlays -> gaze)."""
    session_dir = config.session_output_dir
    anchors_map = anchors_json_by_camera or {}
    steps: list[CommandStep] = []

    for cid in active_camera_ids(config):
        cam_blocks = blocks_for_camera(config, cid)
        cam_dir = session_dir / cid
        cam_dev = camera_device(config, cid)
        cfg_args = (
            "--camera-dir",
            str(cam_dir),
            "--session-config",
            str(config.session_config_path),
            "--camera-id",
            cid,
        )
        smooth_args = (
            "--pose-input",
            "pose_3d_smooth.csv",
            "--tracks-input",
            "tracks_2d_smooth.csv",
        )

        offline = (cam_dir / DETECTION_CACHE_RELPATH).exists()
        refine = offline and config.refine_keypoints
        pose_after_roles = "pose_3d_refined.csv" if refine else "pose_3d_filtered.csv"
        if offline:
            filter_mod = "video_inference.offline_assoc"
            filter_args = ["--camera-dir", str(cam_dir)]
        else:
            filter_mod = "video_analysis.track_filter"
            filter_args = [
                "--session-dir",
                str(session_dir),
                "--camera",
                cid,
                "--blocks",
                build_blocks_arg(cam_blocks),
                "--source-fps",
                str(config.frame_rate),
                "--n-keep",
                "2",
            ]
        if cid in anchors_map:
            filter_args.extend(["--anchors-json", str(anchors_map[cid])])

        steps.append(
            _py_step(f"filter tracks {cid}", filter_mod, *filter_args, camera_id=cid)
        )
        if refine:
            steps.append(
                _py_step(
                    f"refine keypoints {cid}",
                    "video_inference.topdown_refine",
                    "--camera-dir",
                    str(cam_dir),
                    "--device",
                    cam_dev,
                    camera_id=cid,
                    gpu_heavy=True,
                    device=cam_dev,
                )
            )
        steps.extend(
            [
                _py_step(
                    f"interpolate tracks {cid}",
                    "video_analysis.interpolate",
                    "--camera-dir",
                    str(cam_dir),
                    "--target-fps",
                    str(config.frame_rate),
                    "--tracks-input",
                    "tracks_2d_filtered.csv",
                    "--pose-input",
                    pose_after_roles,
                    "--tracks-output",
                    "tracks_2d_interpolated.csv",
                    "--pose-output",
                    "pose_3d_interpolated.csv",
                    camera_id=cid,
                ),
                _py_step(
                    f"smooth tracks {cid}",
                    "video_analysis.temporal_smooth",
                    "--camera-dir",
                    str(cam_dir),
                    "--pose-input",
                    "pose_3d_interpolated.csv",
                    "--tracks-input",
                    "tracks_2d_interpolated.csv",
                    "--pose-output",
                    "pose_3d_smooth.csv",
                    "--tracks-output",
                    "tracks_2d_smooth.csv",
                    camera_id=cid,
                ),
                _py_step(
                    f"pose metrics {cid}",
                    "video_analysis.pose_metrics",
                    *cfg_args,
                    "--pose-input",
                    "pose_3d_smooth.csv",
                    camera_id=cid,
                ),
            ]
        )

        win = config.overlay_seconds
        for block in cam_blocks:
            clips = [
                (
                    f"overlay_{block.name}.mp4",
                    "",
                    block.start_s,
                    min(block.end_s, block.start_s + win),
                )
            ]
            if block.end_s - block.start_s > win:
                clips.append(
                    (
                        f"overlay_{block.name}_end.mp4",
                        " (end)",
                        block.end_s - win,
                        block.end_s,
                    )
                )
            for out_name, suffix, ws, we in clips:
                steps.append(
                    _py_step(
                        f"overlay video {cid} {block.name}{suffix}",
                        "video_analysis.visualize_pose_tracks",
                        "--camera-dir",
                        str(cam_dir),
                        "--output-video",
                        str(cam_dir / out_name),
                        "--pose-csv",
                        "pose_3d_smooth.csv",
                        "--tracks-csv",
                        "tracks_2d_smooth.csv",
                        "--output-fps",
                        str(config.frame_rate),
                        "--start-time",
                        format_seconds_for_cli(ws),
                        "--end-time",
                        format_seconds_for_cli(we),
                        camera_id=cid,
                        optional=True,
                    )
                )

        if config.include_gaze:
            steps.extend(
                [
                    _py_step(
                        f"gaze inference {cid}",
                        GAZE_RUNNER_MODULES[config.gaze_model],
                        *cfg_args,
                        "--device",
                        cam_dev,
                        *smooth_args,
                        camera_id=cid,
                        gpu_heavy=True,
                        device=cam_dev,
                    ),
                    _py_step(
                        f"gaze synchrony {cid}",
                        "gaze_analysis.synchrony",
                        *cfg_args,
                        *smooth_args,
                        camera_id=cid,
                    ),
                    _py_step(
                        f"gaze dashboard {cid}",
                        "gaze_analysis.plotting",
                        *cfg_args,
                        camera_id=cid,
                    ),
                    _py_step(
                        f"gaze metrics {cid}",
                        "video_analysis.gaze_metrics",
                        *cfg_args,
                        *smooth_args,
                        camera_id=cid,
                    ),
                ]
            )
    return steps


def build_session_report_step(config: PortalJobConfig) -> CommandStep:
    """Build the session report + study-table command step."""
    return _py_step(
        "session report",
        "video_analysis.session_report",
        "--session-dir",
        str(config.session_output_dir),
        "--all-sessions-root",
        str(config.output_root),
    )


# ---- Status, stages, notes, and failure messages --------------------------


def write_status(job_dir: Path, payload: dict[str, Any]) -> None:
    """Atomically write ``status.json`` for a job."""
    write_json(Path(job_dir) / "status.json", payload)


def read_status(job_dir: Path) -> dict[str, Any]:
    """Read ``status.json`` for a job, returning a minimal dict if missing/corrupt."""
    path = Path(job_dir) / "status.json"
    if not path.exists():
        return {"state": "missing", "message": "No status file found."}
    payload = read_json(path, default=None)
    if not isinstance(payload, dict):
        return {"state": "missing", "message": "Status file unreadable."}
    return payload


JOB_STAGES: tuple[tuple[str, str], ...] = (
    ("upload", "Upload"),
    ("prepare", "Prepare video"),
    ("find_people", "Find people"),
    ("label_parent", "Label parent (you)"),
    ("track_refine", "Track and refine"),
    ("measure", "Measure"),
    ("report", "Report"),
)
JOB_STAGE_KEYS = tuple(key for key, _ in JOB_STAGES)

STEP_STAGE_TABLE: tuple[tuple[str, str, str, str], ...] = (
    ("uploading", "upload", "Receiving the videos.", "receiving the videos"),
    ("queued", "upload", "Waiting for another job to finish.", "waiting its turn"),
    (
        "finalize uploads",
        "upload",
        "Putting the uploaded videos together.",
        "putting the uploaded videos together",
    ),
    (
        "compression",
        "prepare",
        "Making the videos smaller for processing.",
        "preparing the videos",
    ),
    (
        "pose inference",
        "find_people",
        "Finding the people in every frame. This is the longest step.",
        "finding the people in the videos",
    ),
    (
        "extract anchors",
        "find_people",
        "Picking a few frames for you to label.",
        "picking frames for you to label",
    ),
    (
        "awaiting annotation",
        "label_parent",
        "Waiting for you to mark the parent in a few frames.",
        "waiting for your labels",
    ),
    (
        "phase 2 queued",
        "track_refine",
        "Labels received. Waiting to continue.",
        "starting after your labels",
    ),
    (
        "filter tracks",
        "track_refine",
        "Following the parent and the child through the video.",
        "following the parent and the child",
    ),
    (
        "refine keypoints",
        "track_refine",
        "Refining body positions.",
        "refining body positions",
    ),
    (
        "interpolate tracks",
        "track_refine",
        "Filling short gaps in tracking.",
        "filling short gaps in tracking",
    ),
    ("smooth tracks", "track_refine", "Smoothing movement.", "smoothing movement"),
    ("pose metrics", "measure", "Measuring movement.", "measuring movement"),
    ("overlay video", "measure", "Making short check clips.", "making the check clips"),
    ("gaze", "measure", "Estimating where each person looks.", "estimating gaze"),
    (
        "session report",
        "report",
        "Writing the session report.",
        "writing the session report",
    ),
    ("results zip", "report", "Packing the results.", "packing the results"),
)


def describe_step(step_name: str | None) -> dict[str, str]:
    """Translate an internal step name into stage key, plain message, and failure phrase."""
    name = (step_name or "").strip()
    camera = next((cid for cid in CAMERA_LABELS if cid in name.split()), None)
    for prefix, stage, message, failure in STEP_STAGE_TABLE:
        if name == prefix or name.startswith(prefix + " "):
            if camera is not None:
                video = CAMERA_LABELS[camera]
                return {
                    "stage": stage,
                    "message": f"{video}: {message}",
                    "failure": f"{failure} for {video}",
                }
            return {"stage": stage, "message": message, "failure": failure}
    return {"stage": "", "message": "Working.", "failure": "processing"}


def running_status(
    step_name: str, phase: int | None = None, **extra: Any
) -> dict[str, Any]:
    """Build a ``running`` status payload."""
    info = describe_step(step_name)
    payload: dict[str, Any] = {
        "state": "running",
        "message": info["message"],
        "stage": info["stage"],
        "current_step": step_name,
    }
    if phase is not None:
        payload["phase"] = phase
    payload.update(extra)
    return payload


def support_contact() -> str:
    """Return who to contact about a failed job."""
    return (
        os.environ.get("PORTAL_SUPPORT_CONTACT", "").strip() or DEFAULT_SUPPORT_CONTACT
    )


def friendly_failure_message(step_name: str | None, error: BaseException) -> str:
    """Return a plain-language failure sentence (never a raw command line)."""
    phrase = describe_step(step_name)["failure"]
    if isinstance(error, ValueError) and str(error):
        return f"The job stopped while {phrase}. {error}"
    return (
        f"The job stopped while {phrase}. Open the technical details below "
        f"and send them to {support_contact()}."
    )


def failed_status(
    step_name: str | None, error: BaseException, **extra: Any
) -> dict[str, Any]:
    """Build a ``failed`` status payload."""
    return {
        "state": "failed",
        "message": friendly_failure_message(step_name, error),
        "stage": describe_step(step_name)["stage"],
        "current_step": None,
        "failed_step": step_name,
        "error": f"{type(error).__name__}: {error}",
        **extra,
    }


def failing_step_name(error: BaseException, default: str | None) -> str | None:
    """Return the failing step's internal name tagged by ``run_steps``."""
    return getattr(error, "portal_step_name", None) or default


def read_job_notes(job_dir: Path) -> list[str]:
    """Return the job's plain-language notes."""
    payload = read_json(Path(job_dir) / JOB_NOTES_FILENAME, default=[])
    return [str(item) for item in payload] if isinstance(payload, list) else []


def add_job_note(job_dir: Path, text: str) -> None:
    """Append one plain-language note to the job."""
    notes = read_job_notes(job_dir)
    notes.append(text)
    write_json(Path(job_dir) / JOB_NOTES_FILENAME, notes)


def overlay_skip_note(step: CommandStep) -> str:
    """Plain note for a check clip that could not be made."""
    parts = step.name.split(" ", 3)
    block = parts[3] if len(parts) > 3 else step.name
    if block.endswith(" (end)"):
        block = block[: -len(" (end)")] + " end clip"
    video = CAMERA_LABELS.get(step.camera_id or "", "")
    where = f"{video}, {block}" if video else block
    return (
        f"Check clip not made ({where}). This usually means the block runs "
        "past the end of the video. The measurements are not affected."
    )


def job_config_to_dict(config: PortalJobConfig) -> dict[str, Any]:
    """Convert a ``PortalJobConfig`` to a JSON-safe dictionary."""
    payload = asdict(config)
    for key in ("video_a", "video_b", "job_dir", "output_root", "session_config_path"):
        payload[key] = str(payload[key]) if payload[key] is not None else None
    return payload


# ---- Step execution, zipping, and README ----------------------------------


def run_command_step(step: CommandStep, cwd: Path, log_path: Path) -> None:
    """Run one subprocess step, append to ``log_path``, and record its timing."""
    from portal import run_log

    started = run_log.now()
    ok = False
    run_env = {**os.environ, **step.env} if step.env else None
    try:
        with log_path.open("a", encoding="utf-8") as log_file:
            log_file.write(f"\n\n== {step.name} ==\n{' '.join(step.argv)}\n")
            log_file.flush()
            subprocess.run(
                step.argv,
                cwd=cwd,
                env=run_env,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                check=True,
                text=True,
            )
        ok = True
    finally:
        run_log.record_step(
            Path(log_path).parent, step.name, step.camera_id, started, run_log.now(), ok
        )


def run_steps(
    steps: Sequence[CommandStep],
    cwd: Path,
    log_path: Path,
    on_start: Any = None,
    parallel_cameras: bool = False,
    on_optional_failure: Any = None,
) -> None:
    """Run command steps, optionally one thread per camera with fail-fast and per-GPU locks."""
    groups: dict[str | None, list[CommandStep]] = {}
    for step in steps:
        groups.setdefault(step.camera_id, []).append(step)
    total = len(steps)
    started = 0
    lock = threading.Lock()
    cancel_event = threading.Event()

    def notify(step: CommandStep) -> None:
        nonlocal started
        with lock:
            started += 1
            if on_start is not None:
                on_start(started, total, step)

    def run_one(step: CommandStep, step_log: Path) -> None:
        try:
            run_command_step(step, cwd=cwd, log_path=step_log)
        except Exception as error:
            if step.optional:
                if on_optional_failure is not None:
                    on_optional_failure(step, error)
                return
            if getattr(error, "portal_step_name", None) is None:
                try:
                    error.portal_step_name = step.name  # type: ignore[attr-defined]
                except AttributeError:
                    pass
            cancel_event.set()
            raise

    if not parallel_cameras or len(groups) <= 1:
        for step in steps:
            notify(step)
            run_one(step, log_path)
        return

    part_logs = {
        key: log_path.with_name(f"{log_path.stem}.{key or 'session'}{log_path.suffix}")
        for key in groups
    }
    gpu_locks: dict[str, threading.Lock] = {}

    def get_gpu_lock(device: str | None) -> threading.Lock:
        with lock:
            return gpu_locks.setdefault(device or "default", threading.Lock())

    def run_chain(key: str | None) -> None:
        for step in groups[key]:
            if cancel_event.is_set():
                return
            if step.gpu_heavy:
                with get_gpu_lock(step.device):
                    if cancel_event.is_set():
                        return
                    notify(step)
                    run_one(step, part_logs[key])
            else:
                notify(step)
                run_one(step, part_logs[key])

    errors: list[BaseException] = []
    with ThreadPoolExecutor(max_workers=len(groups)) as pool:
        for future in [pool.submit(run_chain, key) for key in groups]:
            try:
                future.result()
            except BaseException as error:  # noqa: BLE001
                errors.append(error)
    with log_path.open("a", encoding="utf-8") as log_file:
        for part in part_logs.values():
            if part.exists():
                log_file.write(part.read_text(encoding="utf-8", errors="replace"))
                part.unlink()
    if errors:
        raise errors[0]


def make_result_zip(
    session_output_dir: Path,
    zip_path: Path,
    extra_files: Iterable[tuple[Path, Path]] | None = None,
) -> None:
    """Zip session outputs (excluding ``frames/`` & ``intermediate/``), storing already-compressed media."""
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:

        def _write(src: Path, arc: Path) -> None:
            comp = (
                zipfile.ZIP_STORED
                if src.suffix.lower() in STORED_ZIP_SUFFIXES
                else zipfile.ZIP_DEFLATED
            )
            zf.write(src, arc, compress_type=comp)

        for path in session_output_dir.rglob("*"):
            if not path.is_file():
                continue
            if any(
                part in RESULT_ZIP_EXCLUDED_DIRS
                for part in path.relative_to(session_output_dir).parts
            ):
                continue
            _write(path, path.relative_to(session_output_dir.parent))
        for src, arc in extra_files or []:
            if src.exists():
                _write(src, arc)


def bundle_result_zip(job_dir: Path, session_id: str, session_output_dir: Path) -> Path:
    """Build ``<job>/<session>_results.zip`` with outputs, README, and provenance metadata."""
    job_dir = Path(job_dir)
    zip_path = job_dir / f"{session_id}_results.zip"
    meta_root = Path(session_id) / "portal_metadata"
    extras = [(job_dir / "README.md", Path(session_id) / "README.md")] + [
        (job_dir / name, meta_root / name)
        for name in (
            "submission_metadata.json",
            "job_config.json",
            "rapid_compression_summary.json",
            "job.log",
        )
    ]
    make_result_zip(Path(session_output_dir), zip_path, extra_files=extras)
    return zip_path


def result_zip_path(job_dir: Path) -> Path | None:
    """Locate a job's results zip strictly inside ``job_dir``."""
    job_dir = Path(job_dir)
    names: list[str] = []
    stored = read_status(job_dir).get("result_zip")
    if stored:
        names.append(str(stored).replace("\\", "/").rsplit("/", 1)[-1])
    sid = job_session_id(job_dir)
    if sid:
        names.append(f"{sid}_results.zip")
    for name in names:
        if name.endswith(".zip") and name not in ("", ".", ".."):
            candidate = job_dir / name
            if candidate.is_file():
                return candidate
    return None


def build_results_readme(config: PortalJobConfig) -> str:
    """Build the ``README.md`` shipped at the top of the results zip."""
    cams = active_camera_ids(config)
    cam_tree = "\n".join(
        f"  {c + '/':<25}<- pose, tracks, metrics, figures, overlays" for c in cams
    )
    cam_blocks = "\n".join(
        f"- `{c}/` analysis blocks: {', '.join(b.name for b in blocks_for_camera(config, c))}"
        for c in cams
    )
    fps = config.frame_rate
    ov = int(config.overlay_seconds)
    return f"""# {config.session_id} — parent-child interaction analysis

Automated 2D pose tracking and interaction metrics (`{config.model_path}`, **{fps} fps**) using your anchor labels.

```
{config.session_id}/
  README.md                <- this file
  report.html              <- START HERE (open in a browser)
  session_metrics.csv      <- headline numbers per camera x block
  task_metrics.csv         <- same, per camera x task (split parts rejoined)
  session_summary.json     <- run-level config + validation status
{cam_tree}
  portal_metadata/         <- submission_metadata.json, job_config.json, job.log
```

{cam_blocks}

## Which files to analyze

Use **`*_smooth.csv`** (canonical IDs after stage 2: **`0 = parent`**, **`1 = child`**; `interpolated = True` flags gap-filled or low-confidence-infilled rows).

| Stage | tracks | pose | notes |
|---|---|---|---|
| 1. raw | `tracks_2d.csv` | `pose_3d.csv` | All detections before role assignment. |
| 2. filtered | `tracks_2d_filtered.csv` | `pose_3d_filtered.csv` | Parent (`0`) and child (`1`) via anchor labels. |
| 2b. refined | | `pose_3d_refined.csv` | ViTPose-Large refined keypoints. |
| 3. interpolated | `tracks_2d_interpolated.csv` | `pose_3d_interpolated.csv` | Short gaps (<=1 s) filled on real video frame times; `interpolated` flagged. |
| 4. smooth | `tracks_2d_smooth.csv` | `pose_3d_smooth.csv` | Temporal EMA smoothing. **Use these.** |

## File schemas

- **`tracks_2d*.csv`**: `frame_idx`, `timestamp_s`, `track_id` (`0 = parent`, `1 = child`), `track_label`, `bbox_x1..y2` (image pixels, top-left origin), `track_confidence`, `interpolated`.
- **`pose_3d*.csv`**: `frame_idx`, `timestamp_s`, `track_id`, `track_label`, `keypoint_name` (`kp_000`..`kp_016`), `x_m,y_m` (**image pixels, not meters**), `z_m` (always `0`, 2D placeholder), `keypoint_confidence`, `interpolated`.
  COCO-17: `00 nose, 01-02 eyes, 03-04 ears, 05-06 shoulders, 07-08 elbows, 09-10 wrists, 11-12 hips, 13-14 knees, 15-16 ankles`.
- **`pose_metrics_proximity.csv`**: `frame_idx`, `timestamp_s`, `torso_distance_px` (image pixels; compare within a session), `block`.
- **`pose_metrics_sync.csv`**: 20 s windows (`segment_id`, `window_start_s`, `window_end_s`, `sync_r`, `block`); compare against `sync_chance_mean` in `pose_metrics_summary.json`.
- **`pose_metrics_xcorr.csv`**: superseded 5 s windows (`peak_xcorr`, `peak_lag_s`: **Positive = child follows parent**; negative = child leads).
- **Figures & overlays**: `pose_proximity.png/.svg`, `pose_synchrony.png/.svg`, `overlay_<block>.mp4` (+ `_end.mp4` for blocks >{ov} s; `interpolated` joints drawn muted).
- **Gaze (when requested)**: PaGE outputs `gaze_heatmap.csv` (`gaze_peak_x/y`, `inout_score`), `gaze_metrics_categories.csv` (`mutual_gaze`, `parent_watching`, `child_watching`, `both_watching`, `joint_attention`, `independent`, `unknown`), and `gaze_metrics_summary.json` (`<cat>_pct`, `<cat>_chance_pct`, `convergence_mean`, `convergence_chance`).

## Loading in Python

```python
import pandas as pd

cam = "{cams[0]}"  # one of: {", ".join(cams)}
pose = pd.read_csv(f"{config.session_id}/{{cam}}/pose_3d_smooth.csv")
tracks = pd.read_csv(f"{config.session_id}/{{cam}}/tracks_2d_smooth.csv")
prox = pd.read_csv(f"{config.session_id}/{{cam}}/pose_metrics_proximity.csv")
parent = pose[pose.track_label == "parent"]  # track_id 0
nose = parent[parent.keypoint_name == "kp_000"]
```

## Notes

- Top-left pixel origin (`x` right, `y` down); metrics cover only the submitted analysis blocks (excluding extra-person windows).
- Compare pixel distances within a session, not across cameras. Long drop-outs stay empty rather than invented.
"""


# ---- Anchor extraction & Phase 1 / Phase 2 runners ------------------------


def extract_job_anchor_frames(
    config: PortalJobConfig, n_anchors: int = PORTAL_ANCHOR_FRAMES_PER_CAMERA
) -> dict[str, Any]:
    """Render annotation anchor frames for every active camera."""
    from video_analysis.anchor_frames import extract_anchor_frames

    anchors_root = config.job_dir / "anchors"
    anchors_root.mkdir(parents=True, exist_ok=True)
    ffmpeg_bin = os.environ.get("PORTAL_FFMPEG_BIN", "ffmpeg")
    summary: dict[str, Any] = {}
    for cid in active_camera_ids(config):
        tracks_csv = config.session_output_dir / cid / "tracks_2d.csv"
        if not tracks_csv.exists():
            summary[cid] = {"count": 0, "error": "tracks_2d.csv missing"}
            continue
        source_video = config.video_a if cid == "camera_a" else config.video_b
        if source_video is None:
            summary[cid] = {"count": 0, "error": "source video missing"}
            continue
        out_dir = anchors_root / cid
        metadata = extract_anchor_frames(
            tracks_csv=tracks_csv,
            source_video=Path(source_video),
            output_dir=out_dir,
            n_anchors=n_anchors,
            ffmpeg_bin=ffmpeg_bin,
            blocks=[
                (b.name, b.start_s, b.end_s) for b in blocks_for_camera(config, cid)
            ],
        )
        summary[cid] = {"count": len(metadata), "dir": str(out_dir)}
    return summary


def resolve_anchors_json_paths(config: PortalJobConfig) -> dict[str, Path]:
    """Map each active camera to its submitted ``anchors.json`` when present."""
    return {
        cid: p
        for cid in active_camera_ids(config)
        if (p := config.job_dir / "anchors" / cid / "anchors.json").exists()
    }


def _handle_job_failure(
    config: PortalJobConfig,
    current_step: str | None,
    error: BaseException,
    phase: int,
    log_path: Path,
) -> None:
    write_status(
        config.job_dir,
        failed_status(
            failing_step_name(error, current_step),
            error,
            phase=phase,
            log_path=str(log_path),
        ),
    )
    from portal import run_log

    run_log.write_run_record(config, "failed", error=error)


def run_portal_job(config: PortalJobConfig, repo_root: Path) -> None:
    """Run Phase 1 of a portal job: compress -> pose inference -> anchor extraction."""
    from portal import run_log

    log_path = config.job_dir / "job.log"
    compression_settings = CompressionSettings(
        ffmpeg_bin=os.environ.get("PORTAL_FFMPEG_BIN", "ffmpeg")
    )
    compressed_dir = COMPRESSED_DIR / config.job_id
    current_step = "compression"
    try:
        write_status(config.job_dir, running_status(current_step))
        comp_started = run_log.now()
        comp_ok = False
        compression_summaries = []
        try:
            for cam, src in (
                ("camera_a", config.video_a),
                ("camera_b", config.video_b),
            ):
                if src is None:
                    continue
                summary = compress_video_if_needed(
                    src, compressed_dir / f"{cam}_rapid.mp4", compression_settings
                )
                compression_summaries.append(summary)
                setattr(
                    config,
                    "video_a" if cam == "camera_a" else "video_b",
                    Path(summary["output_path"]),
                )
            comp_ok = True
        finally:
            run_log.record_step(
                config.job_dir,
                "compression",
                None,
                comp_started,
                run_log.now(),
                comp_ok,
            )

        write_json(
            config.job_dir / "rapid_compression_summary.json",
            {
                "config": asdict(compression_settings),
                "count": len(compression_summaries),
                "outputs": compression_summaries,
            },
        )
        write_session_config(config)
        write_json(config.job_dir / "job_config.json", job_config_to_dict(config))

        steps = build_phase1_steps(config)
        cameras_msg: dict[str, str] = {}

        def on_p1_start(_i: int, _n: int, step: CommandStep) -> None:
            nonlocal current_step
            current_step = step.name
            if step.camera_id:
                cameras_msg[step.camera_id] = describe_step(step.name)["message"]
            write_status(
                config.job_dir,
                running_status(
                    step.name,
                    phase=1,
                    cameras=dict(sorted(cameras_msg.items())) if step.camera_id else {},
                ),
            )

        run_steps(
            steps,
            cwd=repo_root,
            log_path=log_path,
            on_start=on_p1_start,
            parallel_cameras=config.parallel_cameras,
        )

        from gaze_analysis.config import frame_image_size

        config.image_width, config.image_height = frame_image_size(
            config.session_output_dir / active_camera_ids(config)[0],
            (config.image_width, config.image_height),
        )
        config.frame_rate = achieved_session_frame_rate(config)
        write_session_config(config)
        write_json(config.job_dir / "job_config.json", job_config_to_dict(config))

        current_step = "extract anchors"
        write_status(config.job_dir, running_status(current_step, phase=1))
        anc_started = run_log.now()
        anc_ok = False
        try:
            anchor_summary = extract_job_anchor_frames(config)
            anc_ok = True
        finally:
            run_log.record_step(
                config.job_dir,
                "extract anchors",
                None,
                anc_started,
                run_log.now(),
                anc_ok,
            )

        shutil.rmtree(compressed_dir, ignore_errors=True)

        total_anchors = sum(int(v.get("count", 0)) for v in anchor_summary.values())
        if total_anchors == 0:
            raise ValueError(
                "No frames with both the parent and child clearly visible were found "
                "in the analysis blocks, so there are no frames to label. Check the "
                "task times and submit the session again."
            )
        write_status(
            config.job_dir,
            {
                "state": "awaiting_annotation",
                "message": "Ready for you: mark which person is the parent in a few frames so processing can continue.",
                "stage": "label_parent",
                "current_step": "awaiting annotation",
                "phase": 1,
                "annotate_url": f"/jobs/{config.job_id}/annotate",
                "anchor_summary": anchor_summary,
            },
        )
    except Exception as error:
        shutil.rmtree(compressed_dir, ignore_errors=True)
        _handle_job_failure(config, current_step, error, phase=1, log_path=log_path)
        raise


def resume_portal_job_phase2(config: PortalJobConfig, repo_root: Path) -> None:
    """Run Phase 2 after annotations arrive: roles -> smooth -> metrics -> overlays -> report -> zip."""
    log_path = config.job_dir / "job.log"
    current_step = "phase 2 queued"
    cameras: dict[str, str] = {}
    notes_lock = threading.Lock()
    try:
        config.frame_rate = achieved_session_frame_rate(config)
        steps = build_phase2_steps(
            config, anchors_json_by_camera=resolve_anchors_json_paths(config)
        )

        def on_start(_i: int, _n: int, step: CommandStep) -> None:
            nonlocal current_step
            current_step = step.name
            if step.camera_id:
                cameras[step.camera_id] = describe_step(step.name)["message"]
            write_status(
                config.job_dir,
                running_status(
                    step.name,
                    phase=2,
                    cameras=dict(sorted(cameras.items())) if step.camera_id else {},
                ),
            )

        def on_optional_failure(step: CommandStep, _error: BaseException) -> None:
            with notes_lock:
                add_job_note(config.job_dir, overlay_skip_note(step))

        run_steps(
            steps,
            cwd=repo_root,
            log_path=log_path,
            on_start=on_start,
            parallel_cameras=config.parallel_cameras,
            on_optional_failure=on_optional_failure,
        )
        report_step = build_session_report_step(config)
        on_start(len(steps) + 1, len(steps) + 1, report_step)
        run_command_step(report_step, cwd=repo_root, log_path=log_path)

        current_step = "results zip"
        write_status(config.job_dir, running_status(current_step, phase=2))
        from portal import run_log
        from portal.refresh import write_marker

        run_log.write_run_record(config, "complete")
        atomic_write_text(config.job_dir / "README.md", build_results_readme(config))
        zip_path = bundle_result_zip(
            config.job_dir, config.session_id, config.session_output_dir
        )
        write_marker(config.job_dir)
        artifacts = [
            str(p)
            for p in (
                zip_path,
                config.job_dir / "job.log",
                config.job_dir / "submission_metadata.json",
                config.job_dir / "job_config.json",
                config.job_dir / "rapid_compression_summary.json",
            )
            if p.exists()
        ]
        write_status(
            config.job_dir,
            {
                "state": "complete",
                "message": "Processing complete.",
                "stage": "report",
                "current_step": None,
                "result_zip": str(zip_path),
                "artifacts": artifacts,
            },
        )
    except Exception as error:
        _handle_job_failure(config, current_step, error, phase=2, log_path=log_path)
        raise

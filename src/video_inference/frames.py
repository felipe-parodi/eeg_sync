"""Frame extraction and frame-index helpers for video inference."""

from __future__ import annotations

import csv
import json
import math
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

EXTRACTION_INFO_JSON = "extraction_info.json"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
_SHOWINFO_PTS = re.compile(r"Parsed_showinfo.*?pts_time:\s*([-0-9.eE+]+)")


@dataclass(frozen=True)
class AnalysisWindow:
    """Source-video time window ``[start_s, end_s]`` to extract."""

    name: str
    start_s: float
    end_s: float


@dataclass
class FrameExtractionResult:
    """Frame extraction stage result metadata."""

    video_path: Path
    frames_dir: Path
    frame_rate: float
    frame_paths: List[Path]
    command: List[str]
    executed: bool
    commands: List[List[str]] = field(default_factory=list)


def _parse_timecode(value: str) -> float:
    text = value.strip()
    if not text:
        raise ValueError("time value cannot be empty")
    parts = text.split(":")
    if len(parts) == 1:
        secs = float(parts[0])
    elif len(parts) == 2:
        secs = int(parts[0]) * 60 + float(parts[1])
    elif len(parts) == 3:
        secs = int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
    else:
        raise ValueError(f"Cannot parse time value: {value!r}")
    if not math.isfinite(secs) or secs < 0:
        raise ValueError(f"Time value must be finite and non-negative: {value!r}")
    return secs


def parse_analysis_windows(windows: str) -> List[AnalysisWindow]:
    """Parse a semicolon-delimited ``name,start,end;...`` CLI string."""
    parsed: List[AnalysisWindow] = []
    for entry in windows.split(";"):
        if not entry.strip():
            continue
        parts = [p.strip() for p in entry.split(",")]
        if len(parts) != 3 or not parts[0]:
            raise ValueError(
                f"Invalid analysis window: {entry!r}. Expected format: name,start,end"
            )
        start_s, end_s = _parse_timecode(parts[1]), _parse_timecode(parts[2])
        if end_s <= start_s:
            raise ValueError(f"Analysis window {parts[0]!r} end must be after start")
        parsed.append(AnalysisWindow(parts[0], start_s, end_s))
    return parsed


def _normalize_analysis_windows(
    analysis_windows: Sequence[AnalysisWindow] | str | None,
) -> List[AnalysisWindow]:
    if analysis_windows is None:
        return []
    wins = (
        parse_analysis_windows(analysis_windows)
        if isinstance(analysis_windows, str)
        else list(analysis_windows)
    )
    for w in wins:
        if (
            not (math.isfinite(w.start_s) and math.isfinite(w.end_s))
            or w.start_s < 0
            or w.end_s <= w.start_s
        ):
            raise ValueError(f"Invalid timestamps in analysis window {w.name!r}")
    wins.sort(key=lambda w: (w.start_s, w.end_s))
    for prev, curr in zip(wins, wins[1:]):
        if curr.start_s < prev.end_s - 1e-6:
            raise ValueError(
                f"Overlapping analysis windows {prev.name!r} and {curr.name!r}"
            )
    return wins


def _ffprobe_bin(ffmpeg_bin: str) -> str:
    p = Path(ffmpeg_bin)
    return (
        str(p.with_name("ffprobe" + p.name[6:]))
        if p.name.lower().startswith("ffmpeg")
        else "ffprobe"
    )


def _parse_rate(text: str) -> float:
    if "/" not in text:
        return float(text)
    num, den = text.split("/", 1)
    return float(num) / float(den) if float(den) else 0.0


def probe_source_frame_rate(source: Path, ffmpeg_bin: str = "ffmpeg") -> float:
    """Read a video's first video stream frame rate via ffprobe."""
    cmd = [
        _ffprobe_bin(ffmpeg_bin),
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=r_frame_rate,avg_frame_rate",
        "-of",
        "json",
        str(source),
    ]
    try:
        res = subprocess.run(cmd, check=True, capture_output=True, text=True)
    except FileNotFoundError as exc:
        raise RuntimeError(
            "ffprobe was not found next to ffmpeg. Install ffmpeg."
        ) from exc
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(
            f"Could not read the frame rate of {source}: {(exc.stderr or '').strip()}"
        ) from exc
    streams = json.loads(res.stdout or "{}").get("streams", [])
    if not streams:
        raise RuntimeError(f"No video stream found in {source}.")
    nom = _parse_rate(str(streams[0].get("r_frame_rate", "0/0")))
    avg = _parse_rate(str(streams[0].get("avg_frame_rate", "0/0")))
    rate = nom or avg
    if rate <= 0:
        raise RuntimeError(f"Could not read the frame rate of {source}.")
    if avg and abs(avg - nom) / rate > 0.01:
        print(
            f"[frames] warning: {source.name} has variable frame rate ({nom:.3f} vs {avg:.3f})."
        )
    return rate


def frame_step(source_fps: float, target_fps: float) -> int:
    """Keep every k-th source frame so achieved rate ``source_fps / k`` is near target."""
    if target_fps <= 0:
        raise ValueError("frame_rate must be > 0")
    return max(1, int(round(source_fps / target_fps)))


def _first_source_frame(start_s: float, source_fps: float) -> int:
    return int(math.ceil(start_s * source_fps - 1e-6))


def _select_filter(start_s: float, source_fps: float, step: int) -> str:
    return f"select=not(mod(n+{_first_source_frame(start_s, source_fps)}\\,{step})),showinfo"


def _segment_times(
    start_s: float, count: int, source_fps: float, step: int, stderr: str | None
) -> List[float]:
    reported = [float(m) for m in _SHOWINFO_PTS.findall(stderr or "")]
    if len(reported) == count:
        return [start_s + t for t in reported]
    first = _first_source_frame(start_s, source_fps)
    first_kept = first + ((-first) % step)
    return [
        round(((first_kept + i * step) / source_fps) * source_fps) / source_fps
        for i in range(count)
    ]


def _write_extraction_info(
    dst: Path, source_fps: float, step: int, target_fps: float
) -> float:
    achieved = source_fps / step
    info = {
        "source_fps": source_fps,
        "frame_step": step,
        "requested_frame_rate": target_fps,
        "achieved_frame_rate": achieved,
        "note": "Every k-th source frame from video start; frame_index.csv holds true source times.",
    }
    (dst / EXTRACTION_INFO_JSON).write_text(
        json.dumps(info, indent=2), encoding="utf-8"
    )
    return achieved


def read_achieved_frame_rate(frames_dir: Path, default: float) -> float:
    """Return the achieved extraction rate recorded next to extracted frames."""
    path = Path(frames_dir) / EXTRACTION_INFO_JSON
    return (
        float(json.loads(path.read_text(encoding="utf-8"))["achieved_frame_rate"])
        if path.exists()
        else default
    )


def iter_image_paths(
    image_folder: Path, max_images: Optional[int] = None
) -> List[Path]:
    """Return sorted image files in ``image_folder`` (optionally capped)."""
    paths = sorted(
        p
        for p in Path(image_folder).iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    return paths[:max_images] if max_images is not None else paths


def read_frame_index(frames_dir: Path, *, required: bool = False) -> Dict[int, float]:
    """Read ``{frame_idx: timestamp_s}`` from ``frames_dir / frame_index.csv``."""
    idx_path = Path(frames_dir) / "frame_index.csv"
    if not idx_path.exists():
        if required:
            raise ValueError(f"Missing required frame index file: {idx_path}.")
        return {}
    with idx_path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or not {"frame_idx", "timestamp_s"}.issubset(
            reader.fieldnames
        ):
            raise ValueError(
                f"Invalid frame index {idx_path}: expected frame_idx and timestamp_s columns."
            )
        out: Dict[int, float] = {}
        for row in reader:
            try:
                fidx, ts = int(float(row["frame_idx"])), float(row["timestamp_s"])
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Frame index {idx_path} contains non-numeric values."
                ) from exc
            if not math.isfinite(ts):
                raise ValueError(
                    f"Frame index {idx_path} contains non-finite timestamps."
                )
            out[fidx] = ts
    return out


def read_frame_image_map(frames_dir: Path) -> Dict[int, Path]:
    """Read ``{frame_idx: image_path}`` from ``frames_dir / frame_index.csv``."""
    d = Path(frames_dir)
    with (d / "frame_index.csv").open(encoding="utf-8", newline="") as handle:
        return {
            int(r["frame_idx"]): d / r["image_name"] for r in csv.DictReader(handle)
        }


def _clear_existing_extracted_frames(frames_dir: Path) -> None:
    for path in iter_image_paths(frames_dir):
        path.unlink()
    idx_path = frames_dir / "frame_index.csv"
    if idx_path.exists():
        idx_path.unlink()


def _build_extract_command(
    src: Path,
    pattern: Path,
    win: AnalysisWindow | None,
    source_fps: float,
    step: int,
    start_num: int,
    ffmpeg_bin: str,
    overwrite: bool,
) -> List[str]:
    cmd = [
        ffmpeg_bin,
        "-hide_banner",
        "-nostats",
        "-loglevel",
        "info",
        "-y" if overwrite else "-n",
    ]
    if win is not None:
        cmd.extend(
            ["-ss", f"{win.start_s:.6f}", "-t", f"{win.end_s - win.start_s:.6f}"]
        )
    cmd.extend(
        [
            "-i",
            str(src),
            "-vf",
            _select_filter(win.start_s if win else 0.0, source_fps, step),
            "-fps_mode",
            "passthrough",
        ]
    )
    if win is not None:
        cmd.extend(["-start_number", str(start_num)])
    return cmd + ["-q:v", "2", str(pattern)]


def _run_ffmpeg(cmd: List[str], src: Path, ffmpeg_bin: str, ctx: str) -> str | None:
    try:
        return getattr(
            subprocess.run(cmd, check=True, capture_output=True, text=True),
            "stderr",
            None,
        )
    except FileNotFoundError as exc:
        raise RuntimeError(
            f"'{ffmpeg_bin}' not found. Install ffmpeg or set --ffmpeg-bin."
        ) from exc
    except subprocess.CalledProcessError as exc:
        err = ((exc.stderr or "").strip() or "ffmpeg did not report stderr")[-2000:]
        raise RuntimeError(
            f"ffmpeg frame extraction failed for {src} ({ctx}): {err}"
        ) from exc


def extract_frames_ffmpeg(
    video_path: Path | str,
    frames_dir: Path | str,
    frame_rate: float = 15.0,
    ffmpeg_bin: str = "ffmpeg",
    overwrite: bool = True,
    dry_run: bool = False,
    analysis_windows: Sequence[AnalysisWindow] | str | None = None,
) -> FrameExtractionResult:
    """Extract evenly spaced frames (full video or analysis windows) via ffmpeg."""
    src, dst = Path(video_path), Path(frames_dir)
    dst.mkdir(parents=True, exist_ok=True)
    if not src.exists():
        raise FileNotFoundError(f"Video not found: {src}")

    windows = _normalize_analysis_windows(analysis_windows)
    segmented = bool(windows)
    targets: List[AnalysisWindow | None] = list(windows) if segmented else [None]
    if overwrite and not dry_run:
        _clear_existing_extracted_frames(dst)

    source_fps = probe_source_frame_rate(src, ffmpeg_bin)
    step = frame_step(source_fps, frame_rate)
    achieved = source_fps / step
    pattern = dst / "frame_%06d.jpg"

    commands, counts, stderrs = [], [], []
    next_start = 1
    for win in targets:
        cmd = _build_extract_command(
            src, pattern, win, source_fps, step, next_start, ffmpeg_bin, overwrite
        )
        commands.append(cmd)
        if dry_run:
            continue
        before = set(iter_image_paths(dst))
        stderrs.append(
            _run_ffmpeg(
                cmd, src, ffmpeg_bin, f"window {win.name}" if win else "full video"
            )
        )
        new_count = len(set(iter_image_paths(dst)) - before)
        counts.append(new_count)
        next_start += new_count

    if dry_run:
        return FrameExtractionResult(
            src, dst, achieved, [], commands[0] if commands else [], False, commands
        )

    frame_paths = iter_image_paths(dst)
    rows: List[dict[str, str]] = []
    offset = 0
    for win, cnt, stderr in zip(targets, counts, stderrs):
        seg_paths = frame_paths[offset : offset + cnt]
        for path, ts in zip(
            seg_paths,
            _segment_times(
                win.start_s if win else 0.0, len(seg_paths), source_fps, step, stderr
            ),
        ):
            row = {
                "frame_idx": str(len(rows)),
                "timestamp_s": f"{ts:.6f}",
                "image_name": path.name,
            }
            if win is not None:
                row.update(
                    {
                        "window_name": win.name,
                        "window_start_s": f"{win.start_s:.6f}",
                        "window_end_s": f"{win.end_s:.6f}",
                    }
                )
            rows.append(row)
        offset += cnt
    if len(rows) != len(frame_paths):
        raise RuntimeError(
            f"Inconsistent frame index ({len(rows)} rows for {len(frame_paths)} files)."
        )

    cols = ["frame_idx", "timestamp_s", "image_name"] + (
        ["window_name", "window_start_s", "window_end_s"] if segmented else []
    )
    with (dst / "frame_index.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=cols)
        writer.writeheader()
        writer.writerows(rows)
    _write_extraction_info(dst, source_fps, step, frame_rate)
    return FrameExtractionResult(
        src, dst, achieved, frame_paths, commands[0] if commands else [], True, commands
    )

"""Video compression helpers and rapid batch compression CLI."""

from __future__ import annotations

import argparse
import json
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional

from video_inference.paths import COMPRESSED_DIR

VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}


@dataclass
class CompressionResult:
    """Compression stage result metadata."""

    input_path: Path
    output_path: Path
    command: List[str]
    executed: bool


@dataclass
class RapidCompressionConfig:
    """Configuration for rapid batch compression runs."""

    videos: List[str]
    input_dir: Optional[str]
    output_dir: str
    suffix: str = "_rapid"
    target_fps: float = 10.0
    max_width: int = 960
    crf: int = 30
    preset: str = "veryfast"
    ffmpeg_bin: str = "ffmpeg"
    overwrite: bool = True
    dry_run: bool = False


def compress_video(
    input_path: Path | str,
    output_path: Path | str,
    target_fps: float = 15.0,
    max_width: int = 1280,
    crf: int = 23,
    preset: str = "medium",
    ffmpeg_bin: str = "ffmpeg",
    overwrite: bool = True,
    dry_run: bool = False,
) -> CompressionResult:
    """Compress a video to browser-compatible H.264 (yuv420p) with capped width."""
    src, dst = Path(input_path), Path(output_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not src.exists():
        raise FileNotFoundError(f"Input video not found: {src}")
    cmd = [
        ffmpeg_bin,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y" if overwrite else "-n",
        "-i",
        str(src),
        "-vf",
        f"scale='min({max_width},iw)':-2",
        "-r",
        str(target_fps),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-preset",
        preset,
        "-crf",
        str(crf),
        "-an",
        str(dst),
    ]
    if dry_run or (not overwrite and dst.exists()):
        return CompressionResult(src, dst, cmd, executed=False)
    print(
        f"Compressing {src.name} ({src.stat().st_size / 1048576:.0f} MB) -> {dst.name} ..."
    )
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True)
    except FileNotFoundError as exc:
        raise RuntimeError(
            f"'{ffmpeg_bin}' not found. Install ffmpeg or set --ffmpeg-bin."
        ) from exc
    except subprocess.CalledProcessError as exc:
        detail = (exc.stderr or "").strip()
        raise RuntimeError(
            f"ffmpeg compression failed for {src}" + (f": {detail}" if detail else "")
        ) from exc
    print(f"Done. Wrote {dst} ({dst.stat().st_size / 1048576:.1f} MB).")
    return CompressionResult(src, dst, cmd, executed=True)


def discover_videos(videos: List[str], input_dir: Optional[str]) -> List[Path]:
    """Resolve, deduplicate, and validate input video paths."""
    found = [Path(p) for p in videos]
    if input_dir:
        d = Path(input_dir)
        if not d.exists():
            raise FileNotFoundError(f"Input directory not found: {d}")
        found.extend(
            sorted(
                p
                for p in d.iterdir()
                if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
            )
        )
    unique, seen = [], set()
    for p in found:
        key = str(p.resolve())
        if key not in seen:
            seen.add(key)
            unique.append(p)
    if not unique:
        raise ValueError("No input videos found. Provide --video and/or --input-dir.")
    for p in unique:
        if not p.exists():
            raise FileNotFoundError(f"Input video not found: {p}")
        if p.suffix.lower() not in VIDEO_EXTENSIONS:
            raise ValueError(
                f"Unsupported video extension for {p}. Supported: {sorted(VIDEO_EXTENSIONS)}"
            )
    return unique


def run_rapid_compression(
    config: RapidCompressionConfig,
    compress_fn: Callable[..., CompressionResult] = compress_video,
) -> Dict[str, object]:
    """Compress videos using rapid defaults and write ``rapid_compression_summary.json``."""
    inputs = discover_videos(config.videos, config.input_dir)
    out_dir = Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    counts: Dict[str, int] = {}
    for p in inputs:
        counts[p.stem] = counts.get(p.stem, 0) + 1
    results = []
    for vid in inputs:
        tag = f"_{vid.suffix.lstrip('.').lower()}" if counts[vid.stem] > 1 else ""
        results.append(
            compress_fn(
                input_path=vid,
                output_path=out_dir / f"{vid.stem}{tag}{config.suffix}.mp4",
                target_fps=config.target_fps,
                max_width=config.max_width,
                crf=config.crf,
                preset=config.preset,
                ffmpeg_bin=config.ffmpeg_bin,
                overwrite=config.overwrite,
                dry_run=config.dry_run,
            )
        )
    summary: Dict[str, object] = {
        "config": asdict(config),
        "count": len(results),
        "outputs": [
            {
                "input_path": str(r.input_path),
                "output_path": str(r.output_path),
                "executed": r.executed,
                "command": r.command,
            }
            for r in results
        ],
    }
    summary_path = out_dir / "rapid_compression_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    summary["summary_path"] = str(summary_path)
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="video-compress-rapid",
        description="Rapidly compress videos before inference.",
    )
    p.add_argument("--video", action="append", default=[])
    p.add_argument("--input-dir", default=None)
    p.add_argument("--output-dir", default=str(COMPRESSED_DIR))
    p.add_argument("--suffix", default="_rapid")
    p.add_argument("--target-fps", default=10.0, type=float)
    p.add_argument("--max-width", default=960, type=int)
    p.add_argument("--crf", default=30, type=int)
    p.add_argument("--preset", default="veryfast")
    p.add_argument("--ffmpeg-bin", default="ffmpeg")
    p.add_argument("--no-overwrite", action="store_true", default=False)
    p.add_argument("--dry-run", action="store_true", default=False)
    return p


def main() -> None:
    a = build_arg_parser().parse_args()
    run_rapid_compression(
        RapidCompressionConfig(
            videos=a.video,
            input_dir=a.input_dir,
            output_dir=a.output_dir,
            suffix=a.suffix,
            target_fps=a.target_fps,
            max_width=a.max_width,
            crf=a.crf,
            preset=a.preset,
            ffmpeg_bin=a.ffmpeg_bin,
            overwrite=not a.no_overwrite,
            dry_run=a.dry_run,
        )
    )


if __name__ == "__main__":
    main()

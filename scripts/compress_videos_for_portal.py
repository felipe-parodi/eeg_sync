"""Standalone stdlib-only video compressor for collaborator laptops before portal upload.

Needs Python 3.10+ and ``ffmpeg`` on PATH (or ``ffmpeg.exe`` next to this script).
Outputs go to ``portal_compressed/`` along with ``compression_summary.json``.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

VIDEO_EXTENSIONS = {".avi", ".m4v", ".mkv", ".mov", ".mp4"}
ENCODER_PRESETS = {
    "auto": ("h264_nvenc", "h264_qsv", "h264_amf", "libx264"),
    "nvenc": ("h264_nvenc",),
    "qsv": ("h264_qsv",),
    "amf": ("h264_amf",),
    "cpu": ("libx264",),
}


@dataclass
class CompressionSettings:
    """Settings for portal-compatible video compression."""

    target_fps: float = 10.0
    max_width: int = 854
    quality: int = 34
    cpu_preset: str = "ultrafast"
    ffmpeg_bin: str = "ffmpeg"
    overwrite: bool = True
    target_mb: float = 50.0


def resolve_ffmpeg(script_dir: Path, requested_bin: str) -> str:
    """Resolve ``ffmpeg`` from an explicit path, next to this script, or PATH."""
    if Path(requested_bin).exists():
        return str(Path(requested_bin))
    local = script_dir / ("ffmpeg.exe" if requested_bin == "ffmpeg" else requested_bin)
    if local.exists():
        return str(local)
    return shutil.which(requested_bin) or requested_bin


def discover_videos(
    videos: Sequence[Path | str],
    input_dir: Path | str | None,
    recursive: bool = False,
) -> list[Path]:
    """Find unique input videos from explicit files and/or a folder."""
    discovered = [Path(p) for p in videos if str(p)]
    if input_dir:
        folder = Path(input_dir)
        if not folder.exists():
            raise FileNotFoundError(f"Input folder not found: {folder}")
        it = folder.rglob("*") if recursive else folder.iterdir()
        discovered.extend(
            sorted(
                p for p in it if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
            )
        )
    unique: list[Path] = []
    seen: set[str] = set()
    for path in discovered:
        if not path.exists():
            raise FileNotFoundError(f"Input video not found: {path}")
        if path.suffix.lower() not in VIDEO_EXTENSIONS:
            raise ValueError(
                f"Unsupported video extension for {path.name}. Supported: {sorted(VIDEO_EXTENSIONS)}"
            )
        key = str(path.resolve())
        if key not in seen:
            seen.add(key)
            unique.append(path)
    if not unique:
        raise ValueError("No videos found. Use --video or --input-dir.")
    return unique


def output_path_for(input_path: Path, output_dir: Path, suffix: str) -> Path:
    """Return the compressed output path for one input video."""
    return output_dir / f"{input_path.stem}{suffix}.mp4"


def validate_unique_output_paths(
    input_paths: Sequence[Path], output_paths: Sequence[Path]
) -> None:
    """Reject compression plans where two inputs map to the same output file."""
    seen: dict[Path, Path] = {}
    for inp, out in zip(input_paths, output_paths):
        key = out.resolve()
        if key in seen:
            raise ValueError(
                f"Multiple inputs would write the same compressed output: {seen[key]} and {inp} -> {out}"
            )
        seen[key] = inp


def build_ffmpeg_command(
    input_path: Path, output_path: Path, settings: CompressionSettings, encoder: str
) -> list[str]:
    """Build an ffmpeg H.264 compression command (no audio, browser-safe yuv420p)."""
    q = str(settings.quality)
    enc_flags = {
        "libx264": ["-preset", settings.cpu_preset, "-crf", q],
        "h264_nvenc": ["-preset", "p1", "-cq", q, "-b:v", "0"],
        "h264_qsv": ["-global_quality", q],
        "h264_amf": ["-quality", "speed", "-qp_i", q, "-qp_p", q],
    }
    vf = f"fps={settings.target_fps},scale='min({settings.max_width},iw)':-2"
    cmd = [
        settings.ffmpeg_bin,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y" if settings.overwrite else "-n",
    ]
    if encoder != "libx264":
        cmd.extend(["-hwaccel", "auto"])
    cmd.extend(["-i", str(input_path), "-vf", vf, "-c:v", encoder])
    cmd.extend(enc_flags.get(encoder, ["-crf", q]))
    cmd.extend(
        ["-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an", str(output_path)]
    )
    return cmd


def _size_mb(path: Path) -> float:
    return path.stat().st_size / (1024 * 1024)


def compress_one_video(
    input_path: Path,
    output_path: Path,
    settings: CompressionSettings,
    encoders: Sequence[str],
    dry_run: bool = False,
) -> dict[str, Any]:
    """Compress one video, protecting existing files when ``overwrite=False``."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not settings.overwrite and output_path.exists():
        print(
            f"Skipping {input_path.name}: {output_path.name} already exists (--no-overwrite)."
        )
        return {
            "input_path": str(input_path),
            "output_path": str(output_path),
            "encoder": None,
            "executed": False,
            "skipped": True,
            "command": [],
        }

    errors: list[str] = []
    for encoder in encoders:
        cmd = build_ffmpeg_command(input_path, output_path, settings, encoder)
        print(f"Compressing {input_path.name} with {encoder}...")
        if dry_run:
            return {
                "input_path": str(input_path),
                "output_path": str(output_path),
                "encoder": encoder,
                "executed": False,
                "command": cmd,
            }
        try:
            subprocess.run(cmd, check=True, capture_output=True, text=True)
        except FileNotFoundError as error:
            raise RuntimeError(
                f"ffmpeg ('{settings.ffmpeg_bin}') was not found. "
                "Install ffmpeg and add it to PATH, or place ffmpeg.exe next to this script."
            ) from error
        except subprocess.CalledProcessError as error:
            errors.append(f"{encoder}: {(error.stderr or 'no stderr').strip()}")
            if output_path.exists():
                output_path.unlink(missing_ok=True)
            continue

        in_mb, out_mb = _size_mb(input_path), _size_mb(output_path)
        warning = (
            f"Output is {out_mb:.1f} MB, above the {settings.target_mb:.1f} MB target."
            if out_mb > settings.target_mb
            else None
        )
        print(f"  Done: {out_mb:.1f} MB from {in_mb:.1f} MB")
        if warning:
            print(f"  Warning: {warning}")
        return {
            "input_path": str(input_path),
            "output_path": str(output_path),
            "encoder": encoder,
            "input_size_mb": in_mb,
            "output_size_mb": out_mb,
            "warning": warning,
            "executed": True,
            "command": cmd,
        }
    raise RuntimeError(
        f"All encoder attempts failed for {input_path}: {' | '.join(errors)}"
    )


def run_compression(args: argparse.Namespace) -> dict[str, Any]:
    """Run compression from parsed CLI arguments."""
    ffmpeg_bin = resolve_ffmpeg(Path(__file__).resolve().parent, args.ffmpeg_bin)
    settings = CompressionSettings(
        target_fps=args.target_fps,
        max_width=args.max_width,
        quality=args.quality,
        cpu_preset=args.cpu_preset,
        ffmpeg_bin=ffmpeg_bin,
        overwrite=not args.no_overwrite,
        target_mb=args.target_mb,
    )
    inputs = discover_videos(args.video, args.input_dir, args.recursive)
    out_dir = Path(args.output_dir)
    out_paths = [output_path_for(p, out_dir, args.suffix) for p in inputs]
    validate_unique_output_paths(inputs, out_paths)
    encoders = ENCODER_PRESETS[args.encoder]
    results = [
        compress_one_video(inp, out, settings, encoders, dry_run=args.dry_run)
        for inp, out in zip(inputs, out_paths)
    ]
    summary = {
        "settings": asdict(settings),
        "encoder_mode": args.encoder,
        "count": len(results),
        "outputs": results,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "compression_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Summary written to: {summary_path}")
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the command-line parser."""
    p = argparse.ArgumentParser(
        description="Compress videos for upload to the Video Processing Portal."
    )
    p.add_argument("--video", action="append", default=[], help="Video file path.")
    p.add_argument("--input-dir", default=None, help="Folder of videos.")
    p.add_argument(
        "--recursive", action="store_true", help="Search input folder recursively."
    )
    p.add_argument("--output-dir", default="portal_compressed", help="Output folder.")
    p.add_argument("--suffix", default="_portal", help="Output filename suffix.")
    p.add_argument("--target-fps", default=10.0, type=float)
    p.add_argument("--max-width", default=854, type=int)
    p.add_argument("--quality", default=34, type=int)
    p.add_argument("--cpu-preset", default="ultrafast")
    p.add_argument("--target-mb", default=50.0, type=float)
    p.add_argument("--encoder", choices=sorted(ENCODER_PRESETS), default="auto")
    p.add_argument("--ffmpeg-bin", default="ffmpeg")
    p.add_argument("--no-overwrite", action="store_true", default=False)
    p.add_argument("--dry-run", action="store_true", default=False)
    return p


def main() -> None:
    """CLI entry point."""
    try:
        run_compression(build_arg_parser().parse_args())
    except Exception as error:
        print(f"ERROR: {error}")
        raise SystemExit(1) from error


if __name__ == "__main__":
    main()

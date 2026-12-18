"""Pre-flight environment checks for the pose-training pipeline."""

from __future__ import annotations

import argparse
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

from video_inference.paths import MODELS_DIR, REPO_ROOT

from .coco import validate_flip_idx

DEFAULT_VIDEO_DIR = REPO_ROOT / "compressed_video"
DEFAULT_STUDENT_WEIGHTS = MODELS_DIR / "yolo11l-pose.pt"


@dataclass
class CheckResult:
    """Outcome of one pre-flight check."""

    name: str
    ok: bool
    detail: str


@dataclass
class PreflightReport:
    """Collected pre-flight results."""

    checks: List[CheckResult] = field(default_factory=list)

    @property
    def ready(self) -> bool:
        return all(c.ok for c in self.checks)

    def add(self, name: str, ok: bool, detail: str) -> None:
        self.checks.append(CheckResult(name=name, ok=ok, detail=detail))


def _check_cuda(report: PreflightReport) -> None:
    try:
        import torch
    except ImportError as err:
        report.add("torch", False, f"torch not importable: {err}")
        return
    if not torch.cuda.is_available():
        report.add("cuda", False, f"torch {torch.__version__} has no CUDA.")
        return
    gpus = [
        f"{torch.cuda.get_device_name(i)} ({torch.cuda.get_device_properties(i).total_memory / 1e9:.0f} GB)"
        for i in range(torch.cuda.device_count())
    ]
    report.add("cuda", True, f"torch {torch.__version__}; GPUs: {', '.join(gpus)}")


def _check_binary(report: PreflightReport, name: str) -> None:
    path = shutil.which(name)
    if path is None:
        report.add(name, False, f"{name} not found on PATH")
        return
    try:
        proc = subprocess.run(
            [name, "-version"], capture_output=True, text=True, timeout=15
        )
    except (subprocess.SubprocessError, OSError) as err:
        report.add(name, False, f"{name} failed to run: {err}")
        return
    if proc.returncode != 0:
        report.add(name, False, f"{name} exited with code {proc.returncode}")
        return
    report.add(name, True, proc.stdout.splitlines()[0] if proc.stdout else path)


def run_preflight(video_dir: Path, student_weights: Path) -> PreflightReport:
    """Run every pre-flight check and return the collected report."""
    r = PreflightReport()
    _check_cuda(r)
    for b in ("ffmpeg", "ffprobe"):
        _check_binary(r, b)
    if student_weights.exists():
        mb = student_weights.stat().st_size / 1e6
        r.add("student_weights", True, f"{student_weights.name} ({mb:.0f} MB)")
    else:
        r.add("student_weights", False, f"{student_weights} not found")
    r.add("teacher_weights", True, "yolo11x-pose.pt downloads on first use")
    clips = sorted(video_dir.glob("*.mp4")) if video_dir.exists() else []
    msg = (
        f"{len(clips)} mp4 clip(s) in {video_dir.name}"
        if video_dir.exists()
        else f"{video_dir} not found"
    )
    r.add("videos", bool(clips), msg)
    try:
        validate_flip_idx()
        r.add("flip_idx", True, "COCO-17 flip index is a valid involution")
    except ValueError as err:
        r.add("flip_idx", False, str(err))
    return r


def format_report(report: PreflightReport) -> str:
    """Render a report as a human-readable multi-line string."""
    lines = [
        f"  [{'OK ' if c.ok else 'XX '}] {c.name}: {c.detail}" for c in report.checks
    ]
    verdict = "READY" if report.ready else "NOT READY (fix the XX lines above)"
    return "\n".join(lines + [f"\nPre-flight: {verdict}"])


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Pose-training environment pre-flight.")
    p.add_argument("--video-dir", default=str(DEFAULT_VIDEO_DIR), type=str)
    p.add_argument("--student-weights", default=str(DEFAULT_STUDENT_WEIGHTS), type=str)
    return p


def main() -> None:
    a = build_arg_parser().parse_args()
    rep = run_preflight(Path(a.video_dir), Path(a.student_weights))
    print(format_report(rep))
    raise SystemExit(0 if rep.ready else 1)


if __name__ == "__main__":
    main()

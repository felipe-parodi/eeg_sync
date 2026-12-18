"""End-to-end smoke tests that run the real inference pipeline.

Enable with ``RUN_SMOKE_TESTS=1`` (optionally ``SMOKE_VIDEO_PATH``).
Default ``pytest`` runs skip this entire module.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from tests.factories import make_job_config

ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_SAMPLE_VIDEO = ROOT_DIR / "data" / "compressed" / "P001c_Short_Full_rapid.mp4"
SMOKE_TIMEOUT_S = 600

pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_SMOKE_TESTS") != "1",
    reason="Smoke tests are slow and need real deps. Set RUN_SMOKE_TESTS=1 to enable.",
)


def _require_deps() -> Path:
    video = Path(os.environ.get("SMOKE_VIDEO_PATH") or DEFAULT_SAMPLE_VIDEO)
    if not video.exists():
        pytest.skip(f"Compressed sample video not found at {video}.")
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg is not on PATH; required for frame extraction.")
    try:
        import ultralytics  # noqa: F401
    except ImportError:
        pytest.skip("ultralytics is not installed.")
    return video


def test_video_infer_cli_runs_end_to_end_on_compressed_video(tmp_path: Path) -> None:
    video = _require_deps()
    output_dir = tmp_path / "output"
    cmd = [
        sys.executable,
        "-m",
        "video_inference.pipeline",
        "run",
        "--video-a",
        str(video),
        "--inference-backend",
        "ultralytics",
        "--ultralytics-model-path",
        "yolo11m-pose.pt",
        "--tracker-backend",
        "offline",
        "--max-persons",
        "2",
        "--frame-rate",
        "1.0",
        "--analysis-windows-camera-a",
        "smoke,0:00,0:02",
        "--device",
        "auto",
        "--skip-compress",
        "--output-dir",
        str(output_dir),
        "--session-id",
        "smoke",
    ]
    result = subprocess.run(
        cmd, capture_output=True, text=True, timeout=SMOKE_TIMEOUT_S
    )
    assert result.returncode == 0, f"{result.stdout}\n{result.stderr}"
    cam = output_dir / "smoke" / "camera_a"
    for rel in (
        "tracks_2d.csv",
        "pose_3d.csv",
        "manifest.json",
        "intermediate/detections.npz",
    ):
        assert (cam / rel).exists(), rel


def test_run_portal_job_end_to_end_on_compressed_video(tmp_path: Path) -> None:
    video = _require_deps()
    from portal.jobs import (
        SessionBlock,
        read_status,
        resume_portal_job_phase2,
        run_portal_job,
        write_status,
    )

    staged = tmp_path / "upload" / "camera_a.mp4"
    staged.parent.mkdir(parents=True)
    shutil.copy2(video, staged)
    blocks = [SessionBlock(name="smoke", start_s=0.0, end_s=8.0, color="gray")]
    config = make_job_config(
        tmp_path,
        job_id="smoke_job",
        session_id="smoke",
        two_cameras=False,
        video_a=staged,
        blocks=blocks,
        blocks_by_camera={"camera_a": blocks},
        include_gaze=False,
        frame_rate=2.0,
        max_persons=2,
        device="auto",
    )
    config.job_dir.mkdir(parents=True, exist_ok=True)
    config.output_root.mkdir(parents=True, exist_ok=True)
    write_status(config.job_dir, {"state": "queued", "message": "smoke test"})

    run_portal_job(config, ROOT_DIR)
    assert read_status(config.job_dir)["state"] == "awaiting_annotation"
    cam = config.output_root / "smoke" / "camera_a"
    for name in ("tracks_2d.csv", "pose_3d.csv", "manifest.json"):
        assert (cam / name).exists()

    manifest = json.loads(
        (config.job_dir / "anchors" / "camera_a" / "manifest.json").read_text(
            encoding="utf-8"
        )
    )
    assert manifest
    anchors = [
        {
            "frame_idx": int(e["frame_idx"]),
            "parent_track_id": int(e["tracks"][0]["track_id"]),
            "child_track_id": int(e["tracks"][1]["track_id"]),
        }
        for e in manifest
        if len(e.get("tracks", [])) >= 2
    ]
    if not anchors:
        pytest.skip("Sample video produced no anchors with >=2 tracks.")
    (config.job_dir / "anchors" / "camera_a" / "anchors.json").write_text(
        json.dumps(anchors), encoding="utf-8"
    )

    resume_portal_job_phase2(config, ROOT_DIR)
    final_status = read_status(config.job_dir)
    assert final_status["state"] == "complete", final_status
    for name in (
        "tracks_2d_filtered.csv",
        "tracks_2d_smooth.csv",
        "pose_metrics_summary.json",
        "overlay_smoke.mp4",
    ):
        assert (cam / name).exists() and (cam / name).stat().st_size > 0
    with zipfile.ZipFile(final_status["result_zip"]) as archive:
        assert "smoke/README.md" in archive.namelist()

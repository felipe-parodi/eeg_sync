"""Pure-CPU tests for Exp K PR D: portal persistent worker, 2-slot GPU lease pool,
batched libx264 veryfast overlays, provenance/refresh fixes, and storage compression.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import pytest

from gaze_analysis.config import SessionBlock as GazeSessionBlock
from portal import app as portal_app
from portal import jobs as portal_jobs
from portal import phase2_worker, refresh, run_log
from video_analysis import pose_metrics, session_report, visualize_pose_tracks
from video_inference import frames as frames_mod
from video_inference.visibility import VISIBILITY_VERSION

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_two_person_pose_df(
    n_frames: int = 120,
    fps: float = 5.0,
    *,
    with_visibility: bool = False,
) -> pd.DataFrame:
    rng = np.random.default_rng(123)
    walk_p = np.cumsum(rng.normal(0.0, 2.5, n_frames))
    walk_c = np.cumsum(rng.normal(0.0, 2.5, n_frames))
    rows: list[dict[str, Any]] = []
    for fidx in range(n_frames):
        ts = round(fidx / fps, 6)
        for tid, label, bx, walk, sho_y, hip_y in (
            (0, "parent", 220.0, walk_p[fidx], 120.0, 200.0),
            (1, "child", 460.0, walk_c[fidx], 160.0, 220.0),
        ):
            for k in range(17):
                if k in (5, 6):
                    ky = sho_y
                elif k in (11, 12):
                    ky = hip_y
                else:
                    ky = sho_y + 8.0 * k
                row: dict[str, Any] = {
                    "frame_idx": fidx,
                    "timestamp_s": ts,
                    "track_id": tid,
                    "track_label": label,
                    "keypoint_name": f"kp_{k:03d}",
                    "x_m": float(bx + walk + (k - 8) * 2.0),
                    "y_m": float(ky),
                    "z_m": 0.0,
                    "keypoint_confidence": 0.9,
                }
                if with_visibility:
                    row["visibility_score"] = 0.85
                    row["vis_state"] = "visible"
                    row["raw_keypoint_confidence"] = 0.9
                rows.append(row)
    return pd.DataFrame(rows)


def _make_two_person_tracks_df(n_frames: int = 120, fps: float = 5.0) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for fidx in range(n_frames):
        ts = round(fidx / fps, 6)
        rows.append(
            {
                "frame_idx": fidx,
                "timestamp_s": ts,
                "track_id": 0,
                "track_label": "parent",
                "bbox_x1": 150.0,
                "bbox_y1": 80.0,
                "bbox_x2": 290.0,
                "bbox_y2": 360.0,
                "track_confidence": 0.95,
            }
        )
        rows.append(
            {
                "frame_idx": fidx,
                "timestamp_s": ts,
                "track_id": 1,
                "track_label": "child",
                "bbox_x1": 400.0,
                "bbox_y1": 120.0,
                "bbox_x2": 520.0,
                "bbox_y2": 340.0,
                "track_confidence": 0.92,
            }
        )
    return pd.DataFrame(rows)


def _make_job_config(
    tmp_path: Path,
    *,
    two_cameras: bool = True,
    with_cache: bool = True,
) -> portal_jobs.PortalJobConfig:
    job_dir = tmp_path / "jobs" / "20261219_120000_S1_abc"
    out_root = tmp_path / "output"
    job_dir.mkdir(parents=True, exist_ok=True)
    out_root.mkdir(parents=True, exist_ok=True)
    vid_a = tmp_path / "a.mp4"
    vid_a.write_bytes(b"a")
    vid_b: Path | None = None
    if two_cameras:
        vid_b = tmp_path / "b.mp4"
        vid_b.write_bytes(b"b")
    blocks = [
        portal_jobs.SessionBlock("grocery", 0.0, 90.0, "green"),
        portal_jobs.SessionBlock("storybook", 100.0, 120.0, "blue"),
    ]
    cfg = portal_jobs.PortalJobConfig(
        job_id="20261219_120000_S1_abc",
        session_id="S1",
        video_a=vid_a,
        video_b=vid_b,
        job_dir=job_dir,
        output_root=out_root,
        session_config_path=job_dir / "session_config.json",
        blocks=blocks,
        blocks_by_camera=(
            {"camera_a": blocks, "camera_b": blocks}
            if two_cameras
            else {"camera_a": blocks}
        ),
        include_gaze=False,
    )
    if with_cache:
        for cam in portal_jobs.active_camera_ids(cfg):
            det = cfg.session_output_dir / cam / portal_jobs.DETECTION_CACHE_RELPATH
            det.parent.mkdir(parents=True, exist_ok=True)
            det.write_bytes(b"npz")
    return cfg


# ---------------------------------------------------------------------------
# 1. pose_metrics provenance, half-open block_frames, & deduplication
# ---------------------------------------------------------------------------


def test_pose_metrics_conditional_visibility_version_and_exact_block_frames() -> None:
    assert pose_metrics.METRICS_VERSION == "2026-12-19"

    blocks = [
        GazeSessionBlock("grocery", 0.0, 10.0, "green"),
        GazeSessionBlock("tiny", 0.0, 0.01, "gray"),
    ]
    df_raw = _make_two_person_pose_df(50, fps=5.0, with_visibility=False)
    res_raw = pose_metrics.compute_per_block_metrics(df_raw, blocks, frame_rate=5.0)
    by_block_raw = {s["block"]: s for s in res_raw["block_stats"]}
    assert by_block_raw["grocery"]["metrics_version"] == "2026-12-19"
    assert by_block_raw["grocery"]["visibility_version"] == "raw_confidence"
    # Half-open [0.0, 10.0) at 5 fps = exactly 50 frames (NOT 51).
    assert by_block_raw["grocery"]["block_frames"] == 50
    assert by_block_raw["grocery"]["coverage_both"] == pytest.approx(1.0)
    assert by_block_raw["tiny"]["block_frames"] == 1

    df_vis = _make_two_person_pose_df(50, fps=5.0, with_visibility=True)
    res_vis = pose_metrics.compute_per_block_metrics(df_vis, blocks, frame_rate=5.0)
    by_block_vis = {s["block"]: s for s in res_vis["block_stats"]}
    assert by_block_vis["grocery"]["visibility_version"] == VISIBILITY_VERSION


def test_pose_metrics_deduplicates_torso_centroid_and_keypoint_grids(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    df = _make_two_person_pose_df(200, fps=5.0, with_visibility=True)  # 40 s
    blocks = [
        GazeSessionBlock("grocery", 0.0, 20.0, "green"),
        GazeSessionBlock("storybook", 20.0, 40.0, "blue"),
    ]
    centroid_calls = 0
    grid_calls = 0
    orig_centroid = pose_metrics._torso_centroid
    orig_grids = pose_metrics._keypoint_grids

    def spy_centroid(*args: Any, **kwargs: Any) -> Any:
        nonlocal centroid_calls
        centroid_calls += 1
        return orig_centroid(*args, **kwargs)

    def spy_grids(*args: Any, **kwargs: Any) -> Any:
        nonlocal grid_calls
        grid_calls += 1
        return orig_grids(*args, **kwargs)

    monkeypatch.setattr(pose_metrics, "_torso_centroid", spy_centroid)
    monkeypatch.setattr(pose_metrics, "_keypoint_grids", spy_grids)

    res = pose_metrics.compute_per_block_metrics(df, blocks, frame_rate=5.0)
    # 2 blocks x 2 people = 4 torso centroid calls (was 12 before deduplication).
    assert centroid_calls == 4
    # 2 people pivoted ONCE across the whole session (not per-block + chance).
    assert grid_calls == 2
    assert len(res["block_stats"]) == 2
    for stats in res["block_stats"]:
        assert stats["proximity_median"] > 100.0
        assert stats["block_frames"] == 100


# ---------------------------------------------------------------------------
# 2. session_report duplicate-block guard & mixed-support chance pooling
# ---------------------------------------------------------------------------


def test_session_report_deduplicates_blocks_and_pools_mixed_chance_support(
    tmp_path: Path,
) -> None:
    session_dir = tmp_path / "S1"
    cam_dir = session_dir / "camera_a"
    cam_dir.mkdir(parents=True)

    # Legacy 4-block summary with a duplicated "grocery" block.
    pose_summary = [
        {
            "block": "grocery",
            "block_start_s": 0.0,
            "block_end_s": 100.0,
            "block_frames": 500,
            "frames_with_parent": 200,
            "frames_with_child": 200,
            "frames_with_both": 100,
            "coverage_both": 0.2,
            "proximity_mean": 150.0,
            "proximity_median": 150.0,
            "proximity_n_frames": 100,
        },
        {
            "block": "grocery",
            "block_start_s": 0.0,
            "block_end_s": 100.0,
            "block_frames": 500,
            "frames_with_parent": 480,
            "frames_with_child": 480,
            "frames_with_both": 450,
            "coverage_both": 0.9,
            "proximity_mean": 180.0,
            "proximity_median": 180.0,
            "proximity_n_frames": 450,
        },
        {
            "block": "storybook_part1",
            "block_start_s": 100.0,
            "block_end_s": 120.0,
            "block_frames": 100,
            "frames_with_parent": 100,
            "frames_with_child": 100,
            "frames_with_both": 100,
            "coverage_both": 1.0,
            "proximity_mean": 120.0,
            "proximity_median": 120.0,
            "proximity_n_frames": 100,
        },
        {
            "block": "storybook_part2",
            "block_start_s": 130.0,
            "block_end_s": 140.0,
            "block_frames": 50,
            "frames_with_parent": 50,
            "frames_with_child": 50,
            "frames_with_both": 50,
            "coverage_both": 1.0,
            "proximity_mean": 120.0,
            "proximity_median": 120.0,
            "proximity_n_frames": 50,
        },
    ]
    gaze_summary = [
        {
            "block": "grocery",
            "n_frames": 450,
            "mutual_gaze_pct": 20.0,
            "mutual_gaze_chance_pct": 5.0,
            "convergence_mean": 0.5,
            "convergence_chance": 0.1,
            "convergence_n_frames": 450,
        },
        {
            "block": "storybook_part1",
            "n_frames": 100,
            "mutual_gaze_pct": 40.0,
            "mutual_gaze_chance_pct": 10.0,
            "convergence_mean": 0.6,
            "convergence_chance": 0.2,
            "convergence_n_frames": 100,
        },
        {
            "block": "storybook_part2",
            "n_frames": 50,
            "mutual_gaze_pct": 10.0,
            "mutual_gaze_chance_pct": None,
            "convergence_mean": 0.3,
            "convergence_chance": None,
            "convergence_n_frames": 50,
        },
    ]
    (cam_dir / "pose_metrics_summary.json").write_text(
        json.dumps(pose_summary), encoding="utf-8"
    )
    (cam_dir / "gaze_metrics_summary.json").write_text(
        json.dumps(gaze_summary), encoding="utf-8"
    )

    rows_df = session_report.collect_session_rows(session_dir)
    # 4 rows deduped cleanly to 3 unique blocks; grocery keeps 450-frame entry.
    assert list(rows_df["block"]) == ["grocery", "storybook_part1", "storybook_part2"]
    grocery_row = rows_df.loc[rows_df["block"] == "grocery"].iloc[0]
    assert int(grocery_row["frames_with_both"]) == 450

    tasks_df = session_report.collect_task_rows(session_dir)
    sb = tasks_df.loc[tasks_df["task"] == "storybook"].iloc[0]
    # Observed pools all 150 frames: (100*40 + 50*10) / 150 = 30.0
    assert sb["gaze_mutual_gaze_pct"] == pytest.approx(30.0)
    # Chance pools strictly over the 100 valid chance frames (part1 only).
    assert sb["gaze_mutual_gaze_chance_pct"] == pytest.approx(10.0)
    assert int(sb["gaze_chance_n_frames"]) == 100
    assert sb["gaze_convergence_mean"] == pytest.approx(0.5)
    assert sb["gaze_convergence_chance"] == pytest.approx(0.2)
    assert int(sb["gaze_convergence_chance_n_frames"]) == 100


# ---------------------------------------------------------------------------
# 3. visualize_pose_tracks veryfast + memoryview + render_clips_batch & frames q:v 5
# ---------------------------------------------------------------------------


def test_video_frame_writer_uses_veryfast_crf26_and_memoryview(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured_cmd: list[str] = []
    written_types: list[type] = []
    written_bytes = 0

    class FakeStdin:
        def write(self, data: Any) -> int:
            nonlocal written_bytes
            written_types.append(type(data))
            written_bytes += len(data)
            return len(data)

        def close(self) -> None:
            pass

    class FakeProc:
        def __init__(self, cmd: list[str], **_kwargs: Any) -> None:
            captured_cmd.extend(cmd)
            self.stdin = FakeStdin()
            self.stderr = None
            self.returncode = 0

        def wait(self) -> int:
            return 0

    monkeypatch.setattr(visualize_pose_tracks.shutil, "which", lambda _n: "ffmpeg")
    monkeypatch.setattr(visualize_pose_tracks.subprocess, "Popen", FakeProc)

    writer = visualize_pose_tracks._VideoFrameWriter(
        tmp_path / "out.mp4", fps=5.0, width=64, height=48
    )
    frame = np.zeros((48, 64, 3), dtype=np.uint8)
    writer.write(frame)
    writer.close()

    assert captured_cmd[captured_cmd.index("-c:v") + 1] == "libx264"
    assert captured_cmd[captured_cmd.index("-preset") + 1] == "veryfast"
    assert captured_cmd[captured_cmd.index("-crf") + 1] == "26"
    assert written_types == [memoryview]
    assert written_bytes == 48 * 64 * 3


def test_render_clips_batch_loads_csv_once_and_isolates_failed_clips(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cam_dir = tmp_path / "camera_a"
    frames_dir = cam_dir / "frames"
    frames_dir.mkdir(parents=True)

    # Create 10 synthetic 64x48 JPEGs at 5 fps (0.0 .. 1.8 s).
    index_rows = []
    for fidx in range(10):
        img = np.full((48, 64, 3), 20 * fidx, dtype=np.uint8)
        name = f"frame_{fidx:06d}.jpg"
        cv2.imwrite(str(frames_dir / name), img)
        index_rows.append(
            {
                "frame_idx": fidx,
                "timestamp_s": round(fidx * 0.2, 6),
                "image_name": name,
            }
        )
    pd.DataFrame(index_rows).to_csv(frames_dir / "frame_index.csv", index=False)
    (frames_dir / "extraction_info.json").write_text(
        json.dumps({"achieved_frame_rate": 5.0}), encoding="utf-8"
    )
    _make_two_person_pose_df(10, fps=5.0, with_visibility=True).to_csv(
        cam_dir / "pose_3d_smooth.csv", index=False
    )
    _make_two_person_tracks_df(10, fps=5.0).to_csv(
        cam_dir / "tracks_2d_smooth.csv", index=False
    )

    # Stub _VideoFrameWriter so the test stays instant & ffmpeg-free.
    written_clips: dict[str, int] = {}

    class StubWriter:
        def __init__(self, output_path: Path, fps: float, width: int, height: int):
            self.output_path = Path(output_path)
            self.codec = "libx264"
            self.count = 0

        def write(self, image: np.ndarray) -> None:
            self.count += 1

        def close(self) -> None:
            self.output_path.write_bytes(b"mp4")
            written_clips[self.output_path.name] = self.count

    monkeypatch.setattr(visualize_pose_tracks, "_VideoFrameWriter", StubWriter)

    read_csv_calls: list[str] = []
    orig_read_csv = pd.read_csv

    def spy_read_csv(path: Any, *args: Any, **kwargs: Any) -> pd.DataFrame:
        read_csv_calls.append(Path(str(path)).name)
        return orig_read_csv(path, *args, **kwargs)

    monkeypatch.setattr(visualize_pose_tracks.pd, "read_csv", spy_read_csv)

    clips_json = tmp_path / "clips.json"
    summary_json = tmp_path / "summary.json"
    clips_json.write_text(
        json.dumps(
            {
                "clips": [
                    {
                        "name": "overlay video camera_a clip1",
                        "output_video": str(cam_dir / "clip1.mp4"),
                        "start_time": "0:00",
                        "end_time": "0:00.8",
                    },
                    {
                        "name": "overlay video camera_a clip2",
                        "output_video": str(cam_dir / "clip2.mp4"),
                        "start_time": "0:01.0",
                        "end_time": "0:01.8",
                    },
                    {
                        "name": "overlay video camera_a past_eof",
                        "output_video": str(cam_dir / "past_eof.mp4"),
                        "start_time": "10:00",
                        "end_time": "10:30",
                    },
                ]
            }
        ),
        encoding="utf-8",
    )

    visualize_pose_tracks.main(
        [
            "--camera-dir",
            str(cam_dir),
            "--clips-json",
            str(clips_json),
            "--summary-json",
            str(summary_json),
            "--pose-csv",
            "pose_3d_smooth.csv",
            "--tracks-csv",
            "tracks_2d_smooth.csv",
        ]
    )

    summary = json.loads(summary_json.read_text(encoding="utf-8"))
    assert summary["rendered_clips"] == 2
    assert len(summary["failed_clips"]) == 1
    assert summary["failed_clips"][0]["name"] == "overlay video camera_a past_eof"
    assert written_clips == {"clip1.mp4": 5, "clip2.mp4": 5}
    # pose_3d_smooth.csv and tracks_2d_smooth.csv are each loaded ONCE for all 3 clips!
    assert read_csv_calls.count("pose_3d_smooth.csv") == 1
    assert read_csv_calls.count("tracks_2d_smooth.csv") == 1


def test_frames_extract_uses_jpeg_quality_5(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert frames_mod.DEFAULT_JPEG_QUALITY == 5
    seg_cmd = frames_mod._build_segment_command(
        source=tmp_path / "in.mp4",
        pattern=tmp_path / "frame_%06d.jpg",
        window=frames_mod.AnalysisWindow("grocery", 0.0, 10.0),
        source_fps=10.0,
        step=2,
        start_number=0,
        ffmpeg_bin="ffmpeg",
        overwrite=True,
    )
    assert seg_cmd[seg_cmd.index("-q:v") + 1] == "5"

    seen_cmds: list[list[str]] = []

    def fake_run(cmd: list[str], **_kwargs: Any) -> Any:
        seen_cmds.append(cmd)
        out_dir = Path(cmd[-1]).parent
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "frame_000000.jpg").write_bytes(b"jpg")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(frames_mod, "probe_source_frame_rate", lambda *_a, **_kw: 10.0)
    monkeypatch.setattr(frames_mod.subprocess, "run", fake_run)
    video_path = tmp_path / "v.mp4"
    video_path.write_bytes(b"mp4")
    frames_mod.extract_frames_ffmpeg(video_path, tmp_path / "frames", frame_rate=5.0)
    assert seen_cmds and seen_cmds[0][seen_cmds[0].index("-q:v") + 1] == "5"


# ---------------------------------------------------------------------------
# 4. run_log intrusion prescan Phase-1 classification & refresh fixes
# ---------------------------------------------------------------------------


def test_run_log_classifies_intrusion_prescan_in_phase1() -> None:
    assert "intrusion prescan" in run_log.PHASE1_PREFIXES
    timings = [
        {"step": "pose inference", "started": 0.0, "ended": 100.0},
        {"step": "intrusion prescan camera_a", "started": 100.0, "ended": 120.0},
        {"step": "extract anchors", "started": 120.0, "ended": 125.0},
        # 300 s human labeling wait
        {"step": "phase2 worker camera_a", "started": 425.0, "ended": 500.0},
    ]
    durs = run_log._phase_durations(timings)
    assert durs["phase1"] == pytest.approx(125.0)
    assert durs["label_wait"] == pytest.approx(300.0)
    assert durs["phase2"] == pytest.approx(75.0)
    assert durs["processing"] == pytest.approx(200.0)


def test_refresh_failed_retry_never_masks_earlier_completed_job(tmp_path: Path) -> None:
    job_root = tmp_path / "jobs"
    output_root = tmp_path / "out"

    def make_job(
        job_id: str, session_id: str, state: str, up_to_date: bool = False
    ) -> Path:
        jdir = job_root / job_id
        jdir.mkdir(parents=True)
        (jdir / "status.json").write_text(
            json.dumps({"state": state}), encoding="utf-8"
        )
        (jdir / "job_config.json").write_text(
            json.dumps({"session_id": session_id}), encoding="utf-8"
        )
        (jdir / "session_config.json").write_text("{}", encoding="utf-8")
        cam_dir = output_root / session_id / "camera_a"
        cam_dir.mkdir(parents=True, exist_ok=True)
        (cam_dir / "pose_3d_smooth.csv").write_text("x\n", encoding="utf-8")
        if up_to_date:
            refresh.write_marker(jdir)
        return jdir

    old_complete = make_job("20261201_000001_S1", "S1", "complete")
    make_job("20261202_000002_S1", "S1", "failed")

    # S2 has a newer completed up-to-date job that SHOULD supersede its older one.
    make_job("20261201_000001_S2", "S2", "complete")
    make_job("20261202_000002_S2", "S2", "complete", up_to_date=True)

    selected = refresh._newest_outdated_jobs(job_root, output_root)
    assert selected == [old_complete]


def test_refresh_upgrades_legacy_visibility_in_process_and_passes_latest_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job_dir = tmp_path / "jobs" / "20261201_000001_S1"
    output_root = tmp_path / "out"
    session_dir = output_root / "S1"
    cam_dir = session_dir / "camera_a"
    job_dir.mkdir(parents=True)
    cam_dir.mkdir(parents=True)

    (job_dir / "status.json").write_text(
        json.dumps({"state": "complete"}), encoding="utf-8"
    )
    (job_dir / "job_config.json").write_text(
        json.dumps({"session_id": "S1"}), encoding="utf-8"
    )
    (job_dir / "job.log").write_text("", encoding="utf-8")
    session_cfg = {
        "session_id": "S1",
        "output_dir": str(session_dir),
        "image_width": 854,
        "image_height": 480,
        "frame_rate": 5.0,
        "camera_mappings": [
            {"camera_id": "camera_a", "parent_track_id": 0, "child_track_id": 1}
        ],
        "session_blocks": [
            {"name": "grocery", "start_s": 0.0, "end_s": 24.0, "color": "green"}
        ],
        "session_blocks_by_camera": {
            "camera_a": [
                {"name": "grocery", "start_s": 0.0, "end_s": 24.0, "color": "green"}
            ]
        },
    }
    (job_dir / "session_config.json").write_text(
        json.dumps(session_cfg), encoding="utf-8"
    )

    legacy_pose = _make_two_person_pose_df(120, fps=5.0, with_visibility=False)
    tracks = _make_two_person_tracks_df(120, fps=5.0)
    legacy_pose.to_csv(cam_dir / "pose_3d_smooth.csv", index=False)
    legacy_pose.to_csv(cam_dir / "pose_3d_refined.csv", index=False)
    tracks.to_csv(cam_dir / "tracks_2d_filtered.csv", index=False)

    steps = refresh.refresh_steps(job_dir, output_root, python="py")
    names = [s.name for s in steps]
    assert names[:4] == [
        "score visibility camera_a",
        "interpolate tracks camera_a",
        "smooth tracks camera_a",
        "pose metrics camera_a",
    ]
    report_step = steps[-1]
    assert report_step.name == "session report"
    assert "--latest-only" in report_step.argv

    # Prohibit subprocess.run to prove the fast in-process path spawns 0 subprocesses!
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("unexpected subprocess")),
    )
    refresh.refresh_job(job_dir, output_root, repo_root=tmp_path, in_process=True)

    upgraded_pose = pd.read_csv(cam_dir / "pose_3d_smooth.csv")
    assert "visibility_score" in upgraded_pose.columns
    summary = json.loads(
        (cam_dir / "pose_metrics_summary.json").read_text(encoding="utf-8")
    )
    assert summary[0]["visibility_version"] == VISIBILITY_VERSION
    assert summary[0]["metrics_version"] == "2026-12-19"
    assert (session_dir / "session_config.json").is_file()

    # Subprocess fallback still works when in_process=False.
    called_sub: list[str] = []
    monkeypatch.setattr(
        refresh,
        "run_command_step",
        lambda step, cwd, log_path: called_sub.append(step.name),
    )
    refresh.refresh_job(job_dir, output_root, repo_root=tmp_path, in_process=False)
    assert called_sub[-1] == "session report"


# ---------------------------------------------------------------------------
# 5. phase2_worker manifest execution & portal/jobs orchestration + storage wins
# ---------------------------------------------------------------------------


def test_phase2_worker_manifest_execution_and_error_handling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job_dir = tmp_path / "job"
    job_dir.mkdir()
    result_file = job_dir / "worker_result.json"

    calls: list[tuple[str, list[str]]] = []
    gc_releases = 0

    def fake_invoke(module_name: str, cli_args: list[str]) -> None:
        calls.append((module_name, list(cli_args)))
        if module_name == "mod.optional_fail":
            raise RuntimeError("clip past EOF")
        if module_name == "mod.required_fail":
            raise ValueError("bad inputs")

    monkeypatch.setattr(phase2_worker, "invoke_module_step", fake_invoke)
    monkeypatch.setattr(
        phase2_worker,
        "_release_gpu_memory",
        lambda: globals().update() or None,
    )

    def spy_release() -> None:
        nonlocal gc_releases
        gc_releases += 1

    monkeypatch.setattr(phase2_worker, "_release_gpu_memory", spy_release)

    manifest = {
        "camera_id": "camera_a",
        "job_dir": str(job_dir),
        "device": "cuda:0",
        "result_file": str(result_file),
        "steps": [
            {
                "name": "refine keypoints camera_a",
                "module": "mod.gpu_step",
                "args": ["--device", "cuda"],
                "gpu_heavy": True,
                "optional": False,
            },
            {
                "name": "overlay video camera_a",
                "module": "mod.optional_fail",
                "args": [],
                "gpu_heavy": False,
                "optional": True,
            },
            {
                "name": "pose metrics camera_a",
                "module": "mod.cpu_step",
                "args": ["--camera-id", "camera_a"],
                "gpu_heavy": False,
                "optional": False,
            },
        ],
    }
    res = phase2_worker.run_manifest(manifest, device_override="cuda:1")
    assert res["ok"] is True
    assert calls[0] == ("mod.gpu_step", ["--device", "cuda:1"])
    assert res["steps_run"] == ["refine keypoints camera_a", "pose metrics camera_a"]
    assert len(res["failed_optional_steps"]) == 1
    assert gc_releases == 1
    assert json.loads(result_file.read_text(encoding="utf-8"))["ok"] is True
    assert (job_dir / run_log.STEP_TIMINGS).is_file()

    # Required step failure writes failed_step to result_file and re-raises.
    fail_manifest = {
        "camera_id": "camera_a",
        "result_file": str(result_file),
        "steps": [
            {
                "name": "refine keypoints camera_a",
                "module": "mod.required_fail",
                "args": [],
                "gpu_heavy": True,
                "optional": False,
            }
        ],
    }
    with pytest.raises(ValueError, match="bad inputs"):
        phase2_worker.run_manifest(fail_manifest)
    saved_fail = json.loads(result_file.read_text(encoding="utf-8"))
    assert saved_fail["ok"] is False
    assert saved_fail["failed_step"] == "refine keypoints camera_a"


def test_portal_jobs_siglip2_device_parallel_prescan_worker_batch_slim_zip_and_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _make_job_config(tmp_path, two_cameras=True, with_cache=True)
    cfg.camera_devices = {"camera_a": "cuda:1", "camera_b": "cuda:0"}

    # Fake local CV26 weights for siglip2 + awiros.
    models_root = tmp_path / "models_root"
    (models_root / "models" / "hf_models" / "awiros-person-head").mkdir(parents=True)
    (models_root / "models" / "hf_models" / "siglip2-base-patch16-naflex").mkdir(
        parents=True
    )

    # 1. write_session_config copies session_config.json into session_output_dir.
    portal_jobs.write_session_config(cfg)
    assert (cfg.session_output_dir / "session_config.json").is_file()

    # 2. offline_assoc gets --device <cam_device> when --siglip2-clutter-gate active!
    steps = portal_jobs.build_phase2_steps(cfg, repo_root=models_root)
    by_name = {s.name: s for s in steps}
    fa = by_name["filter tracks camera_a"].argv
    fb = by_name["filter tracks camera_b"].argv
    assert "--siglip2-clutter-gate" in fa
    assert fa[fa.index("--device") + 1] == "cuda:1"
    assert fb[fb.index("--device") + 1] == "cuda:0"

    # 3. Parallel intrusion prescan uses isolated per-camera JSONs & clean parent merge.
    prescan_steps = portal_jobs.build_intrusion_prescan_steps(
        cfg, repo_root=models_root
    )
    assert len(prescan_steps) == 2
    for step, expected_dev in zip(prescan_steps, ("cuda:1", "cuda:0")):
        assert "--merge-output" not in step.argv
        assert step.argv[step.argv.index("--device") + 1] == expected_dev
        out_path = Path(step.argv[step.argv.index("--output") + 1])
        assert out_path.name == f"suspected_intrusions_{step.camera_id}.json"
        out_path.write_text(
            json.dumps(
                [
                    {
                        "camera_id": step.camera_id,
                        "start_s": 10.0,
                        "end_s": 20.0,
                        "reason": "extra",
                    }
                ]
            ),
            encoding="utf-8",
        )
    merged = portal_jobs.merge_suspected_intrusion_files(
        cfg.job_dir, ["camera_a", "camera_b"]
    )
    assert [m["camera_id"] for m in merged] == ["camera_a", "camera_b"]
    assert len(portal_jobs.read_suspected_intrusions(cfg.job_dir)) == 2

    # 4. Batched overlays + persistent phase2 worker (PORTAL_PHASE2_WORKER=1 vs 0).
    batched = portal_jobs.batch_overlay_steps(cfg, steps)
    overlay_steps = [s for s in batched if s.name.startswith("overlay video")]
    assert [s.name for s in overlay_steps] == [
        "overlay video camera_a",
        "overlay video camera_b",
    ]
    assert all("--clips-json" in s.argv for s in overlay_steps)

    worker_steps = portal_jobs.build_phase2_worker_steps(cfg, batched)
    assert [s.name for s in worker_steps] == [
        "phase2 worker camera_a",
        "phase2 worker camera_b",
    ]
    assert all("portal.phase2_worker" in s.argv for s in worker_steps)

    monkeypatch.delenv("PORTAL_PHASE2_WORKER", raising=False)
    assert portal_jobs.phase2_worker_enabled() is True
    monkeypatch.setenv("PORTAL_PHASE2_WORKER", "0")
    assert portal_jobs.phase2_worker_enabled() is False

    # 5. Slim results.zip excludes redundant intermediates, keeps final outputs.
    cam_dir = cfg.session_output_dir / "camera_a"
    for fname in (
        "pose_3d.csv",
        "pose_3d_filtered.csv",
        "pose_3d_refined.csv",
        "pose_3d_rts.csv",
        "pose_3d_vis.csv",
        "pose_3d_interpolated.csv",
        "pose_3d_smooth.csv",
        "tracks_2d.csv",
        "tracks_2d_filtered.csv",
        "tracks_2d_interpolated.csv",
        "tracks_2d_smooth.csv",
        "gaze_heatmap.csv",
        "pose_metrics_proximity.csv",
        "overlay_grocery.mp4",
    ):
        (cam_dir / fname).write_text("x\n", encoding="utf-8")
    (cfg.session_output_dir / "report.html").write_text("<html/>", encoding="utf-8")

    slim_zip = tmp_path / "slim.zip"
    portal_jobs.make_result_zip(cfg.session_output_dir, slim_zip)
    with zipfile.ZipFile(slim_zip) as zf:
        names = {Path(n).name for n in zf.namelist()}
    for kept in (
        "pose_3d_smooth.csv",
        "tracks_2d_smooth.csv",
        "tracks_2d.csv",
        "gaze_heatmap.csv",
        "pose_metrics_proximity.csv",
        "overlay_grocery.mp4",
        "report.html",
    ):
        assert kept in names
    for dropped in (
        "pose_3d.csv",
        "pose_3d_filtered.csv",
        "pose_3d_refined.csv",
        "pose_3d_rts.csv",
        "pose_3d_vis.csv",
        "pose_3d_interpolated.csv",
        "tracks_2d_filtered.csv",
        "tracks_2d_interpolated.csv",
    ):
        assert dropped not in names

    full_zip = tmp_path / "full.zip"
    portal_jobs.make_result_zip(cfg.session_output_dir, full_zip, slim=False)
    with zipfile.ZipFile(full_zip) as zf:
        full_names = {Path(n).name for n in zf.namelist()}
    assert "pose_3d_refined.csv" in full_names

    # 6. Compression fallback & default frame pruning.
    assert portal_jobs.CompressionSettings().encoder_order == ("h264_nvenc", "libx264")
    monkeypatch.delenv("PORTAL_PRUNE_FRAMES_AFTER_DONE", raising=False)
    assert portal_jobs._prune_frames_after_done() is True
    monkeypatch.setenv("PORTAL_PRUNE_FRAMES_AFTER_DONE", "0")
    assert portal_jobs._prune_frames_after_done() is False


# ---------------------------------------------------------------------------
# 6. 2-slot speed-ranked GPU lease pool concurrency, FIFO & non-blocking refresh
# ---------------------------------------------------------------------------


def test_gpu_lease_pool_speed_ranking_concurrency_fifo_and_early_release(
    tmp_path: Path,
) -> None:
    a6000 = portal_app.GpuSlot(
        device="cuda:0",
        name="NVIDIA RTX A6000",
        vram_mb=49140,
        compute_major=8,
        compute_minor=6,
        multiprocessors=84,
    )
    rtx4090 = portal_app.GpuSlot(
        device="cuda:1",
        name="NVIDIA GeForce RTX 4090",
        vram_mb=24564,
        compute_major=8,
        compute_minor=9,
        multiprocessors=128,
    )

    ranked = portal_app.rank_gpu_slots([a6000, rtx4090])
    assert [s.device for s in ranked] == ["cuda:1", "cuda:0"]

    # Longer video (camera_b) gets fastest GPU (RTX 4090 = cuda:1).
    cam_map = portal_app.assign_camera_devices(
        [s.device for s in ranked], {"camera_a": 300.0, "camera_b": 900.0}
    )
    assert cam_map == {"camera_b": "cuda:1", "camera_a": "cuda:0"}

    # Two 1-cam jobs run concurrently on 2 GPUs, fastest GPU handed out first.
    pool = portal_app.GpuLeasePool([a6000, rtx4090])
    barrier = threading.Barrier(2, timeout=5.0)
    claimed_devices: list[str] = []
    claimed_lock = threading.Lock()

    def run_one_cam() -> None:
        with pool.acquire(1) as lease:
            with claimed_lock:
                claimed_devices.append(lease.primary_device)
            barrier.wait()

    t1 = threading.Thread(target=run_one_cam)
    t2 = threading.Thread(target=run_one_cam)
    t1.start()
    t2.start()
    t1.join(timeout=5.0)
    t2.join(timeout=5.0)
    assert set(claimed_devices) == {"cuda:0", "cuda:1"}
    assert pool.available_devices == ("cuda:1", "cuda:0")

    # FIFO fairness + early release before CPU tail:
    # Job A holds 1 GPU; Job B (2-cam) waits; Job C (1-cam) queues behind B
    # and MUST NOT starve B. When A releases early (CPU tail still running),
    # B gets both GPUs first, then C runs.
    lease_a = pool.acquire(1)
    assert lease_a.primary_device == "cuda:1"

    order: list[str] = []
    b_acquired = threading.Event()
    b_release = threading.Event()
    b_positions: list[int] = []
    c_positions: list[int] = []

    def run_b() -> None:
        with pool.acquire(2, on_queue_position=b_positions.append) as lease:
            assert lease.devices == ("cuda:1", "cuda:0")
            order.append("B")
            b_acquired.set()
            b_release.wait(timeout=5.0)

    def run_c() -> None:
        with pool.acquire(1, on_queue_position=c_positions.append) as lease:
            assert lease.primary_device == "cuda:1"
            order.append("C")

    tb = threading.Thread(target=run_b)
    tb.start()
    deadline = time.monotonic() + 3.0
    while pool.waiting_count < 1 and time.monotonic() < deadline:
        time.sleep(0.005)
    assert pool.waiting_count == 1

    tc = threading.Thread(target=run_c)
    tc.start()
    deadline = time.monotonic() + 3.0
    while pool.waiting_count < 2 and time.monotonic() < deadline:
        time.sleep(0.005)
    assert pool.waiting_count == 2

    # Early release (simulating on_gpu_done before CPU-only tail).
    lease_a.release()
    lease_a.release()  # idempotent
    assert b_acquired.wait(timeout=5.0)
    assert order == ["B"]
    b_release.set()
    tb.join(timeout=5.0)
    tc.join(timeout=5.0)
    assert order == ["B", "C"]
    assert 1 in b_positions
    assert 2 in c_positions

    # Holding METRICS_REFRESH_LOCK NEVER blocks GPU lease acquisition.
    with portal_app.METRICS_REFRESH_LOCK:
        with pool.acquire(1) as lease_during_refresh:
            assert lease_during_refresh.primary_device == "cuda:1"


# ---------------------------------------------------------------------------
# 7. Pure-CPU isolation: torch / transformers / safetensors blocked
# ---------------------------------------------------------------------------


def test_expk_prd_modules_run_with_torch_transformers_safetensors_blocked(
    tmp_path: Path,
) -> None:
    code = (
        "import sys\n"
        "for mod in ('torch', 'transformers', 'safetensors'):\n"
        "    sys.modules[mod] = None\n"
        "from portal import app, jobs, phase2_worker, refresh, run_log\n"
        "from video_analysis import pose_metrics, session_report, visualize_pose_tracks\n"
        "from video_inference import frames\n"
        "assert pose_metrics.METRICS_VERSION == '2026-12-19'\n"
        "assert frames.DEFAULT_JPEG_QUALITY == 5\n"
        "assert 'intrusion prescan' in run_log.PHASE1_PREFIXES\n"
        "assert jobs.CompressionSettings().encoder_order == ('h264_nvenc', 'libx264')\n"
        "pool = app.GpuLeasePool([\n"
        "    app.GpuSlot('cuda:0', 'NVIDIA RTX A6000', 49140),\n"
        "    app.GpuSlot('cuda:1', 'NVIDIA GeForce RTX 4090', 24564),\n"
        "])\n"
        "with pool.acquire(1) as lease:\n"
        "    assert lease.primary_device == 'cuda:1'\n"
        "phase2_worker._release_gpu_memory()\n"
        "print('OK')\n"
    )
    repo_src = str(Path(__file__).resolve().parents[1] / "src")
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ, "PYTHONPATH": repo_src},
    )
    assert "OK" in proc.stdout


def test_pose_metrics_handles_single_track_block_without_dtype_merge_error() -> None:
    """Block with 0 parent rows and >0 child rows must not crash _proximity_from_centroids."""
    rows = []
    for fidx in range(10):
        ts = fidx * 0.2
        for kp, x, y in (
            ("kp_005", 290.0, 150.0),
            ("kp_006", 310.0, 150.0),
            ("kp_011", 290.0, 210.0),
            ("kp_012", 310.0, 210.0),
        ):
            rows.append(
                {
                    "frame_idx": fidx,
                    "timestamp_s": ts,
                    "track_id": 1,
                    "track_label": "child",
                    "keypoint_name": kp,
                    "x_m": x,
                    "y_m": y,
                    "z_m": 0.0,
                    "keypoint_confidence": 0.9,
                    "visibility_score": 0.9,
                }
            )
    pose_df = pd.DataFrame(rows)
    blocks = [GazeSessionBlock(name="storybook", start_s=0.0, end_s=2.0)]
    res = pose_metrics.compute_per_block_metrics(pose_df, blocks, frame_rate=5.0)
    assert len(res["block_stats"]) == 1
    assert res["block_stats"][0]["frames_with_both"] == 0
    assert res["proximity_df"].empty

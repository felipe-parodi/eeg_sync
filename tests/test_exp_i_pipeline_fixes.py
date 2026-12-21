"""Regression tests for Exp I corpus-audit pipeline bugfixes (PR 1)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from gaze_analysis.config import (
    SessionBlock,
    load_session_config,
)
from portal import refresh
from portal.jobs import (
    PortalJobConfig,
    probe_camera_frame_sizes,
    write_session_config,
)
from video_analysis.interpolate import (
    InterpolationConfig,
    _read_achieved_fps,
    interpolate_camera_outputs,
)
from video_analysis.session_report import (
    ALL_SESSIONS_CSV,
    GAZE_COLUMNS,
    build_all_sessions_table,
    collect_session_rows,
    collect_task_rows,
    deduplicate_latest_participant_sessions,
    render_report_html,
    write_session_outputs,
)
from video_analysis.session_report import (
    main as session_report_main,
)
from video_analysis.temporal_smooth import (
    infill_low_confidence_keypoints,
    smooth_tracks_2d,
)
from video_analysis.visualize_pose_tracks import _resolve_output_fps
from video_inference.topdown_refine import fuse_person_keypoints, refine_pose_table

# ---------------------------------------------------------------------------
# 1. JSON key mismatch: achieved_frame_rate vs achieved_fps
# ---------------------------------------------------------------------------


def test_read_achieved_fps_reads_achieved_frame_rate_first(tmp_path: Path) -> None:
    """interpolate._read_achieved_fps prefers achieved_frame_rate written by frames.py."""
    camera_dir = tmp_path / "camera_a"
    frames_dir = camera_dir / "frames"
    frames_dir.mkdir(parents=True)

    (frames_dir / "extraction_info.json").write_text(
        json.dumps({"achieved_frame_rate": 5.0, "target_frame_rate": 5.0}),
        encoding="utf-8",
    )
    assert _read_achieved_fps(camera_dir) == pytest.approx(5.0)

    # Backward compatibility: legacy achieved_fps still works when achieved_frame_rate absent.
    (frames_dir / "extraction_info.json").write_text(
        json.dumps({"achieved_fps": 6.0}),
        encoding="utf-8",
    )
    assert _read_achieved_fps(camera_dir) == pytest.approx(6.0)

    # Precedence: achieved_frame_rate takes priority over achieved_fps.
    (frames_dir / "extraction_info.json").write_text(
        json.dumps({"achieved_frame_rate": 4.0, "achieved_fps": 8.0}),
        encoding="utf-8",
    )
    assert _read_achieved_fps(camera_dir) == pytest.approx(4.0)


def test_interpolate_camera_outputs_uses_achieved_frame_rate(tmp_path: Path) -> None:
    """interpolate_camera_outputs uses achieved_frame_rate instead of falling back to 8.0."""
    camera_dir = tmp_path / "camera_a"
    frames_dir = camera_dir / "frames"
    frames_dir.mkdir(parents=True)

    (frames_dir / "extraction_info.json").write_text(
        json.dumps({"achieved_frame_rate": 5.0}),
        encoding="utf-8",
    )
    pd.DataFrame(
        {
            "frame_idx": [0, 1, 2],
            "timestamp_s": [10.0, 10.2, 10.4],
            "image_name": ["frame_000001.jpg", "frame_000002.jpg", "frame_000003.jpg"],
            "window_name": ["grocery"] * 3,
        }
    ).to_csv(frames_dir / "frame_index.csv", index=False)

    pd.DataFrame(
        {
            "frame_idx": [0, 2],
            "timestamp_s": [10.0, 10.4],
            "track_id": [0, 0],
            "track_label": ["parent", "parent"],
            "bbox_x1": [10.0, 30.0],
            "bbox_y1": [20.0, 20.0],
            "bbox_x2": [60.0, 80.0],
            "bbox_y2": [120.0, 120.0],
            "track_confidence": [0.9, 0.9],
        }
    ).to_csv(camera_dir / "tracks_2d.csv", index=False)
    pd.DataFrame(
        {
            "frame_idx": [0, 2],
            "timestamp_s": [10.0, 10.4],
            "track_id": [0, 0],
            "track_label": ["parent", "parent"],
            "keypoint_name": ["kp_000", "kp_000"],
            "x_m": [20.0, 40.0],
            "y_m": [30.0, 30.0],
            "z_m": [0.0, 0.0],
            "keypoint_confidence": [0.9, 0.9],
        }
    ).to_csv(camera_dir / "pose_3d.csv", index=False)

    summary = interpolate_camera_outputs(
        InterpolationConfig(camera_dir=str(camera_dir))
    )
    assert summary["target_fps"] == pytest.approx(5.0)


def test_visualize_resolve_output_fps_reads_achieved_frame_rate(tmp_path: Path) -> None:
    """visualize_pose_tracks._resolve_output_fps prefers achieved_frame_rate."""
    frames_dir = tmp_path / "frames"
    frames_dir.mkdir()

    (frames_dir / "extraction_info.json").write_text(
        json.dumps({"achieved_frame_rate": 4.0, "target_fps": 8.0}),
        encoding="utf-8",
    )
    assert _resolve_output_fps(frames_dir, configured_fps=None) == pytest.approx(4.0)

    # Backward compat with achieved_fps.
    (frames_dir / "extraction_info.json").write_text(
        json.dumps({"achieved_fps": 6.0}),
        encoding="utf-8",
    )
    assert _resolve_output_fps(frames_dir, configured_fps=None) == pytest.approx(6.0)


# ---------------------------------------------------------------------------
# 2. Unbounded spider-web infill & EMA bbox lag
# ---------------------------------------------------------------------------


def _pose_series(
    times: list[float],
    xs: list[float],
    confs: list[float],
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "frame_idx": list(range(len(times))),
            "timestamp_s": times,
            "track_id": [0] * len(times),
            "track_label": ["parent"] * len(times),
            "keypoint_name": ["kp_007"] * len(times),
            "x_m": xs,
            "y_m": [100.0] * len(times),
            "z_m": [0.0] * len(times),
            "keypoint_confidence": confs,
        }
    )


def test_infill_rejects_multiframe_leading_and_trailing_edge_extrapolation() -> None:
    """Multi-frame leading/trailing low-conf edges are NOT extrapolated (no spider-web)."""
    times = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4]
    # 2 low-conf frames at start, 3 high-conf in middle, 3 low-conf at end
    xs = [10.0, 20.0, 200.0, 210.0, 220.0, 400.0, 410.0, 420.0]
    confs = [0.05, 0.05, 0.9, 0.9, 0.9, 0.05, 0.05, 0.05]
    df = _pose_series(times, xs, confs)

    out = infill_low_confidence_keypoints(
        df, conf_threshold=0.3, max_infill_run=3, max_infill_gap_s=1.0
    )

    # Leading 2 frames and trailing 3 frames must stay untouched (not pulled to 200/220).
    np.testing.assert_allclose(out["x_m"].to_numpy(), xs)
    assert not out["interpolated"].any()


def test_infill_interpolates_interior_and_respects_max_infill_gap_s() -> None:
    """Interior runs within max_infill_gap_s interpolate; multi-second gaps do not."""
    # Sparse 3s steps where median_dt=3s would fool a purely step-based split.
    sparse = _pose_series(
        times=[0.0, 3.0, 6.0],
        xs=[10.0, 999.0, 300.0],
        confs=[0.9, 0.05, 0.9],
    )
    out_sparse = infill_low_confidence_keypoints(
        sparse, conf_threshold=0.3, max_infill_run=3, max_infill_gap_s=1.0
    )
    assert out_sparse.loc[1, "x_m"] == pytest.approx(999.0)
    assert not bool(out_sparse.loc[1, "interpolated"])

    # Dense 5 fps interior 3-frame run (missing span = 0.6s <= 1.0s) IS interpolated,
    # whereas with max_infill_gap_s=0.4s it is rejected.
    dense = _pose_series(
        times=[0.0, 0.2, 0.4, 0.6, 0.8],
        xs=[10.0, 999.0, 999.0, 999.0, 50.0],
        confs=[0.9, 0.05, 0.05, 0.05, 0.9],
    )
    out_ok = infill_low_confidence_keypoints(
        dense, conf_threshold=0.3, max_infill_run=5, max_infill_gap_s=1.0
    )
    np.testing.assert_allclose(out_ok["x_m"].to_numpy(), [10.0, 20.0, 30.0, 40.0, 50.0])
    assert list(out_ok["interpolated"]) == [False, True, True, True, False]

    out_tight = infill_low_confidence_keypoints(
        dense, conf_threshold=0.3, max_infill_run=5, max_infill_gap_s=0.4
    )
    np.testing.assert_allclose(
        out_tight["x_m"].to_numpy(), [10.0, 999.0, 999.0, 999.0, 50.0]
    )
    assert not out_tight["interpolated"].any()


def test_smooth_tracks_2d_resets_ema_on_bbox_jump_and_time_gap() -> None:
    """Fast bbox center/size jumps (> 0.25 * max(w, h)) and > 1s gaps reset EMA cleanly."""
    # Person box is 100x200 (max(w, h) = 200 -> jump threshold = 50 px).
    # Sudden 120 px center jump between frame 2 and frame 3 at 5 fps (dt=0.2s).
    tracks = pd.DataFrame(
        {
            "frame_idx": [0, 1, 2, 3, 4, 5],
            "timestamp_s": [0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
            "track_id": [0] * 6,
            "track_label": ["parent"] * 6,
            "bbox_x1": [100.0, 100.0, 100.0, 220.0, 220.0, 220.0],
            "bbox_y1": [50.0] * 6,
            "bbox_x2": [200.0, 200.0, 200.0, 320.0, 320.0, 320.0],
            "bbox_y2": [250.0] * 6,
            "track_confidence": [0.9] * 6,
        }
    )
    out = smooth_tracks_2d(tracks, tau=0.3)
    # Zero lag across the jump: pre-jump stays at 100, post-jump snaps to 220.
    np.testing.assert_allclose(
        out["bbox_x1"].to_numpy(), [100.0, 100.0, 100.0, 220.0, 220.0, 220.0]
    )

    # Size jump > 0.25 * max(w, h): height jumps from 200 to 300 (delta=100 > 50).
    size_jump_tracks = pd.DataFrame(
        {
            "frame_idx": [0, 1, 2, 3],
            "timestamp_s": [0.0, 0.2, 0.4, 0.6],
            "track_id": [0] * 4,
            "track_label": ["parent"] * 4,
            "bbox_x1": [100.0] * 4,
            "bbox_y1": [50.0] * 4,
            "bbox_x2": [200.0] * 4,
            "bbox_y2": [250.0, 250.0, 350.0, 350.0],
            "track_confidence": [0.9] * 4,
        }
    )
    out_size = smooth_tracks_2d(size_jump_tracks, tau=0.3)
    np.testing.assert_allclose(
        out_size["bbox_y2"].to_numpy(), [250.0, 250.0, 350.0, 350.0]
    )

    # Time gap > 1.0 s (1.5 s) resets EMA even for a small 20 px shift.
    gap_tracks = pd.DataFrame(
        {
            "frame_idx": [0, 1, 2, 3],
            "timestamp_s": [0.0, 0.2, 1.7, 1.9],
            "track_id": [0] * 4,
            "track_label": ["parent"] * 4,
            "bbox_x1": [100.0, 100.0, 120.0, 120.0],
            "bbox_y1": [50.0] * 4,
            "bbox_x2": [200.0, 200.0, 220.0, 220.0],
            "bbox_y2": [250.0] * 4,
            "track_confidence": [0.9] * 4,
        }
    )
    out_gap = smooth_tracks_2d(gap_tracks, tau=0.3)
    np.testing.assert_allclose(
        out_gap["bbox_x1"].to_numpy(), [100.0, 100.0, 120.0, 120.0]
    )


# ---------------------------------------------------------------------------
# 3. Unclipped ViTPose crop bleed
# ---------------------------------------------------------------------------


def _sample_skeleton(x1: float, y1: float, w: float, h: float) -> np.ndarray:
    k = np.zeros((17, 3), dtype=float)
    k[:, 0] = x1 + np.linspace(0.1 * w, 0.9 * w, 17)
    k[:, 1] = y1 + np.linspace(0.1 * h, 0.9 * h, 17)
    k[:, 2] = 0.95
    return k


def test_fuse_person_keypoints_rejects_oob_crop_bleed_joints() -> None:
    """Refined joints > 0.15 * max(bw, bh) outside bbox fall back to YOLO."""
    box = np.array([100.0, 100.0, 200.0, 300.0])  # bw=100, bh=200 -> margin=30 px
    student = _sample_skeleton(100.0, 100.0, 100.0, 200.0)
    refined = student.copy()
    refined[:, :2] += 2.0  # slight in-bounds refinement for all joints
    # Joint 9 (wrist) snaps onto adjacent person 200 px outside box (x=400 > 230).
    refined[9, 0] = 400.0
    refined[9, 1] = 200.0
    # Joint 10 stays just inside margin (x=229 <= 230) and within upper jump guard (69 <= 70 px).
    refined[10, 0] = 229.0
    refined[10, 1] = 220.0

    fused, used = fuse_person_keypoints(
        student,
        refined,
        box_height=200.0,
        box_width=100.0,
        box_xyxy=box,
    )
    assert used
    # Bleeding joint 9 falls back to original YOLO keypoint.
    np.testing.assert_allclose(fused[9], student[9])
    # In-margin joint 10 and other valid joints take refined coordinates.
    np.testing.assert_allclose(fused[10, :2], refined[10, :2])
    np.testing.assert_allclose(fused[0, :2], refined[0, :2])
    # Confidences always remain YOLO confidences.
    np.testing.assert_allclose(fused[:, 2], student[:, 2])


def test_refine_pose_table_rejects_oob_bleed_end_to_end() -> None:
    """refine_pose_table passes each person's bbox and blocks cross-person bleed."""
    tracks = pd.DataFrame(
        {
            "frame_idx": [0],
            "timestamp_s": [1.0],
            "track_id": [0],
            "track_label": ["parent"],
            "bbox_x1": [100.0],
            "bbox_y1": [100.0],
            "bbox_x2": [200.0],
            "bbox_y2": [300.0],
            "track_confidence": [0.95],
        }
    )
    student = _sample_skeleton(100.0, 100.0, 100.0, 200.0)
    pose = pd.DataFrame(
        [
            {
                "frame_idx": 0,
                "timestamp_s": 1.0,
                "track_id": 0,
                "track_label": "parent",
                "keypoint_name": f"kp_{i:03d}",
                "x_m": student[i, 0],
                "y_m": student[i, 1],
                "z_m": 0.0,
                "keypoint_confidence": student[i, 2],
            }
            for i in range(17)
        ]
    )

    def bleeding_refiner(batch: list) -> list[list[np.ndarray]]:
        out = []
        for _f, boxes in batch:
            k = student.copy()
            k[:, 0] += 1.5
            k[9, 0] = 520.0  # 320 px outside box right edge
            out.append([k for _ in boxes])
        return out

    refined, summary = refine_pose_table(tracks, pose, bleeding_refiner)
    assert summary["persons_refined"] == 1
    by_kp = refined.set_index("keypoint_name")
    # kp_009 fell back to YOLO; kp_000 took ViTPose's +1.5 refinement.
    assert by_kp.loc["kp_009", "x_m"] == pytest.approx(student[9, 0])
    assert by_kp.loc["kp_000", "x_m"] == pytest.approx(student[0, 0] + 1.5)


# ---------------------------------------------------------------------------
# 4. Per-camera frame sizes (portal/jobs.py & gaze_analysis/config.py)
# ---------------------------------------------------------------------------


def test_per_camera_frame_sizes_probed_persisted_and_loaded(tmp_path: Path) -> None:
    """Different camera resolutions (960x540 vs 854x480) are probed and loaded per camera."""
    output_root = tmp_path / "output"
    job_dir = tmp_path / "job"
    session_dir = output_root / "1019v4"
    for cam, size in (("camera_a", (960, 540)), ("camera_b", (854, 480))):
        frames_dir = session_dir / cam / "frames"
        frames_dir.mkdir(parents=True)
        Image.new("RGB", size, color=(0, 0, 0)).save(frames_dir / "frame_000001.jpg")

    cfg = PortalJobConfig(
        job_id="job_1019v4",
        session_id="1019v4",
        video_a=tmp_path / "a.mp4",
        video_b=tmp_path / "b.mp4",
        job_dir=job_dir,
        output_root=output_root,
        session_config_path=job_dir / "session_config.json",
        blocks=[SessionBlock(name="grocery", start_s=10.0, end_s=100.0)],
    )

    probed = probe_camera_frame_sizes(cfg)
    assert probed == {"camera_a": [960, 540], "camera_b": [854, 480]}
    assert (cfg.image_width, cfg.image_height) == (960, 540)

    write_session_config(cfg)
    raw = json.loads(cfg.session_config_path.read_text(encoding="utf-8"))
    assert raw["frame_sizes_by_camera"] == {
        "camera_a": [960, 540],
        "camera_b": [854, 480],
    }
    assert (raw["image_width"], raw["image_height"]) == (960, 540)

    loaded = load_session_config(cfg.session_config_path)
    assert loaded.frame_sizes_by_camera == {
        "camera_a": [960, 540],
        "camera_b": [854, 480],
    }
    assert loaded.frame_size_for_camera("camera_a") == (960, 540)
    assert loaded.frame_size_for_camera("camera_b") == (854, 480)
    assert loaded.frame_size_for_camera("camera_c") == (960, 540)  # fallback


def test_session_config_frame_size_fallback_and_validation(tmp_path: Path) -> None:
    """Legacy configs without frame_sizes_by_camera fall back; invalid sizes raise ValueError."""
    cfg_path = tmp_path / "session_config.json"
    base = {
        "session_id": "1011v4",
        "image_width": 960,
        "image_height": 540,
        "camera_mappings": [
            {"camera_id": "camera_a", "parent_track_id": 0, "child_track_id": 1}
        ],
    }
    cfg_path.write_text(json.dumps(base), encoding="utf-8")
    loaded = load_session_config(cfg_path)
    assert loaded.frame_sizes_by_camera == {}
    assert loaded.frame_size_for_camera("camera_a") == (960, 540)

    bad = {**base, "frame_sizes_by_camera": {"camera_b": [0, 480]}}
    cfg_path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="frame_sizes_by_camera"):
        load_session_config(cfg_path)


# ---------------------------------------------------------------------------
# 5. Backfill excluded_seconds on refresh (portal/refresh.py)
# ---------------------------------------------------------------------------


def test_refresh_backfills_exclusions_and_populates_excluded_seconds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """refresh_job backfills input_blocks & extra_person_windows from submission_metadata."""
    job_dir = tmp_path / "jobs" / "20261121_180741_1018v4_abc"
    output_root = tmp_path / "out"
    session_dir = output_root / "1018v4"
    cam_a = session_dir / "camera_a"
    job_dir.mkdir(parents=True)
    cam_a.mkdir(parents=True)

    (job_dir / "status.json").write_text(json.dumps({"state": "complete"}), "utf-8")
    (job_dir / "job_config.json").write_text(
        json.dumps({"session_id": "1018v4"}), "utf-8"
    )
    (job_dir / "job.log").write_text("", "utf-8")
    (cam_a / "pose_3d_smooth.csv").write_text("x", "utf-8")

    # Pre-existing v4 session_config.json WITHOUT input_blocks_by_camera / extra_person_windows_by_camera.
    session_cfg = {
        "session_id": "1018v4",
        "output_dir": str(session_dir),
        "image_width": 960,
        "image_height": 540,
        "frame_rate": 5.0,
        "camera_mappings": [
            {"camera_id": "camera_a", "parent_track_id": 0, "child_track_id": 1}
        ],
        "session_blocks_by_camera": {
            "camera_a": [
                {"name": "grocery_part1", "start_s": 100.0, "end_s": 150.0},
                {"name": "grocery_part2", "start_s": 200.0, "end_s": 260.0},
            ]
        },
        "custom_preserved_key": "keep_me",
    }
    (job_dir / "session_config.json").write_text(
        json.dumps(session_cfg, indent=2), encoding="utf-8"
    )
    (job_dir / "submission_metadata.json").write_text(
        json.dumps(
            {
                "input_analysis_blocks_by_camera": {
                    "camera_a": [{"name": "grocery", "start_s": 100.0, "end_s": 260.0}]
                },
                "extra_person_windows_by_camera": {
                    "camera_a": [{"start_s": 150.0, "end_s": 200.0, "reason": ""}]
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    seen_before_first_step: list[dict] = []

    def fake_run_step(step, cwd, log_path):
        seen_before_first_step.append(
            json.loads((job_dir / "session_config.json").read_text(encoding="utf-8"))
        )

    monkeypatch.setattr(refresh, "run_command_step", fake_run_step)
    refresh.refresh_job(job_dir, output_root, repo_root=tmp_path)

    # Backfill happened BEFORE the very first step ran, and preserved existing fields.
    assert seen_before_first_step
    updated = seen_before_first_step[0]
    assert updated["custom_preserved_key"] == "keep_me"
    assert updated["input_blocks_by_camera"]["camera_a"][0]["name"] == "grocery"
    assert updated["extra_person_windows_by_camera"]["camera_a"][0]["start_s"] == 150.0

    # Verify session_report.collect_task_rows computes excluded_seconds == 50.0 from it.
    (cam_a / "pose_metrics_summary.json").write_text(
        json.dumps(
            [
                {
                    "block": "grocery_part1",
                    "block_start_s": 100.0,
                    "block_end_s": 150.0,
                    "block_frames": 250,
                    "frames_with_both": 200,
                    "coverage_both": 0.8,
                    "low_coverage": False,
                },
                {
                    "block": "grocery_part2",
                    "block_start_s": 200.0,
                    "block_end_s": 260.0,
                    "block_frames": 300,
                    "frames_with_both": 240,
                    "coverage_both": 0.8,
                    "low_coverage": False,
                },
            ]
        ),
        encoding="utf-8",
    )
    tasks = collect_task_rows(
        session_dir, session_config_path=job_dir / "session_config.json"
    )
    assert tasks.loc[0, "excluded_seconds"] == pytest.approx(50.0)


def test_backfill_does_not_overwrite_existing_fields(tmp_path: Path) -> None:
    """Backfill is a no-op when session_config.json already has both fields."""
    job_dir = tmp_path / "job"
    job_dir.mkdir()
    existing = {
        "session_id": "1018v4",
        "input_blocks_by_camera": {
            "camera_a": [{"name": "grocery", "start_s": 10.0, "end_s": 20.0}]
        },
        "extra_person_windows_by_camera": {
            "camera_a": [{"start_s": 12.0, "end_s": 14.0, "reason": "kept"}]
        },
    }
    (job_dir / "session_config.json").write_text(json.dumps(existing), "utf-8")
    (job_dir / "submission_metadata.json").write_text(
        json.dumps(
            {
                "input_analysis_blocks_by_camera": {
                    "camera_a": [{"name": "other", "start_s": 0.0, "end_s": 5.0}]
                },
                "extra_person_windows_by_camera": {
                    "camera_a": [{"start_s": 1.0, "end_s": 2.0, "reason": "meta"}]
                },
            }
        ),
        "utf-8",
    )
    assert refresh.backfill_session_config_exclusions(job_dir) is False
    loaded = json.loads((job_dir / "session_config.json").read_text("utf-8"))
    assert loaded == existing


# ---------------------------------------------------------------------------
# 6. Surface both_watching_pct in report.html + deduplicate_latest_participant_sessions
# ---------------------------------------------------------------------------


def test_report_html_surfaces_both_watching_pct_and_chance(tmp_path: Path) -> None:
    """GAZE_COLUMNS includes gaze_both_watching_pct and renders it in report.html."""
    assert ("gaze_both_watching_pct", "Both watching") in GAZE_COLUMNS

    session = tmp_path / "1014v4"
    cam = session / "camera_a"
    cam.mkdir(parents=True)
    (cam / "pose_metrics_summary.json").write_text(
        json.dumps(
            [
                {
                    "block": "storybook",
                    "block_start_s": 100.0,
                    "block_end_s": 200.0,
                    "block_frames": 500,
                    "frames_with_both": 450,
                    "coverage_both": 0.9,
                    "low_coverage": False,
                    "valid_seconds_both": 90.0,
                }
            ]
        ),
        encoding="utf-8",
    )
    (cam / "gaze_metrics_summary.json").write_text(
        json.dumps(
            [
                {
                    "block": "storybook",
                    "n_frames": 450,
                    "mutual_gaze_pct": 0.5,
                    "mutual_gaze_chance_pct": 0.5,
                    "joint_attention_pct": 0.0,
                    "parent_watching_pct": 0.0,
                    "child_watching_pct": 0.0,
                    "both_watching_pct": 99.5,
                    "both_watching_chance_pct": 98.0,
                    "unknown_pct": 0.0,
                }
            ]
        ),
        encoding="utf-8",
    )

    html = render_report_html(session, collect_session_rows(session))
    assert "Both watching (%)" in html
    assert "99.5" in html
    assert "(chance 98)" in html


def test_deduplicate_latest_participant_sessions_and_cli_flag(tmp_path: Path) -> None:
    """deduplicate_latest_participant_sessions keeps v4 over v3 and handles 1020_v4."""
    df = pd.DataFrame(
        [
            {"session_id": "1011v3", "camera_id": "camera_a", "block": "grocery"},
            {"session_id": "1011v4", "camera_id": "camera_a", "block": "grocery"},
            {"session_id": "1020v3", "camera_id": "camera_a", "block": "grocery"},
            {"session_id": "1020_v4", "camera_id": "camera_a", "block": "grocery"},
            {"session_id": "1015", "camera_id": "camera_a", "block": "grocery"},
            {"session_id": "1015v4", "camera_id": "camera_a", "block": "grocery"},
            {"session_id": "1015v10", "camera_id": "camera_a", "block": "grocery"},
            {"session_id": "P001c", "camera_id": "camera_a", "block": "grocery"},
        ]
    )
    deduped = deduplicate_latest_participant_sessions(df)
    assert list(deduped["session_id"]) == ["1011v4", "1020_v4", "1015v10", "P001c"]

    # Default build_all_sessions_table preserves all sessions; latest_only=True deduplicates.
    for sid in ("1011v3", "1011v4", "P001c"):
        cam = tmp_path / sid / "camera_a"
        cam.mkdir(parents=True)
        (cam / "pose_metrics_summary.json").write_text(
            json.dumps(
                [
                    {
                        "block": "grocery",
                        "block_start_s": 0.0,
                        "block_end_s": 100.0,
                        "block_frames": 500,
                        "frames_with_both": 450,
                        "coverage_both": 0.9,
                        "low_coverage": False,
                    }
                ]
            ),
            encoding="utf-8",
        )
        write_session_outputs(tmp_path / sid)

    all_rows = build_all_sessions_table(tmp_path)
    assert sorted(all_rows["session_id"].unique()) == ["1011v3", "1011v4", "P001c"]

    latest_rows = build_all_sessions_table(tmp_path, latest_only=True)
    assert sorted(latest_rows["session_id"].unique()) == ["1011v4", "P001c"]

    # CLI --latest-only writes deduplicated all_sessions_metrics.csv.
    session_report_main(
        [
            "--session-dir",
            str(tmp_path / "1011v4"),
            "--all-sessions-root",
            str(tmp_path),
            "--latest-only",
        ]
    )
    written = pd.read_csv(tmp_path / ALL_SESSIONS_CSV)
    assert sorted(written["session_id"].unique()) == ["1011v4", "P001c"]

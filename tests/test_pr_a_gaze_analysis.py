"""Regression tests for PR A bugfixes across gaze_analysis and video_analysis."""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import pandas as pd
import pytest

from gaze_analysis.config import ExclusionWindow, SessionBlock
from gaze_analysis.head_bbox import HEAD_BBOX_COLUMNS, extract_head_bboxes
from gaze_analysis.synchrony import _body_energy, compute_gaze_convergence
from video_analysis.anchor_frames import extract_anchor_frames, select_anchor_frames
from video_analysis.gaze_metrics import (
    _block_color as gaze_block_color,
)
from video_analysis.gaze_metrics import (
    build_arg_parser as gaze_metrics_arg_parser,
)
from video_analysis.gaze_metrics import (
    plot_gaze_convergence_per_block,
)
from video_analysis.gaze_snapshots import (
    TRACK_COLORS,
    draw_gaze_overlay,
    generate_block_snapshots,
)
from video_analysis.gaze_snapshots import (
    build_arg_parser as gaze_snapshots_arg_parser,
)
from video_analysis.interpolate import InterpolationConfig, interpolate_camera_outputs
from video_analysis.pose_metrics import (
    _block_color as pose_block_color,
)
from video_analysis.pose_metrics import (
    _rolling_window_frames,
    plot_proximity,
)
from video_analysis.session_report import (
    _coverage_cell,
    _fmt_time,
    build_all_sessions_table,
    build_all_sessions_task_table,
    collect_task_rows,
    render_report_html,
    write_session_outputs,
)
from video_analysis.temporal_smooth import (
    infill_low_confidence_keypoints,
    smooth_pose_3d,
)
from video_analysis.track_correction import apply_corrections
from video_analysis.visualize_pose_3d import (
    Visualize3DConfig,
    _render_frame_3d,
    compute_axis_limits,
)
from video_analysis.visualize_pose_tracks import (
    VisualizationConfig,
    _draw_person,
    _load_frames_from_csv,
    render_pose_track_video,
)

# ---------------------------------------------------------------------------
# 1. anchor_frames.py
# ---------------------------------------------------------------------------


def _make_tracks(timestamps: list[float]) -> pd.DataFrame:
    rows = []
    for fidx, ts in enumerate(timestamps):
        for tid, box in (
            (1, (10.0, 10.0, 80.0, 120.0)),
            (2, (300.0, 10.0, 380.0, 120.0)),
        ):
            rows.append(
                {
                    "frame_idx": fidx,
                    "timestamp_s": ts,
                    "track_id": tid,
                    "track_label": f"person_{tid:02d}",
                    "bbox_x1": box[0],
                    "bbox_y1": box[1],
                    "bbox_x2": box[2],
                    "bbox_y2": box[3],
                    "track_confidence": 0.9,
                }
            )
    return pd.DataFrame(rows)


def test_anchor_frames_restricts_pool_to_active_blocks_minus_exclusions() -> None:
    ts = [float(i) for i in range(101)]
    df = _make_tracks(ts)
    blocks = [("grocery", 10.0, 30.0), ("storybook", 60.0, 80.0)]
    exclusions = [ExclusionWindow(start_s=15.0, end_s=25.0, reason="experimenter")]

    picks = select_anchor_frames(
        df, n_anchors=10, edge_margin_s=1.0, blocks=blocks, exclusions=exclusions
    )

    assert len(picks) == 10
    for c in picks:
        in_active = (10.0 <= c.timestamp_s <= 30.0) or (60.0 <= c.timestamp_s <= 80.0)
        assert in_active, f"Anchor sampled outside active blocks: t={c.timestamp_s}"
        assert not (
            15.0 <= c.timestamp_s <= 25.0
        ), f"Anchor sampled inside exclusion window: t={c.timestamp_s}"


def test_anchor_frames_reads_extracted_frames_without_ffmpeg(tmp_path: Path) -> None:
    camera_dir = tmp_path / "camera_a"
    frames_dir = camera_dir / "frames"
    frames_dir.mkdir(parents=True)

    ts = [float(i) for i in range(12)]
    df = _make_tracks(ts)
    tracks_csv = camera_dir / "tracks_2d.csv"
    df.to_csv(tracks_csv, index=False)

    idx_rows = []
    blank = np.zeros((160, 420, 3), dtype=np.uint8)
    for fidx, t in enumerate(ts):
        name = f"frame_{fidx + 1:06d}.jpg"
        cv2.imwrite(str(frames_dir / name), blank)
        idx_rows.append({"frame_idx": fidx, "timestamp_s": t, "image_name": name})
    pd.DataFrame(idx_rows).to_csv(frames_dir / "frame_index.csv", index=False)

    with patch(
        "video_analysis.anchor_frames._extract_frame_at_time",
        side_effect=AssertionError("ffmpeg should not run when frames/*.jpg exist"),
    ):
        meta = extract_anchor_frames(
            tracks_csv=tracks_csv,
            source_video=tmp_path / "nonexistent.mp4",
            output_dir=tmp_path / "anchors",
            n_anchors=4,
            edge_margin_s=1.0,
        )

    assert len(meta) == 4
    for m in meta:
        assert (tmp_path / "anchors" / m.image_filename).is_file()


# ---------------------------------------------------------------------------
# 2. page_runner.py & gazelle_runner.py
# ---------------------------------------------------------------------------


def _build_gaze_camera_fixture(tmp_path: Path) -> tuple[Path, Path]:
    """Create a camera_b fixture with track 0, 1, and extra track 2, plus per-camera blocks."""
    camera_dir = tmp_path / "camera_b"
    frames_dir = camera_dir / "frames"
    frames_dir.mkdir(parents=True)

    img = np.zeros((120, 160, 3), dtype=np.uint8)
    # Camera A block is [0, 2], Camera B block is [10, 12].
    times = [0.0, 0.2, 10.0, 10.2]
    idx_rows = []
    pose_rows = []
    track_rows = []
    for i, t in enumerate(times):
        name = f"frame_{i + 1:06d}.jpg"
        cv2.imwrite(str(frames_dir / name), img)
        fidx = int(round(t * 5.0))
        idx_rows.append({"frame_idx": i, "timestamp_s": t, "image_name": name})
        for tid, cx in ((0, 40.0), (1, 100.0), (2, 140.0)):
            track_rows.append(
                {
                    "frame_idx": fidx,
                    "timestamp_s": t,
                    "track_id": tid,
                    "track_label": f"person_{tid:02d}",
                    "bbox_x1": cx - 15,
                    "bbox_y1": 10.0,
                    "bbox_x2": cx + 15,
                    "bbox_y2": 110.0,
                    "track_confidence": 0.9,
                }
            )
            for kp, dx, dy in (
                ("kp_000", 0.0, 0.0),
                ("kp_001", -5.0, -4.0),
                ("kp_002", 5.0, -4.0),
            ):
                pose_rows.append(
                    {
                        "frame_idx": fidx,
                        "timestamp_s": t,
                        "track_id": tid,
                        "track_label": f"person_{tid:02d}",
                        "keypoint_name": kp,
                        "x_m": cx + dx,
                        "y_m": 25.0 + dy,
                        "z_m": 0.0,
                        "keypoint_confidence": 0.9,
                    }
                )
    pd.DataFrame(idx_rows).to_csv(frames_dir / "frame_index.csv", index=False)
    pd.DataFrame(pose_rows).to_csv(camera_dir / "pose_3d.csv", index=False)
    pd.DataFrame(track_rows).to_csv(camera_dir / "tracks_2d.csv", index=False)

    cfg_path = tmp_path / "session_config.json"
    cfg_path.write_text(
        json.dumps(
            {
                "session_id": "test",
                "image_width": 160,
                "image_height": 120,
                "frame_rate": 5.0,
                "camera_mappings": [
                    {
                        "camera_id": "camera_a",
                        "parent_track_id": 0,
                        "child_track_id": 1,
                    },
                    {
                        "camera_id": "camera_b",
                        "parent_track_id": 0,
                        "child_track_id": 1,
                    },
                ],
                "session_blocks": [
                    {"name": "grocery", "start_s": 0.0, "end_s": 2.0, "color": "blue"}
                ],
                "session_blocks_by_camera": {
                    "camera_a": [
                        {
                            "name": "grocery",
                            "start_s": 0.0,
                            "end_s": 2.0,
                            "color": "blue",
                        }
                    ],
                    "camera_b": [
                        {
                            "name": "grocery",
                            "start_s": 10.0,
                            "end_s": 12.0,
                            "color": "blue",
                        }
                    ],
                },
            }
        ),
        encoding="utf-8",
    )
    return camera_dir, cfg_path


def test_page_runner_filters_tracks_camera_clock_mps_and_missing_inout(
    tmp_path: Path,
) -> None:
    torch = pytest.importorskip("torch")
    from gaze_analysis.page_runner import PageConfig, run_page_inference

    camera_dir, cfg_path = _build_gaze_camera_fixture(tmp_path)

    class _FakePageModel:
        def __call__(self, inputs):
            hms = [
                torch.full((len(boxes), 64, 64), 0.5, dtype=torch.float32)
                for boxes in inputs["bboxes"]
            ]
            return {"heatmap": hms, "inout": None}

    orig_autocast = torch.autocast

    def _forbid_cuda_autocast(*args, **kwargs):
        if kwargs.get("device_type") == "cuda" or (args and args[0] == "cuda"):
            raise AssertionError("CUDA autocast must not be called on non-CUDA device")
        return orig_autocast(*args, **kwargs)

    # Return CPU tensors from .to("mps") by routing device="mps" only through
    # _resolve_device check, or use a stub device string via patched Tensor.to.
    orig_to = torch.Tensor.to

    def _cpu_to(self, *args, **kwargs):
        if args and args[0] == "mps":
            return self
        return orig_to(self, *args, **kwargs)

    with (
        patch("gaze_analysis.page_runner._resolve_device", return_value="mps"),
        patch(
            "gaze_analysis.page_runner.load_page_model", return_value=_FakePageModel()
        ),
        patch.object(torch, "autocast", side_effect=_forbid_cuda_autocast),
        patch.object(torch.Tensor, "to", _cpu_to),
    ):
        summary = run_page_inference(
            PageConfig(
                camera_dir=str(camera_dir),
                session_config_path=str(cfg_path),
                camera_id="camera_b",
                time_block="grocery",
                half=True,
                batch_size=2,
            )
        )

    assert summary["half"] is False
    out_df = pd.read_csv(camera_dir / "gaze_heatmap.csv")
    assert set(out_df["track_id"].unique()) == {0, 1}
    assert 2 not in set(out_df["track_id"].unique())
    assert set(out_df["timestamp_s"].round(3).unique()) == {10.0, 10.2}
    assert (out_df["inout_score"] == 1.0).all()


def test_gazelle_runner_filters_tracks_camera_clock_and_missing_inout(
    tmp_path: Path,
) -> None:
    torch = pytest.importorskip("torch")
    from gaze_analysis.gazelle_runner import GazelleConfig, run_gazelle_inference

    camera_dir, cfg_path = _build_gaze_camera_fixture(tmp_path)

    class _FakeGazelleModel:
        def __call__(self, inputs):
            hms = [
                torch.full((len(boxes), 64, 64), 0.5, dtype=torch.float32)
                for boxes in inputs["bboxes"]
            ]
            return {"heatmap": hms, "inout": None}

    def _fake_transform(_img):
        return torch.zeros((3, 8, 8), dtype=torch.float32)

    with (
        patch("gaze_analysis.gazelle_runner._resolve_device", return_value="cpu"),
        patch(
            "gaze_analysis.gazelle_runner._load_gazelle_model",
            return_value=(_FakeGazelleModel(), _fake_transform),
        ),
    ):
        summary = run_gazelle_inference(
            GazelleConfig(
                camera_dir=str(camera_dir),
                session_config_path=str(cfg_path),
                camera_id="camera_b",
                time_block="grocery",
                batch_size=2,
            )
        )

    assert summary["total_frames"] == 2
    out_df = pd.read_csv(camera_dir / "gaze_heatmap.csv")
    assert set(out_df["track_id"].unique()) == {0, 1}
    assert set(out_df["timestamp_s"].round(3).unique()) == {10.0, 10.2}
    assert (out_df["inout_score"] == 1.0).all()


# ---------------------------------------------------------------------------
# 3. head_bbox.py
# ---------------------------------------------------------------------------


def test_head_bbox_empty_preserves_schema() -> None:
    pose_df = pd.DataFrame(
        [
            {
                "frame_idx": 0,
                "timestamp_s": 0.0,
                "track_id": 0,
                "track_label": "parent",
                "keypoint_name": "kp_000",
                "x_m": 100.0,
                "y_m": 100.0,
                "z_m": 0.0,
                "keypoint_confidence": 0.05,
            }
        ]
    )
    tracks_df = pd.DataFrame(
        columns=[
            "frame_idx",
            "timestamp_s",
            "track_id",
            "track_label",
            "bbox_x1",
            "bbox_y1",
            "bbox_x2",
            "bbox_y2",
            "track_confidence",
        ]
    )
    out = extract_head_bboxes(pose_df, tracks_df, image_width=854, image_height=480)
    assert out.empty
    assert list(out.columns) == HEAD_BBOX_COLUMNS


def test_head_bbox_guards_nan_and_out_of_frame_and_narrows_fallback() -> None:
    # Frame 0: NaN keypoints (must NOT produce [0, 0, 1, 1]; must fall back to body)
    # Frame 1: Out-of-frame keypoints (x > W -> must NOT invert x1 > x2)
    pose_rows = [
        {
            "frame_idx": 0,
            "timestamp_s": 0.0,
            "track_id": 0,
            "keypoint_name": "kp_000",
            "x_m": float("nan"),
            "y_m": 100.0,
            "z_m": 0.0,
            "keypoint_confidence": 0.9,
        },
        {
            "frame_idx": 0,
            "timestamp_s": 0.0,
            "track_id": 0,
            "keypoint_name": "kp_001",
            "x_m": 200.0,
            "y_m": float("nan"),
            "z_m": 0.0,
            "keypoint_confidence": 0.9,
        },
        {
            "frame_idx": 1,
            "timestamp_s": 0.2,
            "track_id": 0,
            "keypoint_name": "kp_000",
            "x_m": 1000.0,
            "y_m": 100.0,
            "z_m": 0.0,
            "keypoint_confidence": 0.9,
        },
        {
            "frame_idx": 1,
            "timestamp_s": 0.2,
            "track_id": 0,
            "keypoint_name": "kp_001",
            "x_m": 1050.0,
            "y_m": 110.0,
            "z_m": 0.0,
            "keypoint_confidence": 0.9,
        },
    ]
    # Frame 0 has a very wide outstretched body bbox (w=400, h=300, cx=300).
    # Frame 1 has no track fallback so it should be skipped cleanly.
    tracks_df = pd.DataFrame(
        [
            {
                "frame_idx": 0,
                "timestamp_s": 0.0,
                "track_id": 0,
                "bbox_x1": 100.0,
                "bbox_y1": 50.0,
                "bbox_x2": 500.0,
                "bbox_y2": 350.0,
                "track_confidence": 0.9,
            }
        ]
    )
    out = extract_head_bboxes(
        pd.DataFrame(pose_rows), tracks_df, image_width=854, image_height=480
    )
    assert len(out) == 1
    row = out.iloc[0]
    assert row["frame_idx"] == 0
    assert row["head_source"] == "body_bbox_fallback"
    # head_h = 0.30 * 300 = 90; center-narrowed width = min(400, 90) = 90 around cx=300
    assert row["head_x1"] == pytest.approx((300.0 - 45.0) / 854.0)
    assert row["head_x2"] == pytest.approx((300.0 + 45.0) / 854.0)
    assert row["head_x2"] > row["head_x1"]
    assert row["head_y2"] > row["head_y1"]


# ---------------------------------------------------------------------------
# 4. synchrony.py
# ---------------------------------------------------------------------------


def test_body_energy_emits_no_runtime_warning_on_empty_slices() -> None:
    t = np.arange(0.0, 2.0, 0.2)
    x = np.ones((len(t), 4), dtype=float)
    y = np.ones((len(t), 4), dtype=float)
    conf_all_low = np.full((len(t), 4), 0.1, dtype=float)
    conf_partial = np.full((len(t), 4), 0.9, dtype=float)
    conf_partial[3:6, :] = 0.05

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        e_all = _body_energy(x, y, conf_all_low, t, conf_min=0.3)
        e_part = _body_energy(x, y, conf_partial, t, conf_min=0.3)

    runtime_warnings = [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert runtime_warnings == []
    assert np.isnan(e_all).all()
    assert np.isfinite(e_part).all()


def test_compute_gaze_convergence_empty_has_schema() -> None:
    out = compute_gaze_convergence(np.zeros((0, 64, 64)), [], 0, 1)
    assert out.empty
    assert list(out.columns) == ["frame_idx", "gaze_convergence_score"]


# ---------------------------------------------------------------------------
# 5. session_report.py
# ---------------------------------------------------------------------------


def test_session_report_excluded_seconds_empty_csv_fmt_time_and_coverage(
    tmp_path: Path,
) -> None:
    # _fmt_time rollover & NaN
    assert _fmt_time(59.8) == "1:00"
    assert _fmt_time(119.6) == "2:00"
    assert _fmt_time(float("nan")) == "–"
    assert _fmt_time(None) == "–"

    # _coverage_cell NaN & clamping
    nan_html = _coverage_cell(pd.Series({"coverage_both": float("nan")}))
    assert nan_html == "–"
    assert "nan" not in nan_html.lower()
    assert "Low coverage" not in nan_html
    over_html = _coverage_cell(
        pd.Series({"coverage_both": 1.35, "low_coverage": False})
    )
    assert "width:100%" in over_html
    assert "100%" in over_html

    # Empty session writes header-only task_metrics.csv and study table survives
    empty_session = tmp_path / "empty_sess"
    empty_session.mkdir()
    write_session_outputs(empty_session)
    task_csv = empty_session / "task_metrics.csv"
    assert task_csv.exists()
    assert task_csv.stat().st_size > 2
    parsed_empty = pd.read_csv(task_csv)
    assert {"session_id", "camera_id", "task"} <= set(parsed_empty.columns)

    # Also plant a corrupt 2-byte CRLF task_metrics.csv to verify EmptyDataError guard
    corrupt = tmp_path / "corrupt_sess"
    corrupt.mkdir()
    (corrupt / "task_metrics.csv").write_bytes(b"\r\n")
    (corrupt / "session_metrics.csv").write_bytes(b"")

    # Session with exclusions in session_config.json
    sess = tmp_path / "S01"
    cam = sess / "camera_a"
    cam.mkdir(parents=True)
    (cam / "pose_metrics_summary.json").write_text(
        json.dumps(
            [
                {
                    "block": "grocery_part1",
                    "block_start_s": 100.0,
                    "block_end_s": 150.0,
                    "block_frames": 250,
                    "frames_with_both": 300,  # > block_frames -> must clamp <= 1.0
                    "coverage_both": 1.0,
                    "valid_seconds_both": 50.0,
                },
                {
                    "block": "grocery_part2",
                    "block_start_s": 200.0,
                    "block_end_s": 260.0,
                    "block_frames": 300,
                    "frames_with_both": 270,
                    "coverage_both": 0.9,
                    "valid_seconds_both": 54.0,
                },
            ]
        ),
        encoding="utf-8",
    )
    (sess / "session_config.json").write_text(
        json.dumps(
            {
                "session_id": "S01",
                "camera_mappings": [
                    {"camera_id": "camera_a", "parent_track_id": 0, "child_track_id": 1}
                ],
                "input_blocks_by_camera": {
                    "camera_a": [{"name": "grocery", "start_s": 100.0, "end_s": 260.0}]
                },
                "extra_person_windows_by_camera": {
                    "camera_a": [
                        {"start_s": 150.0, "end_s": 200.0, "reason": "experimenter"}
                    ]
                },
            }
        ),
        encoding="utf-8",
    )

    tasks = collect_task_rows(sess)
    assert len(tasks) == 1
    assert tasks.iloc[0]["excluded_seconds"] == pytest.approx(50.0)
    assert tasks.iloc[0]["coverage_both"] <= 1.0

    write_session_outputs(sess)
    report = render_report_html(sess, pd.read_csv(sess / "session_metrics.csv"), tasks)
    assert "50 s excluded" in report

    # Study-wide tables survive both empty and 2-byte corrupt files
    all_tasks = build_all_sessions_task_table(tmp_path)
    all_rows = build_all_sessions_table(tmp_path)
    assert list(all_tasks["session_id"]) == ["S01"]
    assert set(all_rows["session_id"]) == {"S01"}


# ---------------------------------------------------------------------------
# 6. visualize_pose_tracks.py
# ---------------------------------------------------------------------------


def test_visualize_pose_tracks_h264_fps_and_mp4v_fallback(tmp_path: Path) -> None:
    camera_dir = tmp_path / "camera_a"
    frames_dir = camera_dir / "frames"
    inter_dir = camera_dir / "intermediate"
    frames_dir.mkdir(parents=True)
    inter_dir.mkdir(parents=True)

    img = np.zeros((120, 160, 3), dtype=np.uint8)
    cv2.imwrite(str(frames_dir / "frame_000001.jpg"), img)
    cv2.imwrite(str(frames_dir / "frame_000002.jpg"), img)
    (frames_dir / "extraction_info.json").write_text(
        json.dumps({"achieved_fps": 5.0}), encoding="utf-8"
    )
    (inter_dir / "inference_raw.json").write_text(
        json.dumps(
            {
                "frames": [
                    {"frame_idx": 0, "image_name": "frame_000001.jpg", "persons": []},
                    {"frame_idx": 1, "image_name": "frame_000002.jpg", "persons": []},
                ]
            }
        ),
        encoding="utf-8",
    )

    out_h264 = camera_dir / "out_h264.mp4"
    summary = render_pose_track_video(
        VisualizationConfig(camera_dir=str(camera_dir), output_video=str(out_h264))
    )
    assert summary["output_fps"] == pytest.approx(5.0)
    assert out_h264.stat().st_size > 0
    if summary["codec"] == "libx264":
        # ftyp + avc1 box marker appears in H.264 MP4s
        raw = out_h264.read_bytes()
        assert b"avc1" in raw

    out_mp4v = camera_dir / "out_mp4v.mp4"
    with patch("video_analysis.visualize_pose_tracks.shutil.which", return_value=None):
        summary_fb = render_pose_track_video(
            VisualizationConfig(camera_dir=str(camera_dir), output_video=str(out_mp4v))
        )
    assert summary_fb["codec"] == "mp4v"
    assert summary_fb["output_fps"] == pytest.approx(5.0)
    assert out_mp4v.stat().st_size > 0


def test_visualize_pose_tracks_tight_tolerance_coco17_slots_and_nan(
    tmp_path: Path,
) -> None:
    frames_dir = tmp_path / "frames"
    frames_dir.mkdir()
    pd.DataFrame(
        [
            {"frame_idx": 0, "timestamp_s": 0.0, "image_name": "frame_000001.jpg"},
            {"frame_idx": 1, "timestamp_s": 0.2, "image_name": "frame_000002.jpg"},
        ]
    ).to_csv(frames_dir / "frame_index.csv", index=False)

    # Tracked ONLY at t=0.0 (dropout at t=0.2); kp_000 is missing, kp_005 & kp_006 present,
    # kp_007 has NaN coordinate.
    tracks_path = tmp_path / "tracks.csv"
    pd.DataFrame(
        [
            {
                "frame_idx": 0,
                "timestamp_s": 0.0,
                "track_id": 0,
                "track_label": "parent",
                "bbox_x1": 10.0,
                "bbox_y1": 10.0,
                "bbox_x2": 90.0,
                "bbox_y2": 90.0,
                "track_confidence": 0.9,
            }
        ]
    ).to_csv(tracks_path, index=False)

    pose_path = tmp_path / "pose.csv"
    pd.DataFrame(
        [
            {
                "frame_idx": 0,
                "timestamp_s": 0.0,
                "track_id": 0,
                "track_label": "parent",
                "keypoint_name": "kp_005",
                "x_m": 30.0,
                "y_m": 40.0,
                "z_m": 0.0,
                "keypoint_confidence": 0.9,
            },
            {
                "frame_idx": 0,
                "timestamp_s": 0.0,
                "track_id": 0,
                "track_label": "parent",
                "keypoint_name": "kp_006",
                "x_m": 60.0,
                "y_m": 40.0,
                "z_m": 0.0,
                "keypoint_confidence": 0.9,
            },
            {
                "frame_idx": 0,
                "timestamp_s": 0.0,
                "track_id": 0,
                "track_label": "parent",
                "keypoint_name": "kp_007",
                "x_m": float("nan"),
                "y_m": 50.0,
                "z_m": 0.0,
                "keypoint_confidence": 0.9,
            },
        ]
    ).to_csv(pose_path, index=False)

    frames = _load_frames_from_csv(pose_path, tracks_path, frames_dir)
    assert len(frames) == 2
    # Dropout frame at t=0.2 (0.2s away > 0.02s tolerance) must NOT smear t=0.0 person
    assert frames[1]["persons"] == []
    kps = frames[0]["persons"][0]["keypoints_3d"]
    assert len(kps) == 17
    assert kps[0] is None
    assert kps[5][:2] == [30.0, 40.0]
    assert kps[6][:2] == [60.0, 40.0]
    assert kps[7] is None  # NaN filtered out

    # Direct _draw_person call with NaN bbox and NaN keypoint must not raise
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    _draw_person(
        img,
        {
            "track_id": 0,
            "track_label": "parent",
            "bbox_xyxy": [float("nan"), 0.0, 10.0, 10.0],
            "keypoints_3d": [
                [float("nan"), 10.0, 0.0, 0.9],
                None,
                [50.0, 50.0, 0.0, 0.9],
            ],
        },
        keypoint_conf_thresh=0.0,
        draw_bbox=True,
    )


# ---------------------------------------------------------------------------
# 7. temporal_smooth.py
# ---------------------------------------------------------------------------


def test_temporal_smooth_infilled_joints_actually_get_smoothed() -> None:
    df = pd.DataFrame(
        {
            "frame_idx": [0, 1, 2, 3, 4],
            "timestamp_s": [0.0, 0.2, 0.4, 0.6, 0.8],
            "track_id": [0] * 5,
            "track_label": ["parent"] * 5,
            "keypoint_name": ["kp_000"] * 5,
            "x_m": [0.0, 0.0, 999.0, 100.0, 100.0],
            "y_m": [0.0] * 5,
            "z_m": [0.0] * 5,
            "keypoint_confidence": [0.9, 0.9, 0.05, 0.9, 0.9],
        }
    )
    infilled = infill_low_confidence_keypoints(df, conf_threshold=0.3, max_infill_run=3)
    assert infilled.loc[2, "keypoint_confidence"] < 0.3
    assert bool(infilled.loc[2, "interpolated"]) is True
    raw_infilled_x = float(infilled.loc[2, "x_m"])

    # Create asymmetric curve around the infilled frame so EMA moves it away from linear midpoint
    infilled.loc[0, "x_m"] = 0.0
    infilled.loc[1, "x_m"] = 0.0
    infilled.loc[2, "x_m"] = 80.0
    infilled.loc[3, "x_m"] = 100.0
    infilled.loc[4, "x_m"] = 100.0
    smoothed = smooth_pose_3d(infilled, tau=0.5, conf_gate=0.3)

    assert raw_infilled_x == pytest.approx(50.0)
    # High-confidence observed frames stay raw, infilled frame is smoothed
    assert smoothed.loc[1, "x_m"] == 0.0
    assert smoothed.loc[3, "x_m"] == 100.0
    assert smoothed.loc[2, "x_m"] != 80.0


# ---------------------------------------------------------------------------
# 8. interpolate.py
# ---------------------------------------------------------------------------


def test_interpolate_preserves_frame_idx_and_low_confidence_on_gaps(
    tmp_path: Path,
) -> None:
    camera_dir = tmp_path / "camera_a"
    frames_dir = camera_dir / "frames"
    frames_dir.mkdir(parents=True)

    times = [100.0, 100.2, 100.4, 100.6, 100.8]
    pd.DataFrame(
        {
            "frame_idx": [0, 1, 2, 3, 4],
            "timestamp_s": times,
            "image_name": [f"frame_{i + 1:06d}.jpg" for i in range(5)],
            "window_name": ["grocery"] * 5,
        }
    ).to_csv(frames_dir / "frame_index.csv", index=False)

    # Gap at t=100.4 (frame_idx=2)
    seen = [(0, 100.0, 10.0), (1, 100.2, 20.0), (3, 100.6, 40.0), (4, 100.8, 50.0)]
    pd.DataFrame(
        [
            {
                "frame_idx": f,
                "timestamp_s": t,
                "track_id": 0,
                "track_label": "parent",
                "bbox_x1": x,
                "bbox_y1": 0.0,
                "bbox_x2": x + 20.0,
                "bbox_y2": 50.0,
                "track_confidence": 0.9,
            }
            for f, t, x in seen
        ]
    ).to_csv(camera_dir / "tracks_2d.csv", index=False)
    pd.DataFrame(
        [
            {
                "frame_idx": f,
                "timestamp_s": t,
                "track_id": 0,
                "track_label": "parent",
                "keypoint_name": "kp_000",
                "x_m": x,
                "y_m": 10.0,
                "z_m": 0.0,
                "keypoint_confidence": 0.9,
            }
            for f, t, x in seen
        ]
    ).to_csv(camera_dir / "pose_3d.csv", index=False)

    # Use default target_fps=8.0 intentionally to confirm it does NOT renumber frame_idx
    interpolate_camera_outputs(InterpolationConfig(camera_dir=str(camera_dir)))

    tracks_out = pd.read_csv(camera_dir / "tracks_2d_interpolated.csv")
    pose_out = pd.read_csv(camera_dir / "pose_3d_interpolated.csv")

    assert list(tracks_out["frame_idx"]) == [0, 1, 2, 3, 4]
    assert list(pose_out["frame_idx"]) == [0, 1, 2, 3, 4]

    filled_track = tracks_out[tracks_out["interpolated"]].iloc[0]
    filled_pose = pose_out[pose_out["interpolated"]].iloc[0]
    assert filled_track["frame_idx"] == 2
    assert filled_track["track_confidence"] == 0.0
    assert filled_pose["keypoint_confidence"] == 0.0
    assert (pose_out[~pose_out["interpolated"]]["keypoint_confidence"] == 0.9).all()


# ---------------------------------------------------------------------------
# 9. pose_metrics.py
# ---------------------------------------------------------------------------


def test_pose_metrics_fps_scaled_rolling_window_and_part_colors(tmp_path: Path) -> None:
    ts_30 = pd.Series(np.arange(1000) / 30.0)
    ts_5 = pd.Series(np.arange(1000) / 5.0)
    assert _rolling_window_frames(ts_30, window_s=3.0) == 90
    assert _rolling_window_frames(ts_5, window_s=3.0) == 15

    assert pose_block_color(SessionBlock("grocery_part1", 0, 10, "gray")) == "#2196F3"
    assert pose_block_color(SessionBlock("custom", 0, 10, "#123456")) == "#123456"

    prox = pd.DataFrame(
        {
            "timestamp_s": np.arange(50) / 5.0,
            "torso_distance_px": np.linspace(100.0, 150.0, 50),
            "block": ["grocery_part1"] * 50,
        }
    )
    plot_proximity(
        prox,
        [SessionBlock("grocery_part1", 0.0, 10.0, "gray")],
        tmp_path / "prox",
        frame_rate=5.0,
    )
    assert (tmp_path / "prox.png").stat().st_size > 0


# ---------------------------------------------------------------------------
# 10. gaze_metrics.py & gaze_snapshots.py
# ---------------------------------------------------------------------------


def test_gaze_metrics_cli_defaults_block_colors_and_heatmap_overlap_label(
    tmp_path: Path,
) -> None:
    args = gaze_metrics_arg_parser().parse_args(
        ["--camera-dir", "cam", "--session-config", "cfg.json"]
    )
    assert args.pose_input == "pose_3d_smooth.csv"
    assert args.tracks_input == "tracks_2d_smooth.csv"

    snap_args = gaze_snapshots_arg_parser().parse_args(
        ["--camera-dir", "cam", "--session-config", "cfg.json"]
    )
    assert snap_args.pose_input == "pose_3d_smooth.csv"
    assert snap_args.tracks_input == "tracks_2d_smooth.csv"

    assert gaze_block_color(SessionBlock("grocery_part1", 0, 10, "gray")) == "#2196F3"
    assert gaze_block_color(SessionBlock("custom", 0, 10, "#ABCDEF")) == "#ABCDEF"

    conv_df = pd.DataFrame(
        {
            "timestamp_s": np.arange(20) / 5.0,
            "gaze_convergence_score": np.linspace(0.2, 0.8, 20),
            "block": ["grocery_part1"] * 20,
        }
    )
    plot_gaze_convergence_per_block(
        conv_df,
        [SessionBlock("grocery_part1", 0.0, 5.0, "gray")],
        tmp_path / "conv",
    )
    svg = (tmp_path / "conv.svg").read_text(encoding="utf-8")
    assert "Heatmap Overlap" in svg
    assert "cosine similarity" not in svg.lower()


def test_gaze_snapshots_honors_role_ids_and_aligns_filenames_on_bad_frame(
    tmp_path: Path,
) -> None:
    # Verify non-0/1 parent_id/child_id get orange/blue colors
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    head_rows = pd.DataFrame(
        [
            {
                "track_id": 5,
                "head_x1": 0.1,
                "head_y1": 0.1,
                "head_x2": 0.3,
                "head_y2": 0.3,
            },
            {
                "track_id": 9,
                "head_x1": 0.6,
                "head_y1": 0.1,
                "head_x2": 0.8,
                "head_y2": 0.3,
            },
        ]
    )
    gaze_rows = pd.DataFrame(
        [
            {"track_id": 5, "gaze_peak_x": 0.7, "gaze_peak_y": 0.2, "inout_score": 0.9},
            {"track_id": 9, "gaze_peak_x": 0.2, "gaze_peak_y": 0.2, "inout_score": 0.9},
        ]
    )
    out_img = draw_gaze_overlay(
        img, gaze_rows, head_rows, 100, 100, parent_id=5, child_id=9
    )
    # Top-left corner of parent bbox (10, 10) should be orange, child (60, 10) blue
    assert tuple(int(c) for c in out_img[10, 10]) == TRACK_COLORS[0]
    assert tuple(int(c) for c in out_img[10, 60]) == TRACK_COLORS[1]

    # Verify unreadable first frame does not misalign filenames for second frame
    cam = tmp_path / "camera_a"
    frames = cam / "frames"
    frames.mkdir(parents=True)
    # Frame 0 corrupt (0 bytes), frame 1 valid JPEG
    (frames / "frame_000001.jpg").write_bytes(b"not-a-jpeg")
    cv2.imwrite(str(frames / "frame_000002.jpg"), img)
    pd.DataFrame(
        [
            {"frame_idx": 0, "timestamp_s": 0.0, "image_name": "frame_000001.jpg"},
            {"frame_idx": 1, "timestamp_s": 10.0, "image_name": "frame_000002.jpg"},
        ]
    ).to_csv(frames / "frame_index.csv", index=False)

    gaze_df = pd.DataFrame(
        [
            {
                "frame_idx": 0,
                "timestamp_s": 0.0,
                "track_id": 5,
                "gaze_peak_x": 0.5,
                "gaze_peak_y": 0.5,
                "inout_score": 0.9,
            },
            {
                "frame_idx": 50,
                "timestamp_s": 10.0,
                "track_id": 5,
                "gaze_peak_x": 0.5,
                "gaze_peak_y": 0.5,
                "inout_score": 0.9,
            },
        ]
    )
    heads_df = pd.DataFrame(
        [
            {
                "frame_idx": 0,
                "timestamp_s": 0.0,
                "track_id": 5,
                "head_x1": 0.1,
                "head_y1": 0.1,
                "head_x2": 0.3,
                "head_y2": 0.3,
            },
            {
                "frame_idx": 50,
                "timestamp_s": 10.0,
                "track_id": 5,
                "head_x1": 0.1,
                "head_y1": 0.1,
                "head_x2": 0.3,
                "head_y2": 0.3,
            },
        ]
    )
    out_dir = tmp_path / "snaps"
    saved = generate_block_snapshots(
        cam,
        gaze_df,
        heads_df,
        [SessionBlock("grocery", 0.0, 20.0, "blue")],
        out_dir,
        n_samples=2,
        image_width=100,
        image_height=100,
        parent_id=5,
        child_id=9,
        frame_rate=5.0,
    )
    assert len(saved) == 1
    indiv = sorted(p.name for p in out_dir.glob("gaze_grocery_*.jpg"))
    # Must be named with frame 50 (0m10s), NOT shifted to frame 0 (0m00s)
    assert indiv == ["gaze_grocery_00_0m10s_f50.jpg"]


# ---------------------------------------------------------------------------
# 11. track_correction.py
# ---------------------------------------------------------------------------


def test_track_correction_vectorized_syncs_track_label() -> None:
    df = pd.DataFrame(
        {
            "frame_idx": [0, 0, 1, 1],
            "track_id": [0, 1, 0, 1],
            "track_label": ["parent", "child", "parent", "child"],
        }
    )
    out = apply_corrections(df, {0: {0: 1, 1: 0}})
    f0 = out[out["frame_idx"] == 0]
    f1 = out[out["frame_idx"] == 1]
    assert list(f0["track_id"]) == [1, 0]
    assert list(f0["track_label"]) == ["child", "parent"]
    assert list(f1["track_id"]) == [0, 1]
    assert list(f1["track_label"]) == ["parent", "child"]


# ---------------------------------------------------------------------------
# 12. visualize_pose_3d.py
# ---------------------------------------------------------------------------


def test_visualize_pose_3d_agg_before_pyplot_and_zero_azim() -> None:
    import matplotlib.pyplot as plt

    import video_analysis.visualize_pose_3d as mod

    src = Path(mod.__file__).read_text(encoding="utf-8")
    assert src.index('matplotlib.use("Agg")') < src.index("import matplotlib.pyplot")

    frame_df = pd.DataFrame(
        [
            {
                "frame_idx": 0,
                "track_id": 0,
                "keypoint_name": "kp_000",
                "x_m": 100.0,
                "y_m": 200.0,
                "z_m": 0.0,
                "keypoint_confidence": 0.9,
            }
        ]
    )
    limits = compute_axis_limits(frame_df)
    cfg = Visualize3DConfig(pose_csv="x.csv", output_dir="y", azim=-60.0)
    fig = _render_frame_3d(frame_df, 0, limits, cfg, azim_override=0.0)
    try:
        assert fig.axes[0].azim == pytest.approx(0.0)
    finally:
        plt.close(fig)

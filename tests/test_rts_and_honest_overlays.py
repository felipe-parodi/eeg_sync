"""Pure-CPU regression tests for PR 1: RTS P0 fixes, honest overlays, 3D viz, gaze snapshots, schema, and portal wiring.

Runs with zero torch/transformers imports so CPU CI exercises 100% of this module.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from portal.jobs import (
    PortalJobConfig,
    SessionBlock,
    build_phase2_steps,
    build_results_readme,
)
from video_analysis.gaze_snapshots import (
    build_arg_parser as gaze_snapshots_arg_parser,
)
from video_analysis.gaze_snapshots import (
    draw_gaze_overlay,
)
from video_analysis.visualize_pose_3d import (
    Visualize3DConfig,
    _render_frame_3d,
    compute_axis_limits,
    render_pose_3d,
)
from video_analysis.visualize_pose_3d import (
    build_arg_parser as viz3d_arg_parser,
)
from video_analysis.visualize_pose_tracks import (
    _load_frames_from_csv,
    draw_person_pose,
    region_visibility_thresholds,
)
from video_analysis.visualize_pose_tracks import (
    build_arg_parser as viz2d_arg_parser,
)
from video_inference.close_contact import (
    DEFAULT_RTS_MAX_BRIDGE_S,
    DEFAULT_RTS_MIN_CONF,
    rts_kalman_smooth_joint,
    rts_smooth_keypoints,
    smooth_pose_table_rts,
)
from video_inference.schema import (
    VALID_VIS_STATES,
    validate_pose_3d,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _build_rigid_person_sequence(
    n_frames: int,
    *,
    x0: float = 200.0,
    vx: float = 2.0,
    y0: float = 200.0,
    conf: float = 0.90,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(kps, boxes)`` shaped ``(T, 1, 17, 3)`` and ``(T, 1, 4)``."""
    offsets = {
        0: (0, -60),
        1: (-5, -65),
        2: (5, -65),
        3: (-10, -60),
        4: (10, -60),
        5: (-20, -30),
        6: (20, -30),
        7: (-30, 0),
        8: (30, 0),
        9: (-35, 30),
        10: (35, 30),
        11: (-15, 25),
        12: (15, 25),
        13: (-18, 60),
        14: (18, 60),
        15: (-18, 95),
        16: (18, 95),
    }
    kps = np.zeros((n_frames, 1, 17, 3), dtype=np.float32)
    boxes = np.zeros((n_frames, 1, 4), dtype=np.float32)
    for t in range(n_frames):
        cx = x0 + vx * t
        for k, (dx, dy) in offsets.items():
            kps[t, 0, k] = [cx + dx, y0 + dy, conf]
        boxes[t, 0] = [cx - 50.0, y0 - 80.0, cx + 50.0, y0 + 110.0]
    return kps, boxes


# ---------------------------------------------------------------------------
# 1. Urgent P0 RTS fixes (close_contact.py)
# ---------------------------------------------------------------------------


def test_rts_never_boosts_low_confidence_or_coasts_long_occlusions() -> None:
    """RTS must never promote 0.02 -> 0.35 and must never coast across long occlusions."""
    assert DEFAULT_RTS_MIN_CONF == pytest.approx(0.30)
    assert DEFAULT_RTS_MAX_BRIDGE_S == pytest.approx(1.0)

    # 5 fps over 20 seconds (100 frames).
    n_frames = 100
    ts = np.arange(n_frames, dtype=np.float64) * 0.2
    kps, boxes = _build_rigid_person_sequence(n_frames, x0=150.0, vx=1.5)

    # Left ankle (kp 15): visible for t=0..10 (2 s) and t=85..99 (3 s),
    # occluded for 74 frames (~15 s >> 1.0 s) with raw conf=0.02 and distinct coords.
    orig_occ_xy = np.stack(
        [np.full(74, 333.0, dtype=np.float32), np.full(74, 444.0, dtype=np.float32)],
        axis=1,
    )
    kps[11:85, 0, 15, :2] = orig_occ_xy
    kps[11:85, 0, 15, 2] = 0.02

    # Right ankle (kp 16): short 3-frame interior occlusion (0.6 s <= 1.0 s) at t=40..42
    # flanked by many valid frames on both sides, with wild occluded coords.
    true_short_xy = kps[40:43, 0, 16, :2].copy()
    kps[40:43, 0, 16, :2] = [900.0, 900.0]
    kps[40:43, 0, 16, 2] = 0.02

    # Wrist (kp 9): 1-frame high-conf velocity outlier at t=25.
    true_wrist_xy = kps[25, 0, 9, :2].copy()
    kps[25, 0, 9, :2] = [800.0, 20.0]
    kps[25, 0, 9, 2] = 0.90

    sm, stats = rts_smooth_keypoints(kps, boxes=boxes, timestamps_s=ts)

    # Long occlusion (kp 15): NEVER boosted to 0.35 and coords completely untouched.
    assert float(sm[11:85, 0, 15, 2].max()) == pytest.approx(0.02, abs=1e-6)
    assert np.allclose(sm[11:85, 0, 15, :2], orig_occ_xy, atol=1e-5)

    # Short <=1.0 s bridge (kp 16): coords smoothly bridged AND conf stays 0.02 (< 0.30)!
    assert (
        float(np.linalg.norm(sm[40:43, 0, 16, :2] - true_short_xy, axis=1).max()) < 3.0
    )
    assert float(sm[40:43, 0, 16, 2].max()) == pytest.approx(0.02, abs=1e-6)

    # Velocity outlier bridged cleanly AND confidence capped strictly < 0.30.
    assert stats["vel_outliers"] >= 1
    assert float(np.linalg.norm(sm[25, 0, 9, :2] - true_wrist_xy)) < 5.0
    assert float(sm[25, 0, 9, 2]) < 0.30


def test_rts_splits_on_inter_block_time_and_frame_gaps() -> None:
    """Block/exclusion gaps split RTS independently so blocks never bleed or trigger vel spikes."""
    # Block 1: t = 0.0..2.8 (15 frames) at x ~ 120; Block 2: t = 180.0..182.8 (15 frames) at x ~ 620.
    n_block = 15
    kps1, boxes1 = _build_rigid_person_sequence(n_block, x0=120.0, vx=1.0)
    kps2, boxes2 = _build_rigid_person_sequence(n_block, x0=620.0, vx=-1.0)
    kps = np.concatenate([kps1, kps2], axis=0)
    boxes = np.concatenate([boxes1, boxes2], axis=0)
    ts1 = np.arange(n_block, dtype=np.float64) * 0.2
    ts2 = 180.0 + np.arange(n_block, dtype=np.float64) * 0.2
    ts = np.concatenate([ts1, ts2])

    sm_joint, stats_joint = rts_smooth_keypoints(kps, boxes=boxes, timestamps_s=ts)
    sm_b1, _ = rts_smooth_keypoints(kps1, boxes=boxes1, timestamps_s=ts1)
    sm_b2, _ = rts_smooth_keypoints(kps2, boxes=boxes2, timestamps_s=ts2)

    # Zero false velocity outliers across the 180 s block boundary!
    assert stats_joint["vel_outliers"] == 0
    # Smoothed outputs match independent per-block smoothing bit-for-bit.
    assert np.allclose(sm_joint[:n_block], sm_b1, atol=1e-5)
    assert np.allclose(sm_joint[n_block:], sm_b2, atol=1e-5)

    # Direct rts_kalman_smooth_joint also splits on frame_idx gaps > 1 when timestamps_s is None.
    obs_xy = np.concatenate([kps1[:, 0, 0, :2], kps2[:, 0, 0, :2]], axis=0)
    obs_conf = np.full(2 * n_block, 0.9, dtype=np.float64)
    valid = np.ones(2 * n_block, dtype=bool)
    fidx = np.concatenate([np.arange(n_block), 1000 + np.arange(n_block)])

    sm_fidx = rts_kalman_smooth_joint(obs_xy, obs_conf, valid, frame_indices=fidx)
    sm_ref1 = rts_kalman_smooth_joint(
        obs_xy[:n_block], obs_conf[:n_block], valid[:n_block]
    )
    sm_ref2 = rts_kalman_smooth_joint(
        obs_xy[n_block:], obs_conf[n_block:], valid[n_block:]
    )
    assert np.allclose(sm_fidx[:n_block], sm_ref1, atol=1e-5)
    assert np.allclose(sm_fidx[n_block:], sm_ref2, atol=1e-5)


def test_rts_caps_bridge_duration_clamps_to_bbox_and_checks_flanks() -> None:
    """Bridging requires gap <= max_bridge_s, >=2 valid frames per side, and clamps to bbox+margin."""
    n_frames = 40
    ts = np.arange(n_frames, dtype=np.float64) * 0.2
    kps, boxes = _build_rigid_person_sequence(n_frames, x0=200.0, vx=0.0)

    # kp 13: 5-frame gap (1.0 s == max_bridge_s) flanked by >=2 valid frames -> BRIDGED!
    kps[15:20, 0, 13, :2] = [800.0, 800.0]
    kps[15:20, 0, 13, 2] = 0.05

    # kp 14: 6-frame gap (1.2 s > max_bridge_s) -> NOT bridged (coords untouched!).
    kps[15:21, 0, 14, :2] = [777.0, 666.0]
    kps[15:21, 0, 14, 2] = 0.05

    # kp 15: 1-frame gap with only 1 valid frame on left (t=0 valid, t=1 invalid, t=2..39 valid) -> NOT bridged!
    kps[1, 0, 15, :2] = [555.0, 444.0]
    kps[1, 0, 15, 2] = 0.05

    # kp 16: short 1-frame gap inside narrow bbox -> bridged point clamped to bbox + 5% margin.
    # Tight box on t=20 is [190, 250, 210, 270] (w=20, h=20, 5% margin=1 px -> [189..211, 249..271]).
    kps[:, 0, 16, 0] = 200.0
    kps[:, 0, 16, 1] = 295.0  # outside tight box y=271 on t=20
    kps[20, 0, 16, 2] = 0.05
    boxes[20, 0] = [190.0, 250.0, 210.0, 270.0]

    sm, _ = rts_smooth_keypoints(kps, boxes=boxes, timestamps_s=ts, max_bridge_s=1.0)

    # kp 13 (1.0 s gap) bridged back near x=182, y=260; conf kept at 0.05.
    assert float(abs(sm[17, 0, 13, 0] - 182.0)) < 5.0
    assert float(sm[17, 0, 13, 2]) == pytest.approx(0.05, abs=1e-6)

    # kp 14 (1.2 s gap) left completely untouched.
    assert np.allclose(sm[15:21, 0, 14, :2], [777.0, 666.0], atol=1e-5)
    assert float(sm[15:21, 0, 14, 2].max()) == pytest.approx(0.05, abs=1e-6)

    # kp 15 (only 1 valid frame on left) left completely untouched.
    assert np.allclose(sm[1, 0, 15, :2], [555.0, 444.0], atol=1e-5)

    # kp 16 clamped to tight box + 5% margin (y <= 271.0).
    assert 189.0 - 1e-3 <= float(sm[20, 0, 16, 0]) <= 211.0 + 1e-3
    assert 249.0 - 1e-3 <= float(sm[20, 0, 16, 1]) <= 271.0 + 1e-3


def test_smooth_pose_table_rts_reads_visibility_score_and_preserves_additive_cols() -> (
    None
):
    """smooth_pose_table_rts uses visibility_score when present and preserves additive columns."""
    rows = []
    for f in range(12):
        ts = f * 0.2
        for k in range(17):
            # kp_015 has high raw conf=0.85 on t=5, but visibility_score=0.05 (occluded!)
            # with a wild jump that must be bridged when gated by visibility_score.
            is_occ = f == 5 and k == 15
            rows.append(
                {
                    "frame_idx": f,
                    "timestamp_s": ts,
                    "track_id": 0,
                    "track_label": "parent",
                    "keypoint_name": f"kp_{k:03d}",
                    "x_m": 650.0 if is_occ else 150.0 + float(k),
                    "y_m": 100.0 + 5.0 * float(k),
                    "z_m": 0.0,
                    "keypoint_confidence": 0.85,
                    "visibility_score": 0.05 if is_occ else 0.88,
                    "vis_state": "occluded" if is_occ else "visible",
                    "raw_keypoint_confidence": 0.85,
                }
            )
    pose_df = pd.DataFrame(rows)
    out, _ = smooth_pose_table_rts(pose_df)

    # All additive columns preserved with identical values.
    for col in ("visibility_score", "vis_state", "raw_keypoint_confidence"):
        assert col in out.columns
        assert out[col].tolist() == pose_df[col].tolist()

    # Frame 5 kp_015 was gated via visibility_score=0.05 < 0.30 and bridged near 165.0!
    row_occ = out[(out["frame_idx"] == 5) & (out["keypoint_name"] == "kp_015")].iloc[0]
    assert abs(float(row_occ["x_m"]) - 165.0) < 5.0
    assert float(row_occ["keypoint_confidence"]) < 0.30


# ---------------------------------------------------------------------------
# 2. Visually honest 2D overlays (visualize_pose_tracks.py)
# ---------------------------------------------------------------------------


def _make_standing_person(
    *,
    lower_conf: float = 0.15,
    lower_vis: float | None = None,
    lower_filled: bool = False,
    lower_state: str | None = None,
    track_interpolated: bool = False,
) -> dict[str, object]:
    """Build a single COCO-17 person dict on a 300x300 canvas."""
    coords = [
        (150, 40),  # 0 nose
        (145, 36),  # 1 leye
        (155, 36),  # 2 reye
        (138, 40),  # 3 lear
        (162, 40),  # 4 rear
        (125, 80),  # 5 lsho
        (175, 80),  # 6 rsho
        (110, 120),  # 7 lelb
        (190, 120),  # 8 relb
        (100, 155),  # 9 lwri
        (200, 155),  # 10 rwri
        (132, 150),  # 11 lhip
        (168, 150),  # 12 rhip
        (132, 210),  # 13 lkne
        (168, 210),  # 14 rkne
        (132, 270),  # 15 lank
        (168, 270),  # 16 rank
    ]
    kps = []
    vis_scores = []
    vis_states = []
    for k, (x, y) in enumerate(coords):
        is_lower = k >= 13
        c = lower_conf if is_lower else 0.90
        f = lower_filled if is_lower else False
        kps.append([x, y, 0.0, c, f])
        if lower_vis is not None:
            vis_scores.append(lower_vis if is_lower else 0.90)
        if lower_state is not None:
            vis_states.append(lower_state if is_lower else "visible")

    person: dict[str, object] = {
        "track_id": 0,
        "track_label": "parent",
        "bbox_xyxy": [90, 30, 210, 285],
        "interpolated": track_interpolated,
        "keypoints_3d": kps,
    }
    if lower_vis is not None:
        person["visibility_scores"] = vis_scores
    if lower_state is not None:
        person["vis_states"] = vis_states
    return person


def test_clean_mode_hides_occluded_lower_body_and_debug_shows_faint_dashed() -> None:
    assert region_visibility_thresholds(0) == (0.25, 0.55)
    assert region_visibility_thresholds(9) == (0.30, 0.60)
    assert region_visibility_thresholds(15) == (0.40, 0.70)

    person = _make_standing_person(lower_conf=0.15)

    # Clean mode: upper body drawn; occluded knees/ankles & shins completely undrawn.
    img_clean = np.zeros((300, 300, 3), dtype=np.uint8)
    draw_person_pose(img_clean, person, visibility_mode="clean", draw_bbox=False)
    assert int(img_clean[40, 150].sum()) > 0  # nose visible
    assert int(img_clean[80, 150].sum()) > 0  # shoulder bone visible
    # Region around shins/ankles (y=200..280, x=120..180) must be completely empty!
    assert int(img_clean[200:280, 120:180].sum()) == 0

    # Debug mode: upper body drawn PLUS occluded lower body rendered faint dashed + hollow rings.
    img_debug = np.zeros((300, 300, 3), dtype=np.uint8)
    draw_person_pose(img_debug, person, visibility_mode="debug", draw_bbox=False)
    # Shin line (x=132, y=215..265) has faint painted dashes AND unpainted gaps.
    shin_col = img_debug[215:265, 132].sum(axis=1)
    assert (shin_col > 0).any()
    assert (shin_col == 0).any()  # dashed gaps
    # Faint alpha ~0.25 -> max channel intensity <= 90 (vs 255 for full solid).
    assert int(img_debug[215:265, 132].max()) <= 90
    # Hollow ring at ankle (132, 270): center pixel untouched, ring perimeter faintly painted.
    assert int(img_debug[270, 132].sum()) == 0
    assert int(img_debug[267:274, 129:136].sum()) > 0


def test_visibility_score_hysteresis_dashed_bbox_and_label_pill() -> None:
    # visibility_score overrides raw keypoint_confidence in clean mode.
    person_vs = _make_standing_person(lower_conf=0.92, lower_vis=0.10)
    img_vs = np.zeros((300, 300, 3), dtype=np.uint8)
    draw_person_pose(img_vs, person_vs, visibility_mode="clean", draw_bbox=False)
    assert int(img_vs[200:280, 120:180].sum()) == 0

    # 1-frame render hysteresis on knee (kp_13: v_min=0.40, enter=0.44, exit=0.36).
    state: dict[tuple[int, int], bool] = {}
    scores_seq = [0.50, 0.38, 0.35, 0.42, 0.45]
    expected_vis = [True, True, False, False, True]
    for score, exp in zip(scores_seq, expected_vis):
        p = _make_standing_person(lower_conf=score)
        canvas = np.zeros((300, 300, 3), dtype=np.uint8)
        draw_person_pose(
            canvas, p, visibility_mode="clean", draw_bbox=False, visibility_state=state
        )
        assert state[(0, 13)] is exp
        knee_painted = int(canvas[210, 132].sum()) > 0
        assert knee_painted is exp

    # Interpolated track row renders a dashed bounding box; white background darkened by label pill.
    p_interp_box = _make_standing_person(lower_conf=0.90, track_interpolated=True)
    img_box = np.zeros((300, 300, 3), dtype=np.uint8)
    draw_person_pose(img_box, p_interp_box, visibility_mode="clean", draw_bbox=True)
    top_edge = img_box[30, 95:205].sum(axis=1)
    bottom_edge = img_box[285, 95:205].sum(axis=1)
    assert (top_edge > 0).any() and (top_edge == 0).any()
    assert (bottom_edge > 0).any() and (bottom_edge == 0).any()

    # Label pill darkens a bright white background behind the track label.
    img_white = np.full((300, 300, 3), 255, dtype=np.uint8)
    draw_person_pose(
        img_white,
        _make_standing_person(lower_conf=0.90, track_interpolated=False),
        visibility_mode="clean",
        draw_bbox=True,
    )
    # Pill sits above y1=30 (y=4..28, x=90..180); pixels must be significantly darker than 255.
    assert int(img_white[4:28, 90:180].min()) < 120

    # Interpolated joint (vis_state="inferred" or legacy filled=True) draws dashed bone + hollow dot;
    # vis_state="occluded" stays hidden even when interpolated=True.
    p_bridged = _make_standing_person(
        lower_conf=0.0, lower_filled=True, lower_state="inferred"
    )
    img_br = np.zeros((300, 300, 3), dtype=np.uint8)
    draw_person_pose(img_br, p_bridged, visibility_mode="clean", draw_bbox=False)
    assert int(img_br[270, 132].sum()) == 0  # hollow center
    assert int(img_br[267:274, 129:136].sum()) > 0  # hollow ring
    shin_br = img_br[215:265, 132].sum(axis=1)
    assert (shin_br > 0).any() and (shin_br == 0).any()

    p_occ_interp = _make_standing_person(
        lower_conf=0.0, lower_filled=True, lower_state="occluded"
    )
    img_occ_i = np.zeros((300, 300, 3), dtype=np.uint8)
    draw_person_pose(img_occ_i, p_occ_interp, visibility_mode="clean", draw_bbox=False)
    assert int(img_occ_i[200:280, 120:180].sum()) == 0

    # CLI flags parse properly.
    parser = viz2d_arg_parser()
    a_default = parser.parse_args(["--camera-dir", "c", "--output-video", "o.mp4"])
    assert a_default.visibility_mode == "clean"
    assert a_default.show_occluded is False
    assert a_default.keypoint_conf_thresh is None
    a_debug = parser.parse_args(
        ["--camera-dir", "c", "--output-video", "o.mp4", "--show-occluded"]
    )
    assert a_debug.show_occluded is True
    a_zero = parser.parse_args(
        [
            "--camera-dir",
            "c",
            "--output-video",
            "o.mp4",
            "--keypoint-conf-thresh",
            "0.0",
        ]
    )
    assert a_zero.keypoint_conf_thresh == 0.0


def test_load_frames_from_csv_carries_visibility_columns_and_track_interpolated(
    tmp_path: Path,
) -> None:
    frames_dir = tmp_path / "frames"
    frames_dir.mkdir()
    pd.DataFrame(
        [{"frame_idx": 0, "timestamp_s": 0.0, "image_name": "frame_000001.jpg"}]
    ).to_csv(frames_dir / "frame_index.csv", index=False)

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
                "bbox_x2": 100.0,
                "bbox_y2": 200.0,
                "track_confidence": 0.9,
                "interpolated": True,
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
                "keypoint_name": "kp_015",
                "x_m": 40.0,
                "y_m": 190.0,
                "z_m": 0.0,
                "keypoint_confidence": 0.85,
                "visibility_score": 0.12,
                "vis_state": "occluded",
                "interpolated": False,
            }
        ]
    ).to_csv(pose_path, index=False)

    frames = _load_frames_from_csv(pose_path, tracks_path, frames_dir)
    person = frames[0]["persons"][0]
    assert person["interpolated"] is True
    assert person["visibility_scores"][15] == pytest.approx(0.12)
    assert person["vis_states"][15] == "occluded"


# ---------------------------------------------------------------------------
# 3. 3D visualization (visualize_pose_3d.py)
# ---------------------------------------------------------------------------


def test_visualize_pose_3d_nan_conf_outlier_axes_and_video_fallback(
    tmp_path: Path,
) -> None:
    rows = []
    for f in range(3):
        for k in range(17):
            rows.append(
                {
                    "frame_idx": f,
                    "timestamp_s": f * 0.2,
                    "track_id": 0,
                    "track_label": "parent",
                    "keypoint_name": f"kp_{k:03d}",
                    "x_m": 100.0 + float(k) * 5.0,
                    "y_m": 150.0 + float(k) * 6.0,
                    "z_m": 0.1 * float(k),
                    "keypoint_confidence": 0.85 if k < 13 else 0.05,
                    "interpolated": k in (7, 9),
                }
            )
    # Inject NaN confidence, NaN coordinates, and a huge low-confidence outlier.
    rows.append(
        {
            "frame_idx": 0,
            "timestamp_s": 0.0,
            "track_id": 1,
            "track_label": "child",
            "keypoint_name": "kp_000",
            "x_m": 99999.0,
            "y_m": 99999.0,
            "z_m": 5000.0,
            "keypoint_confidence": 0.05,
            "interpolated": False,
        }
    )
    rows.append(
        {
            "frame_idx": 0,
            "timestamp_s": 0.0,
            "track_id": 1,
            "track_label": "child",
            "keypoint_name": "kp_001",
            "x_m": 50000.0,
            "y_m": 50000.0,
            "z_m": 1000.0,
            "keypoint_confidence": float("nan"),
            "interpolated": False,
        }
    )
    rows.append(
        {
            "frame_idx": 0,
            "timestamp_s": 0.0,
            "track_id": 1,
            "track_label": "child",
            "keypoint_name": "kp_002",
            "x_m": float("nan"),
            "y_m": 200.0,
            "z_m": 0.0,
            "keypoint_confidence": 0.95,
            "interpolated": False,
        }
    )
    df = pd.DataFrame(rows)
    limits = compute_axis_limits(df, keypoint_conf_thresh=0.2)
    assert limits["x"][1] < 500.0
    assert limits["y"][1] < 500.0
    assert limits["z"][1] < 10.0

    # Render frame 0 in default mode: NaN conf never bypasses, occluded edges hidden,
    # interpolated edges dashed.
    cfg_clean = Visualize3DConfig(
        pose_csv=str(tmp_path / "p.csv"),
        output_dir=str(tmp_path / "out"),
        keypoint_conf_thresh=0.2,
        show_occluded=False,
    )
    fig_clean = _render_frame_3d(df[df["frame_idx"] == 0], 0, limits, cfg_clean)
    ax_clean = fig_clean.axes[0]
    styles_clean = [line.get_linestyle() for line in ax_clean.lines]
    assert "--" in styles_clean
    assert ":" not in styles_clean
    plt.close(fig_clean)

    # Render frame 0 with show_occluded=True: occluded edges appear as faint dotted lines.
    cfg_debug = Visualize3DConfig(
        pose_csv=str(tmp_path / "p.csv"),
        output_dir=str(tmp_path / "out"),
        keypoint_conf_thresh=0.2,
        show_occluded=True,
    )
    fig_debug = _render_frame_3d(df[df["frame_idx"] == 0], 0, limits, cfg_debug)
    ax_debug = fig_debug.axes[0]
    dotted = [line for line in ax_debug.lines if line.get_linestyle() == ":"]
    assert len(dotted) > 0
    assert all(line.get_alpha() == pytest.approx(0.25) for line in dotted)
    plt.close(fig_debug)

    # Video output with mp4v fallback when ffmpeg is absent.
    csv_path = tmp_path / "pose_3d.csv"
    df.to_csv(csv_path, index=False)
    out_mp4 = tmp_path / "pose3d_fb.mp4"
    with patch("video_analysis.visualize_pose_tracks.shutil.which", return_value=None):
        summary = render_pose_3d(
            Visualize3DConfig(
                pose_csv=str(csv_path),
                output_dir=str(tmp_path / "snaps"),
                output_video=str(out_mp4),
                output_fps=5.0,
            )
        )
    assert summary["codec"] == "mp4v"
    assert out_mp4.exists() and out_mp4.stat().st_size > 0

    args = viz3d_arg_parser().parse_args(
        ["--pose-csv", "p.csv", "--output-dir", "o", "--show-occluded"]
    )
    assert args.show_occluded is True


# ---------------------------------------------------------------------------
# 4. Gaze snapshots (gaze_snapshots.py)
# ---------------------------------------------------------------------------


def test_gaze_snapshots_gates_low_inout_and_dashes_fallback_head_box() -> None:
    img = np.zeros((240, 320, 3), dtype=np.uint8)
    head_rows = pd.DataFrame(
        [
            {
                "track_id": 0,
                "head_x1": 0.1,
                "head_y1": 0.1,
                "head_x2": 0.25,
                "head_y2": 0.3,
                "head_source": "body_bbox_fallback",
            }
        ]
    )
    gaze_low = pd.DataFrame(
        [{"track_id": 0, "gaze_peak_x": 0.8, "gaze_peak_y": 0.8, "inout_score": 0.20}]
    )

    # Default (show_occluded=False): low inout omits solid gaze arrow/target at (256, 192)
    # and draws muted "out of view" pill near head box; fallback head box is dashed.
    out_clean = draw_gaze_overlay(img, gaze_low, head_rows, 320, 240)
    assert (
        int(out_clean[180:205, 245:270].sum()) == 0
    )  # no target bulls-eye or arrow tip
    # Dashed top edge of fallback head box (y=24, x=32..80) has painted dashes AND unpainted gaps.
    top_edge = out_clean[24, 34:78].sum(axis=1)
    assert (top_edge > 0).any() and (top_edge == 0).any()
    # Muted pill region right of head box (x=82..240, y=20..46) has non-zero painted pill text.
    assert int(out_clean[20:48, 82:240].sum()) > 0

    # show_occluded=True: draws faint dashed arrow/ring reaching (256, 192).
    out_debug = draw_gaze_overlay(
        img, gaze_low, head_rows, 320, 240, show_occluded=True
    )
    assert int(out_debug[180:205, 245:270].sum()) > 0
    assert int(out_debug[180:205, 245:270].max()) <= 90

    # High inout (>= 0.5) draws full-intensity solid arrow + bulls-eye; keypoints head box is solid.
    head_kp = head_rows.assign(head_source="keypoints")
    gaze_high = gaze_low.assign(inout_score=0.85)
    out_high = draw_gaze_overlay(img, gaze_high, head_kp, 320, 240)
    assert int(out_high[192, 256].max()) >= 200
    assert (out_high[24, 34:78].sum(axis=1) > 0).all()

    snap_args = gaze_snapshots_arg_parser().parse_args(
        ["--camera-dir", "cam", "--session-config", "cfg.json", "--show-occluded"]
    )
    assert snap_args.show_occluded is True


# ---------------------------------------------------------------------------
# 5. Schema validation (schema.py)
# ---------------------------------------------------------------------------


def _base_pose_df() -> pd.DataFrame:
    rows = []
    for f in range(2):
        for tid, lbl in ((0, "parent"), (1, "child")):
            rows.append(
                {
                    "frame_idx": f,
                    "timestamp_s": f * 0.2,
                    "track_id": tid,
                    "track_label": lbl,
                    "keypoint_name": "kp_000",
                    "x_m": 100.0 + tid * 50.0,
                    "y_m": 120.0,
                    "z_m": 0.0,
                    "keypoint_confidence": 0.9,
                }
            )
    return pd.DataFrame(rows)


def test_schema_validate_pose_3d_optional_visibility_columns() -> None:
    # Legacy 9-column table stays 100% valid.
    legacy = _base_pose_df()
    assert validate_pose_3d(legacy) == []

    # Valid additive visibility columns pass cleanly.
    valid_ext = legacy.copy()
    valid_ext["visibility_score"] = [0.95, 0.40, 0.05, 0.0]
    valid_ext["raw_keypoint_confidence"] = [0.95, 0.60, 0.20, 0.10]
    valid_ext["vis_state"] = ["visible", "inferred", "occluded", "out_of_frame"]
    assert set(valid_ext["vis_state"]) == set(VALID_VIS_STATES)
    assert validate_pose_3d(valid_ext) == []

    # Out-of-range visibility_score rejected.
    bad_vis = valid_ext.copy()
    bad_vis.loc[0, "visibility_score"] = 1.25
    errs = validate_pose_3d(bad_vis)
    assert any("visibility_score must be in [0, 1]" in e for e in errs)

    # Non-finite visibility_score rejected.
    bad_vis_inf = valid_ext.copy()
    bad_vis_inf.loc[0, "visibility_score"] = float("inf")
    errs_inf = validate_pose_3d(bad_vis_inf)
    assert any("visibility_score must be finite" in e for e in errs_inf)

    # Out-of-range raw_keypoint_confidence rejected.
    bad_raw = valid_ext.copy()
    bad_raw.loc[1, "raw_keypoint_confidence"] = -0.1
    errs_raw = validate_pose_3d(bad_raw)
    assert any("raw_keypoint_confidence must be in [0, 1]" in e for e in errs_raw)

    # Invalid vis_state value rejected.
    bad_state = valid_ext.copy()
    bad_state.loc[0, "vis_state"] = "guessed"
    errs_state = validate_pose_3d(bad_state)
    assert any("vis_state contains invalid value" in e for e in errs_state)


# ---------------------------------------------------------------------------
# 6. Portal jobs wiring & README wording (portal/jobs.py)
# ---------------------------------------------------------------------------


def test_portal_phase2_close_contact_writes_rts_cpu_step_and_readme_wording(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("PORTAL_CV26_ENABLED", raising=False)
    repo_root = tmp_path / "repo"
    models = repo_root / "models" / "hf_models"
    (models / "awiros-person-head").mkdir(parents=True)
    (models / "sam2.1-hiera-large").mkdir(parents=True)
    (models / "vitpose-plus-large").mkdir(parents=True)

    output_root = tmp_path / "output"
    job_dir = tmp_path / "job"
    cfg = PortalJobConfig(
        job_id="job-rts",
        session_id="P202",
        video_a=tmp_path / "camera_a.mp4",
        video_b=None,
        job_dir=job_dir,
        output_root=output_root,
        session_config_path=job_dir / "session_config.json",
        blocks=[SessionBlock(name="free_play", start_s=0.0, end_s=60.0)],
    )
    cache = cfg.session_output_dir / "camera_a" / "intermediate" / "detections.npz"
    cache.parent.mkdir(parents=True)
    cache.write_bytes(b"npz")

    steps = build_phase2_steps(cfg, repo_root=repo_root)
    by_name = {s.name: s for s in steps}

    cc = by_name["close contact camera_a"]
    assert cc.gpu_heavy is False
    out_idx = cc.argv.index("--pose-output")
    assert cc.argv[out_idx + 1] == "pose_3d_rts.csv"
    in_idx = cc.argv.index("--pose-input")
    assert cc.argv[in_idx + 1] == "pose_3d_refined.csv"

    vis = by_name["score visibility camera_a"]
    vis_in_idx = vis.argv.index("--pose-input")
    assert vis.argv[vis_in_idx + 1] == "pose_3d_rts.csv"
    assert vis.argv[vis.argv.index("--output") + 1] == "pose_3d_vis.csv"

    interp = by_name["interpolate tracks camera_a"]
    interp_in_idx = interp.argv.index("--pose-input")
    assert interp.argv[interp_in_idx + 1] == "pose_3d_vis.csv"

    readme = build_results_readme(cfg)
    assert "left undrawn" in readme
    assert "dashed" in readme
    assert "muted" in readme
    assert "Every keypoint is drawn" not in readme


def test_rts_splits_on_whole_body_bbox_jump_zero_ringing() -> None:
    """Whole-body track jump (445 px swap) must split RTS with 0 px Gibbs ringing."""
    from video_inference.close_contact import rts_smooth_keypoints

    n_frames = 20
    kps = np.zeros((n_frames, 1, 17, 3), dtype=np.float32)
    boxes = np.zeros((n_frames, 1, 4), dtype=np.float32)
    present = np.ones((n_frames, 1), dtype=bool)
    ts = np.arange(n_frames, dtype=np.float64) * 0.2

    for t in range(n_frames):
        if t < 10:
            boxes[t, 0] = [574.0, 316.0, 700.0, 496.0]
            kps[t, 0, :, 0] = 615.0
            kps[t, 0, :, 1] = np.linspace(340.0, 480.0, 17)
        else:
            boxes[t, 0] = [129.0, 241.0, 365.0, 540.0]
            kps[t, 0, :, 0] = 206.5
            kps[t, 0, :, 1] = np.linspace(281.0, 520.0, 17)
        kps[t, 0, :, 2] = 0.95

    out, stats = rts_smooth_keypoints(
        kps, boxes=boxes, present=present, timestamps_s=ts
    )
    assert stats["vel_outliers"] == 0
    # Zero Gibbs ringing on either side of the 408 px discontinuity!
    np.testing.assert_allclose(out[:10, 0, 0, 0], 615.0, atol=0.5)
    np.testing.assert_allclose(out[10:, 0, 0, 0], 206.5, atol=0.5)


def test_rts_splits_on_whole_body_pose_jump_without_boxes() -> None:
    """Even without bounding boxes, a whole-body pose teleport must split RTS cleanly."""
    from video_inference.close_contact import rts_smooth_keypoints

    n_frames = 16
    kps = np.zeros((n_frames, 1, 17, 3), dtype=np.float32)
    ts = np.arange(n_frames, dtype=np.float64) * 0.2
    for t in range(n_frames):
        cx = 600.0 if t < 8 else 200.0
        kps[t, 0, :, 0] = cx
        kps[t, 0, :, 1] = np.linspace(150.0, 350.0, 17)
        kps[t, 0, :, 2] = 0.90

    out, stats = rts_smooth_keypoints(kps, boxes=None, timestamps_s=ts)
    assert stats["vel_outliers"] == 0
    np.testing.assert_allclose(out[:8, 0, 0, 0], 600.0, atol=0.5)
    np.testing.assert_allclose(out[8:, 0, 0, 0], 200.0, atol=0.5)

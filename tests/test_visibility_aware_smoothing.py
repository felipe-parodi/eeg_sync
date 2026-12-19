"""Tests for PR 3: visibility-aware interpolation and zero-bleed smoothing."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from video_analysis import interpolate as interpolate_mod
from video_analysis.interpolate import (
    InterpolationConfig,
    interpolate_camera_outputs,
    interpolate_pose_3d,
)
from video_analysis.temporal_smooth import (
    SmoothingConfig,
    infill_low_confidence_keypoints,
    smooth_camera_outputs,
    smooth_pose_3d,
)


def _pose_series(
    times: list[float],
    xs: list[float],
    confs: list[float],
    *,
    ys: list[float] | None = None,
    zs: list[float] | None = None,
    track_id: int = 0,
    keypoint_name: str = "kp_015",
    interpolated: list[bool] | None = None,
    visibility_score: list[float] | None = None,
    vis_state: list[str] | None = None,
    raw_keypoint_confidence: list[float] | None = None,
) -> pd.DataFrame:
    n = len(times)
    data: dict[str, object] = {
        "frame_idx": list(range(n)),
        "timestamp_s": times,
        "track_id": [track_id] * n,
        "track_label": ["child" if track_id == 1 else "parent"] * n,
        "keypoint_name": [keypoint_name] * n,
        "x_m": xs,
        "y_m": ys if ys is not None else [200.0] * n,
        "z_m": zs if zs is not None else [0.0] * n,
        "keypoint_confidence": confs,
    }
    if interpolated is not None:
        data["interpolated"] = interpolated
    if visibility_score is not None:
        data["visibility_score"] = visibility_score
    if vis_state is not None:
        data["vis_state"] = vis_state
    if raw_keypoint_confidence is not None:
        data["raw_keypoint_confidence"] = raw_keypoint_confidence
    return pd.DataFrame(data)


def _tracks_series(
    times: list[float],
    bbox_h: float = 200.0,
    track_id: int = 0,
) -> pd.DataFrame:
    n = len(times)
    return pd.DataFrame(
        {
            "frame_idx": list(range(n)),
            "timestamp_s": times,
            "track_id": [track_id] * n,
            "track_label": ["child" if track_id == 1 else "parent"] * n,
            "bbox_x1": [50.0] * n,
            "bbox_y1": [50.0] * n,
            "bbox_x2": [150.0] * n,
            "bbox_y2": [50.0 + bbox_h] * n,
            "track_confidence": [0.95] * n,
        }
    )


# ---------------------------------------------------------------------------
# 1. Zero-bleed visibility-weighted bidirectional EMA invariance
# ---------------------------------------------------------------------------


def test_zero_bleed_invariance_10000px_occluded_outlier() -> None:
    """Injecting a 10,000 px occluded outlier causes exact 0.0 px shift on all neighbors."""
    times = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2]
    # vis, bridged, vis, OCCLUDED (index 3), bridged, vis, vis
    base_xs = [100.0, 108.0, 110.0, 115.0, 122.0, 130.0, 135.0]
    base_ys = [200.0, 204.0, 206.0, 210.0, 214.0, 220.0, 224.0]
    confs = [0.9, 0.0, 0.85, 0.05, 0.0, 0.9, 0.9]
    interps = [False, True, False, False, True, False, False]

    clean = _pose_series(times, base_xs, confs, ys=base_ys, interpolated=interps)
    corrupted = _pose_series(
        times,
        [100.0, 108.0, 110.0, 10_115.0, 122.0, 130.0, 135.0],
        confs,
        ys=[200.0, 204.0, 206.0, 10_210.0, 214.0, 220.0, 224.0],
        interpolated=interps,
    )

    out_clean = smooth_pose_3d(clean, tau=0.25, conf_gate=0.3)
    out_corrupted = smooth_pose_3d(corrupted, tau=0.25, conf_gate=0.3)

    neighbor_idx = [0, 1, 2, 4, 5, 6]
    # Exact 0.0 px shift on every adjacent visible and bridged frame.
    np.testing.assert_array_equal(
        out_clean.loc[neighbor_idx, "x_m"].to_numpy(),
        out_corrupted.loc[neighbor_idx, "x_m"].to_numpy(),
    )
    np.testing.assert_array_equal(
        out_clean.loc[neighbor_idx, "y_m"].to_numpy(),
        out_corrupted.loc[neighbor_idx, "y_m"].to_numpy(),
    )
    # Visible frames pass through raw.
    assert out_corrupted.loc[0, "x_m"] == 100.0
    assert out_corrupted.loc[2, "x_m"] == 110.0
    assert out_corrupted.loc[5, "x_m"] == 130.0
    assert out_corrupted.loc[6, "x_m"] == 135.0
    # Bridged frames ARE smoothly filtered using valid neighbors only.
    assert out_corrupted.loc[1, "x_m"] != 108.0
    assert out_corrupted.loc[4, "x_m"] != 122.0
    # Un-infilled occluded frame stays untouched (no EMA drifting smear).
    assert out_corrupted.loc[3, "x_m"] == 10_115.0
    assert out_corrupted.loc[3, "y_m"] == 10_210.0


def test_zero_bleed_invariance_with_visibility_score_and_vis_state() -> None:
    """When visibility_score < conf_gate (even if YOLO conf is high), zero bleed holds."""
    times = [0.0, 0.2, 0.4, 0.6, 0.8]
    # Index 2 has stale high keypoint_confidence=0.85, but visibility_score=0.05!
    confs = [0.9, 0.0, 0.85, 0.0, 0.9]
    vis_scores = [0.9, 0.0, 0.05, 0.0, 0.9]
    vis_states = ["visible", "inferred", "occluded", "inferred", "visible"]
    interps = [False, True, False, True, False]

    clean = _pose_series(
        times,
        [100.0, 105.0, 110.0, 115.0, 120.0],
        confs,
        interpolated=interps,
        visibility_score=vis_scores,
        vis_state=vis_states,
        raw_keypoint_confidence=confs,
    )
    corrupted = clean.copy()
    corrupted.loc[2, "x_m"] = 10_000.0
    corrupted.loc[2, "y_m"] = -10_000.0

    out_clean = smooth_pose_3d(clean, tau=0.25, conf_gate=0.3)
    out_corrupted = smooth_pose_3d(corrupted, tau=0.25, conf_gate=0.3)

    for idx in [0, 1, 3, 4]:
        assert out_clean.loc[idx, "x_m"] == out_corrupted.loc[idx, "x_m"]
        assert out_clean.loc[idx, "y_m"] == out_corrupted.loc[idx, "y_m"]
    assert out_corrupted.loc[2, "x_m"] == 10_000.0
    assert out_corrupted.loc[2, "y_m"] == -10_000.0


def test_smooth_pose_3d_resets_across_default_1s_gap_and_jump_breaks() -> None:
    """Default max_gap=1.0 s and spatial jump breaks prevent cross-gap/teleport smear."""
    # Time gap of 1.4 s (> default max_gap=1.0 s) between frame 1 and frame 2.
    gap_df = _pose_series(
        times=[0.0, 0.2, 1.6, 1.8],
        xs=[10.0, 12.0, 40.0, 42.0],
        confs=[0.9, 0.0, 0.0, 0.9],
        interpolated=[False, True, True, False],
    )
    out_gap = smooth_pose_3d(gap_df, tau=0.5, conf_gate=0.3)
    # Frame 1 must only smooth with frame 0 (<= 12.0), never pulled toward 40.0.
    assert out_gap.loc[1, "x_m"] <= 12.0
    # Frame 2 must only smooth with frame 3 (>= 40.0), never pulled toward 12.0.
    assert out_gap.loc[2, "x_m"] >= 40.0

    # Abrupt 200 px teleport between frame 1 and frame 2 at 5 fps (dt=0.2 s).
    jump_df = _pose_series(
        times=[0.0, 0.2, 0.4, 0.6],
        xs=[10.0, 12.0, 212.0, 214.0],
        confs=[0.9, 0.0, 0.0, 0.9],
        interpolated=[False, True, True, False],
    )
    tracks = _tracks_series([0.0, 0.2, 0.4, 0.6], bbox_h=200.0)
    out_jump = smooth_pose_3d(jump_df, tau=0.5, conf_gate=0.3, tracks_df=tracks)
    assert out_jump.loc[1, "x_m"] <= 12.0
    assert out_jump.loc[2, "x_m"] >= 212.0


def test_smooth_pose_3d_treats_occluded_vis_state_as_zero_bleed_even_if_interpolated() -> (
    None
):
    """Occluded-endpoint rows from interpolate_pose_3d (interpolated=True, vis_state='occluded') do not bleed."""
    times = [0.0, 0.2, 0.4, 0.6, 0.8]
    clean = _pose_series(
        times,
        [100.0, 105.0, 110.0, 115.0, 120.0],
        [0.9, 0.0, 0.0, 0.0, 0.9],
        interpolated=[False, True, True, True, False],
        visibility_score=[0.9, 0.0, 0.0, 0.0, 0.9],
        vis_state=["visible", "inferred", "occluded", "inferred", "visible"],
    )
    corrupted = clean.copy()
    corrupted.loc[2, "x_m"] = 10_000.0

    out_clean = smooth_pose_3d(clean, tau=0.25, conf_gate=0.3)
    out_corrupted = smooth_pose_3d(corrupted, tau=0.25, conf_gate=0.3)

    for idx in [0, 1, 3, 4]:
        assert out_clean.loc[idx, "x_m"] == out_corrupted.loc[idx, "x_m"]
    assert out_corrupted.loc[2, "x_m"] == 10_000.0


# ---------------------------------------------------------------------------
# 2. Confidence inflation fix in infill_low_confidence_keypoints
# ---------------------------------------------------------------------------


def test_infill_never_upgrades_fill_confidence_zero_or_low_conf() -> None:
    """fill_confidence=0.0 and low conf (<0.05) are never upgraded to 0.299."""
    df = _pose_series(
        times=[0.0, 0.2, 0.4, 0.6, 0.8],
        xs=[100.0, 999.0, 999.0, 999.0, 140.0],
        confs=[0.9, 0.0, 0.04, 0.85, 0.9],
        interpolated=[False, True, False, False, False],
        visibility_score=[0.9, 0.0, 0.04, 0.05, 0.9],
        vis_state=["visible", "inferred", "occluded", "occluded", "visible"],
        raw_keypoint_confidence=[0.9, 0.0, 0.04, 0.85, 0.9],
    )
    out = infill_low_confidence_keypoints(df, conf_threshold=0.3, max_infill_run=3)

    # Coordinates linearly interpolated from 100 -> 140.
    np.testing.assert_allclose(
        out["x_m"].to_numpy(), [100.0, 110.0, 120.0, 130.0, 140.0]
    )
    # 0.0 stays 0.0; 0.04 stays 0.04; stale 0.85 (vis=0.05) capped strictly < 0.30.
    assert out.loc[1, "keypoint_confidence"] == 0.0
    assert out.loc[2, "keypoint_confidence"] == pytest.approx(0.04)
    assert out.loc[3, "keypoint_confidence"] == pytest.approx(0.299)
    assert out.loc[3, "keypoint_confidence"] < 0.30
    # visibility_score is also never inflated.
    assert out.loc[1, "visibility_score"] == 0.0
    assert out.loc[2, "visibility_score"] == pytest.approx(0.04)
    assert out.loc[3, "visibility_score"] == pytest.approx(0.05)
    # raw_keypoint_confidence stays untouched; vis_state becomes 'inferred'.
    assert list(out["raw_keypoint_confidence"]) == [0.9, 0.0, 0.04, 0.85, 0.9]
    assert list(out["vis_state"]) == [
        "visible",
        "inferred",
        "inferred",
        "inferred",
        "visible",
    ]
    assert list(out["interpolated"]) == [False, True, True, True, False]


# ---------------------------------------------------------------------------
# 3. Blip despiking, spatial displacement sanity, and edge-hold gating
# ---------------------------------------------------------------------------


def test_isolated_031_blip_inside_long_occlusion_does_not_stitch_phantom_bridges() -> (
    None
):
    """Isolated 1-frame 0.31 spike(s) inside a long occlusion must NOT bridge phantoms."""
    # Single wild 0.31 hallucination (x=280, +180 px jump) inside a 5-frame occlusion.
    times = [0.2 * i for i in range(9)]
    xs = [100.0, 100.0, 102.0, 104.0, 280.0, 106.0, 108.0, 100.0, 100.0]
    confs = [0.9, 0.9, 0.05, 0.05, 0.31, 0.05, 0.05, 0.9, 0.9]
    df = _pose_series(times, xs, confs)

    out = infill_low_confidence_keypoints(
        df, conf_threshold=0.3, max_infill_run=3, max_infill_gap_s=1.0
    )
    # Because blip at index 4 is demoted, indices 2..6 form a 5-frame occlusion (>3):
    # ZERO phantom bridges stitched!
    np.testing.assert_allclose(out["x_m"].to_numpy(), xs)
    assert not out["interpolated"].any()

    # Two wild 0.31 hallucinations (close to each other at x=280 and x=290, far from
    # real anchors at x=100) inside an 8-frame occlusion must ALSO not bridge each other.
    times2 = [0.2 * i for i in range(12)]
    xs2 = [
        100.0,
        100.0,
        102.0,
        104.0,
        280.0,
        105.0,
        106.0,
        290.0,
        107.0,
        108.0,
        100.0,
        100.0,
    ]
    confs2 = [0.9, 0.9, 0.05, 0.05, 0.31, 0.05, 0.05, 0.31, 0.05, 0.05, 0.9, 0.9]
    df2 = _pose_series(times2, xs2, confs2)

    out2 = infill_low_confidence_keypoints(
        df2, conf_threshold=0.3, max_infill_run=3, max_infill_gap_s=1.0
    )
    np.testing.assert_allclose(out2["x_m"].to_numpy(), xs2)
    assert not out2["interpolated"].any()


def test_infill_spatial_sanity_and_edge_hold_threshold() -> None:
    """Interior infill rejects teleports; 1-frame edge hold requires adjacent score >= 0.50."""
    # Teleport between endpoints: 100 -> 300 (200 px > 0.5 * 200 px and > 100 px).
    times = [0.0, 0.2, 0.4, 0.6, 0.8]
    tele_df = _pose_series(
        times,
        [100.0, 100.0, 500.0, 300.0, 300.0],
        [0.9, 0.9, 0.05, 0.9, 0.9],
    )
    tracks = _tracks_series(times, bbox_h=200.0)
    out_tele = infill_low_confidence_keypoints(
        tele_df, conf_threshold=0.3, max_infill_run=3, tracks_df=tracks
    )
    assert out_tele.loc[2, "x_m"] == 500.0
    assert not out_tele["interpolated"].any()

    # Scale-aware check: bbox_h=160 -> max_disp = 80 px; 95 px jump rejected, 50 px allowed.
    tracks_small = _tracks_series(times, bbox_h=160.0)
    jump_95 = _pose_series(
        times, [100.0, 100.0, 500.0, 195.0, 195.0], [0.9, 0.9, 0.05, 0.9, 0.9]
    )
    out_95 = infill_low_confidence_keypoints(
        jump_95, conf_threshold=0.3, max_infill_run=3, tracks_df=tracks_small
    )
    assert out_95.loc[2, "x_m"] == 500.0
    assert not out_95["interpolated"].any()

    jump_50 = _pose_series(
        times, [100.0, 100.0, 500.0, 150.0, 150.0], [0.9, 0.9, 0.05, 0.9, 0.9]
    )
    out_50 = infill_low_confidence_keypoints(
        jump_50, conf_threshold=0.3, max_infill_run=3, tracks_df=tracks_small
    )
    assert out_50.loc[2, "x_m"] == pytest.approx(125.0)
    assert bool(out_50.loc[2, "interpolated"]) is True

    # 1-frame boundary edge hold: rejected when adjacent frame has weak 0.31 score,
    # allowed when adjacent frame has strong 0.60 score.
    weak_edge = _pose_series(
        [0.0, 0.2, 0.4],
        [500.0, 100.0, 102.0],
        [0.05, 0.31, 0.9],
    )
    out_weak = infill_low_confidence_keypoints(
        weak_edge, conf_threshold=0.3, max_infill_run=3
    )
    assert out_weak.loc[0, "x_m"] == 500.0
    assert not out_weak["interpolated"].any()

    strong_edge = _pose_series(
        [0.0, 0.2, 0.4],
        [500.0, 100.0, 102.0],
        [0.05, 0.60, 0.9],
    )
    out_strong = infill_low_confidence_keypoints(
        strong_edge, conf_threshold=0.3, max_infill_run=3
    )
    assert out_strong.loc[0, "x_m"] == 100.0
    assert bool(out_strong.loc[0, "interpolated"]) is True
    assert out_strong.loc[0, "keypoint_confidence"] == pytest.approx(0.05)


# ---------------------------------------------------------------------------
# 4. Latent NaN bypass fix in infill_low_confidence_keypoints
# ---------------------------------------------------------------------------


def test_infill_latent_nan_bypass_does_not_fill_long_nan_run() -> None:
    """Long NaN runs in the same stretch as a short infilled run must stay NaN."""
    times = [0.2 * i for i in range(9)]
    # Frames 1..5 are a 5-frame NaN run (> max_infill_run=3); frame 7 is a 1-frame low run.
    xs = [10.0, np.nan, np.nan, np.nan, np.nan, np.nan, 20.0, 999.0, 30.0]
    confs = [0.9, 0.05, 0.05, 0.05, 0.05, 0.05, 0.9, 0.05, 0.9]
    df = _pose_series(times, xs, confs)

    out = infill_low_confidence_keypoints(df, conf_threshold=0.3, max_infill_run=3)

    # Short interior run at frame 7 IS infilled to 25.0.
    assert out.loc[7, "x_m"] == pytest.approx(25.0)
    assert bool(out.loc[7, "interpolated"]) is True
    # Long NaN run at frames 1..5 must NOT be silently filled!
    assert out.loc[1:5, "x_m"].isna().all()
    assert not out.loc[1:5, "interpolated"].any()

    # Even if the long NaN run erroneously carried high confidence (0.9), it stays NaN.
    df_hi_nan = _pose_series(times, xs, [0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.05, 0.9])
    out_hi_nan = infill_low_confidence_keypoints(
        df_hi_nan, conf_threshold=0.3, max_infill_run=3
    )
    assert out_hi_nan.loc[7, "x_m"] == pytest.approx(25.0)
    assert out_hi_nan.loc[1:5, "x_m"].isna().all()


# ---------------------------------------------------------------------------
# 5. Endpoint-visibility gate & 17-keypoint invariant in interpolate_pose_3d
# ---------------------------------------------------------------------------


def test_interpolate_pose_3d_occluded_endpoint_preserves_17_finite_rows() -> None:
    """Occluded endpoints emit finite nearest-obs rows with conf=0.0, preserving 17 kps/frame."""
    rows: list[dict[str, object]] = []
    for k in range(17):
        kp = f"kp_{k:03d}"
        if k <= 12:
            # Both endpoints visible -> should linearly bridge to midpoint 110.0.
            c0, c2 = 0.9, 0.85
            v0, v2 = 0.9, 0.85
            s0, s2 = "visible", "visible"
            x0, x2 = 100.0, 120.0
        elif k <= 14:
            # One visible endpoint, one occluded noise endpoint -> must NOT linearly average to 500!
            c0, c2 = 0.9, 0.05
            v0, v2 = 0.9, 0.05
            s0, s2 = "visible", "occluded"
            x0, x2 = 100.0, 900.0
        else:
            # Both endpoints occluded -> must NOT linearly average to 500!
            c0, c2 = 0.05, 0.04
            v0, v2 = 0.05, 0.04
            s0, s2 = "occluded", "occluded"
            x0, x2 = 200.0, 800.0

        rows.append(
            {
                "frame_idx": 0,
                "timestamp_s": 0.0,
                "track_id": 1,
                "track_label": "child",
                "keypoint_name": kp,
                "x_m": x0,
                "y_m": 200.0,
                "z_m": 0.0,
                "keypoint_confidence": c0,
                "visibility_score": v0,
                "vis_state": s0,
                "raw_keypoint_confidence": c0,
            }
        )
        rows.append(
            {
                "frame_idx": 2,
                "timestamp_s": 0.4,
                "track_id": 1,
                "track_label": "child",
                "keypoint_name": kp,
                "x_m": x2,
                "y_m": 200.0,
                "z_m": 0.0,
                "keypoint_confidence": c2,
                "visibility_score": v2,
                "vis_state": s2,
                "raw_keypoint_confidence": c2,
            }
        )

    pose_df = pd.DataFrame(rows)
    target_ts = np.array([0.0, 0.2, 0.4])
    out = interpolate_pose_3d(
        pose_df,
        target_timestamps=target_ts,
        target_fps=5.0,
        max_gap_seconds=1.0,
        fill_confidence=0.0,
        min_endpoint_conf=0.30,
    )

    # Strict 17-rows-per-(frame_idx, track_id) invariant and zero NaNs everywhere.
    mid = out[np.isclose(out["timestamp_s"], 0.2)].set_index("keypoint_name")
    assert len(mid) == 17
    for col in (
        "x_m",
        "y_m",
        "z_m",
        "keypoint_confidence",
        "visibility_score",
        "raw_keypoint_confidence",
    ):
        assert np.all(np.isfinite(out[col].to_numpy(dtype=float)))
    assert not out["vis_state"].isna().any()

    # Valid-endpoint joints linearly bridged to 110.0, vis_state='inferred', conf=0.0.
    for k in range(13):
        row = mid.loc[f"kp_{k:03d}"]
        assert row["x_m"] == pytest.approx(110.0)
        assert bool(row["interpolated"]) is True
        assert row["keypoint_confidence"] == 0.0
        assert row["visibility_score"] == 0.0
        assert row["vis_state"] == "inferred"

    # Mixed visible/occluded joints NOT linearly averaged to 500.0; tie breaks to visible 100.0.
    for k in (13, 14):
        row = mid.loc[f"kp_{k:03d}"]
        assert row["x_m"] == pytest.approx(100.0)
        assert bool(row["interpolated"]) is True
        assert row["keypoint_confidence"] == 0.0
        assert row["visibility_score"] == 0.0
        assert row["vis_state"] == "occluded"

    # Both-occluded joints NOT linearly averaged to 500.0; use nearest finite obs (200.0).
    for k in (15, 16):
        row = mid.loc[f"kp_{k:03d}"]
        assert row["x_m"] == pytest.approx(200.0)
        assert bool(row["interpolated"]) is True
        assert row["keypoint_confidence"] == 0.0
        assert row["visibility_score"] == 0.0
        assert row["vis_state"] == "occluded"

    # Even when fill_confidence=None (direct call), occluded endpoints STILL get conf=0.0.
    out_none = interpolate_pose_3d(
        pose_df, target_timestamps=target_ts, target_fps=5.0, fill_confidence=None
    )
    mid_none = out_none[np.isclose(out_none["timestamp_s"], 0.2)].set_index(
        "keypoint_name"
    )
    assert mid_none.loc["kp_013", "keypoint_confidence"] == 0.0
    assert mid_none.loc["kp_015", "keypoint_confidence"] == 0.0
    assert mid_none.loc["kp_000", "keypoint_confidence"] == pytest.approx(0.875)


def test_interpolate_cli_defaults_fill_confidence_to_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """CLI main() passes fill_confidence=0.0 even when frame_index.csv is absent."""
    camera_dir = tmp_path / "camera_a"
    camera_dir.mkdir()
    pd.DataFrame(
        {
            "frame_idx": [0, 2],
            "timestamp_s": [0.0, 0.4],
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
            "timestamp_s": [0.0, 0.4],
            "track_id": [0, 0],
            "track_label": ["parent", "parent"],
            "keypoint_name": ["kp_000", "kp_000"],
            "x_m": [20.0, 40.0],
            "y_m": [30.0, 30.0],
            "z_m": [0.0, 0.0],
            "keypoint_confidence": [0.9, 0.9],
        }
    ).to_csv(camera_dir / "pose_3d.csv", index=False)

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "video-interpolate",
            "--camera-dir",
            str(camera_dir),
            "--target-fps",
            "5.0",
        ],
    )
    interpolate_mod.main()

    tracks_out = pd.read_csv(camera_dir / "tracks_2d_interpolated.csv")
    pose_out = pd.read_csv(camera_dir / "pose_3d_interpolated.csv")
    assert tracks_out.loc[tracks_out["interpolated"], "track_confidence"].eq(0.0).all()
    assert pose_out.loc[pose_out["interpolated"], "keypoint_confidence"].eq(0.0).all()


# ---------------------------------------------------------------------------
# 6. End-to-end additive column survival across interpolate -> infill -> smooth
# ---------------------------------------------------------------------------


def test_additive_columns_survive_interp_infill_smooth_pipeline() -> None:
    """visibility_score, vis_state, raw_keypoint_confidence, and extra cols survive intact."""
    # Observed at t=0.0, 0.4, 0.6, 0.8 (missing t=0.2); t=0.6 is low-vis to trigger infill.
    pose_in = pd.DataFrame(
        [
            {
                "frame_idx": 0,
                "timestamp_s": 0.0,
                "track_id": 1,
                "track_label": "child",
                "keypoint_name": "kp_005",
                "x_m": 100.0,
                "y_m": 150.0,
                "z_m": 0.0,
                "keypoint_confidence": 0.92,
                "visibility_score": 0.90,
                "vis_state": "visible",
                "raw_keypoint_confidence": 0.92,
                "custom_meta": "cam_a",
            },
            {
                "frame_idx": 2,
                "timestamp_s": 0.4,
                "track_id": 1,
                "track_label": "child",
                "keypoint_name": "kp_005",
                "x_m": 120.0,
                "y_m": 150.0,
                "z_m": 0.0,
                "keypoint_confidence": 0.88,
                "visibility_score": 0.86,
                "vis_state": "visible",
                "raw_keypoint_confidence": 0.88,
                "custom_meta": "cam_a",
            },
            {
                "frame_idx": 3,
                "timestamp_s": 0.6,
                "track_id": 1,
                "track_label": "child",
                "keypoint_name": "kp_005",
                "x_m": 500.0,
                "y_m": 150.0,
                "z_m": 0.0,
                "keypoint_confidence": 0.04,
                "visibility_score": 0.04,
                "vis_state": "occluded",
                "raw_keypoint_confidence": 0.04,
                "custom_meta": "cam_a",
            },
            {
                "frame_idx": 4,
                "timestamp_s": 0.8,
                "track_id": 1,
                "track_label": "child",
                "keypoint_name": "kp_005",
                "x_m": 140.0,
                "y_m": 150.0,
                "z_m": 0.0,
                "keypoint_confidence": 0.91,
                "visibility_score": 0.89,
                "vis_state": "visible",
                "raw_keypoint_confidence": 0.91,
                "custom_meta": "cam_a",
            },
        ]
    )
    target_ts = np.array([0.0, 0.2, 0.4, 0.6, 0.8])
    tracks = _tracks_series(target_ts.tolist(), bbox_h=200.0, track_id=1)

    step1 = interpolate_pose_3d(
        pose_in,
        target_timestamps=target_ts,
        target_fps=5.0,
        max_gap_seconds=1.0,
        fill_confidence=0.0,
    )
    step2 = infill_low_confidence_keypoints(
        step1,
        conf_threshold=0.3,
        max_infill_run=3,
        max_infill_gap_s=1.0,
        tracks_df=tracks,
    )
    step3 = smooth_pose_3d(step2, tau=0.15, conf_gate=0.3, tracks_df=tracks)

    for stage_df in (step1, step2, step3):
        for col in (
            "visibility_score",
            "vis_state",
            "raw_keypoint_confidence",
            "custom_meta",
            "interpolated",
        ):
            assert col in stage_df.columns
        assert len(stage_df) == 5
        assert np.all(np.isfinite(stage_df["visibility_score"].to_numpy(dtype=float)))
        assert np.all(
            np.isfinite(stage_df["raw_keypoint_confidence"].to_numpy(dtype=float))
        )
        assert set(stage_df["vis_state"]).issubset(
            {"visible", "inferred", "occluded", "out_of_frame"}
        )
        assert (stage_df["custom_meta"] == "cam_a").all()

    s3 = step3.sort_values("timestamp_s").reset_index(drop=True)
    # Observed visible frames stay raw with original visibility & raw confidence.
    assert s3.loc[0, "x_m"] == 100.0
    assert s3.loc[2, "x_m"] == 120.0
    assert s3.loc[4, "x_m"] == 140.0
    assert s3.loc[0, "raw_keypoint_confidence"] == pytest.approx(0.92)
    assert s3.loc[2, "visibility_score"] == pytest.approx(0.86)
    # Gap-filled t=0.2 stays conf=0.0 (never inflated to 0.299!), vis_state='inferred'.
    assert s3.loc[1, "keypoint_confidence"] == 0.0
    assert s3.loc[1, "visibility_score"] == 0.0
    assert s3.loc[1, "vis_state"] == "inferred"
    assert bool(s3.loc[1, "interpolated"]) is True
    # Infilled t=0.6 stays conf=0.04 (never inflated to 0.299!), vis_state='inferred'.
    assert s3.loc[3, "keypoint_confidence"] == pytest.approx(0.04)
    assert s3.loc[3, "visibility_score"] == pytest.approx(0.04)
    assert s3.loc[3, "vis_state"] == "inferred"
    assert bool(s3.loc[3, "interpolated"]) is True
    assert 120.0 < s3.loc[3, "x_m"] < 140.0


def test_despike_scale_aware_with_tracks_df() -> None:
    """With tracks_df (bbox_h=160 -> 0.35*160=56 px), 65 px blip is rejected while 25 px glimpse is kept."""
    times = [0.2 * i for i in range(9)]
    tracks = _tracks_series(times, bbox_h=160.0)
    confs = [0.9, 0.9, 0.05, 0.05, 0.31, 0.05, 0.05, 0.9, 0.9]

    wild_xs = [100.0, 100.0, 101.0, 102.0, 165.0, 102.0, 101.0, 100.0, 100.0]
    out_wild = infill_low_confidence_keypoints(
        _pose_series(times, wild_xs, confs),
        conf_threshold=0.3,
        max_infill_run=3,
        max_infill_gap_s=1.0,
        tracks_df=tracks,
    )
    assert not out_wild["interpolated"].any()
    np.testing.assert_allclose(out_wild["x_m"].to_numpy(), wild_xs)

    calm_xs = [100.0, 100.0, 500.0, 500.0, 125.0, 500.0, 500.0, 100.0, 100.0]
    out_calm = infill_low_confidence_keypoints(
        _pose_series(times, calm_xs, confs),
        conf_threshold=0.3,
        max_infill_run=3,
        max_infill_gap_s=1.0,
        tracks_df=tracks,
    )
    # 25 px <= 56 px, so the genuine glimpse is kept and flanking 2-frame gaps infill cleanly.
    assert out_calm.loc[[2, 3, 5, 6], "interpolated"].all()
    assert out_calm.loc[4, "x_m"] == 125.0


def test_out_of_frame_vis_state_zero_bleed_and_camera_pipeline_roundtrip(
    tmp_path: Path,
) -> None:
    """out_of_frame stays untouched with 0.0 px bleed; CSV camera pipeline preserves vis cols."""
    camera_dir = tmp_path / "camera_a"
    frames_dir = camera_dir / "frames"
    frames_dir.mkdir(parents=True)

    times = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8]
    pd.DataFrame(
        {
            "frame_idx": list(range(len(times))),
            "timestamp_s": times,
            "image_name": [f"frame_{i + 1:06d}.jpg" for i in range(len(times))],
            "window_name": ["grocery"] * len(times),
        }
    ).to_csv(frames_dir / "frame_index.csv", index=False)

    # Track observed at every frame except t=0.2 (short gap bridged).
    seen_idx = [0, 2, 3, 4, 5, 6, 7, 8, 9]
    tracks = _tracks_series([times[i] for i in seen_idx], bbox_h=200.0, track_id=1)
    tracks["frame_idx"] = seen_idx
    tracks.to_csv(camera_dir / "tracks_2d.csv", index=False)

    # Keypoint visible at t=0.0, 0.4; then out_of_frame for 6 frames (t=0.6..1.6 -> > 1.0 s); visible at t=1.8.
    pose_rows = []
    for i in seen_idx:
        oof = 3 <= i <= 8
        pose_rows.append(
            {
                "frame_idx": i,
                "timestamp_s": times[i],
                "track_id": 1,
                "track_label": "child",
                "keypoint_name": "kp_015",
                "x_m": 10_000.0 if oof else 100.0 + 10.0 * i,
                "y_m": 600.0 if oof else 300.0,
                "z_m": 0.0,
                "keypoint_confidence": 0.02 if oof else 0.9,
                "visibility_score": 0.0 if oof else 0.9,
                "vis_state": "out_of_frame" if oof else "visible",
                "raw_keypoint_confidence": 0.02 if oof else 0.9,
            }
        )
    pd.DataFrame(pose_rows).to_csv(camera_dir / "pose_3d.csv", index=False)

    interpolate_camera_outputs(
        InterpolationConfig(camera_dir=str(camera_dir), target_fps=5.0)
    )
    smooth_camera_outputs(
        SmoothingConfig(
            camera_dir=str(camera_dir),
            tau=0.15,
            conf_threshold=0.3,
            conf_gate=0.3,
        )
    )

    smooth_df = pd.read_csv(camera_dir / "pose_3d_smooth.csv").sort_values(
        "timestamp_s", ignore_index=True
    )
    assert len(smooth_df) == 10
    for col in (
        "visibility_score",
        "vis_state",
        "raw_keypoint_confidence",
        "interpolated",
    ):
        assert col in smooth_df.columns
    # Bridged frame at t=0.2 stays conf=0.0, vis_state='inferred', and receives 0.0 px bleed from 10_000.
    assert smooth_df.loc[1, "keypoint_confidence"] == 0.0
    assert smooth_df.loc[1, "vis_state"] == "inferred"
    assert bool(smooth_df.loc[1, "interpolated"]) is True
    assert 100.0 <= smooth_df.loc[1, "x_m"] <= 120.0
    # Long out_of_frame span (indices 3..8) stays untouched and labeled out_of_frame.
    assert (smooth_df.loc[3:8, "vis_state"] == "out_of_frame").all()
    assert (smooth_df.loc[3:8, "x_m"] == 10_000.0).all()
    # Visible frame at t=1.8 stays exact raw 190.0 with zero bleed from 10_000.
    assert smooth_df.loc[9, "x_m"] == 190.0
